"""Training one layer at a time, and what it saves in memory.

When no error passes between layers (`reach` 0), nothing a layer needs for learning comes from the layers above it. So a layer can see the spikes from
below, answer, learn and forget, and only then the next one starts. Backpropagation cannot do that: every layer has to keep its activity until the error
has come back from the top. train.py computes all layers together (simpler, a little faster); this file does the same step layer by layer.

    python one_layer.py same [STEPS]            the two ways give the same weights, on real practice pictures (6 steps from G's starting weights; 390 = one pass)
    python one_layer.py memory KIND [STEPS]     peak memory and time of one training step at G's full size, one KIND per process:
                                        backprop (settings of G_bp), hop (G), strict (G_own), layer (G_own, one layer at a time)
"""
import json, os, sys, time

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D, fast as F, model as M, train as TR


def layer_step(l, specs, cfg):
    """The whole training step of layer l and its own readout: forward, error, backward, optimiser, running means.
    In: its own state, the spikes and membranes of the layer below, the labels. Out: its new state, its spikes and membranes, its loss."""
    sp, first = specs[l], l == 0
    heard = any(b["src"] == l and b["res"] for b in specs)  # does a later layer use this one's membrane (shortcut)?

    def f(p, st, opt, ep, es, s, m, tgt, lr, step, mom):
        T, N = cfg["T"], s.shape[0] // (1 if first else cfg["T"])
        q = M.full([p], cfg, l)[0]
        if sp["res"]:
            m = M.shortcut(m.reshape(T, N, *m.shape[1:]), sp).reshape(T * N, sp["size"], sp["size"], sp["c"])
        c = F.fwd(q, sp, s, m if sp["res"] else None, cfg, first, heard)
        g, b, loss, _, _ = F.module_bwd(q, sp, c, F.side_fwd(q, sp, c["z"], cfg), cfg, tgt)
        g = M.shared([g], cfg, l)[0]
        new, opt = TR.opt_step([(f"{l}.{k}", v) for k, v in p.items()], [(f"{l}.{k}", v) for k, v in g.items()], opt, lr, step, cfg)
        p = {k.split(".", 1)[1]: v for k, v in new}
        st = tree_map(lambda a, b: a + 0.1 * (b - a), st, b)
        mean = lambda old, now: tree_map(lambda a, b: a + (1 - mom) * (b - a), old, now)
        return p, st, opt, mean(ep, p), mean(es, st), c["s"], c["mo"] if heard else None, loss
    return mx.compile(f)


def by_layer(fns, state, x, tgt, lr, step, mom):
    """One training step, one layer after the other. After every layer everything it computed is dropped, except its new state and what the next layer hears."""
    P, S, O, EP, ES = state
    s, m, losses = x.astype(F.F16), None, []
    for l, f in enumerate(fns):
        P[l], S[l], O[l], EP[l], ES[l], s, m, loss = f(P[l], S[l], O[l], EP[l], ES[l], s, m, tgt, lr, step, mom)
        mx.eval(P[l], S[l], O[l], EP[l], ES[l], s, m, loss)
        losses.append(loss)
    return mx.stack(losses)


def together(specs, cfg):
    """the step of train.py (without its pictures' mixing), for any rule"""
    spike = M.make_spike(cfg["sgw"])

    def f(params, stats, opt, ep, es, x, tgt, lr, step, mom):
        g, b, losses, _ = F.train_grads(M.full(params, cfg), specs, cfg, spike, x, tgt, tgt)
        new, opt = TR.opt_step(tree_flatten(params), tree_flatten(M.shared(g, cfg)), opt, lr, step, cfg)
        params = tree_unflatten(new)
        stats = [tree_map(lambda a, b: a + 0.1 * (b - a), a, c) for a, c in zip(stats, b)]
        mean = lambda old, now: tree_map(lambda a, b: a + (1 - mom) * (b - a), old, now)
        return params, stats, opt, mean(ep, params), mean(es, stats), losses
    return mx.compile(f)


def start(run, over={}):
    cfg = {**TR.DEFAULT, **json.load(open(os.path.join(TR.RUNS, run, "config.json"))), **over}
    D.use(cfg["data"])
    mx.set_cache_limit(int(cfg["cache_gb"] * 1e9))
    specs, params, stats = M.build(cfg, mx.random.key(cfg["seed"]))
    copy = lambda t: tree_map(lambda a: a + 0, t)
    return cfg, specs, params, stats, TR.opt_init(tree_flatten(params), cfg), copy(params), copy(stats)


def batches(cfg, n):
    x, y = D.load(cfg["split"])
    for k in range(n):
        i = np.random.default_rng([5, k]).permutation(len(x))[:cfg["batch"]]
        t = mx.eye(D.CLASSES)[mx.array(y[i])] * (1 - cfg["ls"]) + cfg["ls"] / D.CLASSES
        yield M.see(mx.array(D._crop_flip(x[i], np.random.default_rng([6, k]))), cfg), t, mx.array(np.full(len(cfg["arch"]), cfg["lr"] * (k + 1) / n, np.float32)), mx.array(k + 1, mx.float32), mx.array(min(cfg["ema"], (2 + k) / (11 + k)), mx.float32)


def split_state(params, stats, opt, ep, es):
    n = len(params)
    return [list(params), list(stats), [{k: v for k, v in opt.items() if k.startswith(f"{l}.")} for l in range(n)], list(ep), list(es)]


def same(steps=6):
    steps, all_equal, far = int(steps), 0, 0.0
    cfg, specs, *st = start("G", {"reach": 0.0})
    mx.eval(st)
    a, B, fa, fb = st, split_state(*st), together(specs, cfg), [layer_step(l, specs, cfg) for l in range(len(specs))]
    for k, (x, t, lr, step, mom) in enumerate(batches(cfg, steps)):
        *a, la = fa(*a, x, t, lr, step, mom)
        mx.eval(a, la)
        lb = by_layer(fb, B, x, t, lr, step, mom)
        mx.eval(lb)
        fl = lambda t: dict(tree_flatten(t))
        pa, pb = fl(a[0]), fl(B[0])
        worst = max((float((mx.abs(pa[n] - pb[n]).max() / (mx.abs(pa[n]).max() + 1e-30)).item()), n) for n in pa)
        equal = sum(bool(mx.array_equal(pa[n], pb[n]).item()) for n in pa)
        all_equal, far = all_equal + (equal == len(pa)), max(far, worst[0])
        if steps <= 10 or k + 1 == steps:
            print(json.dumps(dict(step=k + 1, losses_together=[round(float(v), 6) for v in la], losses_by_layer=[round(float(v), 6) for v in lb], weight_tables_equal_to_the_last_bit=f"{equal} of {len(pa)}", largest_relative_difference=worst)), flush=True)
    print(json.dumps(dict(steps=steps, steps_after_which_every_weight_table_is_equal_to_the_last_bit=all_equal, weight_tables=len(pa), largest_relative_difference=far)), flush=True)


def memory(kind, steps=25):
    steps = int(steps)
    cfg, specs, *st = start(dict(backprop="G_bp", hop="G").get(kind, "G"), {} if kind in ("backprop", "hop") else {"reach": 0.0})
    mx.eval(st)
    data = list(batches(cfg, 5))
    mx.eval([d[:1] + d[1:] for d in data])
    if kind == "layer":
        S, fns = split_state(*st), [layer_step(l, specs, cfg) for l in range(len(specs))]
        del st
        go = lambda d: mx.eval(by_layer(fns, S, *d))
    else:
        S, f = [st], together(specs, cfg)
        del st

        def go(d):  # the old state is let go of before anything is computed, so that its memory can be used for the new one, as in the layer-by-layer version
            *now, loss = f(*S.pop(), *d)
            S.append(now)
            mx.eval(now, loss)
    for d in data:
        go(d)
    mx.clear_cache()
    rest = mx.get_active_memory()
    mx.reset_peak_memory()
    t = time.time()
    for k in range(steps):
        go(data[k % len(data)])
    sec = (time.time() - t) / steps
    print(json.dumps(dict(kind=kind, batch=cfg["batch"], steps=steps, state_GB=round(rest / 1e9, 3), peak_GB=round(mx.get_peak_memory() / 1e9, 3), working_memory_GB=round((mx.get_peak_memory() - rest) / 1e9, 3), ms_per_step=round(1000 * sec))), flush=True)


if __name__ == "__main__":
    dict(same=same, memory=memory)[sys.argv[1]](*sys.argv[2:])
