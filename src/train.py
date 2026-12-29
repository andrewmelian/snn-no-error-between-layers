"""Train a locally-learned spiking network. Usage: python train.py '{"name": "...", ...overrides}'"""
import json
import math
import os
import shutil
import sys
import time
from functools import partial

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import fast as F
import model as M

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs")


def vgg(widths, pools):
    return [dict(c=c, pool=(i in pools)) for i, c in enumerate(widths)]


ARCH = {
    # pool index i: layer i halves resolution before its spikes
    "p8": vgg([128, 128, 256, 256, 512, 512, 512, 512], {2, 4, 6}),
    "p6": vgg([128, 256, 256, 512, 512, 512], {1, 3, 5}),
    "r12": vgg([128] * 3 + [256] * 4 + [512] * 5, {3, 7}),
}

DEFAULT = dict(
    data="c100",  # or "c10" (CIFAR-10)
    name="dev", seed=0, arch="p8", res=False, T=2, lam=0.5, th=1.0, sgw=1.0, levels=1,
    epochs=30, batch=128, opt="adamw", lr=1e-3, wd=0.01, warm=2, final_lr=0.01,
    head_grid=4, aux="", aux_grid=8, aux_c=256, aux_pool=2, aux_depth=1, side_depth=1, side_res=False, side_skip=False, side_min=4, heads=1, aux_rate=False, l_aux=1.0, l_boost=0.0, boost_t=1.0, l_kd=0.0, kd_tau=1.0, kd_ramp=0.5, teacher="", readout="causal", proj=0, l_pred=1.0, l_con=0.0, l_sim=0.0, tau=0.1,
    ls=0.1, mix=0.0, mix_off=0.0, aug="basic", cutout=0, altflip=False, ema=0.998, split="train45", eval_every=1, workers=2,
    stagger=0.0,  # 0.5: layer 0 finishes its schedule at 50% of training, the last layer at 100%
    cache_gb=1.5, max_hours=0, ckpt_every=5, init_from="", trunk_from="", trunk_n=0,
    sym="",  # e.g. "88882222", one digit per layer: every filter of the layer is used in 8 orientations (turned and mirrored) or in 2 (mirrored); see model.full
    side_sym=0,  # the same for the layers inside the readouts: 2 or 8 orientations (at most as many as the main layer they read)
    grey=False,  # the network sees only the brightness of the pictures, no colours: it has to go by shape
    turn=False,  # every picture is turned by 0, 90, 180 or 270 degrees and the readouts have to name the class and the turn: 400 answers
    own4=0.0,  # > 0 (with turn): every batch holds each picture in all four turns (4x the work per picture), and each readout learns to give, from a
               # single look at the upright picture, the mean answer it gives itself over the four turns. Weight of that part of the loss
    reach=0.0,  # > 0: a main layer also gets the error of the next module's readout, times this weight; it goes no further down
    hops=1,  # how many modules down such an error may travel. 99 = all the way (ordinary backpropagation), only to measure what locality costs
    top=False,  # with hops=99: the main layers learn from the last readout's error alone (textbook end-to-end backpropagation). The other readouts
                # still learn to read their layer and still vote, but the layers do not hear them. Only for the comparison with backpropagation
    cuts=(),  # modules (counted from 0) that hand nothing down: they start a new block, and with hops=99 errors stay inside the blocks
    rho=0.0, rho_on=False,  # sharpness-aware learning inside each module (fast.uphill); twice the work per step
    rho_last=0,  # n > 0: only in the last n epochs
    rho_part=0,  # n > 1: the way uphill is found with 1/n of the batch only, which costs 1/n of a step instead of a whole one; the whole network then
                 # learns from there (without it every module sees the spikes of the undisturbed network below)
    rho_ramp=False,  # strength grows with depth: nothing for the first module, all of it for the last. The lower ones have few weights and do not learn by heart
    msam=0.0,  # sharpness-aware learning at no extra cost (Momentum-SAM, arXiv 2401.12033): the gradient is measured at a point ahead of the weights,
               # against the running mean of the module's own past gradients, instead of measuring it twice. rho_on and rho_last apply to it too
    ema_ramp=10,  # the running mean of the weights covers about the last 1/(ema_ramp - 1) of the steps until `ema` limits it; 2 = plain mean of all steps
    cycle=0,  # n > 0: the augmented pictures of n epochs are used again and again, so a teacher has to answer each of them only once
    aug_seed=None, shift=0,
    keep=(),  # epochs after which a copy of the whole state is kept, as ckpt_keep<epoch>.npz
    fork="",  # e.g. "G/ckpt_keep100.npz": go on from this kept state (weights, optimiser, epoch) of another run, with this run's own seed
)


# ---------------------------------------------------------------- optimisers (all strictly per layer)
def is_conv(path):
    return path.endswith(".w")


def decays(path):
    k = path.split(".")[-1]
    return k in ("w", "hw", "pw", "ahw") or k.startswith("aw")


def orth(G, steps=5):
    """Newton-Schulz orthogonalisation of one layer's update (Muon)."""
    X = G.reshape(G.shape[0], -1)
    tr = X.shape[0] > X.shape[1]
    X = X.T if tr else X
    X = (X / (mx.linalg.norm(X) + 1e-7)).astype(M.DT)
    for _ in range(steps):
        A = X @ X.T
        B = A @ X
        X = 3.4445 * X - 4.7750 * B + 2.0315 * (A @ B)
    X = X.T if tr else X
    return X.astype(mx.float32).reshape(G.shape)


def opt_init(flat, cfg):
    st = {}
    for k, v in flat:
        st[k] = dict(m=mx.zeros_like(v))
        if cfg["opt"] == "adamw" or (cfg["opt"] == "muon" and not is_conv(k)):
            st[k]["v"] = mx.zeros_like(v)
    return st


def opt_step(flat_p, flat_g, st, lrs, step, cfg):
    new_p, new_s = [], {}
    wds = [cfg["wd"] * d.get("wd_mult", 1.0) for d in cfg["arch"]]
    flat_g = dict(flat_g)
    for k, p in flat_p:
        g = flat_g[k].astype(mx.float32)
        lr, wd = lrs[int(k.split(".")[0])], wds[int(k.split(".")[0])]
        s = st[k]
        if cfg["opt"] == "sgd":
            if decays(k):
                g = g + wd * p
            m = 0.9 * s["m"] + g
            new_s[k] = dict(m=m)
            p = p - lr * (g + 0.9 * m)
        elif "v" in s:
            m = 0.9 * s["m"] + 0.1 * g
            v = 0.999 * s["v"] + 0.001 * g * g
            new_s[k] = dict(m=m, v=v)
            a_lr = lr if cfg["opt"] == "adamw" else lr * cfg.get("aux_lr", 0.05)
            u = (m / (1 - 0.9 ** step)) / (mx.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
            if decays(k):
                p = p * (1 - a_lr * wd)
            p = p - a_lr * u
        else:  # muon on convolutions: unit-norm filters, orthogonalised step
            m = 0.9 * s["m"] + g
            new_s[k] = dict(m=m)
            u = orth(g + 0.9 * m)
            scale = math.sqrt(p.shape[0])  # normalised so lr is a relative step size
            p = p - lr * u * (mx.linalg.norm(p) / scale)
            if cfg.get("wnorm", True):
                p = p * (scale / (mx.linalg.norm(p) + 1e-7))
        new_p.append((k, p))
    return new_p, new_s


# ---------------------------------------------------------------- run
def run(over):
    cfg = {**DEFAULT, **over}
    D.use(cfg["data"])
    if isinstance(cfg["arch"], str):
        s = cfg["arch"]  # preset name, or e.g. "128,128,256p,256" where p = halve resolution in that layer
        cfg["arch"] = [dict(c=int(k.rstrip("p")), pool=k.endswith("p")) for k in s.split(",")] if "," in s else [dict(d) for d in ARCH[s]]
        w = over.get("width", 1.0)
        for d in cfg["arch"]:
            d["c"] = int(d["c"] * w)
    out = os.path.join(RUNS, cfg["name"])
    os.makedirs(out, exist_ok=True)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    log = open(os.path.join(out, "log.jsonl"), "a")

    def emit(**r):
        log.write(json.dumps(r) + "\n")
        log.flush()
        print(json.dumps(r), flush=True)

    mx.set_cache_limit(int(cfg["cache_gb"] * 1e9))
    spike = M.make_spike(cfg["sgw"])
    M.DT = mx.float32  # evaluation uses exact float32 convolutions; training uses the fast kernels
    specs, params, stats = M.build(cfg, mx.random.key(cfg["seed"]))
    per = M.macs(cfg)
    n_par = sum(v.size for k, v in tree_flatten(params))
    n_conv = sum(v.size for k, v in tree_flatten(params) if is_conv(k))

    xtr, ytr = D.load(cfg["split"])
    xva, yva = D.load("val") if cfg["split"] in ("train45", "train11") else (None, None)
    loader = D.Loader(xtr, ytr, cfg["batch"], cfg["aug"], cfg["cutout"], cfg["seed"], cfg["workers"], cfg["altflip"], cfg["aug_seed"], cfg["shift"], cfg["cycle"])
    total = cfg["epochs"] * loader.steps
    emit(event="start", gmacs_per_step=round(sum(per) / 1e9, 3), T=cfg["T"], params_M=round(n_par / 1e6, 2),
         conv_params_M=round(n_conv / 1e6, 2), steps=total, layers=len(specs))

    flat = tree_flatten(params)
    opt = opt_init(flat, cfg)
    ema_p, ema_s = params, stats
    start_epoch, step = 0, 0
    ck = os.path.join(out, "ckpt.npz")
    if cfg["fork"] and not os.path.exists(ck):
        shutil.copy(os.path.join(RUNS, cfg["fork"]), ck + ".tmp")
        os.replace(ck + ".tmp", ck)
    if os.path.exists(ck):
        z = mx.load(ck)
        g = lambda pre: tree_unflatten([(k[len(pre):], v) for k, v in z.items() if k.startswith(pre)])
        params, stats, ema_p, ema_s = g("p."), g("s."), g("ep."), g("es.")
        opt = {}
        for k, v in z.items():
            if k.startswith("o."):
                name, slot = k[2:].rsplit("|", 1)
                opt.setdefault(name, {})[slot] = v
        start_epoch = int(z["epoch"].item())
        step = start_epoch * loader.steps
        emit(event="resume", epoch=start_epoch)
    elif cfg["init_from"]:
        z = mx.load(os.path.join(RUNS, cfg["init_from"], "ckpt.npz"))
        params = tree_unflatten([(k[3:], v) for k, v in z.items() if k.startswith("ep.")])
        old = tree_unflatten([(k[3:], v) for k, v in z.items() if k.startswith("es.")])
        T = cfg["T"]
        fit = lambda a: mx.concatenate([a] + [a[-1:]] * max(0, T - a.shape[0]))[:T]
        stats = tree_map(fit, old)
        ema_p, ema_s = params, stats

    if cfg["trunk_from"] and not os.path.exists(ck):  # start with the first layers of a finished run (design probes)
        z = mx.load(os.path.join(RUNS, cfg["trunk_from"], "ckpt.npz"))
        for t, pre in ((params, "ep."), (stats, "es.")):
            old = tree_unflatten([(k[3:], v) for k, v in z.items() if k.startswith(pre)])
            t[:cfg["trunk_n"]] = old[:cfg["trunk_n"]]
            for l, d in enumerate(cfg["arch"]):  # {"like": k}: this module starts as a copy of the finished run's module k
                if "like" in d:
                    assert {k: v.shape for k, v in tree_flatten(t[l])} == {k: v.shape for k, v in tree_flatten(old[d["like"]])}
                    t[l] = dict(old[d["like"]])
        ema_p, ema_s = params, stats

    teach, tspec = [], []  # finished columns whose vote is an extra soft label (comma-separated run names)
    tnames = list(filter(None, cfg["teacher"].split(",")))
    for n in tnames:
        tcfg = {**DEFAULT, **json.load(open(os.path.join(RUNS, n, "config.json")))}
        z = mx.load(os.path.join(RUNS, n, "ckpt.npz"))
        teach.append([tree_unflatten([(k[3:], v) for k, v in z.items() if k.startswith(pre)]) for pre in ("ep.", "es.")])
        tspec.append((M.build(tcfg, mx.random.key(0))[0], tcfg))

    assert not (teach and cfg["grey"]), "a teacher would be shown the pupil's version of the pictures"
    eye = mx.eye(D.CLASSES)

    nl = len(specs)
    mult = np.array([0.0 if d.get("frozen") else d.get("lr_mult", 1.0) for d in cfg["arch"]])
    ends = np.array([total * (1 - cfg["stagger"] * (1 - l / max(1, nl - 1))) for l in range(nl)])

    def lr_at(s):
        """One learning rate per layer: with stagger > 0 lower layers settle first."""
        w = cfg["warm"] * loader.steps
        if s < w:
            return (mult * cfg["lr"] * (s + 1) / w).astype(np.float32)
        t = np.clip((s - w) / np.maximum(1, ends - w), 0, 1)
        return (mult * cfg["lr"] * (cfg["final_lr"] + (1 - cfg["final_lr"]) * 0.5 * (1 + np.cos(np.pi * t)))).astype(np.float32)


    def mixed(x, x2w, box):
        """normalised pictures after mixup / cutmix with the reversed batch: x2w = weight of partner image, box = cutmix mask"""
        x = M.see(x, cfg)
        xr = x[::-1]
        return mx.where(box[None, :, :, None] > 0, xr, x * (1 - x2w) + xr * x2w)

    @mx.compile
    def ask(teachers, x, x2w, box):
        """The joint vote of the finished columns on the very pictures the pupil gets."""
        x = mixed(x, x2w, box)
        return (sum(F.forward_vote(*t, s, c, x) for t, (s, c) in zip(teachers, tspec)) / len(tspec)).astype(mx.float16)

    def train_step(cfg, params, stats, opt, ema_p, ema_s, x, y, x2w, box, lr, step, mom, kd, soft):
        x = mixed(x, x2w, box)
        Y = eye[y]
        Yr = Y[::-1]
        a = mx.where(box.max() > 0, box.mean(), x2w)
        Y = Y * (1 - a) + Yr * a
        if cfg["own4"]:
            x, Y = mx.concatenate([x] * 4), mx.concatenate([Y] * 4)
        if cfg["turn"]:  # a quarter of the batch per orientation; the order of the pictures is random anyway
            q = len(x) // 4
            x = mx.concatenate([M.turned(x[k * q:(k + 1) * q], k) for k in range(4)])
            Y = (mx.repeat(mx.eye(4), q, axis=0)[:, :, None] * Y[:, None]).reshape(len(x), 4 * D.CLASSES)
        tgt = Y * (1 - cfg["ls"]) + cfg["ls"] / Y.shape[1]
        own_params, params = params, M.full(params, cfg)
        assert not (cfg["sym"] and cfg["msam"])
        ahead = lambda l, p, c: F.uphill(p, {k: opt[f"{l}.{k}"]["m"] for k in p}, -c["msam"] * F.ramp(cfg, l), bool(c["rho_on"])) if c["msam"] else p
        at = [ahead(l, p, M.lcfg(cfg, sp)) for l, (p, sp) in enumerate(zip(params, specs))]
        if cfg["rho"] and cfg["rho_part"]:  # every module's own error on a part of the batch tells it where uphill is
            n = len(x) // cfg["rho_part"]
            up, bst0 = F.train_grads(params, specs, {**cfg, "rho": 0.0, "reach": 0.0}, spike, x[:n], tgt[:n], Y[:n])[:2]
            at = [F.uphill(p, g, cfg["rho"] * F.ramp(cfg, l), bool(cfg["rho_on"])) for l, (p, g) in enumerate(zip(params, up))]
        grads, bst, losses, accs = F.train_grads(at, specs, {**cfg, "rho": 0.0} if cfg["rho_part"] else cfg, spike, x, tgt, Y, kd, soft.astype(mx.float32) if teach else None)
        if cfg["rho"] and cfg["rho_part"]:
            bst = bst0  # the normalisation statistics belong to the weights themselves, not to the point uphill
        params, grads = own_params, M.shared(grads, cfg)
        fp, fg = tree_flatten(params), tree_flatten(grads)
        new_p, opt = opt_step(fp, fg, opt, lr, step, cfg)
        params = tree_unflatten(new_p)
        stats = [a if b is None else tree_map(lambda a, b: a + 0.1 * (b - a), a, b) for a, b in zip(stats, bst)]
        ema_p = tree_map(lambda a, b: a + (1 - mom) * (b - a), ema_p, params)
        ema_s = tree_map(lambda a, b: a + (1 - mom) * (b - a), ema_s, stats)
        return params, stats, opt, ema_p, ema_s, losses, accs

    csteps = {late: mx.compile(partial(train_step, {**cfg, **{k: cfg[k] if late or not cfg["rho_last"] else 0.0 for k in ("rho", "msam")}})) for late in (False, True)}
    cpred = mx.compile(lambda p, s, x: M.predict(M.full(p, cfg), s, specs, cfg, spike, M.see(x, cfg)))

    def answers(p, s, x, k=None):
        outs, rates = [], []
        for i in range(0, len(x), 100):  # small batches: the exact float32 convolutions need a lot of memory
            o, r = cpred(p, s, mx.array(np.ascontiguousarray(M.turned(x[i:i + 100], k or 0))))
            mx.eval(o, r)
            outs.append(np.array(o)[..., M.block(cfg, k)])
            rates.append(np.array(r))
        o = np.concatenate(outs, 1)  # [L, N, 100] linear readouts, then [L, N, 100] spiking side readouts if any
        return o, o - np.log(np.exp(o - o.max(-1, keepdims=True)).sum(-1, keepdims=True)) - o.max(-1, keepdims=True), rates

    def evaluate(p, s, x, y):
        o, lp, rates = answers(p, s, x)
        layer = (o.argmax(-1) == y).mean(1)
        n = len(specs)
        vote = lambda q: [float((q[k:].mean(0).argmax(-1) == y).mean()) for k in range(n)]
        cum = vote(lp[:n])
        w = np.sqrt(np.arange(n) + 1.0)  # the fixed voting rule of the final network: layer l votes with weight sqrt(l)
        r = dict(vote=float((np.tensordot(w, lp[:n], 1).argmax(-1) == y).mean()), last=float(layer[n - 1]), ens=max(cum), ens_all=cum[0], ens_from=int(np.argmax(cum)))
        if cfg["turn"]:  # four looks: the picture in all four orientations
            four = sum(answers(p, s, x, k)[1] for k in range(4))
            r.update(vote4=float((np.tensordot(w, four[:n], 1).argmax(-1) == y).mean()), layers4=[round(float(a), 4) for a in (four.argmax(-1) == y).mean(1)])
        if len(o) > n:
            hid, both = vote(lp[n:]), vote(lp[:n] + lp[n:])
            r.update(hlast=float(layer[-1]), hens=max(hid), hens_all=hid[0], hens_from=int(np.argmax(hid)), both=max(both), both_all=both[0])
        return dict(r, layers=[round(float(a), 4) for a in layer], rate=[round(float(r), 3) for r in np.mean(rates, 0)])

    def save(epoch):
        d = {"epoch": mx.array(epoch)}
        for pre, t in (("p.", params), ("s.", stats), ("ep.", ema_p), ("es.", ema_s)):
            d.update({pre + k: v for k, v in tree_flatten(t)})
        for k, slots in opt.items():
            d.update({f"o.{k}|{n}": v for n, v in slots.items()})
        tmp = ck.replace(".npz", ".tmp.npz")
        np.savez(tmp, **{k: np.array(v) for k, v in d.items()})  # mx.savez stops at 1,024 arrays
        os.replace(tmp, ck)

    t_run = time.time()
    rng = np.random.default_rng(cfg["seed"] + 777)
    for e in range(start_epoch, cfg["epochs"]):
        t0, L, A = time.time(), [], []
        mix_p = cfg["mix"] if e < cfg["epochs"] * (1 - cfg["mix_off"]) else 0.0
        cstep = csteps[e >= cfg["epochs"] - cfg["rho_last"]]
        sheet, bank, asked = None, None, []  # the teachers' answers for this epoch, in the order of the pictures
        if cfg["cycle"]:  # same pictures, same order and same mixing as `cycle` epochs ago
            rng = np.random.default_rng([cfg["seed"] + 777, loader.aug_epoch(e)])
            if teach:
                sheet = os.path.join(out, "answers", f"{'mixed' if mix_p else 'plain'}_{loader.aug_epoch(e)}.npy")
                bank = np.load(sheet) if os.path.exists(sheet) else None
        for i, (xb, yb, _) in enumerate(loader.epoch(e, prefetch=e + 1 < cfg["epochs"])):
            x2w, box = 0.0, np.zeros((32, 32), np.float32)
            if rng.random() < mix_p:
                lamb = rng.beta(1.0, 1.0)
                if rng.random() < 0.5:
                    x2w = min(lamb, 1 - lamb)
                else:
                    h = int(round(32 * math.sqrt(1 - lamb)))
                    cy, cx = rng.integers(0, 32, 2)
                    box[max(0, cy - h // 2):cy + (h + 1) // 2, max(0, cx - h // 2):cx + (h + 1) // 2] = 1
            soft = mx.zeros((1,))
            if teach:
                soft = ask(teach, mx.array(xb), mx.array(x2w, mx.float32), mx.array(box)) if bank is None else mx.array(bank[i * cfg["batch"]:(i + 1) * cfg["batch"]])
                asked.append(soft)
            step += 1
            mom = min(cfg["ema"], (1 + step) / (cfg["ema_ramp"] + step))
            params, stats, opt, ema_p, ema_s, losses, accs = cstep(
                params, stats, opt, ema_p, ema_s, mx.array(xb), mx.array(yb), mx.array(x2w, mx.float32),
                mx.array(box), mx.array(lr_at(step - 1)), mx.array(step, mx.float32), mx.array(mom, mx.float32),
                mx.array(cfg["l_kd"] * min(1.0, step / max(1.0, cfg["kd_ramp"] * total)), mx.float32), soft)
            mx.async_eval(params, stats, opt, ema_p, ema_s, losses, accs)
            L.append(losses)
            A.append(accs)
            if len(L) % 20 == 0:
                mx.eval(L[-10])
        L, A = np.array(mx.stack(L)).mean(0), np.array(mx.stack(A)).mean(0)
        if sheet and bank is None:
            os.makedirs(os.path.dirname(sheet), exist_ok=True)
            np.save(sheet + ".tmp.npy", np.concatenate([np.array(a) for a in asked]))
            os.replace(sheet + ".tmp.npy", sheet)
        r = dict(epoch=e + 1, sec=round(time.time() - t0, 1), loss=[round(float(v), 3) for v in L],
                 tr=[round(float(v), 3) for v in A], mem=round(mx.get_peak_memory() / 1e9, 2))
        if not np.isfinite(L).all():
            emit(event="diverged", **r)
            break
        if xva is not None and ((e + 1) % cfg["eval_every"] == 0 or e + 1 == cfg["epochs"]):
            r["val"] = evaluate(ema_p, ema_s, xva, yva)
        emit(**r)
        if (e + 1) % cfg["ckpt_every"] == 0 or e + 1 == cfg["epochs"] or e + 1 in cfg["keep"]:
            save(e + 1)
        if e + 1 in cfg["keep"]:
            shutil.copy(ck, os.path.join(out, f"ckpt_keep{e + 1}.npz"))
    emit(event="done", hours=round((time.time() - t_run) / 3600, 3))
    loader.close()


if __name__ == "__main__":
    run(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
