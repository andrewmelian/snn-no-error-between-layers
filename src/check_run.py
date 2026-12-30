"""The locality test on a real trained network: python check_run.py run_name

Takes the run's own weights and real training images, computes the gradients of every module with the same kernels training
uses (before the optimiser), then wrecks all modules above a cut and computes them again. If any signal came down from above, the
gradients of the modules below the cut would change. They have to stay bit-identical for every cut. For a run trained with `reach` the main
layers up to `hops` modules below the cut may change (they hear their neighbours), but never across the border of a block (`cuts`);
their readouts and all modules further down may not. The output names, for every cut, the layers below it whose filters did change."""
import json, os, sys

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D, fast as F, model as M, train as TR

name = sys.argv[1]
cfg = {**TR.DEFAULT, **json.load(open(os.path.join(TR.RUNS, name, "config.json")))}
z = mx.load(os.path.join(TR.RUNS, name, "ckpt.npz"))
pre = "p." if any(k.startswith("p.") for k in z) else "ep."  # the published files hold only the averaged weights
params = M.full(tree_unflatten([(k[len(pre):], v) for k, v in z.items() if k.startswith(pre)]), cfg)
specs, _, _ = M.build(cfg, mx.random.key(0))
D.use(cfg["data"])
x, y = D.load(cfg["split"])
i = np.random.default_rng(0).permutation(len(x))[:32]
xb = M.see(mx.array(D._crop_flip(x[i], np.random.default_rng(1))), cfg)
Y = mx.eye(D.CLASSES)[mx.array(y[i])]
spike = M.make_spike(cfg["sgw"])


def updates(p):
    g = F.train_grads(p, specs, cfg, spike, xb, Y * (1 - cfg["ls"]) + cfg["ls"] / D.CLASSES, Y)[0]
    mx.eval(g)
    return [{k: np.array(v) for k, v in tree_flatten(m)} for m in g]


g = updates(params)
again = updates(params)
same = lambda a, b: all(np.array_equal(a[k], b[k]) for k in a)
assert all(same(a, b) for a, b in zip(g, again)), "the computation itself is not repeatable"
hops = cfg["hops"] if cfg["reach"] else 0
changed = {}  # layers below the cut (counted from 1) whose filters got another gradient
for cut in range(1, len(specs)):
    b = updates(params[:cut] + [tree_map(lambda a: a * -37.0 + 5.0, p) for p in params[cut:]])
    low = cut if cut in cfg["cuts"] else max(0, cut - hops, *[c for c in cfg["cuts"] if c < cut])  # the first module whose main layer may feel a wrecked one
    assert all(same(u, v) for u, v in zip(g[:low], b[:low])), f"modules below {low} feel a later module"
    own = lambda m: {k: v for k, v in m.items() if k.startswith("a")}  # everything that belongs to the module's readout
    for m in range(low, cut):
        assert own(g[m]) and same(own(g[m]), own(b[m])), f"the readout of module {m} feels a later module"
    assert not any(same(u, v) for u, v in zip(g[cut:], b[cut:])), "wrecking the later modules had no effect on themselves"
    changed[cut] = [m + 1 for m in range(cut) if not same(g[m], b[m])]
size = [float(np.abs(m["w"]).max()) for m in g]
assert min(size) > 0
print(json.dumps(dict(run=name, epoch=int(z["epoch"].item()), modules=len(specs), images=len(i), errors_travel_at_most_this_many_modules_down=min(hops, len(specs) - 1), blocks_they_never_leave=[int(c) + 1 for c in cfg["cuts"]] or None, updates_outside_that_range_unchanged=True, filters_that_changed_below_each_cut=changed,
                      largest_update_signal_in_each_main_layer=[float(f"{s:.2g}") for s in size])))
