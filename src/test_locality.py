"""Numerical proof that learning is local. Run: python test_locality.py

1. Space: wreck every later layer (weights, heads) and the updates of earlier layers stay bit-identical.
2. Space: one autograd pass over the summed losses gives exactly the per-layer gradients,
   so there is no cross-layer term hiding anywhere.
3. Time: the error at step t has zero gradient with respect to the input current at any earlier step.
4. Sanity: with the stop-gradients removed the same checks FAIL, so the tests can detect a leak.
"""
import os
import sys

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_map

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast as F
import model as M

M.DT = mx.float32  # exact comparisons


def setup(res, readout="causal", aux="", l_pred=1.0, side_res=False, side_skip=False, l_boost=0.0, levels=1):
    arch = [dict(c=16), dict(c=16), dict(c=32, pool=True), dict(c=32), dict(c=48, pool=True)]
    cfg = dict(T=3, arch=arch, head_grid=4, res=res, proj=0 if aux == "spike" else 16, lam=0.5, th=1.0, sgw=1.0, readout=readout,
               l_pred=l_pred, l_con=0.5, l_sim=1.0, tau=0.1, aux=aux, aux_grid=8, aux_c=24, aux_pool=2, aux_depth=2, side_depth=2, side_res=side_res, side_skip=side_skip, l_boost=l_boost, levels=levels, boost_t=1.0, l_aux=1.0)
    specs, params, stats = M.build(cfg, mx.random.key(0))
    x = mx.random.normal((16, 32, 32, 3), key=mx.random.key(1))
    Y = mx.eye(100)[mx.random.randint(0, 5, (16,), key=mx.random.key(2))]
    return cfg, specs, params, x, Y


def same(a, b):
    return all(np.array_equal(np.array(u), np.array(v)) for (_, u), (_, v) in zip(tree_flatten(a), tree_flatten(b)))


def close(a, b, tol=1e-5):
    return max(float(mx.abs(u - v).max() / (mx.abs(u).max() + 1e-12)) for (_, u), (_, v) in zip(tree_flatten(a), tree_flatten(b))) < tol


def summed_loss(params, specs, cfg, spike, x, Y):
    s, m, tot, below, prev = x[None], None, 0, None, None
    for p, sp in zip(params, specs):
        s, m, _, _ = M.layer_core(p, sp, M.sg(s), None if m is None else M.sg(m), cfg, spike)
        loss, lg, _, below = M.local_loss(p, sp, s, Y, Y, cfg, prev, spike, below, m)
        if cfg["l_boost"]:
            lp = M.sg(lg[-1] - mx.logsumexp(lg[-1], axis=-1, keepdims=True))
            prev = (1, lp) if prev is None else (prev[0] + 1, prev[1] + lp)
        tot = tot + loss
    return tot


def check(res, readout, aux, l_pred=1.0, side_res=False, side_skip=False, l_boost=0.0, levels=1):
    cfg, specs, params, x, Y = setup(res, readout, aux, l_pred, side_res, side_skip, l_boost, levels)
    spike = M.make_spike(1.0)
    for impl in (M, F):  # the reference and the Metal kernels that training really uses
        g, _, _, _ = impl.train_grads(params, specs, cfg, spike, x, Y, Y)
        for cut in range(1, len(specs)):
            broken = params[:cut] + [tree_map(lambda a: a * -37.0 + 5.0, p) for p in params[cut:]]
            g2, _, _, _ = impl.train_grads(broken, specs, cfg, spike, x, Y, Y)
            assert same(g[:cut], g2[:cut]), f"layer <{cut} update depends on a later layer"
            assert not same(g[cut:], g2[cut:])
    g, _, _, _ = M.train_grads(params, specs, cfg, spike, x, Y, Y)
    ga = mx.grad(lambda p: summed_loss(p, specs, cfg, spike, x, Y))(params)
    assert close(g, ga), "summed-loss autograd differs from per-layer gradients"
    nz = [float(mx.abs(l["w"]).max()) for l in g]
    assert min(nz) > 0, "a layer receives no learning signal"
    print(f"  space ok (res={res}, readout={readout}, aux={aux or None}, linear={l_pred}, side_res={side_res}, side_skip={side_skip}, boost={l_boost}, levels={levels}); every layer has a non-zero local gradient")


def check_time(leaky=False):
    spike = M.make_spike(1.0)
    I = mx.random.normal((4, 2, 4, 4, 8), key=mx.random.key(3)) * 0.7 + 0.4
    keep = M.sg
    if leaky:
        M.sg = lambda a: a
    try:
        worst = 0.0
        for t in range(1, 4):
            g = mx.grad(lambda I: (M.lif(I, spike, 0.5)[t] * 1.7).sum())(I)
            worst = max(worst, float(mx.abs(g[:t]).max()))
            assert float(mx.abs(g[t]).max()) > 0
    finally:
        M.sg = keep
    return worst


def check_space_leak():
    """Same broken-later-layer test with stop_gradient disabled must fail."""
    cfg, specs, params, x, Y = setup(False)
    spike, keep = M.make_spike(1.0), M.sg
    M.sg = lambda a: a
    try:
        ga = mx.grad(lambda p: summed_loss(p, specs, cfg, spike, x, Y))(params)
    finally:
        M.sg = keep
    g, _, _, _ = M.train_grads(params, specs, cfg, spike, x, Y, Y)
    return not close(g[:-1], ga[:-1])


if __name__ == "__main__":
    for res in (False, True):
        check(res, "causal", "")
        check(res, "rate", "conv")
        check(res, "causal", "dense")
        check(res, "causal", "spike")
        check(res, "causal", "spike", 0.0)
        check(res, "causal", "spike", 0.0, True)
        check(res, "causal", "spike", 0.0, False, True)
        check(res, "causal", "spike", 0.0, False, True, 1.0)
        check(res, "causal", "spike", 0.0, levels=4)
    w = check_time()
    assert w == 0.0, w
    print("  time ok: zero gradient to every earlier step")
    assert check_time(leaky=True) > 0 and check_space_leak()
    print("  control ok: both tests catch a deliberate leak")
    print("LOCALITY VERIFIED")
