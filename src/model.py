"""A deep spiking network in which every layer learns only from its own local loss.

Locality rules enforced here (and checked numerically in test_locality.py):
  * space: each layer's input is wrapped in stop_gradient, so no gradient crosses a layer.
  * time:  the membrane carried from t-1 is wrapped in stop_gradient, so there is no BPTT.
           The weight update at step t uses only step-t spikes, membrane and local error.
  * no pretrained teacher: the only outside signal a layer gets is the class label.

Layer l:  I = Norm(conv(spikes_{l-1}));  m = I + shortcut;  s = LIF(m);  local loss on s.
Everything passed between layers is a binary spike, plus the membrane shortcut when res=True
(MS-ResNet style: a membrane-to-membrane addition, never fed to a convolution un-spiked).

Tensors are [T, N, H, W, C].
"""
import math

import mlx.core as mx
import numpy as np

import data as D

DT = mx.bfloat16
sg = mx.stop_gradient


# ---------------------------------------------------------------- spike function
def make_spike(width):
    @mx.custom_function
    def spike(v):
        return (v >= 0).astype(v.dtype)

    @spike.vjp
    def spike_vjp(primals, cotangent, output):
        v = primals
        return cotangent * mx.maximum(1 - mx.abs(v) / width, 0) / width

    return spike


def make_count(levels):
    """Spike count 0..levels of a neuron that integrates its input and then fires once per threshold it has crossed
    (soft reset, half a threshold of head start). Trained as a count, deployed as `levels` steps of 0/1 spikes: synapses are
    linear, so the sum of the currents of single spikes is the current of the count (I-LIF, arXiv 2407.20708).
    Surrogate gradient: 1 inside the working range [0, levels], 0 outside."""
    @mx.custom_function
    def count(v):
        return mx.clip(mx.round(v), 0, levels)

    @count.vjp
    def count_vjp(primals, cotangent, output):
        return cotangent * ((primals >= 0) & (primals <= levels)).astype(primals.dtype)

    return count


def lif(I, spike, lam, th=1.0, levels=1):
    """Leaky integrate-and-fire with soft reset. Membrane history is detached (no BPTT).
    levels > 1: up to that many spikes per step t, see make_count."""
    u, out, count = None, [], make_count(levels) if levels > 1 else None
    for t in range(I.shape[0]):
        m = I[t] if u is None else I[t] + lam * sg(u)
        s = spike(m - th) if count is None else count(m / th)
        out.append(s)
        u = sg(m) - th * sg(s)
    return mx.stack(out)


# ---------------------------------------------------------------- normalisation
def norm_train(x, g, b, eps=1e-5):
    """Batch norm with separate statistics per time step, so it stays local in time."""
    x = x.astype(mx.float32)
    mu = x.mean(axis=(1, 2, 3), keepdims=True)
    var = (x * x).mean(axis=(1, 2, 3), keepdims=True) - mu * mu
    y = (x - mu) * mx.rsqrt(var + eps) * g + b
    return y.astype(DT), sg(mu), sg(var)


def norm_eval(x, g, b, mu, var, eps=1e-5):
    return ((x.astype(mx.float32) - mu) * mx.rsqrt(var + eps) * g + b).astype(DT)


def conv(x, w, stride=1):
    T, N = x.shape[:2]
    y = mx.conv2d(x.reshape(T * N, *x.shape[2:]).astype(DT), w.astype(DT), stride=stride, padding=w.shape[1] // 2)
    return y.reshape(T, N, *y.shape[1:])


def maxpool2(x):
    T, N, H, W, C = x.shape
    return x.reshape(T, N, H // 2, 2, W // 2, 2, C).max(axis=(3, 5))


def avgpool_to(x, g):
    """[T,N,H,W,C] -> [T,N,g,g,C]"""
    T, N, H, W, C = x.shape
    if H == g:
        return x.astype(mx.float32)
    return x.astype(mx.float32).reshape(T, N, g, H // g, g, W // g, C).mean(axis=(3, 5))


# ---------------------------------------------------------------- filters in several orientations ("sym")
# A layer with sym 8 owns C/8 filters and uses each of them in all eight orientations (four quarter turns, each also mirrored); with sym 2 it
# owns C/2 filters, each also used mirrored. So whatever it learns in one orientation it knows in the others (group convolution, Cohen &
# Welling 2016; on CIFAR-100: Weiler & Cesa, arXiv 1911.08251). Channel = filter * copies + orientation, orientation 2r+m = r quarter turns,
# then mirrored if m. The sharing is inside one layer, so learning stays as local as it was: a filter's update is the sum of its copies' updates.
def _oriented(e, a):
    a = np.rot90(a, e // 2)
    return a[:, ::-1] if e % 2 else a


_GRID = np.arange(9).reshape(3, 3)
_POS = [_oriented(e, _GRID).reshape(9) for e in range(8)]  # which filter point sits where after orientation e
_WHICH = {tuple(p): e for e, p in enumerate(_POS)}
_MUL = [[_WHICH[tuple(_oriented(a, _oriented(b, _GRID)).reshape(9))] for b in range(8)] for a in range(8)]
_INV = [m.index(0) for m in _MUL]


def copies(cfg):
    """per layer: for each of its filter tables (orientations a filter is used in, orientations of the channels it reads). `sym` has one digit per
    main layer; `side_sym` is the number for the readouts' own layers, which can have at most as many as the layer they read"""
    n = len(cfg["arch"])
    s, out = [int(c) for c in cfg["sym"]] if cfg.get("sym") else [1] * n, []
    assert len(s) == n and all(a in (1, 2, 8) and (i == 0 or a <= s[i - 1]) for i, a in enumerate(s)), "orientations can only be given up on the way, not gained"
    for i, a in enumerate(s):
        d, k = {"w": (a, 1 if i == 0 else s[i - 1])}, a
        for j in range(cfg.get("side_depth", 1) if cfg.get("aux") == "spike" else 0):
            h = min(int(cfg.get("side_sym") or 1), k)
            d[f"aw{j or ''}"], k = (h, k), h
        out.append(d)
    return out


def _spread(h, k):
    """for every orientation g of the filter and every (point, input orientation): where in the filter's own table that weight stands"""
    return np.stack([[_POS[g][p] * k + (_MUL[_INV[g]][q] if k > 1 else 0) for p in range(9) for q in range(k)] for g in range(h)])


def full(params, cfg, first=0):
    """the network's ordinary weights: every filter written out in all its orientations. first: the layer that params[0] belongs to"""
    if not cfg.get("sym"):
        return params
    out = []
    for p, d in zip(params, copies(cfg)[first:]):
        p = dict(p)
        for n, (h, k) in d.items():
            if h > 1:
                F, _, _, C = p[n].shape
                t = p[n].reshape(F, 9, C // k, k).transpose(0, 2, 1, 3).reshape(F, C // k, 9 * k)
                t = mx.take(t, mx.array(_spread(h, k).reshape(-1)), axis=-1).reshape(F, C // k, h, 9, k)
                p[n] = t.transpose(0, 2, 3, 1, 4).reshape(F * h, 3, 3, C)
        out.append(p)
    return out


def shared(grads, cfg, first=0):
    """adjoint of `full`: the learning signals of all copies of a filter are added up"""
    if not cfg.get("sym"):
        return grads
    out = []
    for g, d in zip(grads, copies(cfg)[first:]):
        g = dict(g)
        for n, (h, k) in d.items():
            if h > 1:
                N, _, _, C = g[n].shape
                F, back = N // h, np.concatenate([i * 9 * k + np.argsort(a) for i, a in enumerate(_spread(h, k))])
                t = g[n].reshape(F, h, 9, C // k, k).transpose(0, 3, 1, 2, 4).reshape(F, C // k, h * 9 * k)
                t = mx.take(t, mx.array(back), axis=-1).reshape(F, C // k, h, 9, k).sum(2)
                g[n] = t.transpose(0, 2, 1, 3).reshape(F, 3, 3, C)
        out.append(g)
    return out


# ---------------------------------------------------------------- network definition
def lcfg(cfg, sp):
    """Settings of one layer: the network's, plus that layer's own overrides (arch entry "over")."""
    return {**cfg, **sp["over"]} if sp.get("over") else cfg


def see(x, cfg):
    """What a network gets from pictures with values 0..255: the normalised colours, or with `grey` only the brightness (in all three channels)"""
    x = x.astype(mx.float32)
    if cfg.get("grey"):
        x = mx.broadcast_to((x * mx.array([0.299, 0.587, 0.114])).sum(-1, keepdims=True), x.shape)
    return (x - mx.array(D.MEAN * 255)) / mx.array(D.STD * 255)


def turned(x, k):
    """[N,H,W,C] pictures turned by k quarter turns; works for numpy and mlx arrays"""
    return (x, x.transpose(0, 2, 1, 3)[:, ::-1], x[:, ::-1, ::-1], x.transpose(0, 2, 1, 3)[:, :, ::-1])[k]


def classes(cfg):
    return D.SETS[cfg.get("data", "c100")][3]


def n_out(cfg):
    """answers per readout: one per class, or with `turn` every class in four orientations (class + classes * quarter turns); with `own4`
    one more per class for a single look at the upright picture"""
    return classes(cfg) * (5 if cfg.get("own4") else 4 if cfg.get("turn") else 1)


def block(cfg, k=None):
    """which of a readout's answers count for a picture turned by k quarter turns; None: for one look at the upright picture"""
    n = classes(cfg)
    a = (4 * n if cfg.get("own4") else 0) if k is None else n * k
    return slice(a, a + n)


def build(cfg, key):
    """Returns (specs, params, stats). specs is static; params and stats are lists of dicts.
    A layer is fed by the one before it unless its arch entry says {"from": j}: design probes hang several
    variants of a layer on one shared trunk, which is fair because layers never influence what is below them."""
    specs, params, stats = [], [], []
    base, T = cfg, cfg["T"]
    TH = 1 if cfg["readout"] == "rate" else T
    for l, d in enumerate(cfg["arch"]):
        src, cfg = d.get("from", l - 1), {**base, **d.get("over", {})}
        cin, size = (specs[src]["c"], specs[src]["size"]) if src >= 0 else (3, 32)
        c, pool = d["c"], d.get("pool", False)
        k = d.get("k", 3)
        out = size // 2 if pool else size
        hgrid = min(cfg["head_grid"], out)
        grid = min(max(hgrid, d.get("side_grid", cfg.get("aux_grid", 0)) if cfg.get("aux") in ("conv", "mlp", "spike") else 0), out)  # resolution handed to the heads
        res = bool(cfg["res"]) and src >= 0
        sp = dict(cin=cin, c=c, pool=pool, size=out, grid=grid, hgrid=hgrid, res=res, k=k, grow=res and c != cin, src=src, over=d.get("over", {}), frozen=bool(d.get("frozen")))
        keys = mx.random.split(key, 6)
        key = keys[0]
        reuse = {n: h for n, (h, _) in copies(base)[l].items()} if base.get("sym") else {}  # orientations each filter table is used in
        own = c // reuse.get("w", 1)  # filters this layer owns
        p = dict(w=mx.random.normal((own, k, k, cin), key=keys[1]) * math.sqrt(1.0 / (k * k * cin)),
                 g=mx.ones((c,)), b=mx.zeros((c,)))
        feat = hgrid * hgrid * c
        sp["lin"] = cfg.get("aux") != "spike" or cfg["l_pred"] > 0  # is there a linear readout on the layer's own spikes?
        if sp["lin"]:
            p["hg"], p["hb"] = mx.ones((feat,)), mx.zeros((feat,))
            p["hw"] = mx.random.normal((feat, classes(cfg)), key=keys[2]) * 0.01
            p["hc"] = mx.zeros((classes(cfg),))
        if cfg["proj"]:
            pin = feat if not cfg.get("aux") else cfg["aux_c"] if cfg["aux"] == "dense" else min(cfg["aux_c"], c * 2) * min(cfg["aux_pool"], grid) ** 2
            p["pw"] = mx.random.normal((pin, cfg["proj"]), key=keys[3]) * math.sqrt(1.0 / pin)
        if cfg.get("aux") == "dense":  # one hidden layer on the pooled spikes: [hgrid*hgrid*C] -> aux_c -> 100
            h = cfg["aux_c"]
            p["aw"] = mx.random.normal((feat, h), key=keys[4]) * math.sqrt(1.0 / feat)
            p["ag"], p["ab"] = mx.ones((h,)), mx.zeros((h,))
            p["ahw"], p["ahc"] = mx.random.normal((h, 100), key=keys[5]) * 0.01, mx.zeros((100,))
        elif cfg.get("aux") == "spike":  # spiking side readout: conv -> batch norm -> LIF -> pooled spikes -> linear
            c2, g2 = d.get("side_c", cfg["aux_c"]), min(cfg["aux_pool"], grid)  # a layer may have its own side width and grid
            sp.update(ac=c2, a2=g2)
            f2 = g2 * g2 * c2
            K = cfg.get("heads", 1)  # the side layer's channels are split into K groups; each group has its own readout and loss
            p.update(ahg=mx.ones((f2,)), ahb=mx.zeros((f2,)), ahw=mx.random.normal((K, f2 // K, n_out(cfg)), key=keys[5]) * 0.01, ahc=mx.zeros((K, 1, n_out(cfg))))
            D, ci, G, sp["side"] = cfg.get("side_depth", 1), c, grid, []
            for i, kk in enumerate(mx.random.split(keys[4], D) if D > 1 else [keys[4]]):
                p[f"aw{i or ''}"] = mx.random.normal((c2 // reuse.get(f"aw{i or ''}", 1), 3, 3, ci), key=kk) * math.sqrt(1.0 / (9 * ci))
                p[f"ag{i or ''}"], p[f"ab{i or ''}"] = mx.ones((c2,)), mx.zeros((c2,))
                Gn = g2 if i == D - 1 else max(min(G, cfg.get("side_min", 4)), G // 2)  # resolution handed on after pooling the spikes
                sp["side"].append((str(i or ""), G, Gn))
                ci, G = c2, Gn
        elif cfg.get("aux"):
            ak, c2, g2 = (3 if cfg["aux"] == "conv" else 1), min(cfg["aux_c"], c * 2), min(cfg["aux_pool"], grid)
            ks, ci = mx.random.split(keys[4], cfg.get("aux_depth", 1)), c
            for i in range(cfg.get("aux_depth", 1)):
                sfx = "" if i == 0 else str(i)
                p["aw" + sfx] = mx.random.normal((c2, ak, ak, ci), key=ks[i]) * math.sqrt(1.0 / (ak * ak * ci))
                p["ag" + sfx], p["ab" + sfx], ci = mx.ones((c2,)), mx.zeros((c2,)), c2
            p["ahw"] = mx.random.normal((g2 * g2 * c2, 100), key=keys[5]) * 0.01
            p["ahc"] = mx.zeros((100,))
        st = dict(mu=mx.zeros((T, 1, 1, 1, c)), var=mx.ones((T, 1, 1, 1, c)))
        if sp["lin"]:
            st.update(hmu=mx.zeros((TH, 1, feat)), hvar=mx.ones((TH, 1, feat)))
        if cfg.get("aux") == "spike":
            st.update(ahmu=mx.zeros((T, 1, f2)), ahvar=mx.ones((T, 1, f2)))
            for i, _, _ in sp["side"]:
                st.update({f"amu{i}": mx.zeros((T, 1, 1, 1, c2)), f"avar{i}": mx.ones((T, 1, 1, 1, c2))})
        specs.append(sp)
        params.append(p)
        stats.append(st)
    return specs, params, stats


def macs(cfg):
    per, out = [], []
    for l, d in enumerate(cfg["arch"]):
        k, src = d.get("k", 3), d.get("from", l - 1)
        cin, size = out[src] if src >= 0 else (3, 32)
        per.append(size * size * k * k * cin * d["c"])
        out.append((d["c"], size // 2 if d.get("pool") else size))
    return per


# ---------------------------------------------------------------- one layer
def shortcut(m, sp):
    if sp["pool"]:
        m = maxpool2(m)
    if sp["grow"]:
        T, N, H, W, C = m.shape
        if sp["c"] > C:
            m = mx.concatenate([m, mx.zeros((T, N, H, W, sp["c"] - C), m.dtype)], axis=-1)
        else:
            m = m[..., : sp["c"]]
    return m


def layer_core(p, sp, x, m_prev, cfg, spike, st=None):
    """Forward of one layer. st=None -> batch statistics (training); else running statistics."""
    I = conv(x, p["w"])
    if sp["pool"]:
        I = maxpool2(I)
    if st is None:
        I, mu, var = norm_train(I, p["g"], p["b"])
    else:
        n = I.shape[0]
        I, mu, var = norm_eval(I, p["g"], p["b"], st["mu"][:n], st["var"][:n]), None, None
    if I.shape[0] == 1 and cfg["T"] > 1:  # first layer: the image is the same at every step
        I = mx.broadcast_to(I, (cfg["T"], *I.shape[1:]))
    m = I + shortcut(m_prev, sp) if sp["res"] else I
    s = lif(m, spike, cfg["lam"], cfg["th"], cfg.get("levels", 1))
    return s, m, mu, var


def pool_grid(z, g):
    """[T,N,G,G,C] -> [T,N,g,g,C]"""
    T, N, G, _, C = z.shape
    return z if G == g else z.reshape(T, N, g, G // g, g, G // g, C).mean(axis=(3, 5))


def flat_norm(z, mu=None, var=None):
    """[T,N,g,g,C] spike counts -> normalised [T,N,g*g*C]"""
    z = z.reshape(z.shape[0], z.shape[1], -1)
    if mu is None:
        mu = z.mean(axis=1, keepdims=True)
        var = (z * z).mean(axis=1, keepdims=True) - mu * mu
    return (z - mu) * mx.rsqrt(var + 1e-3), sg(mu), sg(var)


def readout_features(z, sp, st=None):
    """Flattened, normalised spike counts for the linear readout."""
    return flat_norm(pool_grid(z, sp["hgrid"]), *((None, None) if st is None else (st["hmu"], st["hvar"])))


# ---------------------------------------------------------------- spiking side readout (aux="spike")
LIN, HID = ("hg", "hb", "hw", "hc"), ("ahg", "ahb", "ahw", "ahc")


def fit_skip(m, G, c2):
    """Membrane shortcut into a side layer: average-pooled to its G x G grid, then padded (or cut) to c2 channels."""
    C, m = m.shape[-1], avgpool_to(m, G)
    return m[..., :c2] if C >= c2 else mx.concatenate([m, mx.zeros((*m.shape[:-1], c2 - C), m.dtype)], axis=-1)


def branch_spikes(p, z, sp, cfg, spike, st=None, below=None, m=None):
    """The layer's own side readout: (conv on pooled spikes, batch norm, LIF) x side_depth.
    z: [T,N,G,G,C] -> pooled spikes of the last side layer, spikes of every side layer, batch statistics, membranes.
    below: side membranes of the module underneath. With side_res they are added (detached) to this module's own
    side currents, so its readout refines the evidence from below instead of starting from nothing.
    m: membrane of this module's main layer. With side_skip it is added to the first side layer's current, and that
    layer's membrane to the next one's (MS-ResNet style shortcuts inside the module, so the module's own error uses them too)."""
    out, new, mem, skip = [], {}, [], m if cfg.get("side_skip") else None
    for k, (i, G, g) in enumerate(sp["side"]):
        I = conv(z, p["aw" + i])
        if st is None:
            I, new["amu" + i], new["avar" + i] = norm_train(I, p["ag" + i], p["ab" + i])
        else:
            I = norm_eval(I, p["ag" + i], p["ab" + i], st["amu" + i], st["avar" + i])
        if cfg.get("side_res") and below:
            I = I + sg(below[k] if below[k].shape[2] == G else maxpool2(below[k]))
        if skip is not None:
            skip = I = I + fit_skip(skip, G, I.shape[-1]).astype(I.dtype)
        mem.append(sg(I))
        out.append(lif(I, spike, cfg["lam"], cfg["th"], cfg.get("levels", 1)))
        z = avgpool_to(out[-1], g)
    return z, out, new, mem


def linear_head(h, names, f):
    g, b, w, c = (h[k] for k in names)
    return (f * g + b) @ w + c


def group_heads(h, f, g2):
    """[T,N,g2*g2*C] normalised spike counts -> logits [K,T,N,100] of K readouts, each on its own C/K channels."""
    T, N, F = f.shape
    K = h["ahw"].shape[0]
    f = f * h["ahg"] + h["ahb"]
    if K > 1:
        f = f.reshape(T * N, g2 * g2, K, -1).transpose(2, 0, 1, 3)
    return (f.reshape(K, T * N, F // K) @ h["ahw"] + h["ahc"]).reshape(K, T, N, -1)


def causal_mean(z):
    """Readout integrates evidence over time; the past is a detached state (local in time)."""
    acc, out = None, []
    for t in range(z.shape[0]):
        acc = z[t] if acc is None else sg(acc) + z[t]
        out.append(acc / (t + 1))
    return mx.stack(out)


def side_vote(o):
    """[K,...,100] logits -> the group's joint vote (mean log-probability)."""
    return o[0] if o.shape[0] == 1 else (o - mx.logsumexp(o, axis=-1, keepdims=True)).mean(0)


def side_loss(h, names, z, tgt, cfg, teacher=None, kd=0.0, grid=None, prev=None):
    """Cross-entropy of the layer's readouts at every step on the evidence so far. teacher: detached vote (mean
    log-probabilities [N,100]) of finished columns, a broadcast target like the label, not a gradient."""
    f, mu, var = flat_norm(z if grid is None else pool_grid(z, grid))
    if names[0] == HID[0]:
        o = group_heads(h, f, z.shape[2])
        o = mx.stack([causal_mean(a) for a in o])
        if cfg.get("own4"):  # the batch holds every picture in all four turns. The readout's own mean answer over the four teaches its single look
            q = o.shape[2] // 4
            joint, one, y = o[..., :400], o[:, :, :q, 400:], tgt[:q, :100]
            four = sum(joint[:, :, k * q:(k + 1) * q, block(cfg, k)] for k in range(4)) / 4
            loss = ce(joint, tgt) + cfg["own4"] * (ce(one, mx.softmax(sg(four), axis=-1)) + ce(one, y / y.sum(-1, keepdims=True)))
            logits = side_vote(joint)
        else:
            loss, logits = ce(o, tgt), side_vote(o)
    else:
        logits = causal_mean(linear_head(h, names, f))
        loss = ce(logits, tgt)
    if teacher is not None:
        tau = cfg["kd_tau"]
        loss = (1 - kd) * loss + kd * tau * tau * ce(logits / tau, mx.softmax(teacher / tau, axis=-1))
    if cfg["l_sim"]:
        loss = loss + cfg["l_sim"] * simloss(f, tgt)
    if prev is not None:  # boosting: also correct the (detached) vote of the n modules below. The factor n + 1 undoes the
        n, v = prev  # shrinking of this module's share in the mean, so the signal is as strong as that of the module's own loss
        loss = loss + cfg["l_boost"] * (n + 1) * ce((v + logits - mx.logsumexp(logits, axis=-1, keepdims=True)) / (n + 1) * cfg["boost_t"], tgt)
    return loss, (logits, mu, var)


# ---------------------------------------------------------------- local losses
def ce(logits, tgt):
    return -(tgt * (logits - mx.logsumexp(logits, axis=-1, keepdims=True))).sum(-1).mean()


def supcon(z, Y, tau):
    """Label-similarity contrastive loss within a batch, per time step. Y: [N,100] soft labels."""
    z = z * mx.rsqrt((z * z).sum(-1, keepdims=True) + 1e-8)
    N = z.shape[1]
    sim = (z @ z.transpose(0, 2, 1)) / tau - 1e9 * mx.eye(N)
    logp = sim - mx.logsumexp(sim, axis=-1, keepdims=True)
    P = (Y @ Y.T) * (1 - mx.eye(N))
    P = mx.where(P > 0.2, P, 0.0)
    w = P.sum(-1, keepdims=True)
    P = P / mx.maximum(w, 1e-6)
    has = (w[:, 0] > 0).astype(mx.float32)
    per = -(P[None] * mx.maximum(logp, -1e6)).sum(-1)  # [T,N]
    return (per * has[None]).sum() / (mx.maximum(has.sum(), 1) * z.shape[0])


def simloss(z, Y):
    """Similarity matching (Nokland & Eidnes 2019) between feature and label correlation matrices."""
    z = z - z.mean(-1, keepdims=True)
    z = z * mx.rsqrt((z * z).sum(-1, keepdims=True) + 1e-8)
    y = Y - Y.mean(-1, keepdims=True)
    y = y * mx.rsqrt((y * y).sum(-1, keepdims=True) + 1e-8)
    return ((z @ z.transpose(0, 2, 1) - (y @ y.T)[None]) ** 2).mean()


def bn_plain(x, axes, eps=1e-3):
    mu = x.mean(axis=axes, keepdims=True)
    return (x - mu) * mx.rsqrt((x * x).mean(axis=axes, keepdims=True) - mu * mu + eps)


def aux_features(h, z, cfg):
    """Training-only readout with one or more hidden layers. It exists to give this layer a better error
    signal; it is thrown away at inference and never touches another layer."""
    T, N, G, _, C = z.shape
    BF = mx.bfloat16
    x = bn_plain(z, (1, 2, 3))
    for i in range(cfg.get("aux_depth", 1)):
        w = h["aw" + ("" if i == 0 else str(i))]
        g, b = h["ag" + ("" if i == 0 else str(i))], h["ab" + ("" if i == 0 else str(i))]
        if i > 0 and G > max(4, cfg["aux_pool"]):  # halve the resolution between hidden layers
            x, G = pool_grid(x, G // 2), G // 2
        if w.shape[1] == 1:
            y = x.reshape(-1, x.shape[-1]).astype(BF) @ w.reshape(w.shape[0], -1).T.astype(BF)
        else:
            y = mx.conv2d(x.reshape(T * N, G, G, -1).astype(BF), w.astype(BF), padding=1)
        x = mx.maximum(bn_plain(y.astype(mx.float32).reshape(T, N, G, G, -1), (1, 2, 3)) * g + b, 0)
    x = pool_grid(x, min(cfg["aux_pool"], G))
    return x.reshape(T, N, -1)


def head_loss(h, z, sp, cfg, tgt, Y, prev=None):
    """Everything one layer is trained on. h: this layer's readout weights. prev: detached summed logits of
    the layers below (only used when l_boost > 0)."""
    if cfg["readout"] == "rate":
        # Error computed once per image from spike counts. Its gradient is the same for every step, so the
        # update is (local error) x (eligibility = sum_t pre[t] * surrogate[t]): local in time, no BPTT.
        z = z.mean(axis=0, keepdims=True)
    f, hmu, hvar = readout_features(z, sp)
    logits = (f * h["hg"] + h["hb"]) @ h["hw"] + h["hc"]
    acc = causal_mean if cfg["readout"] == "causal" else (lambda a: a)
    loss = cfg["l_pred"] * ce(acc(logits), tgt)
    if cfg.get("l_boost") and prev is not None:
        loss = loss + cfg["l_boost"] * ce(acc(logits) + sg(prev), tgt)
    q = f
    if cfg.get("aux") == "dense":
        q = mx.maximum(bn_plain(f @ h["aw"], (1,)) * h["ag"] + h["ab"], 0)
        loss = loss + cfg["l_aux"] * ce(acc(q @ h["ahw"] + h["ahc"]), tgt)
    elif cfg.get("aux"):
        # aux_rate: the hidden readout sees spike counts over the whole presentation (cost independent of T)
        q = aux_features(h, z.mean(axis=0, keepdims=True) if cfg.get("aux_rate") else z, cfg)
        loss = loss + cfg["l_aux"] * ce(acc(bn_plain(q, (1,)) @ h["ahw"] + h["ahc"]), tgt)
    if cfg["proj"]:
        q = q @ h["pw"]
        if cfg["l_con"]:
            loss = loss + cfg["l_con"] * supcon(q, Y, cfg["tau"])
        if cfg["l_sim"]:
            loss = loss + cfg["l_sim"] * simloss(q, Y)
    return loss, acc(logits), hmu, hvar


def local_loss(p, sp, s, tgt, Y, cfg, prev=None, spike=None, below=None, m=None):
    z = avgpool_to(s, sp["grid"])
    if cfg.get("aux") == "spike":
        zb, _, new, mem = branch_spikes(p, z, sp, cfg, spike, None, below, m)
        loss, (lb, ahmu, ahvar) = side_loss(p, HID, zb, tgt, cfg, prev=prev if cfg.get("l_boost") else None)
        loss, st = cfg["l_aux"] * loss, dict(new, ahmu=ahmu, ahvar=ahvar)
        if sp["lin"]:
            l1, (_, hmu, hvar) = side_loss(p, LIN, pool_grid(z, sp["hgrid"]), tgt, cfg)
            loss, st = loss + cfg["l_pred"] * l1, dict(st, hmu=hmu, hvar=hvar)
        return loss, (lb,), st, mem
    loss, logits, hmu, hvar = head_loss(p, z, sp, cfg, tgt, Y, prev)
    return loss, (logits,), dict(hmu=hmu, hvar=hvar), None


# ---------------------------------------------------------------- whole-network passes
def train_grads(params, specs, cfg, spike, x, tgt, Y):
    """Forward pass that returns each layer's own gradient. Nothing is ever sent backwards."""
    grads, new_stats, losses, accs = [], [], [], []
    lab = tgt.argmax(-1)
    S, Mo, P, Be, base = [], [], [], [], cfg
    for p, sp in zip(params, specs):
        j, cfg = sp["src"], lcfg(base, sp)
        s, m, prev, below = (S[j], Mo[j], P[j], Be[j]) if j >= 0 else (x[None], None, None, None)

        def f(p, s_in, m_in):
            s_out, m_out, mu, var = layer_core(p, sp, s_in, m_in, cfg, spike)
            loss, logits, st, mem = local_loss(p, sp, s_out, tgt, Y, cfg, prev, spike, below, m_out)
            return loss, (s_out, m_out, logits[-1], dict(mu=mu, var=var, **st), mem)

        (loss, (s, m, logits, st, below)), g = mx.value_and_grad(f)(p, sg(s), None if m is None else sg(m))
        s, m = sg(s), sg(m)
        if cfg.get("aux") == "spike":  # (number of modules below, sum of their log-probabilities)
            lp = sg(logits - mx.logsumexp(logits, axis=-1, keepdims=True))
            prev = (1, lp) if prev is None else (prev[0] + 1, prev[1] + lp)
        else:
            prev = sg(logits) if prev is None else prev + sg(logits)
        if st["mu"].shape[0] == 1:
            st["mu"] = mx.broadcast_to(st["mu"], (cfg["T"], *st["mu"].shape[1:]))
            st["var"] = mx.broadcast_to(st["var"], (cfg["T"], *st["var"].shape[1:]))
        for a, b in zip((S, Mo, P, Be), (s, m, prev, below)):
            a.append(b)
        grads.append(g)
        new_stats.append(st)
        losses.append(loss)
        accs.append((logits.mean(0).argmax(-1) == lab).mean())
    return grads, new_stats, mx.stack(losses), mx.stack(accs)


def predict(params, stats, specs, cfg, spike, x):
    """Returns time-averaged logits [K, N, 100] of every readout (the linear ones first, then the spiking side
    readouts, whichever exist) and firing rates: main layers first, then every side layer, module by module."""
    lin, side, r1, r2, S, Mo, Be, base = [], [], [], [], [], [], [], cfg
    for p, sp, st in zip(params, specs, stats):
        j, cfg = sp["src"], lcfg(base, sp)
        s, m, below = (S[j], Mo[j], Be[j]) if j >= 0 else (x[None], None, None)
        s, m, _, _ = layer_core(p, sp, s, m, cfg, spike, st)
        z = avgpool_to(s, sp["grid"])
        r1.append(s.astype(mx.float32).mean())
        if sp["lin"]:
            f, _, _ = readout_features(z.mean(axis=0, keepdims=True) if cfg["readout"] == "rate" else z, sp, st)
            lin.append(linear_head(p, LIN, f).mean(0))
        if cfg.get("aux") == "spike":
            zb, sb, _, below = branch_spikes(p, z, sp, cfg, spike, st, below, m)
            side.append(side_vote(group_heads(p, flat_norm(zb, st["ahmu"], st["ahvar"])[0], sp["a2"]).mean(1)))
            r2 += [a.astype(mx.float32).mean() for a in sb]
        for a, b in zip((S, Mo, Be), (s, m, below)):
            a.append(b)
    return mx.stack(lin + side), mx.stack(r1 + r2)
