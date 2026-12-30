"""Score finished networks. Validation can be scored any time; the 10,000 test images only once per network.

    python final_test.py '["run_a", "run_b"]' val
    python final_test.py '["run_a", "run_b"]' test --use-the-test-set

Several runs are treated as independent columns of one network. Columns count equally; inside a column the readout of
layer l votes with weight sqrt(l), chosen on validation. The voting rule is fixed here, in code, before any test image is read:
    plain     = weighted sum of log-probabilities of all readouts, every column sees the image once, as it is
    own_view  = every column still sees the image once, but each from its own fixed position: the first shifted by two pixels,
                the second shifted the other way and mirrored, the third as it is. Same cost as plain
    two_looks = every column sees the image twice: shifted by two pixels, and shifted the other way and mirrored. Twice the cost
All three are always computed and always reported.
Networks trained with spike counts (levels > 1) are scored step by step: every neuron integrates and fires 0/1 spikes over
`levels` time steps (deploy.py). The count-based network used in training answers the first 1,000 images too, as a cross-check.
Every use of the test set is written to runs/test_log.jsonl before the first image is read, and a network with a finished
entry is refused. Each column's answers are kept in runs/test_answers/, so a run that was cut short (power, crash) goes on where
it stopped instead of looking at the images again.
"""
import datetime
import json
import os
import sys

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import deploy as DP
import model as M
import train as TR

M.DT = mx.float32
RUNS = TR.RUNS
LOG = os.path.join(RUNS, "test_log.jsonl")
KEEP = os.path.join(RUNS, "test_answers")


def vote(o):
    """[layers, images, classes] log-probabilities of one column -> its vote"""
    w = np.sqrt(np.arange(len(o)) + 1.0)
    return np.tensordot(w / w.sum(), o, 1)


def log_softmax(o):
    o = o - o.max(-1, keepdims=True)
    return o - np.log(np.exp(o).sum(-1, keepdims=True))


def shift(x, dy, dx):
    """move the picture by up to four pixels; the strip that opens gets the mean colour, as in training"""
    p = np.empty((len(x), 40, 40, 3), np.uint8)
    p[:] = np.array(D.FILL, np.uint8)
    p[:, 4:36, 4:36] = x
    return p[:, 4 + dy:36 + dy, 4 + dx:36 + dx]


def looks(x):
    return shift(x, 2, -2), shift(x, -2, 2)[:, :, ::-1]


def own(i, o, om):
    """the answers of column i from its own position: o = image as it is, om = the two shifted looks"""
    return (om[0], om[1], o)[i % 3]


def load_column(name):
    cfg = {**TR.DEFAULT, **json.load(open(os.path.join(RUNS, name, "config.json")))}
    D.use(cfg["data"])
    z = mx.load(os.path.join(RUNS, name, "ckpt.npz"))
    for k in list(z):  # early runs stored one readout per layer without the group axis
        if k.endswith((".ahw", ".ahc")) and z[k].ndim == (2 if k.endswith("w") else 1):
            z[k] = z[k][None] if k.endswith("w") else z[k][None, None]
    get = lambda pre: tree_unflatten([(k[len(pre):], v) for k, v in z.items() if k.startswith(pre)])
    specs, _, _ = M.build(cfg, mx.random.key(0))
    own = get("ep.")  # with `sym` a layer stores each filter once; from here on every orientation is written out like an ordinary weight
    return dict(name=name, cfg=cfg, specs=specs, params=M.full(own, cfg), stats=get("es."), epoch=int(z["epoch"].item()),
                learned_M=round(sum(v.size for _, v in tree_flatten(own)) / 1e6, 1))


def run_column(c, x, k=None):
    """-> log-probabilities [layers, images, classes] of the readouts and mean firing rates. k: turn the pictures by k quarter turns first"""
    spike = M.make_spike(c["cfg"]["sgw"])
    f = mx.compile(lambda p, s, x: M.predict(p, s, c["specs"], c["cfg"], spike, M.see(x, c["cfg"])))
    outs, rates = [], []
    for i in range(0, len(x), 25):  # small batches: the plain convolutions of a wide network need a lot of memory
        o, r = f(c["params"], c["stats"], mx.array(np.ascontiguousarray(M.turned(x[i:i + 25], k or 0))))
        mx.eval(o, r)
        outs.append(np.array(o)[..., M.block(c["cfg"], k)])
        rates.append(np.array(r))
    return log_softmax(np.concatenate(outs, 1)), np.mean(rates, 0)


def run_steps(c, x, k=None):
    """The deployed network: 0/1 spikes, step by step. -> log-probabilities [layers, images, classes]"""
    outs = []
    for i in range(0, len(x), 25):
        o = DP.run(c, M.see(mx.array(np.ascontiguousarray(M.turned(x[i:i + 25], k or 0))), c["cfg"]), k)
        mx.eval(o)
        outs.append(np.array(o))
    assert DP.SEEN["values"] <= {0.0, 1.0}, "a neuron sent something else than 0 or 1"
    return np.concatenate(outs, 1)


def additions(c, rates):
    """Synaptic additions per image, [(filters, readout) of every layer]: each spike counts once for every synapse it drives (3x3 filters; edges not
    subtracted), a spike that is averaged with its neighbours on the way into a readout too. The first layer reads the image and has none.
    rates: spikes per neuron and time step of the main layers, then of the layers in the readouts, module by module."""
    cfg, L, out, size = c["cfg"], len(c["specs"]), [], 32
    T, side = cfg["T"], iter([float(r) for r in rates[L:]])
    for l, sp in enumerate(c["specs"]):
        main = T * float(rates[l - 1]) * size * size * 9 * sp["cin"] * sp["c"] if l else 0.0
        spikes, readout = T * float(rates[l]) * sp["size"] ** 2 * sp["c"], 0.0
        for _, grid, _ in sp.get("side", []):
            readout += spikes * 9 * sp["ac"]
            spikes = T * next(side) * grid * grid * sp["ac"]
        out.append((main, readout + spikes * M.n_out(cfg) if sp.get("side") else 0.0))
        size = sp["size"]
    return out


def cost(c, rates):
    """Deployed weights, multiply-accumulates of the first (image) layer and synaptic additions of everything after it."""
    L, first = len(c["specs"]), c["specs"][0]
    return dict(params_M=round(sum(v.size for _, v in tree_flatten(c["params"])) / 1e6, 1), image_MACs_G=round(32 * 32 * 9 * 3 * first["c"] / 1e9, 4),
                synaptic_ops_G=round(sum(map(sum, additions(c, rates))) / 1e9, 2), rate_main=[round(float(a), 3) for a in rates[:L]], rate_side=[round(float(a), 3) for a in rates[L:]])


def main():
    names, split = json.loads(sys.argv[1]), sys.argv[2]
    sets = {json.load(open(os.path.join(RUNS, n, "config.json"))).get("data", "c100") for n in names}
    assert len(sets) == 1, "these networks learned different data sets"
    D.use(sets.pop())
    if split == "test":
        assert "--use-the-test-set" in sys.argv, "the test set is for the final network only"
        used = [r["columns"] for r in map(json.loads, open(LOG)) if "plain" in r] if os.path.exists(LOG) else []
        assert names not in used, "this network has already been scored on the test set"
        os.makedirs(KEEP, exist_ok=True)
        with open(LOG, "a") as f:
            f.write(json.dumps(dict(time=datetime.datetime.now().isoformat(timespec="seconds"), data=D.NAME, split=split, columns=names, started=True)) + "\n")
    else:
        assert split == "val"
    mx.set_cache_limit(int(3e8))
    DP.exact_model()  # the cross-check with counts uses the same plain convolution as the step-by-step run
    x, y = D.load(split)
    if "--first" in sys.argv:  # quick trial on a few validation images
        assert split == "val"
        k = int(sys.argv[sys.argv.index("--first") + 1])
        x, y = x[:k], y[:k]
    acc = lambda q: round(float((q.argmax(-1) == y).mean()) * 100, 2)
    plain, more, view, report = [], [], [], []
    for n in names:
        c = load_column(n)
        assert c["epoch"] == c["cfg"]["epochs"], f"{n} is not finished ({c['epoch']}/{c['cfg']['epochs']} epochs)"
        if split == "val":
            assert c["cfg"]["split"] == "train45", "this column was trained on the validation images"
        steps = c["cfg"]["levels"] if c["cfg"]["levels"] > 1 else c["cfg"]["T"]
        run = run_steps if c["cfg"]["levels"] > 1 else lambda c, x: run_column(c, x)[0]
        kept = os.path.join(KEEP, n + ".npz")
        if split == "test" and os.path.exists(kept):
            z = np.load(kept)
            q, r, o, om = z["q"], z["r"], z["o"], z["om"]
        else:
            q, r = run_column(c, x[:1000])
            o = run(c, x)
            om = np.stack([run(c, a) for a in looks(x)])  # [looks, layers, images, classes]
            if split == "test":
                np.savez(kept + ".tmp.npz", q=q, r=r, o=o, om=om)
                os.replace(kept + ".tmp.npz", kept)
        plain.append(o)
        view.append(own(len(view), o, om))
        two = sum(vote(a) for a in om)
        more.append(two)
        report.append(dict(column=n, epochs=c["epoch"], time_steps=steps, learned_M=c["learned_M"], vote=acc(vote(o)), last_layer=acc(o[-1]), each_layer=[acc(a) for a in o],
                           two_looks=acc(two), same_answer_as_counts=round(float((vote(o)[:len(q[0])].argmax(-1) == vote(q).argmax(-1)).mean()), 4), **cost(c, r)))
        print(json.dumps(report[-1]), flush=True)
    p, v, m = sum(vote(o) for o in plain), sum(vote(o) for o in view), sum(more)
    res = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), data=D.NAME, split=split, images=len(y), columns=names,
               plain=acc(p), own_view=acc(v), two_looks=acc(m), correct=int((p.argmax(-1) == y).sum()),
               correct_own_view=int((v.argmax(-1) == y).sum()), correct_two_looks=int((m.argmax(-1) == y).sum()))
    print(json.dumps(res))
    if split == "test":
        with open(LOG, "a") as f:
            f.write(json.dumps({**res, "report": report}) + "\n")


if __name__ == "__main__":
    main()
