"""Binary spikes against counts, neuron by neuron: python spike_check.py RUN [IMAGES]

A network learns with counts of 0 to 4 spikes per neuron (model.py) and is scored step by step with binary spikes (deploy.py). This program runs both
versions on the same training images, altered as in training, and compares the answers and every neuron. Where the two first differ in an image,
everything the neuron receives was still equal. Then either its potential is the same in both and lies exactly between two counts (training rounds to
the even one, binary spikes round up), or the potentials differ in their last digits, because the same numbers were added in another order.
Adds a line to runs/spike_check.jsonl."""
import json
import os
import sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import deploy as DP
import final_test as FT
import model as M


def pictures(n):
    """n training images: shifted, mirrored, TrivialAugment and cutout, as in training"""
    x, _ = D.load("train50")
    i = np.random.default_rng(777).permutation(len(x))[:n]
    D._init(x, "c100")
    return np.concatenate([D._augment((i[k:k + 2500], [777, k], "ta", 16, None)) for k in range(0, n, 2500)])


def counts(c, x):
    """as in training -> [(potential, count)] of the neurons, for every layer: the layer, the first and the second convolution of its readout; the readouts"""
    cfg, spike, s, m, seen, out = c["cfg"], M.make_spike(c["cfg"]["sgw"]), x[None], None, [], []
    for p, sp, st in zip(c["params"], c["specs"], c["stats"]):
        s, m, _, _ = M.layer_core(p, sp, s, m, cfg, spike, st)
        seen.append((m[0], s[0]))
        z = M.avgpool_to(s, sp["grid"])
        for i, _, grid in sp["side"]:
            u = M.norm_eval(M.conv(z, p["aw" + i]), p["ag" + i], p["ab" + i], st["amu" + i], st["avar" + i])
            b = M.lif(u, spike, cfg["lam"], cfg["th"], cfg["levels"])
            seen.append((u[0], b[0]))
            z = M.avgpool_to(b, grid)
        out.append(M.side_vote(M.group_heads(p, M.flat_norm(z, st["ahmu"], st["ahvar"])[0], sp["a2"]).mean(1)))
    return seen, mx.stack(out)


def binary(c, x):
    """as in testing (deploy.run) -> the same, with the number of spikes sent in the four steps as the count"""
    cfg, spikes, potentials, seen, out = c["cfg"], [], [], [], []
    T, th = cfg["levels"], cfg["th"]
    for p, sp, st in zip(c["params"], c["specs"], c["stats"]):
        j = sp["src"]
        gain, bias = DP.scale_shift(p, "g", "b", st["mu"], st["var"])
        skip = M.shortcut(potentials[j][None], sp)[0] if sp["res"] else None
        u, s = DP.layer(None if j < 0 else spikes[j], p["w"], gain, bias, T, th, sp["pool"], skip, x if j < 0 else None)
        mx.eval(u, s)
        spikes.append(s)
        potentials.append(u)
        seen.append((u, sum(s)))
        z = [M.avgpool_to(q[None], sp["grid"])[0] for q in s]
        for i, _, grid in sp["side"]:
            gain, bias = DP.scale_shift(p, "ag" + i, "ab" + i, st["amu" + i], st["avar" + i])
            u, s = DP.layer(z, p["aw" + i], gain, bias, T, th)
            seen.append((u, sum(s)))
            z = [M.avgpool_to(q[None], grid)[0] for q in s]
        r = mx.rsqrt(st["ahvar"].reshape(-1) + 1e-3) * p["ahg"]
        o = -((st["ahmu"].reshape(-1) * r - p["ahb"]) @ p["ahw"][0]) + p["ahc"][0, 0]
        for q in z:
            o = o + (q.reshape(len(q), -1) * r) @ p["ahw"][0]
        out.append(o)
    return seen, mx.stack(out)


def main(run, n=10000, batch=25):
    DP.exact_model()  # both versions use the same plain convolution
    c, x = FT.load_column(run), pictures(int(n))
    layers, same, tie, order, gap = len(c["specs"]), 0, 0, 0, 0.0
    for k in range(0, len(x), batch):
        xb = M.see(mx.array(x[k:k + batch]), c["cfg"])
        (a, oa), (b, ob) = counts(c, xb), binary(c, xb)
        differ = mx.stack([(p[1] != q[1]).reshape(len(xb), -1).any(1) for p, q in zip(a, b)])
        mx.eval(differ, oa, ob)
        differ, below = np.array(differ), np.zeros(len(xb), bool)  # below: a main layer further down already differs
        same += int((FT.vote(np.array(oa)).argmax(-1) == FT.vote(np.array(ob)).argmax(-1)).sum())
        for l in range(layers):
            for part in range(3):
                i = 3 * l + part
                for im in np.where(differ[i] & ~below & ~differ[3 * l:i].any(0))[0]:
                    at = np.array(a[i][1][int(im)] != b[i][1][int(im)])
                    ua, ub = np.array(a[i][0][int(im)])[at], np.array(b[i][0][int(im)])[at]
                    tie, order, gap = tie + int((ua == ub).sum()), order + int((ua != ub).sum()), max(gap, float(np.abs(ua - ub).max()))
            below |= differ[3 * l]
    r = dict(run=run, images=len(x), same_answer=same, first_differences=tie + order, same_potential_so_the_tie_rule_decides=tie, largest_difference_of_the_potentials=gap)
    print(json.dumps(r), flush=True)
    return r


if __name__ == "__main__":
    r = main(*sys.argv[1:3])
    with open(os.path.join(FT.RUNS, "spike_check.jsonl"), "a") as f:
        f.write(json.dumps(r) + "\n")
