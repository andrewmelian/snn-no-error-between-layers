"""Run a finished network step by step with plain 0/1 spikes.

    python deploy.py run_name [images]      compares it with the count-based network used for training, on validation

Training lets a neuron emit a count of 0..D spikes per presentation (model.make_count). Here every neuron really works in time:
    D steps in   each step it receives the current of one 0/1 spike map and adds it to its membrane,
    D steps out  it starts with half a threshold and fires one spike per step while the membrane is above threshold (soft reset).
Every convolution and every readout below is asserted to see only zeros and ones (or their local averages, for average-pooled
spikes). Layers are pipelined, so the network runs in D time steps per layer, like any layer-by-layer spiking network.
Normalisation constants are fixed numbers at inference: they only scale the weights and add a constant input current.
"""
import json
import os
import sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import model as M


class Neurons:
    """A population of integrate-and-fire neurons."""

    def __init__(self, steps, th):
        self.D, self.th, self.u = steps, th, None

    def receive(self, current):
        self.u = current if self.u is None else self.u + current

    def fire(self):
        """-> D binary spike maps"""
        u, out = self.u + 0.5 * self.th, []
        for _ in range(self.D):
            s = (u >= self.th).astype(mx.float32)
            u = u - self.th * s
            out.append(s)
        return out


SEEN = dict(values=set())


def conv3(x, w):
    """3x3 convolution as one plain matrix product. mx.conv2d switches to a faster but rougher algorithm for many channels,
    and its rounding is large enough to flip neurons that sit right at threshold."""
    N, H, W, C = x.shape
    p = mx.pad(x, [(0, 0), (1, 1), (1, 1), (0, 0)])
    return mx.concatenate([p[:, i:i + H, j:j + W] for i in range(3) for j in range(3)], axis=-1) @ w.reshape(w.shape[0], -1).T


def exact_model():
    """make the count-based network use the same plain convolution"""
    def conv(x, w, stride=1):
        T, N = x.shape[:2]
        y = conv3(x.reshape(T * N, *x.shape[2:]).astype(mx.float32), w)
        return y.reshape(T, N, *y.shape[1:])
    M.conv = conv


def binary(maps):
    for s in maps:
        SEEN["values"] |= set(np.unique(np.array(s[:2])).tolist())
    return maps


def scale_shift(p, g, b, mu, var):
    """batch norm as (gain on the synaptic current, constant current)"""
    a = p[g] * mx.rsqrt(var.reshape(-1) + 1e-5)
    return a, p[b] - mu.reshape(-1) * a


def layer(spikes, w, gain, bias, steps, th, pool=False, skip=None, image=None):
    """spikes: D binary maps -> membrane after D steps, and D binary output maps"""
    n = Neurons(steps, th)
    if image is not None:  # first layer: constant input current from the image
        cur = conv3(image, w)
        for _ in range(steps):
            n.receive(cur / steps)
    else:
        for s in spikes:
            n.receive(conv3(s, w))
            mx.eval(n.u)  # one step at a time keeps the memory small
    if pool:  # max pooling of the integrated current
        n.u = M.maxpool2(n.u[None])[0]
    n.u = n.u * gain + bias
    if skip is not None:
        n.receive(skip)
    return n.u, n.fire()


def run(c, x, k=None):
    """-> log-probabilities [layers, images, 100] of a network trained with T = 1 and `levels` = D.
    k: the pictures have been turned by k quarter turns; networks trained with `turn` have their own answers for that"""
    cfg, res, S, Mo = c["cfg"], [], [], []
    assert cfg["T"] == 1 and cfg["levels"] > 1 and not cfg.get("side_res") and not cfg.get("side_skip")
    steps = cfg["levels"]
    for p, sp, st in zip(c["params"], c["specs"], c["stats"]):
        j = sp["src"]
        a, b = scale_shift(p, "g", "b", st["mu"], st["var"])
        skip = M.shortcut(Mo[j][None], sp)[0] if sp["res"] else None
        u, s = layer(None if j < 0 else S[j], p["w"], a, b, steps, cfg["th"], sp["pool"], skip, x if j < 0 else None)
        mx.eval(u, s)
        S.append(binary(s))
        Mo.append(u)
        z = [M.avgpool_to(m[None], sp["grid"])[0] for m in s]
        for i, G, g in sp["side"]:
            a, b = scale_shift(p, "ag" + i, "ab" + i, st["amu" + i], st["avar" + i])
            _, s = layer(z, p["aw" + i], a, b, steps, cfg["th"])
            z = [M.avgpool_to(m[None], g)[0] for m in binary(s)]
        # linear readout: one leak-free output neuron per class adds up the weighted spikes of all steps
        r = mx.rsqrt(st["ahvar"].reshape(-1) + 1e-3) * p["ahg"]
        out = -((st["ahmu"].reshape(-1) * r - p["ahb"]) @ p["ahw"][0]) + p["ahc"][0, 0]
        for m in z:
            out = out + (m.reshape(len(m), -1) * r) @ p["ahw"][0]
        out = out[:, M.block(cfg, k)]
        res.append(out - mx.logsumexp(out, axis=-1, keepdims=True))
    return mx.stack(res)


def main():
    import final_test as FT
    c = FT.load_column(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    x, y = D.load("val")
    x, y = x[:n], y[:n]
    outs = []
    for i in range(0, n, 25):
        o = run(c, M.see(mx.array(x[i:i + 25]), c["cfg"]))
        mx.eval(o)
        outs.append(np.array(o))
    step = np.concatenate(outs, 1)
    exact_model()
    count, _ = FT.run_column(c, x)
    a, b = step.mean(0), count.mean(0)
    print(json.dumps(dict(run=sys.argv[1], images=n, time_steps=c["cfg"]["levels"], values_sent=sorted(SEEN["values"]),
                          same_class_vote=round(float((a.argmax(-1) == b.argmax(-1)).mean()), 5),
                          same_class_each_layer=[round(float(v), 4) for v in (step.argmax(-1) == count.argmax(-1)).mean(1)],
                          largest_difference=float(np.abs(a - b).max()),
                          accuracy_step_by_step=round(float((a.argmax(-1) == y).mean()) * 100, 2),
                          accuracy_counts=round(float((b.argmax(-1) == y).mean()) * 100, 2))))


if __name__ == "__main__":
    main()
