"""Count the binary spikes of finished networks one by one: python count_spikes.py RUN [RUN ...]

Runs the network step by step (deploy.py) on the 1,000 training images of additions.py, checks that every neuron sends only 0 or 1, and adds up the ones.
Writes runs/spikes.json: for each network the spikes of every main layer and of the two layers of every readout, summed over the images. The additions that
follow from these spikes are printed beside those of additions.py, which come from the mean spike counts of the network without time."""
import json, os, sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import deploy as DP
import final_test as FT
import model as M


def count(c, x):
    """-> [main layer, first and second layer of its readout] for every main layer: spikes summed over the images"""
    sent, total = [], 0

    def binary(maps):  # deploy.run calls this for the spike maps of every layer, in order
        s = mx.stack(maps)
        assert ((s == 0) | (s == 1)).all().item(), "a neuron sent something else than 0 or 1"
        sent.append((s == 1).sum().item())
        return maps

    DP.binary = binary
    for i in range(0, len(x), 25):
        sent.clear()
        mx.eval(DP.run(c, M.see(mx.array(x[i:i + 25]), c["cfg"])))
        total = total + np.array(sent, np.int64)
    return total.reshape(len(c["specs"]), 3)


if __name__ == "__main__":
    x, _ = D.load("train50")
    x = x[np.sort(np.random.default_rng(778).permutation(len(x))[:1000])]  # the same as in additions.py
    path = os.path.join(FT.RUNS, "spikes.json")
    found = json.load(open(path)) if os.path.exists(path) else {}
    with open(os.path.join(FT.RUNS, "additions.json")) as f:
        spent = json.load(f)
    for name in sys.argv[1:]:
        c = FT.load_column(name)
        n = count(c, x)
        found[name] = dict(images=len(x), main_layers=n[:, 0].tolist(), readouts_first_layer=n[:, 1].tolist(), readouts_second_layer=n[:, 2].tolist())
        k, h = [s["c"] for s in c["specs"]], c["cfg"]["aux_c"]
        additions = sum(a * 9 * b for a, b in zip(n[:-1, 0], k[1:])) + ((n[:, 0] + n[:, 1]) * 9 * h + n[:, 2] * 100).sum()
        print(f"{name}: {n[:-1, 0].sum() / len(x):,.1f} spikes per image from one main layer to the next; additions {additions / len(x) / 1e9:.4f} billion,"
              f" additions.py {spent[name]['total'] / 1e9:.4f}", flush=True)
        with open(path + ".tmp", "w") as f:
            json.dump(found, f, indent=1)
        os.replace(path + ".tmp", path)
