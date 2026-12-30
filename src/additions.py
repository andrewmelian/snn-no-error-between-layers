"""Synaptic additions per image of finished networks: python additions.py RUN [RUN ...]

Counts the spikes a network sends on 1,000 training images, shown as they are, and what every spike drives (final_test.additions). Writes runs/additions.json:
for each network the additions of every layer's filters and of every readout, so that the cost of a part of the network can be added up."""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import final_test as FT

if __name__ == "__main__":
    x, _ = D.load("train50")
    x = x[np.sort(np.random.default_rng(778).permutation(len(x))[:1000])]
    path = os.path.join(FT.RUNS, "additions.json")
    found = json.load(open(path)) if os.path.exists(path) else {}
    for name in sys.argv[1:]:
        c = FT.load_column(name)
        rates = FT.run_column(c, x)[1]
        layers = FT.additions(c, rates)
        found[name] = dict(images=len(x), filters=[round(a) for a, _ in layers], readouts=[round(b) for _, b in layers], total=round(sum(map(sum, layers))),
                           spikes_per_neuron=[round(float(r), 4) for r in rates])
        print(name, f"{found[name]['total'] / 1e9:.3f} billion, last readout alone {(sum(found[name]['filters']) + found[name]['readouts'][-1]) / 1e9:.3f}", flush=True)
        with open(path + ".tmp", "w") as f:
            json.dump(found, f, indent=1)
        os.replace(path + ".tmp", path)
