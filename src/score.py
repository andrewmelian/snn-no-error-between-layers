"""Run a trained network step by step with binary spikes and print its accuracy:

    python src/score.py G_own              the 10,000 test images of CIFAR-100, compared with the answers stored in results/
    python src/score.py G_own train50 500  the first 500 training images

Needs the images (python get_data.py) and the weights in runs/NAME/ckpt.npz (python get_data.py weights NAME)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D
import final_test as FT


def main(name, split="test", n=None):
    x, y = D.load(split)
    x, y = x[:int(n or len(x))], y[:int(n or len(y))]
    o = FT.run_steps(FT.load_column(name), x)  # log-probabilities [readouts, images, classes]
    each, joint = o.argmax(-1), FT.vote(o).argmax(-1)
    print(f"{name}, {len(y):,} images of '{split}': {(joint == y).sum():,} right, {100 * (joint == y).mean():.2f}%")
    print("each readout alone:", " ".join(f"{100 * a:.2f}" for a in (each == y).mean(1)))
    stored = os.path.join(FT.RUNS, "..", "results", "answers.npz")
    if split == "test" and name in (A := np.load(stored)):
        print(f"same answer as the stored one: {(joint == A[name + '/all'][:len(y)]).sum():,} of {len(y):,}; "
              f"single readouts: {(each == A[name][:, :len(y)]).sum():,} of {each.size:,}")


if __name__ == "__main__":
    main(*sys.argv[1:]) if len(sys.argv) > 1 else print(__doc__)
