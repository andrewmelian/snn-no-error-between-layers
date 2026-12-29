"""Classify pictures with a trained network, step by step with binary spikes: python src/predict.py G_own picture.png [more ...]

The network knows the 100 classes of CIFAR-100 and sees 32x32 pixels; larger pictures are cropped to a square and shrunk.
Needs the weights in runs/NAME/ckpt.npz (python get_data.py weights NAME) and the class names (python get_data.py)."""
import os, pickle, sys

import mlx.core as mx
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D, deploy as DP, model as M
from final_test import load_column, log_softmax, vote


def classify(net, x):
    """x: uint8 [n,32,32,3] -> class probabilities [n,100]"""
    return np.exp(log_softmax(vote(np.array(DP.run(net, M.see(mx.array(np.ascontiguousarray(x)), net["cfg"]))))))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    net = load_column(sys.argv[1])
    with open(os.path.join(D.ROOT, "cifar-100-python", "meta"), "rb") as f:
        classes = pickle.load(f, encoding="latin1")["fine_label_names"]
    for f in sys.argv[2:]:
        im = Image.open(f).convert("RGB")
        s = min(im.size)
        im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2)).resize((32, 32), Image.LANCZOS)
        p = classify(net, np.asarray(im)[None])[0]
        print(f, " ".join(f"{classes[i]} {100 * p[i]:.0f}%" for i in p.argsort()[::-1][:5]))
