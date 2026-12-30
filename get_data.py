"""Fetch what this repository does not contain, from where it is published:

    python get_data.py                 CIFAR-100 (169 MB) and the lists of near-copies in its test set, into data/
    python get_data.py weights         the trained weights of the paper's networks (492 MB), into runs/*/ckpt.npz
    python get_data.py weights G_own   only those of one network
    python get_data.py answers         the log-probabilities of every readout for the 10,000 test images, into results/

Every file is checked against its known checksum."""
import hashlib, io, json, os, pickle, sys, tarfile, urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CIFAR = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz", "md5", "eb9058c3a382ffc7106e4002c42a8d85"
COPIES = {"duplicates_cifar100.csv": "3891498a862f2d73df00cd5dc2ee9ae2b6dccf5238691d3c29d9abb12e1c63cb",  # test images with a near-copy among the training images
          "duplicates_cifar100_test.csv": "78c9d8d17eda11b468a137119ed51f09332393d65a6329035e2250888edb2760"}  # and among the test images; Barz & Denzler 2020
RELEASE = os.environ.get("RELEASE", "https://github.com/andrewmelian/snn-no-error-between-layers/releases/download/v1.0/")


def fetch(url, kind, want):
    print("fetching", url, flush=True)
    raw = urllib.request.urlopen(url, timeout=600).read()
    assert hashlib.new(kind, raw).hexdigest() == want, f"{url} is not the expected file"
    return raw


def put(path, raw):
    path = os.path.join(HERE, path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(raw)
    os.replace(path + ".tmp", path)
    print("wrote", os.path.relpath(path), f"({len(raw) / 1e6:.1f} MB)")


def near_copies():
    for name, checksum in COPIES.items():
        if not os.path.exists(os.path.join(HERE, "data", name)):
            put("data/" + name, fetch("https://raw.githubusercontent.com/cvjena/cifair/master/meta/" + name, "sha256", checksum))


def cifar():
    if os.path.exists(os.path.join(HERE, "data", "test.npz")):
        return print("data/ is complete")
    with tarfile.open(fileobj=io.BytesIO(fetch(*CIFAR)), mode="r:gz") as t:
        part = {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
    put("data/cifar-100-python/meta", part["cifar-100-python/meta"])
    for name in ("train", "test"):  # the published files are Python pickles; the checksum above makes sure they are the published ones
        d = pickle.loads(part["cifar-100-python/" + name], encoding="latin1")
        x, y = d["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy(), np.array(d["fine_labels"], np.int32)
        b = io.BytesIO()
        np.savez(b, x=x, y=y)
        put(f"data/{name}.npz", b.getvalue())


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "cifar"
    if what == "cifar":
        near_copies()
        cifar()
    else:
        sums = json.load(open(os.path.join(HERE, "results", "release.json")))
        if what == "weights":
            for n in sys.argv[2:] or ("G_own", "G", "G_bp", "G_small"):
                put(f"runs/{n}/ckpt.npz", fetch(RELEASE + n + ".npz", "sha256", sums[n + ".npz"]))
        elif what == "answers":
            put("results/test_log_probabilities.npz", fetch(RELEASE + "test_log_probabilities.npz", "sha256", sums["test_log_probabilities.npz"]))
        else:
            sys.exit(__doc__)
