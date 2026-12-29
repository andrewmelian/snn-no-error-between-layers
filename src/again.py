"""Train a network of the paper again with its recorded settings: python src/again.py G_own [new name]

Writes to runs/<new name> (again_G_own if none is given) and goes on from the last save, every 3 epochs, when it is started again.
G_own and G were planned with 220 epochs until epoch 3 and with 230 until epoch 6; the learning rate follows the planned length and the
random numbers for mixing begin again at every start, so these stops are repeated here.
Afterwards: python src/check_run.py NAME, and python src/final_test.py '["NAME"]' test --use-the-test-set (once per network)."""
import json, os, signal, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")


def saved(name):
    path = os.path.join(RUNS, name, "ckpt.npz")
    return int(np.load(path)["epoch"]) if os.path.exists(path) else 0


def main(old, new=None):
    new = new or "again_" + old
    cfg = json.load(open(os.path.join(RUNS, old, "config.json")))
    total = cfg["epochs"]
    stages = [(220, 3), (230, 6), (total, total)] if old in ("G_own", "G") else [(total, total)]  # (planned length, stop after this epoch)
    while (at := saved(new)) < total:
        length, stop = next(s for s in stages if at < s[1])
        p = subprocess.Popen([sys.executable, os.path.join(HERE, "train.py"), json.dumps({**cfg, "name": new, "epochs": length})], start_new_session=True)
        try:
            while p.poll() is None and not (stop < total and saved(new) >= stop):
                time.sleep(2)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
            p.wait()
        if saved(new) == at:
            sys.exit("training ended without a new save")


if __name__ == "__main__":
    main(*sys.argv[1:]) if len(sys.argv) > 1 else print(__doc__)
