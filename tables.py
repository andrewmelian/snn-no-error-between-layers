"""Compute the numbers of the paper from the stored answers and logs: python tables.py      (needs only numpy)

results/answers.npz holds, for every network, the class each readout named for each image (uint8, [readouts, images]) and the class all readouts
named together (key NAME/all), next to the labels: the 10,000 test images of CIFAR-100 for the four networks scored on them, the 5,000 held-out
training images for the small ones. The scores of the four networks are compared with those written down at their only scoring (runs/test_log.jsonl)."""
import csv, json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
A = np.load(os.path.join(HERE, "results", "answers.npz"))
lines = lambda *p: [json.loads(line) for line in open(os.path.join(HERE, "runs", *p))]
right = lambda run: A[run + "/all"] == A["test/labels" if A[run + "/all"].size == 10000 else "held_out/labels"]


def paired(a, b):
    """difference of two networks on the same images, with its standard error"""
    d = 100.0 * (a.astype(float) - b.astype(float))
    return f"{d.mean():+.2f} ± {d.std(ddof=1) / len(d) ** 0.5:.2f}"


def test_scores():
    y, score = A["test/labels"], {r["columns"][0]: r["report"][0] | {"correct": r["correct"]} for r in lines("test_log.jsonl") if "report" in r}
    copies, path = None, os.path.join(HERE, "data", "duplicates_cifar100.csv")
    if os.path.exists(path):  # python get_data.py fetches the list
        copies = np.zeros(len(y), bool)
        copies[[int(r["TestID"]) for r in csv.DictReader(open(path))]] = True
    print("Test accuracy on CIFAR-100 (10,000 images)\n")
    print(f"{'':26}{'weights':>9}{'correct':>9}{'accuracy':>10}{'difference':>16}{'without near-copies':>21}{'additions':>11}")
    names = {"G_own": "strictly local", "G": "one hop", "G_bp": "backpropagation", "G_small": "strictly local, smaller"}
    for run, name in names.items():
        ok, each, r = right(run), (A[run] == y).mean(1) * 100, score[run]
        assert ok.sum() == r["correct"] and np.allclose(each, r["each_layer"], atol=0.006), run  # the same as at the scoring
        print(f"{name:26}{r['learned_M']:8.1f}M{ok.sum():9,}{100 * ok.mean():9.2f}%{'' if run == 'G_own' else paired(ok, right('G_own')):>16}"
              f"{'-' if copies is None else f'{100 * ok[~copies].mean():.2f}%':>21}{r['synaptic_ops_G']:10.2f}G")
    print("\nEach readout alone (%)\n")
    print(f"{'':26}" + "".join(f"{l:7}" for l in range(1, 11)) + "    all")
    for run, name in names.items():
        print(f"{name:26}" + "".join(f"{a:7.2f}" for a in (A[run] == y).mean(1) * 100) + f"{100 * right(run).mean():7.2f}")


def training_step():
    print("\nOne training step on 128 images\n")
    print(f"{'':34}{'peak GB':>9}{'working GB':>12}{'ms':>6}")
    rows = lines("one_layer_memory.jsonl")
    for kind, name in (("backprop", "backpropagation"), ("hop", "one hop"), ("strict", "strictly local, layers together"), ("layer", "strictly local, layer by layer")):
        r = [q for q in rows if q["kind"] == kind]
        print(f"{name:34}{r[0]['peak_GB']:9.2f}{r[0]['working_memory_GB']:12.2f}{sum(q['ms_per_step'] for q in r) / len(r):6.0f}")


def small_networks():
    print("\nEight-layer networks on 5,000 held-out training images (%)\n")
    for name, a, b in (("larger readout", "n_nolin", "s_g16"), ("spikes per neuron, 1 to 4", "n_lv1", "n_lv4"), ("orientations, 1 to 8", "T0", "T10main"),
                       ("boundaries crossed, 0 to 1", "hop0", "T10main"), ("boundaries crossed, 0 to 2", "hop0", "hop2"),
                       ("boundaries crossed, 0 to 4", "hop0", "hop4"), ("boundaries crossed, 0 to all", "hop0", "bp_all")):
        print(f"{name:30}{100 * right(a).mean():7.2f}{100 * right(b).mean():7.2f}   {paired(right(b), right(a))}")


if __name__ == "__main__":
    test_scores()
    training_step()
    small_networks()
