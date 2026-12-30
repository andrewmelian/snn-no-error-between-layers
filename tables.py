"""Compute the numbers of the paper from the stored answers and logs: python tables.py      (needs only numpy)

results/answers.npz holds, for every network, the class each readout named for each image (uint8, [readouts, images]) and the class all readouts
named together (key NAME/all), next to the labels: the 10,000 test images of CIFAR-100 for the four networks scored on them, the 5,000 held-out
training images for the small ones. For the four networks it also holds the class that the last k readouts (NAME/last, k = 1 to 10) and the first
seven (NAME/seven) named together. The scores are compared with those written down at the only scoring (runs/test_log.jsonl)."""
import csv, json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
A = np.load(os.path.join(HERE, "results", "answers.npz"))
NAMES = {"G_own": "local", "G": "one hop", "G_bp": "backpropagation", "G_small": "local, small"}
lines = lambda *p: [json.loads(line) for line in open(os.path.join(HERE, "runs", *p))]
settings = lambda run: json.load(open(os.path.join(HERE, "runs", run, "config.json")))
right = lambda run: A[run + "/all"] == A["test/labels" if A[run + "/all"].size == 10000 else "held_out/labels"]


def paired(a, b):
    """difference of two networks on the same images, with its standard error"""
    d = 100.0 * (a.astype(float) - b.astype(float))
    return f"{d.mean():+.2f} ± {d.std(ddof=1) / len(d) ** 0.5:.2f}"


def weights(run, written_out=False, turned=None):
    """learned weights of the filters of every layer and of every readout. written_out: every filter in all its orientations;
    turned: other numbers of orientations of the main layers than those of the run"""
    c, out, cin = settings(run), [], 3
    h, r = c["aux_c"], 1 if written_out else c["side_sym"]
    for a, s in zip(c["arch"], turned or c["sym"]):
        k = a["c"]
        out.append((9 * cin * k // (1 if written_out else int(s)) + 2 * k, 9 * k * h // r + 9 * h * h // r + 4 * h + 2 * h + 100 * h + 100))
        cin = k
    return np.array(out).T


def near_copies():
    """test images without a near-copy among the training images; of these, one of every pair that are near-copies of each other"""
    path = [os.path.join(HERE, "data", f) for f in ("duplicates_cifar100.csv", "duplicates_cifar100_test.csv")]
    if not all(map(os.path.exists, path)):
        return print("\n(python get_data.py fetches the lists of near-copies)")
    first, second = ([(int(r["TestID"]), int(r["TrainID"])) for r in csv.DictReader(open(p))] for p in path)
    clean = np.ones(10000, bool)
    clean[[i for i, _ in first]] = False
    alone = clean.copy()
    for a, b in second:  # both numbers are test images here; the first of the two is left out
        if alone[a] and alone[b]:
            alone[a] = False
    print(f"\nWithout near-copies (%): {(~clean).sum()} test images have one among the training images, {len(second)} pairs are near-copies of each other\n")
    print(f"{'':26}{f'{clean.sum():,} images':>16}{f'{alone.sum():,} images':>16}")
    for run, name in NAMES.items():
        print(f"{name:26}{100 * right(run)[clean].mean():16.2f}{100 * right(run)[alone].mean():16.2f}")


def test_scores():
    y, spent = A["test/labels"], json.load(open(os.path.join(HERE, "runs", "additions.json")))
    score = {r["columns"][0]: r["report"][0] | {k: r[k] for k in ("correct", "own_view", "two_looks")} for r in lines("test_log.jsonl") if "report" in r}
    last = {run: A[run][-1] == y for run in NAMES}
    print("Test accuracy on CIFAR-100 (10,000 images, %)\n")
    print(f"{'':26}{'weights':>9}{'written out':>13}{'additions':>11}{'correct':>9}{'accuracy':>10}{'difference':>16}{'last readout':>14}{'difference':>16}{'shifted copy':>14}{'two copies':>12}")
    for run, name in NAMES.items():
        ok, r, own = right(run), score[run], run == "G_own"
        assert ok.sum() == r["correct"] and np.allclose((A[run] == y).mean(1) * 100, r["each_layer"], atol=0.006), run  # the same as at the scoring
        print(f"{name:26}{weights(run).sum() / 1e6:8.1f}M{weights(run, True).sum() / 1e6:12.1f}M{spent[run]['total'] / 1e9:10.2f}G{ok.sum():9,}{100 * ok.mean():10.2f}"
              f"{'' if own else paired(ok, right('G_own')):>16}{100 * last[run].mean():14.2f}{'' if own else paired(last[run], last['G_own']):>16}{r['own_view']:14.2f}{r['two_looks']:12.2f}")
    w, out = weights("G_own"), weights("G_own", True)
    print(f"\nlocal, all readouts minus the last one: {paired(right('G_own'), last['G_own'])}")
    print(f"backpropagation minus one hop: {paired(right('G_bp'), right('G'))}, last readout alone {paired(last['G_bp'], last['G'])}")
    print(f"learned weights: {w[0].sum():,} in the main layers ({w[0, 0]:,} in the first), {w[1].sum():,} in the readouts ({100 * w[1].sum() / w.sum():.0f}%)")
    print(f"with the last readout alone: {w[0].sum() + w[1, -1]:,}, written out {out[0].sum() + out[1, -1]:,}")
    print(f"with two orientations instead of eight in layers 5 to 10: {weights('G_own', turned='8888222222').sum() / 1e6:.1f}M")
    side, neurons = 32, []
    for a in settings("G_own")["arch"]:
        side = side // 2 if a["pool"] else side
        neurons.append(a["c"] * side * side)
    sent = json.load(open(os.path.join(HERE, "runs", "spikes.json")))
    for run, name in NAMES.items():
        q = sent[run]
        print(f"{name}: {sum(q['main_layers'][:-1]) / q['images']:,.0f} binary spikes per image from one main layer to the next, counted on {q['images']:,} training images"
              + (f"; {sum(neurons[:-1]):,} potentials through the shortcuts" if run == "G_own" else ""))
    near_copies()
    for run, name in NAMES.items():
        w, a = weights(run) / 1e6, np.array([spent[run]["filters"], spent[run]["readouts"]]) / 1e9
        print(f"\nReadouts kept: {name}\n\n{'':40}" + "".join(f"{k:7}" for k in range(1, 11)))
        alone, kept = (lambda q: np.cumsum(q[0]) + q[1]), (lambda q: q[0].sum() + np.cumsum(q[1][::-1]))
        for what, v, digits in (("readout of layer k alone, %", 100 * (A[run] == y).mean(1), 2), ("  weights, millions", alone(w), 1), ("  of these in main layers", np.cumsum(w[0]), 2),
                                ("  additions, billions", alone(a), 2), ("last k readouts, %", 100 * (A[run + "/last"] == y).mean(1), 2), ("  weights, millions", kept(w), 1),
                                ("  additions, billions", kept(a), 2)):
            print(f"{what:40}" + "".join(f"{q:7.{digits}f}" for q in v))
        print(f"without layers 8 to 10: {100 * (A[run + '/seven'] == y).mean():.2f}% with {w[:, :7].sum():.1f} M weights")
    gap = 100 * ((A["G_bp/last"] == y).mean(1) - (A["G_own/last"] == y).mean(1))
    print(f"\n{'backpropagation minus local, last k':40}" + "".join(f"{q:7.2f}" for q in gap))
    own, bp = (np.array([spent[run]["filters"], spent[run]["readouts"]], float) for run in ("G_own", "G_bp"))
    with_last = lambda q: q[0].sum() + q[1, -1]
    print(f"additions of the local network: {100 * (own.sum() / bp.sum() - 1):+.0f}% against backpropagation, with the last readout alone {100 * (with_last(own) / with_last(bp) - 1):+.0f}%;"
          f" without readouts 1 to 3 {-100 * own[1, :3].sum() / own.sum():+.0f}% against all ten")


def mixing():
    """In which batches were images mixed? train.py draws this from a generator that starts anew whenever the program does: G_own and G were started at
    epochs 0, 3 and 6, G_bp once."""
    def mixed(run):
        log, starts, out = lines(run, "log.jsonl"), [], []
        for k, q in enumerate(log):
            if q.get("event") == "start":
                starts.append((log[k + 1]["epoch"] if log[k + 1].get("event") == "resume" else 0, q["steps"] // 390))  # first epoch, planned length
        for k, (first, plan) in enumerate(starts):
            rng = np.random.default_rng(settings(run)["seed"] + 777)
            for e in range(first, starts[k + 1][0] if k + 1 < len(starts) else 250):
                for _ in range(390):
                    out.append(rng.random() < (0.5 if e < plan * 0.9 else 0.0))
                    if out[-1]:  # the share and the box, drawn as in train.py
                        rng.beta(1.0, 1.0)
                        if rng.random() >= 0.5:
                            rng.integers(0, 32, 2)
        return np.array(out)
    own, hop, bp = mixed("G_own"), mixed("G"), mixed("G_bp")
    assert (own == hop).all()
    print(f"\nMixed images only in the local and one-hop training or only with backpropagation: {(own != bp).sum():,} of {len(own):,} batches")


def training_step():
    print("\nOne training step on 128 images\n")
    print(f"{'':34}{'peak GB':>9}{'ms, median':>12}{'measurements':>14}{'ms, average of the training':>30}")
    rows = lines("one_layer_memory.jsonl")
    for kind, name, run in (("backprop", "backpropagation", "G_bp"), ("hop", "one hop", "G"), ("strict", "local, layers together", "G_own"), ("layer", "local, layer by layer", None)):
        r, sec = [q for q in rows if q["kind"] == kind], [q["sec"] for q in lines(run, "log.jsonl") if "sec" in q] if run else None
        print(f"{name:34}{r[0]['peak_GB']:9.2f}{np.median([q['ms_per_step'] for q in r]):12.0f}{len(r):14}{f'{1000 * sum(sec) / len(sec) / 390:.0f}' if run else '-':>30}")
    r = lines("one_layer_same.jsonl")[-1]
    print(f"together and layer by layer: {r['weight_tables']} weight tables equal to the last bit after {r['steps_after_which_every_weight_table_is_equal_to_the_last_bit']} of {r['steps']} steps")


def binary_spikes():
    print("\nBinary spikes against counts of 0 to 4, on altered training images (src/spike_check.py)\n")
    r = {q["run"]: q for q in lines("spike_check.jsonl")}
    first, tie = "first_differences", "same_potential_so_the_tie_rule_decides"
    for run, name in NAMES.items():
        q = r[run]
        print(f"{name:26}same answer for {q['same_answer']:,} of {q['images']:,}; first differences: {q[first]}, of these {q[tie]} on a tie")
    print(f"{'together':26}first differences: {sum(q[first] for q in r.values()):,}, of these {sum(q[tie] for q in r.values())} on a tie")


def small_networks():
    print("\nEight-layer networks on 5,000 held-out training images (%)\n")
    for name, a, b in (("readout, second convolution", "n_nolin", "o_d2"), ("readout, 512 channels instead of 256", "n_nolin", "o_c512"), ("readout, both", "n_nolin", "r_c512d2"),
                       ("readout, both, first on 16x16 cells", "n_nolin", "s_g16"),
                       ("spikes per neuron, 1 to 4", "n_lv1", "n_lv4"), ("orientations, main layers, 1 to 8 (upper four: 2)", "T0", "T5sym"),
                       ("orientations, readouts, 1 to 2", "T5sym", "T6side"), ("orientations, upper four main layers, 2 to 8", "T6side", "T10main"),
                       ("boundaries crossed, 0 to 1", "hop0", "T10main"), ("boundaries crossed, 0 to 2", "hop0", "hop2"),
                       ("boundaries crossed, 0 to 4", "hop0", "hop4"), ("boundaries crossed, 0 to all", "hop0", "bp_all"), ("boundaries crossed, 0 to all, last loss only", "hop0", "bp_top"),
                       ("learning rate, 0.003 to 0.006, local", "hop0", "hop0_twice"), ("learning rate, 0.003 to 0.006, one hop", "T10main", "loc_twice"),
                       ("learning rate, 0.003 to 0.006, backpropagation", "bp_all", "bp_all_twice"),
                       ("at 0.006: local to one hop", "hop0_twice", "loc_twice"), ("at 0.006: local to backpropagation", "hop0_twice", "bp_all_twice")):
        print(f"{name:52}{100 * right(a).mean():7.2f}{100 * right(b).mean():7.2f}   {paired(right(b), right(a))}")


def answers_and_logs():
    """The logs hold the scores computed during training, 100 images at a time (the first runs: 250); the answers in results/ were computed later, most of them
    25 at a time. MLX picks its convolution algorithm by the size of the input, so the rounding differs (README)"""
    print("\nThe small networks once more: accuracy from the stored answers and in the log (%)\n")
    print(f"{'':16}{'all readouts':>14}{'log':>8}{'largest difference of a single readout':>42}")
    y, together, single = A["held_out/labels"], [], []
    for run in sorted(k for k in A.files if A[k].ndim == 2 and "/" not in k and A[k].shape[1] == len(y)):
        log = [q["val"] for q in lines(run, "log.jsonl") if "val" in q][-1]
        layers, all_ = 100 * (A[run] == y).mean(1), 100 * right(run).mean()
        single.append(np.abs(layers - 100 * np.array(log["layers"][-len(layers):])).max())
        if "vote" in log:  # the earliest logs have only the sum with equal factors
            together.append(abs(all_ - 100 * log["vote"]))
        logged = f"{100 * log['vote']:.2f}" if "vote" in log else "-"
        print(f"{run:16}{all_:14.2f}{logged:>8}{single[-1]:42.2f}")
    print(f"{'largest':16}{max(together):22.2f}{max(single):42.2f}")


if __name__ == "__main__":
    test_scores()
    mixing()
    training_step()
    binary_spikes()
    small_networks()
    answers_and_logs()
