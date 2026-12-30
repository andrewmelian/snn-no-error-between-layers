# Training Deep Spiking Neural Networks With No Error Between Main Layers

Code and data of the paper by Andrew Melian.

A spiking convolutional network with ten main layers for CIFAR-100. Each main layer has its own readout, two spiking convolutions and a linear
map, and learns from the classification error of that readout alone. The error is backpropagated through these three trained layers to the filters
of the main layer and stops there. *Local* means here that no gradient passes from one main layer to another. Training uses the 50,000 training
images of CIFAR-100, without pretraining and without a teacher network.

In training the network has no time: a neuron sends a count from 0 to 4. In testing it sends the count as binary spikes in four time steps, one layer
after the other, 52 steps to the last readout. The shortcuts pass membrane potentials, which are real numbers.

## Scores

Accuracy on the 10,000 test images of CIFAR-100, with binary spikes. Each network was trained once (seed 11) and scored once.

| Network | Folder | Losses that reach the filters of a layer | Learned weights | Additions per image | All ten readouts | Last readout alone |
|---|---|---|---|---|---|---|
| Local | `runs/G_own` | own readout | 37.1 M | 4.94 billion | **84.71%** | 81.77% |
| Local, small | `runs/G_small` | own readout | 11.9 M | 2.07 billion | 81.78% | 79.16% |
| One hop | `runs/G` | own and next readout | 37.1 M | 4.43 billion | 85.51% | 83.35% |
| Backpropagation | `runs/G_bp` | all readouts | 37.1 M | 4.07 billion | 85.86% | 83.82% |

`python tables.py` prints these numbers and those of the paper's other tables, with accuracy, weights and additions for every number of readouts kept.

- **Weights.** 81% are in the readouts. With the last readout alone the networks of 37.1 M need 10.6 M. Main layers use each filter in eight
  orientations, readouts in two; written out, 37.1 M are 115.6 M, 10.6 M are 63.2 M and 11.9 M are 36.7 M.
- **Additions.** One for each spike and each connection it drives, on average over 1,000 training images (`src/additions.py`, `runs/additions.json`). Not
  counted: the products of the image with the first filters, the shortcuts and max-pooling. The program itself computes every connection, with or without
  a spike. The additions in `runs/test_log.jsonl`, written at the
  scoring, are about 5% too low. `src/count_spikes.py` counts the binary spikes themselves on the same images (`runs/spikes.json`): in the local network
  437,792 per image from one main layer to the next, beside 1,114,112 potentials through the shortcuts.
- **Learning rate.** All four networks were trained with 0.003, the lower of the two rates tested in the small networks. There 0.006 scored higher with
  every rule: +1.64 ± 0.44 points (local), +1.34 ± 0.44 (one hop) and +0.60 ± 0.42 (backpropagation), with the standard error over 5,000 held-out images.
  None of the four networks was trained with it.
- **Shifted copies.** The scoring program computes three answers at the same time: from the image as it is (the scores above), from a copy shifted by
  two pixels, and from two shifted copies together, one of them mirrored. All three are in `runs/test_log.jsonl`.
- **Near-copies.** `tables.py` also gives the scores without the 891 test images that have a near-copy among the training images, and without the image
  in the column `TestID` of each of the 30 pairs of near-copies then left among the test images: 9,079 images.
- **Different starts.** `G` was stopped after epochs 3 and 6 to raise its length from 220 to 230 and 250 epochs, because an epoch took less time than
  planned; `G_own` repeats these stops. After each stop the random numbers for mixing images started anew. `G_bp` was not stopped: in 43,419 of the 97,500 batches either only `G_own` and `G`
  or only `G_bp` saw mixed images.
- **Hours.** While `G_own` and `G_small` were trained, a second program kept one processor core busy; with another network this made an epoch 8%
  shorter. The hours in the logs therefore do not compare the rules. `runs/one_layer_memory.jsonl` has the time of a training step for all of them, seven
  measurements each.

## Use

```sh
git clone https://github.com/andrewmelian/snn-no-error-between-layers
cd snn-no-error-between-layers
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python tables.py                          # the paper's numbers from the stored answers and logs (needs only numpy)
python get_data.py                        # CIFAR-100 (169 MB) and the lists of near-copies in its test set
python get_data.py weights G_own          # the trained weights of one network (148 MB)
python src/score.py G_own                 # runs the network on the 10,000 test images
python src/predict.py G_own picture.png   # names what is in a picture
```

The programs in `src/` use [MLX](https://github.com/ml-explore/mlx). They were run on a Mac mini (Apple M6, 24 GB). Training and the checks of
the learning rule use Metal kernels and need a Mac with Apple silicon.

## Check the learning rule

```sh
python src/check_run.py G_own             # changes all weights above a cut and names the layers below whose gradients change (G_own: none)
python src/test_locality.py               # the same on small untrained networks, with a control that has to fail
python src/one_layer.py same 100          # 100 steps layer by layer and with all layers together, without mixed images: compares all weights after every step
python src/one_layer.py memory layer      # memory and time of one training step; also: backprop, hop, strict
python src/spike_check.py G_small         # binary spikes against the counts used in training, neuron by neuron, on 10,000 training images
```

All networks were trained with all layers together. Training layer by layer was measured separately (`runs/one_layer_memory.jsonl`) and compared
over 100 steps (`runs/one_layer_same.jsonl`).

## Train again

```sh
python src/again.py G_own                 # recorded settings, 10 hours; goes on from the last save when it is started again
```

The other networks train the same way: `G` (one hop), `G_bp` (backpropagation), `G_small` and the small ones below.

## Files

| | |
|---|---|
| `tables.py` | computes the tables of the paper and compares the test scores with those written down at the only scoring |
| `get_data.py` | fetches the images, the weights and the full answers |
| `src/model.py` | the network, its losses and the reference version of the learning rule |
| `src/fast.py` | the same training step in Metal kernels, used for all trainings |
| `src/train.py`, `src/data.py` | training, images and their augmentation |
| `src/deploy.py` | the network step by step with binary spikes |
| `src/final_test.py` | the scoring; refuses to score a network on the test images twice |
| `src/additions.py` | synaptic additions per image, for every layer and readout |
| `src/count_spikes.py` | binary spikes per image, counted one by one in the network step by step |
| `runs/NAME/` | settings and training log of every network |
| `runs/test_log.jsonl` | every use of the test images |
| `results/answers.npz` | the class that each readout named for each image, and the labels |

Weights and the log-probabilities of all readouts for the test images are in the
[release](https://github.com/andrewmelian/snn-no-error-between-layers/releases/tag/v1.0).

The small networks (eight layers, 64 to 256 channels) were scored on 5,000 held-out training images:

| Row of the paper's table | From | To |
|---|---|---|
| Readout, second convolution | `n_nolin` | `o_d2` |
| Readout, 512 channels | `n_nolin` | `o_c512` |
| Readout, both | `n_nolin` | `r_c512d2` |
| Readout, both, first on 16x16 cells | `n_nolin` | `s_g16` |
| Spikes per neuron, 1 to 4 | `n_lv1` | `n_lv4` |
| Orientations, main layers, 1 to 8 (upper four: 2) | `T0` | `T5sym` |
| Orientations, readouts, 1 to 2 | `T5sym` | `T6side` |
| Boundaries an error may cross, 0 to 1, 2, 4, all | `hop0` | `T10main`, `hop2`, `hop4`, `bp_all` |
| The same, with the loss of the last readout only | `hop0` | `bp_top` |
| In the text: orientations, upper four main layers, 2 to 8 | `T6side` | `T10main` |
| Learning rate, 0.003 to 0.006, local (trained after the scoring) | `hop0` | `hop0_twice` |
| Learning rate, 0.003 to 0.006, one hop | `T10main` | `loc_twice` |
| Learning rate, 0.003 to 0.006, backpropagation | `bp_all` | `bp_all_twice` |

### Why the logs and the paper give slightly different scores for the small networks

The scores in the logs were computed during training, 100 images at a time (in the first runs 250). The scores of the paper come from answers that were
computed again after training and stored, most of them 25 images at a time. They differ by up to 0.14 points for all readouts together and by up to
0.42 points for a single readout; `tables.py` prints both for every network.

The cause is rounding. MLX uses a faster, less exact algorithm (Winograd) for 3x3 convolutions with many channels as soon as images x height x width
reaches 4,096 ([source](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/conv.cpp#L1435)). On maps of 8x8 this holds for 100 images, but not for 25. The potentials then differ in their last
digits, and some neurons send another count. Computed 100 images at a time, the answers of `hop0_twice` give exactly the scores in its log.

The answers of `s_g16`, `o_d2`, `o_c512`, `r_c512d2` and `n_lv4` were stored when 200 images were computed at a time and equal their logs. The rows of the
table that start from `n_nolin` and `n_lv1` therefore compare answers computed in both ways; in all other rows both networks were computed 25 images at a time.
The scores on the test images are not affected: there every convolution is a plain matrix product (`src/deploy.py`).

In the logs `vote` is the answer of all readouts with the factors of the paper; the earliest logs have only the one with equal factors (`ens_all`; for `n_nolin`
`hens_all`).

## Not in this repository

CIFAR-100 ([Krizhevsky 2009](https://www.cs.toronto.edu/~kriz/cifar.html)) and the lists of near-copies
([Barz and Denzler 2020](https://github.com/cvjena/cifair)) are fetched from where their authors publish them.

## License

[MIT](LICENSE), for the programs, logs, stored answers and trained weights.

## Use of AI

An AI agent, Claude Opus 5.6 (Anthropic), designed the network, wrote the code, ran the experiments and drafted the text under the direction of the
author, who is responsible for it.
