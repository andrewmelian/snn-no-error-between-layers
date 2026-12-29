# Training Deep Spiking Neural Networks With No Error Between Layers

Code and data of the paper by Andrew Melian.

A ten-layer spiking convolutional network for CIFAR-100. Each layer has its own readout, two spiking convolutions and a linear map, and
learns from the classification error of that readout alone. No error passes from one layer to another, and none passes through time.
Backpropagation runs inside a readout and stops at the filters of its layer. Training uses the 50,000 training images of CIFAR-100, without
pretraining and without a teacher network.

## Scores

Accuracy on the 10,000 test images of CIFAR-100, with binary spikes and four time steps per layer. Each network was trained once and scored once.

| Network | Folder | Losses that reach the filters of a layer | Learned weights | Accuracy |
|---|---|---|---|---|
| Strictly local | `runs/G_own` | own readout | 37.1 M | **84.71%** |
| One hop | `runs/G` | own and next readout | 37.1 M | 85.51% |
| Backpropagation | `runs/G_bp` | all readouts | 37.1 M | 85.86% |
| Strictly local, smaller | `runs/G_small` | own readout | 11.9 M | 81.78% |

## Use

```sh
git clone https://github.com/andrewmelian/snn-no-error-between-layers
cd snn-no-error-between-layers
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python tables.py                          # the paper's numbers from the stored answers and logs (needs only numpy)
python get_data.py                        # CIFAR-100 (169 MB) and the list of near-copies in its test set
python get_data.py weights G_own          # the trained weights of one network (148 MB)
python src/score.py G_own                 # runs the network on the 10,000 test images
python src/predict.py G_own picture.png   # names what is in a picture
```

The programs in `src/` use [MLX](https://github.com/ml-explore/mlx). They were run on a Mac mini (Apple M6, 24 GB). Training and the checks of
the learning rule use Metal kernels and need a Mac with Apple silicon.

## Check the learning rule

```sh
python src/check_run.py G_own             # changes all weights above a cut: the updates of the layers below stay equal to the last bit
python src/test_locality.py               # the same on small untrained networks, with a control that has to fail
python src/one_layer.py same              # training layer by layer gives the same weights as training all layers together
python src/one_layer.py memory layer      # memory and time of one training step; also: backprop, hop, strict
```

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
| `runs/NAME/` | settings and training log of every network |
| `runs/test_log.jsonl` | every use of the test images |
| `results/answers.npz` | the class that each readout named for each image, and the labels |

Weights and the log-probabilities of all readouts for the test images are in the
[release](https://github.com/andrewmelian/snn-no-error-between-layers/releases/tag/v1.0).

The small networks (eight layers, 64 to 256 channels) were scored on 5,000 held-out training images:

| Row of the paper's table | From | To |
|---|---|---|
| Larger readout | `n_nolin` | `s_g16` |
| Spikes per neuron, 1 to 4 | `n_lv1` | `n_lv4` |
| Orientations, 1 to 8 | `T0` | `T10main` |
| Boundaries an error may cross, 0 to 1, 2, 4, all | `hop0` | `T10main`, `hop2`, `hop4`, `bp_all` |

Their stored answers were computed again after training and differ by up to 0.12 points from the values in the logs.

## Not in this repository

CIFAR-100 ([Krizhevsky 2009](https://www.cs.toronto.edu/~kriz/cifar.html)) and the list of near-copies
([Barz and Denzler 2020](https://github.com/cvjena/cifair)) are fetched from where their authors publish them.

## License

[MIT](LICENSE), for the programs, logs, stored answers and trained weights.

## Use of AI

An AI agent, Claude Opus 5.6 (Anthropic), designed the network, wrote the code, ran the experiments and drafted the text under the direction of the
author, who is responsible for it.
