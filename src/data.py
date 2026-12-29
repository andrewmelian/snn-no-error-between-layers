"""CIFAR-100 (or CIFAR-10) loading, a fixed train/val split, and CPU-side augmentation one epoch ahead.

The test set is only ever loaded by `load(split="test")`, which training code never calls.
"""
import multiprocessing as mp
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
# start of the file names, mean and spread of the colours in the training images, number of classes
SETS = {"c100": ("", (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762), 100),
        "c10": ("c10_", (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616), 10)}


def use(name):
    """choose the data set for everything that follows in this process; CIFAR-100 unless told otherwise"""
    global NAME, FILES, MEAN, STD, FILL, CLASSES, VAL_PER_CLASS
    NAME, (FILES, mean, std, CLASSES) = name, SETS[name]
    MEAN, STD = np.array(mean, np.float32), np.array(std, np.float32)
    FILL = tuple(int(round(m * 255)) for m in MEAN)
    VAL_PER_CLASS = 5000 // CLASSES  # 5,000 validation images, taken from the training set


use("c100")


def load(split):
    """split: 'train45' | 'val' (both cut from the 50k training set) | 'train50' | 'test' | 'train11' (a quarter of train45, for quick tests)."""
    if split == "test":
        d = np.load(os.path.join(ROOT, FILES + "test.npz"))
        return d["x"], d["y"]
    d = np.load(os.path.join(ROOT, FILES + "train.npz"))
    x, y = d["x"], d["y"]
    if split == "train50":
        return x, y
    rng = np.random.default_rng(20261221)  # fixed forever: the split must never move
    val = np.concatenate([rng.permutation(np.where(y == c)[0])[:VAL_PER_CLASS] for c in range(CLASSES)])
    if split == "train11":
        rest = np.setdiff1d(np.arange(len(y)), val)
        few = np.sort(np.concatenate([rest[y[rest] == c][:11200 // CLASSES] for c in range(CLASSES)]))
        return x[few], y[few]
    mask = np.zeros(len(y), bool)
    mask[val] = True
    return (x[mask], y[mask]) if split == "val" else (x[~mask], y[~mask])


_X = None


def _init(x, name="c100"):
    global _X
    _X = x
    use(name)


def _crop_flip(x, rng, pad=4, flip=None, edge="plain"):
    """shift by up to `pad` pixels and mirror half of the pictures. The strip that opens shows the mean colour, or with edge="reflect" the
    mirrored edge of the picture"""
    n = len(x)
    if edge == "reflect":
        p = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="reflect")
    else:
        p = np.empty((n, 32 + 2 * pad, 32 + 2 * pad, 3), np.uint8)
        p[:] = np.array(FILL, np.uint8)
        p[:, pad:pad + 32, pad:pad + 32] = x
    i, j = rng.integers(0, 2 * pad + 1, n), rng.integers(0, 2 * pad + 1, n)
    rows = i[:, None] + np.arange(32)[None]
    cols = j[:, None] + np.arange(32)[None]
    flip = rng.random(n) < 0.5 if flip is None else flip
    cols[flip] = cols[flip, ::-1]
    return p[np.arange(n)[:, None, None], rows[:, :, None], cols[:, None, :]]


def _cutout(x, rng, size):
    n = len(x)
    cy, cx = rng.integers(0, 32, n), rng.integers(0, 32, n)
    g = np.arange(32)
    my = (g[None] >= (cy - size // 2)[:, None]) & (g[None] < (cy + size - size // 2)[:, None])
    mx_ = (g[None] >= (cx - size // 2)[:, None]) & (g[None] < (cx + size - size // 2)[:, None])
    m = my[:, :, None] & mx_[:, None, :]
    x[m] = np.array(FILL, np.uint8)
    return x


def _recolour(x, rng, share):
    """turn the hue by up to 60 degrees and change the colourfulness (0 = grey) of a share of the pictures; brightness stays"""
    n = len(x)
    pick = rng.random(n) < share
    f = x[pick].astype(np.float32)
    to = np.array([[.299, .587, .114], [.596, -.274, -.322], [.211, -.523, .312]], np.float32)  # RGB -> brightness + two colour axes
    q = f @ to.T
    a, s = rng.uniform(-np.pi / 3, np.pi / 3, len(f)), rng.uniform(0, 1.5, len(f))
    c, d = (s * np.cos(a))[:, None, None].astype(np.float32), (s * np.sin(a))[:, None, None].astype(np.float32)
    q[..., 1], q[..., 2] = c * q[..., 1] - d * q[..., 2], d * q[..., 1] + c * q[..., 2]
    x[pick] = np.clip(q @ np.linalg.inv(to).T.astype(np.float32) + .5, 0, 255).astype(np.uint8)
    return x


def _zoom(x, rng, share):
    """a share of the pictures is seen from closer (a part of it enlarged, down to 60% of the side) or from further away"""
    from PIL import Image
    for i in np.where(rng.random(len(x)) < share)[0]:
        z = float(np.exp(rng.uniform(np.log(.7), np.log(1 / .6))))
        im = Image.fromarray(x[i])
        if z >= 1:
            w = 32 / z
            u, v = rng.uniform(0, 32 - w, 2)
            x[i] = np.asarray(im.resize((32, 32), Image.BICUBIC, box=(u, v, u + w, v + w)))
        else:
            w = int(round(32 * z))
            u, v = rng.integers(0, 33 - w, 2)
            small = np.asarray(im.resize((w, w), Image.BICUBIC))
            x[i] = np.array(FILL, np.uint8)
            x[i, u:u + w, v:v + w] = small
    return x


def _augment(task):
    idx, seed, policy, cutout, flip = task
    rng = np.random.default_rng(seed)
    x = _crop_flip(_X[idx], rng, flip=flip, edge="reflect" if policy.endswith("~") else "plain")
    policy = policy.rstrip("~")  # "ta~" = "ta" with mirrored edges
    if policy == "ta+":  # more variety in distance and colour, before TrivialAugment
        x, policy = _recolour(_zoom(x, rng, .5), rng, .3), "ta"
    if policy != "basic":
        import torch
        from PIL import Image
        from torchvision.transforms import v2 as T

        torch.set_num_threads(1)
        torch.manual_seed(int(rng.integers(2 ** 31)))
        tf = {"aa": lambda: T.AutoAugment(T.AutoAugmentPolicy.CIFAR10, fill=FILL),
              "ta": lambda: T.TrivialAugmentWide(fill=FILL)}[policy]()
        x = np.stack([np.asarray(tf(Image.fromarray(im))) for im in x])
    if cutout:
        x = _cutout(x, rng, cutout)
    return x


class Loader:
    """Yields (uint8 images, labels, image numbers) batches; augments the next epoch while the current one trains.

    aug_seed=None: augmentation and order both come from `seed`. Otherwise the augmented version of image i in epoch e
    depends only on (aug_seed, e, i), so several columns can share it (and a teacher's answers to it) while each column
    keeps its own order of images (`seed`) and its own order of epochs (`shift`)."""

    def __init__(self, x, y, batch, policy="basic", cutout=0, seed=0, workers=3, altflip=False, aug_seed=None, shift=0, cycle=0):
        self.aug_seed, self.shift, self.cycle = aug_seed, shift, cycle
        self.x, self.y, self.batch = x, y, batch
        self.policy, self.cutout, self.seed = policy, cutout, seed
        self.pool = mp.get_context("spawn").Pool(workers, _init, (x, NAME))
        self.pending = {}
        self.steps = len(x) // batch
        # alternating flip: an image shown as it is in one epoch is mirrored in the next, instead of a coin toss each time
        self.side = np.random.default_rng([seed if aug_seed is None else aug_seed, 4242]).random(len(x)) < 0.5 if altflip else None

    def _submit(self, epoch):
        if epoch in self.pending:
            return
        shared, ae = self.aug_seed is not None, self.aug_epoch(epoch)
        rng = np.random.default_rng([self.seed, epoch if shared else ae])  # with `cycle` alone, whole epochs repeat exactly
        order = rng.permutation(len(self.x))[: self.steps * self.batch]
        chunks = np.array_split(np.arange(len(self.x)) if shared else order, max(1, len(order) // 2500))
        flips = [None if self.side is None else self.side[c] ^ (ae % 2 == 1) for c in chunks]
        tasks = [(c, [self.aug_seed if shared else self.seed, ae, k], self.policy, self.cutout, f) for k, (c, f) in enumerate(zip(chunks, flips))]
        self.pending[epoch] = (order, self.pool.map_async(_augment, tasks, chunksize=1))

    def aug_epoch(self, e):
        return (e + self.shift) % self.cycle if self.cycle else e

    def epoch(self, e, prefetch=True):
        self._submit(e)
        if prefetch:
            self._submit(e + 1)
        order, res = self.pending.pop(e)
        x = np.concatenate(res.get())
        x = x if self.aug_seed is None else x[order]
        y = self.y[order]
        for i in range(self.steps):
            s = slice(i * self.batch, (i + 1) * self.batch)
            yield x[s], y[s], order[s]

    def close(self):
        self.pool.terminate()
