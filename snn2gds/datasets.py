"""Datasets, all returned as dense spike tensors [N, T, C] (uint8) + labels [N].

  yinyang   : generated locally (re-implementation of Kriener et al. 2022), 4 inputs, 3 classes
  braille   : Müller-Cleve et al. 2022, 12 taxels -> 24 ON/OFF channels, 27 classes
  ntidigits : Anumula et al. 2018 (via tonic), 64 cochlea channels, 11 classes

Everything is cached under data/ as .npz after the first call.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

# Relative to the current working directory, so the cache location depends on where
# the scripts are launched from (sim.py, by contrast, anchors paths to the repo root).
DATA = Path("data")

N_INPUTS = {"yinyang": 4, "braille": 24, "ntidigits": 64}
N_CLASSES = {"yinyang": 3, "braille": 27, "ntidigits": 11}


# ------------------------------------------------------------------ Yin-Yang
def _yy_class(x, y, r_small=0.1, r_big=0.5):
    """Class of point (x, y): 0 = yang, 1 = yin, 2 = one of the two small dots.
    Follows the decision rule of the reference Yin-Yang dataset implementation."""
    # Distances to the centres of the right and left small dots.
    d_right = np.hypot(x - 1.5 * r_big, y - r_big)
    d_left = np.hypot(x - 0.5 * r_big, y - r_big)
    if d_right < r_small or d_left < r_small:
        return 2
    # Yin region: the small right dot (only its exact boundary reaches here, since the
    # interior already returned 2), the ring around the left dot, and the upper half
    # outside the right inner semicircle.
    yin = (d_right <= r_small) or (r_small < d_left <= 0.5 * r_big) or (y > r_big and d_right > 0.5 * r_big)
    return int(yin)


def _yy_points(n, seed, r_big=0.5):
    """Sample n points uniformly inside the big circle, with roughly balanced classes.

    For each sample a target class is drawn first, then points are rejection-sampled
    until one falls in that class. Returns features [n, 4] = (x, y, 1-x, 1-y), all in
    [0, 1], and labels [n]. The mirrored coordinates give every class some early spikes
    under latency coding.
    """
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    while len(xs) < n:
        want = rng.integers(3)  # balance classes
        while True:
            x, y = rng.random(2) * 2 * r_big                  # uniform in the bounding square
            if np.hypot(x - r_big, y - r_big) > r_big:        # reject points outside the big circle
                continue
            if _yy_class(x, y) == want:
                break
        xs.append((x, y))
        ys.append(want)
    p = np.array(xs)
    feats = np.stack([p[:, 0], p[:, 1], 1 - p[:, 0], 1 - p[:, 1]], 1)
    return feats.astype(np.float32), np.array(ys, dtype=np.int64)


def _latency_encode(feats, T, t_min=0.0, t_max=0.8):
    """One spike per channel at t = round((t_min + v*(t_max-t_min)) * (T-1)); earlier = smaller value.

    With t_max = 0.8, all input spikes fall in the first 80% of the window, leaving the
    final steps for the network to integrate and respond. Nearby values can round to the
    same time step, so T sets the input resolution.
    """
    n, c = feats.shape
    t = np.round((t_min + feats * (t_max - t_min)) * (T - 1)).astype(int)   # [n, c] spike times
    out = np.zeros((n, T, c), np.uint8)
    # Fancy indexing: for every sample i and channel j, set out[i, t[i, j], j] = 1.
    out[np.arange(n)[:, None], t, np.arange(c)[None, :]] = 1
    return out


def load_yinyang(T):
    # Sizes and seeds match the reference dataset (train 5000 / seed 42, test 1000 / seed 40),
    # and are independent of the training seed, so every run sees the same data.
    xtr, ytr = _yy_points(5000, seed=42)
    xte, yte = _yy_points(1000, seed=40)
    return (_latency_encode(xtr, T), ytr), (_latency_encode(xte, T), yte)


# ------------------------------------------------------------------- Braille
BRAILLE_ZIP = "https://zenodo.org/api/records/7050094/files/reading_braille_data.zip/content"
BRAILLE_T_END = 1.25  # seconds; longest recording in the th_1 set


def _download(url, dst: Path):
    """Download url to dst unless dst already exists.
    No checksum or atomic rename: an interrupted download leaves a partial file that later
    calls will treat as complete. Delete it by hand if extraction fails."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dst)
    return dst


def load_braille(T, seed=0, threshold=1):
    """Müller-Cleve et al. 2022 (Zenodo 7050094). Each sample: 12 taxels x {ON, OFF} event-time lists.
    Channel order matches the reference repo: c = 2*taxel + polarity. 80/20 stratified-free random split.

    threshold selects which pre-encoded event file to use (th_1, th_2, ...).
    Note: _load() calls this with the defaults and caches by T only, so a different seed
    or threshold needs the cached data/braille_T{T}.npz deleted first.
    """
    import zipfile

    import pandas as pd
    raw = DATA / "braille" / "raw"
    pkl = raw / f"data_braille_letters_th_{threshold}.pkl"
    if not pkl.exists():
        # Extract only the pickle we need; assumes it sits at the zip's top level.
        z = _download(BRAILLE_ZIP, raw / "reading_braille_data.zip")
        with zipfile.ZipFile(z) as zf:
            zf.extract(pkl.name, raw)
    d = pd.DataFrame(pd.read_pickle(pkl))
    # Sorted class names give a stable label order across runs.
    letters = sorted(set(d["letter"]))
    labels = np.array([letters.index(l) for l in d["letter"]], np.int64)
    X = np.zeros((len(d), T, 24), np.uint8)
    for n, sample in enumerate(d["events"]):
        for taxel, pols in enumerate(sample):
            for pol, times in enumerate(pols):
                if len(times):
                    # Map event times (s) to bins 0..T-1; anything at or past T_END goes in the last bin.
                    b = np.minimum((np.asarray(times) / BRAILLE_T_END * T).astype(int), T - 1)
                    X[n, b, 2 * taxel + pol] = 1
    # Plain random split (not stratified), reproducible through `seed`.
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_te = len(X) // 5
    te, tr = idx[:n_te], idx[n_te:]
    return (X[tr], labels[tr]), (X[te], labels[te])


# ----------------------------------------------------------------- N-TIDIGITS
NTIDIGITS_T_END = 1.4  # seconds; covers 99% of single-digit utterances, later events dropped


def load_ntidigits(T):
    """Anumula et al. 2018 via tonic (downloads n-tidigits.hdf5, 441 MB). Single digits, 11 classes.
    Fixed window of NTIDIGITS_T_END seconds binned into T steps."""
    from tonic.datasets import NTIDIGITS18

    def conv(train):
        """Convert one split (train=True/False) of tonic events into a dense [N, T, 64] array."""
        ds = NTIDIGITS18(save_to=str(DATA), train=train, single_digits=True)
        X = np.zeros((len(ds), T, 64), np.uint8)
        Y = np.zeros(len(ds), np.int64)
        for n in range(len(ds)):
            ev, label = ds[n]                              # structured array with fields t, x, ...
            t = ev["t"].astype(np.float64) * 1e-6          # tonic gives microseconds
            # Drop events after the window (unlike braille, which clips them into the last bin).
            keep = t < NTIDIGITS_T_END
            b = (t[keep] / NTIDIGITS_T_END * T).astype(int)   # bins 0..T-1, since t < T_END
            X[n, b, ev["x"][keep].astype(int)] = 1          # x = cochlea channel index
            Y[n] = label
        return X, Y

    return conv(True), conv(False)


# -------------------------------------------------------------------- common
def n_inputs(name: str, bias_step: int = -1) -> int:
    """Input width of the network, including the optional bias channel."""
    return N_INPUTS[name] + (1 if bias_step >= 0 else 0)


def _add_bias(X, bias_step):
    """Append one input channel that spikes once, at time step `bias_step`, in every sample.

    QLinear has no bias term, so this channel gives the first layer a learnable,
    input-independent kick through its weights. Hidden layers do not receive it.
    bias_step must be < T.
    """
    b = np.zeros(X.shape[:2] + (1,), np.uint8)
    b[:, bias_step, 0] = 1
    return np.concatenate([X, b], axis=2)


def load(name: str, T: int, bias_step: int = -1):
    """Public entry point: (train, test) spike tensors for `name`, with an optional bias channel.
    bias_step < 0 disables the bias channel."""
    (xtr, ytr), (xte, yte) = _load(name, T)
    # The bias channel is added after caching, so one cache file serves every bias_step.
    if bias_step >= 0:
        xtr, xte = _add_bias(xtr, bias_step), _add_bias(xte, bias_step)
    return (xtr, ytr), (xte, yte)


def _load(name: str, T: int):
    """Load from data/{name}_T{T}.npz if present, else build with the dataset's loader and cache it.
    The cache key covers only name and T; loader parameters beyond that use their defaults."""
    cache = DATA / f"{name}_T{T}.npz"
    if cache.exists():
        z = np.load(cache)
        return (z["xtr"], z["ytr"]), (z["xte"], z["yte"])
    fn = {"yinyang": load_yinyang, "braille": load_braille, "ntidigits": load_ntidigits}[name]
    (xtr, ytr), (xte, yte) = fn(T)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    return (xtr, ytr), (xte, yte)
