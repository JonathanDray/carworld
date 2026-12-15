"""Shared measures: data split, batches, sign and state probes, code shape and sample figure."""

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "algorithms"))
from data import DATA_DIR, load_frames

RUNS_DIR = Path(__file__).resolve().parent / "runs"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PIXELS = 64 * 64 * 3
FOLDS = 5
SIGN_VISIBLE = (5, 30)
SIGN_BINS = [(5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 35), (40, 60)]
STATE_TARGETS = [
    ("offset", "lateral offset"),
    ("heading_error", "heading error"),
    ("track_curvature", "track curvature under the car"),
    ("speed", "speed (not visible in a single frame)"),
]


class Report:
    def __init__(self, out):
        self.out = out
        self.lines = []
        out.mkdir(parents=True, exist_ok=True)

    def __call__(self, line):
        print(line, flush=True)
        self.lines.append(line)

    def save(self):
        (self.out / "report.txt").write_text("\n".join(self.lines) + "\n")


@dataclass
class Batches:
    train: np.ndarray
    sign: np.ndarray
    other: np.ndarray
    sign_share: float | None
    size: int

    def draw(self, rng):
        if self.sign_share is None:
            return rng.choice(self.train, self.size)
        with_sign = int(round(self.size * self.sign_share))
        return np.concatenate([rng.choice(self.sign, with_sign), rng.choice(self.other, self.size - with_sign)])


@dataclass
class Split:
    frames: dict
    held_out: np.ndarray
    episodes: int
    batches: Batches

    def sign_folds(self, seed):
        return np.random.default_rng(seed + 1).permutation(self.episodes)[self.frames["episode"]] % FOLDS


def load_split(series, data_dir, held_out_share, batch, sign_share, rng, log):
    start = time.time()
    frames = load_frames(series, data_dir)
    n = len(frames["images"])
    episodes = int(frames["episode"].max()) + 1
    test_episodes = rng.choice(episodes, max(1, int(episodes * held_out_share)), replace=False)
    held_out = np.isin(frames["episode"], test_episodes)
    log(f"Data: {n} frames ({n * PIXELS / 1e9:.1f} GB) from {episodes} episodes, {len(test_episodes)} held out, loaded in {time.time() - start:.0f} s")
    visible = visible_signs(frames)
    batches = Batches(np.flatnonzero(~held_out), np.flatnonzero(visible & ~held_out), np.flatnonzero(~visible & ~held_out), sign_share, batch)
    share = visible.mean() if sign_share is None else sign_share
    log(f"Frames with a sign {SIGN_VISIBLE[0]}-{SIGN_VISIBLE[1]} m ahead: {100 * visible.mean():.1f} % of the data, {100 * share:.1f} % of each batch")
    return Split(frames, held_out, episodes, batches)


def to_device(images, indices):
    x = torch.from_numpy(images[np.sort(indices)]).to(DEVICE, non_blocking=True)
    return x.permute(0, 3, 1, 2).float().div_(255)


def to_uint8(x):
    return (x.clamp(0, 1).permute(0, 2, 3, 1).float().cpu().numpy() * 255).round().astype(np.uint8)


def pixel_error(error):
    return (error / PIXELS) ** 0.5 * 255


def facing_road(frames, max_heading_error):
    state = frames["state"]
    return (state["on_road"] > 0.5) & (np.abs(state["heading_error"]) < max_heading_error)


def probe_signs(frames):
    return facing_road(frames, 0.3) & (frames["sign_ahead_direction"] != 0) & (frames["sign_spacing"] >= frames["fog_far"])


def visible_signs(frames):
    distance = frames["sign_ahead_distance"]
    return (frames["sign_ahead_direction"] != 0) & (distance >= SIGN_VISIBLE[0]) & (distance < SIGN_VISIBLE[1])


def linear_probe_accuracy(x_train, y_train, x_test, y_test, l2=1e-3, iterations=400):
    center, scale = x_train.mean(0), x_train.std(0).clamp_min(0.05)
    x_train, x_test = (x_train - center) / scale, (x_test - center) / scale
    w = torch.zeros(x_train.shape[1], device=DEVICE, requires_grad=True)
    b = torch.zeros(1, device=DEVICE, requires_grad=True)
    optimizer = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(iterations):
        loss = F.binary_cross_entropy_with_logits(x_train @ w + b, y_train) + l2 * (w**2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return (((x_test @ w + b) > 0).float() == y_test).float().mean().item()


def mlp_probe_r2(x_train, y_train, x_test, y_test, rng, iterations=3000, batch=1024):
    x_train, y_train, x_test, y_test = (torch.from_numpy(np.ascontiguousarray(a)).to(DEVICE) for a in (x_train, y_train, x_test, y_test))
    center, scale = y_train.mean(), y_train.std()
    x_center, x_scale = x_train.mean(0), x_train.std(0).clamp_min(1e-3)
    x_train, x_test = (x_train - x_center) / x_scale, (x_test - x_center) / x_scale
    probe = nn.Sequential(nn.Linear(x_train.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1)).to(DEVICE)
    optimizer = torch.optim.Adam(probe.parameters(), lr=1e-3)
    for _ in range(iterations):
        i = torch.from_numpy(rng.integers(0, len(x_train), batch)).to(DEVICE)
        loss = ((probe(x_train[i])[:, 0] - (y_train[i] - center) / scale) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        prediction = probe(x_test)[:, 0] * scale + center
        return (1 - ((prediction - y_test) ** 2).mean() / y_test.var()).item()


def sign_probe(frames, codes, fold, log):
    """codes: one array of codes, or a dict of named features that can be indexed by frame."""
    if not isinstance(codes, dict):
        codes = {"code": codes}
    distance = frames["sign_ahead_distance"]
    eligible = probe_signs(frames)
    if not eligible.any():
        log("  no series with signs farther apart than the fog")
        return
    target = torch.from_numpy((frames["sign_ahead_direction"] == 1).astype(np.float32)).to(DEVICE)
    sign = np.zeros(len(distance), np.int64)
    sign[eligible] = frames["episode"][eligible].astype(np.int64) * 100_000 + np.round(frames["state"]["s"][eligible] + distance[eligible]).astype(np.int64)
    sources = [("pixels", lambda i: to_device(frames["images"], i).flatten(1), 1e-2)]
    sources += [(name, lambda i, f=features: torch.from_numpy(np.asarray(f[i], np.float32)).to(DEVICE), 1e-3) for name, features in codes.items()]
    log("  sign ahead    frames   signs " + "".join(f"{name:>10s}" for name, _, _ in sources))
    for low, high in SIGN_BINS:
        selected = np.flatnonzero(eligible & (distance >= low) & (distance < high))
        correct = np.zeros(len(sources))
        for k in range(FOLDS):
            train_idx, test_idx = selected[fold[selected] != k], selected[fold[selected] == k]
            for j, (_, features, l2) in enumerate(sources):
                correct[j] += len(test_idx) * linear_probe_accuracy(features(train_idx), target[train_idx], features(test_idx), target[test_idx], l2=l2)
        accuracy = 100 * correct / len(selected)
        label = f"{low}-{high} m"
        log(f"  {label:10s} {len(selected):8d} {len(np.unique(sign[selected])):7d} " + "".join(f"{a:8.1f} %" for a in accuracy))


def state_probe(frames, codes, held_out, rng, log):
    on_road = frames["state"]["on_road"] > 0.5
    train_idx, test_idx = np.flatnonzero(on_road & ~held_out), np.flatnonzero(on_road & held_out)
    for field, label in STATE_TARGETS:
        y = frames["state"][field]
        log(f"  {label:38s} R² = {mlp_probe_r2(codes[train_idx], y[train_idx], codes[test_idx], y[test_idx], rng):.2f}")


def code_shape(frames, codes, log):
    spread = codes.std(0)
    active = spread > 0.1
    log(f"  active numbers (spread > 0.1): {active.sum()} of {codes.shape[1]}")
    if active.any():
        centered = codes[:, active] - codes[:, active].mean(0)
        kurtosis = (centered**4).mean(0) / (centered**2).mean(0) ** 2
        log(f"  kurtosis of the active numbers (3 = gaussian, higher = mostly near 0 with rare large values): median {np.median(kurtosis):.1f}, max {kurtosis.max():.1f}")
    distance = frames["sign_ahead_distance"]
    eligible = probe_signs(frames) & (distance >= 10) & (distance < 15)
    if eligible.any():
        direction = frames["sign_ahead_direction"][eligible].astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.nan_to_num([np.corrcoef(codes[eligible, i], direction)[0, 1] for i in range(codes.shape[1])])
        best = int(np.argmax(np.abs(r)))
        log(f"  single number that best follows the sign 10-15 m ahead: n°{best + 1}, r = {r[best]:+.2f}")


@torch.no_grad()
def save_samples(frames, held_out, path, seed, reconstruct, sample):
    """reconstruct(x) redraws a batch of frames, sample(n) draws n frames from random codes."""
    rng = np.random.default_rng(seed)
    state = frames["state"]
    facing = facing_road(frames, 0.2)
    columns = []
    signs = facing & held_out & (frames["sign_spacing"] >= frames["fog_far"])
    for distance in (30, 20, 10):
        for direction, name in ((-1, "left"), (1, "right")):
            pick = signs & (frames["sign_ahead_direction"] == direction) & (np.abs(frames["sign_ahead_distance"] - distance) < 0.7)
            if pick.any():
                columns.append((rng.choice(np.flatnonzero(pick)), f"{name} sign\n{distance} m ahead"))
    turn = facing & held_out & (np.abs(state["track_curvature"]) > 0.03)
    grass = held_out & (state["on_road"] < 0.5)
    for pick, title in ((turn, "in a\nturn"), (grass, "on the\ngrass")):
        if pick.any():
            columns.append((rng.choice(np.flatnonzero(pick)), title))

    indices = np.array([i for i, _ in columns])
    x = torch.from_numpy(frames["images"][indices]).to(DEVICE).permute(0, 3, 1, 2).float() / 255
    rows = [
        ("camera", frames["images"][indices]),
        ("reconstruction", to_uint8(reconstruct(x))),
        ("sample\n(random code)", to_uint8(sample(len(indices)))),
    ]
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(2 * len(columns), 2.15 * len(rows)), squeeze=False)
    for r, (title, images) in enumerate(rows):
        for c in range(len(columns)):
            ax = axes[r, c]
            ax.imshow(images[c], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(columns[c][1], fontsize=10)
            if c == 0:
                ax.set_ylabel(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def add_common_arguments(parser, default_out):
    parser.add_argument("series", nargs="+", help="series to train on")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=default_out)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--held-out", type=float, default=0.1, help="share of episodes kept for testing")
    parser.add_argument("--seed", type=int, default=0)
