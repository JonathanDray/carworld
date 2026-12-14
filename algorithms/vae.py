"""Train a VAE that compresses each 64 x 64 camera image into 32 numbers, then measure what the code keeps."""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import DATA_DIR, load_frames

RUNS_DIR = Path(__file__).resolve().parent / "runs"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LATENT = 32
KL_TOLERANCE = 0.5 * LATENT
PIXELS = 64 * 64 * 3
FOLDS = 5
SIGN_BINS = [(5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 35), (40, 60)]
STATE_TARGETS = [
    ("offset", "lateral offset"),
    ("heading_error", "heading error"),
    ("track_curvature", "track curvature under the car"),
    ("speed", "speed (not visible in a single frame)"),
]


class VAE(nn.Module):
    def __init__(self, latent=LATENT):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2), nn.ReLU(),
            nn.Flatten(),
        )
        self.mean = nn.Linear(1024, latent)
        self.log_var = nn.Linear(1024, latent)
        self.expand = nn.Linear(latent, 1024)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(1024, 128, 5, 2), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 5, 2), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 6, 2), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 6, 2), nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.mean(h), self.log_var(h)

    def decode(self, z):
        return self.decoder(self.expand(z).view(-1, 1024, 1, 1))

    def forward(self, x):
        mean, log_var = self.encode(x)
        z = mean + torch.randn_like(mean) * (0.5 * log_var).exp()
        return self.decode(z), mean, log_var


def vae_loss(x, reconstruction, mean, log_var):
    error = ((reconstruction - x) ** 2).sum(dim=(1, 2, 3)).mean()
    kl = (-0.5 * (1 + log_var - mean**2 - log_var.exp()).sum(dim=1)).mean()
    return error + torch.clamp(kl, min=KL_TOLERANCE), error, kl


def to_device(images, indices):
    x = torch.from_numpy(images[np.sort(indices)]).to(DEVICE, non_blocking=True)
    return x.permute(0, 3, 1, 2).float().div_(255)


def to_uint8(x):
    return (x.clamp(0, 1).permute(0, 2, 3, 1).float().cpu().numpy() * 255).round().astype(np.uint8)


def pixel_error(error):
    return (error / PIXELS) ** 0.5 * 255


def train(model, images, train_idx, test_idx, steps, batch, rng, log):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-4)
    start = time.time()
    for step in range(1, steps + 1):
        x = to_device(images, rng.choice(train_idx, batch))
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            reconstruction, mean, log_var = model(x)
        loss, error, kl = vae_loss(x, reconstruction.float(), mean.float(), log_var.float())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step == 1 or step % 500 == 0:
            log(f"  step {step:5d}  error {error.item():7.1f} ({pixel_error(error.item()):4.1f}/255 per channel)  KL {kl.item():5.1f}  {time.time() - start:4.0f} s")

    model.eval()
    errors = []
    with torch.no_grad():
        for _ in range(40):
            x = to_device(images, rng.choice(test_idx, batch))
            mean, _ = model.encode(x)
            errors.append(((model.decode(mean) - x) ** 2).sum(dim=(1, 2, 3)).mean().item())
    error = float(np.mean(errors))
    log(f"  held-out episodes: error {error:.1f} ({pixel_error(error):.1f}/255 per channel)")
    return time.time() - start


@torch.no_grad()
def encode_all(model, images, chunk=4096):
    codes = np.empty((len(images), LATENT), np.float32)
    for start in range(0, len(images), chunk):
        x = to_device(images, np.arange(start, min(start + chunk, len(images))))
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            mean, _ = model.encode(x)
        codes[start : start + len(x)] = mean.float().cpu().numpy()
    return codes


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
    probe = nn.Sequential(nn.Linear(LATENT, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1)).to(DEVICE)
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


def facing_road(frames, max_heading_error):
    state = frames["state"]
    return (state["on_road"] > 0.5) & (np.abs(state["heading_error"]) < max_heading_error)


def sign_probe(frames, codes, fold, log):
    distance = frames["sign_ahead_distance"]
    eligible = facing_road(frames, 0.3) & (frames["sign_ahead_direction"] != 0) & (frames["sign_spacing"] >= frames["fog_far"])
    if not eligible.any():
        log("  no series with signs farther apart than the fog")
        return
    target = torch.from_numpy((frames["sign_ahead_direction"] == 1).astype(np.float32)).to(DEVICE)
    sign = np.zeros(len(distance), np.int64)
    sign[eligible] = frames["episode"][eligible].astype(np.int64) * 100_000 + np.round(frames["state"]["s"][eligible] + distance[eligible]).astype(np.int64)
    pixels = lambda i: to_device(frames["images"], i).flatten(1)
    code = lambda i: torch.from_numpy(codes[i]).to(DEVICE)
    log("  sign ahead    frames   signs    pixels    code")
    for low, high in SIGN_BINS:
        selected = np.flatnonzero(eligible & (distance >= low) & (distance < high))
        correct = np.zeros(2)
        for k in range(FOLDS):
            train_idx, test_idx = selected[fold[selected] != k], selected[fold[selected] == k]
            correct[0] += len(test_idx) * linear_probe_accuracy(pixels(train_idx), target[train_idx], pixels(test_idx), target[test_idx], l2=1e-2)
            correct[1] += len(test_idx) * linear_probe_accuracy(code(train_idx), target[train_idx], code(test_idx), target[test_idx])
        accuracy = 100 * correct / len(selected)
        label = f"{low}-{high} m"
        log(f"  {label:10s} {len(selected):8d} {len(np.unique(sign[selected])):7d}   {accuracy[0]:5.1f} %   {accuracy[1]:5.1f} %")


def state_probe(frames, codes, held_out, rng, log):
    on_road = frames["state"]["on_road"] > 0.5
    train_idx, test_idx = np.flatnonzero(on_road & ~held_out), np.flatnonzero(on_road & held_out)
    for field, label in STATE_TARGETS:
        y = frames["state"][field]
        log(f"  {label:38s} R² = {mlp_probe_r2(codes[train_idx], y[train_idx], codes[test_idx], y[test_idx], rng):.2f}")


@torch.no_grad()
def save_samples(model, frames, held_out, path, seed):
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
    mean, _ = model.encode(x)
    rows = [
        ("camera", frames["images"][indices]),
        ("VAE\nreconstruction", to_uint8(model.decode(mean))),
        ("VAE sample\n(random code)", to_uint8(model.decode(torch.randn(len(indices), LATENT, device=DEVICE)))),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", nargs="+", help="series to train on")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "vae")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--held-out", type=float, default=0.1, help="share of episodes kept for testing")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    report = []

    def log(line):
        print(line, flush=True)
        report.append(line)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    start = time.time()
    frames = load_frames(args.series, args.data)
    n = len(frames["images"])
    episodes = int(frames["episode"].max()) + 1
    test_episodes = rng.choice(episodes, max(1, int(episodes * args.held_out)), replace=False)
    held_out = np.isin(frames["episode"], test_episodes)
    log(f"Data: {n} frames ({n * PIXELS / 1e9:.1f} GB) from {episodes} episodes, {len(test_episodes)} held out, loaded in {time.time() - start:.0f} s")

    model = VAE().to(DEVICE)
    log(f"VAE: {sum(p.numel() for p in model.parameters()):,} parameters, {args.steps} steps of {args.batch} frames")
    seconds = train(model, frames["images"], np.flatnonzero(~held_out), np.flatnonzero(held_out), args.steps, args.batch, rng, log)
    log(f"Training: {seconds:.0f} s")
    torch.save(model.state_dict(), args.out / "vae.pt")

    start = time.time()
    codes = encode_all(model, frames["images"])
    np.savez(args.out / "codes.npz", codes=codes, episode=frames["episode"], series=frames["series"], step=frames["step"], series_names=np.array(args.series))
    log(f"Encoded {n} frames in {time.time() - start:.0f} s")

    log(f"\nSign direction from a single frame (linear probe, {FOLDS}-fold cross-validation over episodes, chance = 50 %)")
    sign_probe(frames, codes, rng.permutation(episodes)[frames["episode"]] % FOLDS, log)

    log("\nCar state from the code (small MLP probe, on-road frames, held-out episodes)")
    state_probe(frames, codes, held_out, rng, log)

    save_samples(model, frames, held_out, args.out / "samples.png", args.seed + 1)
    log(f"\nSamples: {args.out / 'samples.png'}")
    (args.out / "report.txt").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
