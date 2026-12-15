"""Redraw camera frames with a sign about 10 m ahead through several models (VAEs or tokens).

Two measures: sign-colored pixels in the redrawn image (strict colors, blurred signs count as 0), and whether the
redrawn sign has the right color, blue for right and orange for left: the chance that a right sign comes out bluer
than a left sign where the camera shows the sign (100 % = always right). A model that draws no sign still gets about
60 to 73 %, because left and right signs do not sit at exactly the same place in the image.
"""

import argparse
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from measures import DATA_DIR, RUNS_DIR, load_frames


def sign_mask(images):
    r, g, b = (images[..., c].astype(np.int32) for c in range(3))
    orange = (r > g + 40) & (r > b + 80)
    blue = (b > r + 60) & (b > g + 30)
    return orange | blue


def sign_pixels(images):
    return sign_mask(images).sum(axis=(1, 2))


def right_color_chance(images, mask, direction):
    blue_minus_red = images[..., 2].astype(np.float64) - images[..., 0]
    score = np.array([blue_minus_red[i][mask[i]].mean() for i in range(len(images))])
    right, left = score[direction == 1], score[direction == -1]
    return 100 * ((right[:, None] > left[None, :]).mean() + 0.5 * (right[:, None] == left[None, :]).mean())


def load_reconstruct(checkpoint):
    """A function that redraws a batch of frames, for a VAE checkpoint (vae.pt) or a local code (model.pt)."""
    saved = torch.load(checkpoint, map_location="cpu")
    if "kind" in saved:
        from tokens import load_checkpoint

        return load_checkpoint(checkpoint).reconstruct
    from vae_variants import VAE

    model = VAE(decoder_width=saved["decoder.0.weight"].shape[1] // 128)
    model.load_state_dict(saved)
    model.eval()
    return lambda x: model.decode(model.encode(x)[0])


@torch.no_grad()
def redraw(reconstruct, images):
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
    return (reconstruct(x).float().clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


def load_first_episodes(series, data_dir, count):
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / series
        target.mkdir()
        for path in sorted((data_dir / series).glob("ep_*.npz"))[:count]:
            (target / path.name).symlink_to(path.resolve())
        return load_frames([series], Path(folder))


def pick_frames(frames, count, seed):
    state = frames["state"]
    distance = frames["sign_ahead_distance"]
    pick = (state["on_road"] > 0.5) & (np.abs(state["heading_error"]) < 0.15) & (frames["sign_ahead_direction"] != 0) & (distance > 8.5) & (distance < 11.5)
    candidates = np.flatnonzero(pick)
    return np.sort(np.random.default_rng(seed).choice(candidates, min(count, len(candidates)), replace=False))


class SignTest:
    """Frames to show in the figure, and frames to score the color of the redrawn sign."""

    def __init__(self, data_dir=DATA_DIR, series="scenic_160", episodes=80, count=12, scored=300, seed=0):
        frames = load_first_episodes(series, data_dir, episodes)
        self.shown = frames["images"][pick_frames(frames, count, seed)]
        picked = pick_frames(frames, scored, seed + 1)
        images, direction = frames["images"][picked], frames["sign_ahead_direction"][picked]
        mask = sign_mask(images)
        keep = mask.sum(axis=(1, 2)) >= 10
        self.scored, self.direction, self.mask = images[keep], direction[keep], mask[keep]

    def measure(self, reconstruct):
        """Returns the redrawn shown frames, their mean sign-colored pixels and the right-color chance in %."""
        shown = redraw(reconstruct, self.shown)
        return shown, sign_pixels(shown).mean(), right_color_chance(redraw(reconstruct, self.scored), self.mask, self.direction)


def save_zoom(rows, mask, path, columns=6, size=20):
    """Crops of size x size pixels around the sign, enlarged, for the frames where the camera shows the sign best."""
    shown = sorted(np.argsort(-mask.sum(axis=(1, 2)), kind="stable")[:columns])
    fig, axes = plt.subplots(len(rows), len(shown), figsize=(2.2 * len(shown), 2.3 * len(rows)), squeeze=False)
    for c, i in enumerate(shown):
        ys, xs = np.nonzero(mask[i])
        y0 = int(np.clip(ys.mean() - size // 2, 0, 64 - size))
        x0 = int(np.clip(xs.mean() - size // 2, 0, 64 - size))
        for r, (label, images) in enumerate(rows):
            ax = axes[r, c]
            ax.imshow(images[i][y0 : y0 + size, x0 : x0 + size], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_figure(rows, path):
    columns = len(rows[0][1])
    fig, axes = plt.subplots(len(rows), columns, figsize=(1.5 * columns, 1.6 * len(rows)), squeeze=False)
    for r, (label, images) in enumerate(rows):
        for c in range(columns):
            ax = axes[r, c]
            ax.imshow(images[c], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", nargs=2, metavar=("LABEL", "CHECKPOINT"), required=True)
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--series", default="scenic_160")
    parser.add_argument("--episodes", type=int, default=80, help="episodes to load from the start of the series")
    parser.add_argument("--count", type=int, default=12, help="frames to show")
    parser.add_argument("--scored", type=int, default=300, help="frames for the color measure")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "signs_10m.png", help="figure; the table goes next to it as .txt")
    parser.add_argument("--zoom", type=Path, default=None, help="also save enlarged crops around the sign")
    args = parser.parse_args()

    test = SignTest(args.data, args.series, args.episodes, args.count, args.scored, args.seed)
    lines = [
        f"Sign 8.5-11.5 m ahead. Pixels: mean over {len(test.shown)} frames. Right color: {len(test.scored)} frames with at least 10 sign pixels in the camera.",
        f"  {'':32s} {'pixels':>7s}  {'right color':>11s}",
    ]
    rows = []
    for label, checkpoint in [("camera", None)] + args.model:
        shown, pixels, color = test.measure((lambda x: x) if checkpoint is None else load_reconstruct(checkpoint))
        rows.append((label, shown))
        lines.append(f"  {label:32s} {pixels:7.1f}  {color:9.1f} %")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_figure(rows, args.out)
    if args.zoom:
        save_zoom(rows, sign_mask(test.shown), args.zoom)
    args.out.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Figure: {args.out}")


if __name__ == "__main__":
    main()
