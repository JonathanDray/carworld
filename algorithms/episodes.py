"""Load CarWorld episodes recorded by game/server/server.py."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def list_series(data_dir: Path = DATA_DIR) -> dict[str, int]:
    if not data_dir.exists():
        return {}
    return {d.name: len(list(d.glob("ep_*.npz"))) for d in sorted(data_dir.iterdir()) if d.is_dir()}


def episode_files(series: str, data_dir: Path = DATA_DIR) -> list[Path]:
    return sorted((data_dir / series).glob("ep_*.npz"))


def load_episode(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        fields = [str(name) for name in f["state_fields"]]
        states = f["states"]
        return {
            "images": f["images"],
            "actions": f["actions"],
            "states": states,
            "state": {name: states[:, k] for k, name in enumerate(fields)},
            "state_fields": fields,
            "track": {key: f[f"track_{key}"] for key in ("x", "z", "heading", "curvature")},
            "meta": json.loads(str(f["meta"])),
        }


def load_series(series: str, max_episodes: int | None = None, data_dir: Path = DATA_DIR) -> dict:
    files = episode_files(series, data_dir)[:max_episodes]
    if not files:
        raise FileNotFoundError(f"no episodes in {data_dir / series}")
    episodes = [load_episode(path) for path in files]
    fields = episodes[0]["state_fields"]
    states = np.concatenate([e["states"] for e in episodes])
    return {
        "images": np.concatenate([e["images"] for e in episodes]),
        "actions": np.concatenate([e["actions"] for e in episodes]),
        "states": states,
        "state": {name: states[:, k] for k, name in enumerate(fields)},
        "state_fields": fields,
        "episode": np.concatenate([np.full(len(e["actions"]), i) for i, e in enumerate(episodes)]),
        "metas": [e["meta"] for e in episodes],
        "files": files,
    }


def contact_sheet(series: str, output: Path, episodes: int = 6, frames: int = 8, zoom: int = 2, data_dir: Path = DATA_DIR):
    try:
        from PIL import Image
    except ImportError as error:
        raise SystemExit("--sheet needs Pillow: pip install pillow") from error

    rows = []
    for path in episode_files(series, data_dir)[:episodes]:
        images = load_episode(path)["images"]
        picks = np.linspace(0, len(images) - 1, frames).astype(int)
        rows.append(np.concatenate([np.pad(images[i], ((1, 1), (1, 1), (0, 0))) for i in picks], axis=1))
    width = max(row.shape[1] for row in rows)
    sheet = np.concatenate([np.pad(row, ((0, 0), (0, width - row.shape[1]), (0, 0))) for row in rows])
    Image.fromarray(sheet).resize((sheet.shape[1] * zoom, sheet.shape[0] * zoom), Image.NEAREST).save(output)


def summarize(series: str, data_dir: Path = DATA_DIR):
    data = load_series(series, data_dir=data_dir)
    state = data["state"]
    drivers = Counter(meta["driver"] for meta in data["metas"])
    endings = Counter(meta["end_reason"] for meta in data["metas"])
    print(f"{series}: {len(data['metas'])} episodes, {len(data['actions'])} steps")
    print(f"  images {data['images'].shape} {data['images'].dtype}, actions {data['actions'].shape}, states {data['states'].shape}")
    print(f"  drivers {dict(drivers)}, endings {dict(endings)}")
    print(f"  mean speed {state['speed'].mean():.1f} m/s, on road {100 * state['on_road'].mean():.1f} %, slipping {100 * state['slipping'].mean():.1f} %")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", nargs="?")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--sheet", type=Path, help="write a PNG contact sheet of the series")
    args = parser.parse_args()
    if not args.series:
        for name, count in list_series(args.data).items():
            print(f"{name:30s} {count:6d} episodes")
        return
    summarize(args.series, args.data)
    if args.sheet:
        contact_sheet(args.series, args.sheet, data_dir=args.data)
        print(f"  contact sheet: {args.sheet}")


if __name__ == "__main__":
    main()
