"""Load CarWorld episodes into flat per-frame arrays."""

import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_frames(series, data_dir=DATA_DIR):
    files = [(k, path) for k, name in enumerate(series) for path in sorted((Path(data_dir) / name).glob("ep_*.npz"))]
    if not files:
        raise FileNotFoundError(f"no episodes for {series} in {data_dir}")

    lengths = []
    for _, path in files:
        with np.load(path) as f:
            lengths.append(len(f["actions"]))
    with np.load(files[0][1]) as f:
        fields = [str(name) for name in f["state_fields"]]
        size = int(json.loads(str(f["meta"]))["image_size"])
    n = sum(lengths)

    frames = {
        "images": np.empty((n, size, size, 3), np.uint8),
        "actions": np.empty((n, 3), np.float32),
        "states": np.empty((n, len(fields)), np.float32),
        "episode": np.empty(n, np.int32),
        "series": np.empty(n, np.int8),
        "step": np.empty(n, np.int32),
        "sign_ahead_distance": np.full(n, np.inf, np.float32),
        "sign_ahead_direction": np.zeros(n, np.int8),
        "sign_spacing": np.zeros(n, np.float32),
        "fog_far": np.zeros(n, np.float32),
        "state_fields": fields,
        "series_names": list(series),
    }

    s_column = fields.index("s")
    start = 0
    for episode, ((k, path), length) in enumerate(zip(files, lengths)):
        end = start + length
        with np.load(path) as f:
            frames["images"][start:end] = f["images"]
            frames["actions"][start:end] = f["actions"]
            frames["states"][start:end] = f["states"]
            meta = json.loads(str(f["meta"]))

        signs = sorted(meta["signs"]["list"], key=lambda sign: sign["s"])
        if signs:
            position = np.array([sign["s"] for sign in signs], np.float32)
            direction = np.array([sign["direction"] for sign in signs], np.int8)
            s = frames["states"][start:end, s_column]
            following = np.searchsorted(position, s, side="right")
            ahead = following < len(position)
            frames["sign_ahead_distance"][start:end][ahead] = position[following[ahead]] - s[ahead]
            frames["sign_ahead_direction"][start:end][ahead] = direction[following[ahead]]

        frames["sign_spacing"][start:end] = meta["signs"]["distance"] if meta["signs"]["enabled"] else 0
        frames["fog_far"][start:end] = meta["fog"]["far"]
        frames["episode"][start:end] = episode
        frames["series"][start:end] = k
        frames["step"][start:end] = np.arange(length)
        start = end

    frames["state"] = {name: frames["states"][:, i] for i, name in enumerate(fields)}
    return frames
