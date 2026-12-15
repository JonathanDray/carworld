#!/usr/bin/env python3
"""Serve the CarWorld web app, store the episodes it records as .npz files and optionally run a trained VAE on the camera image."""

import argparse
import json
import re
import struct
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

GAME_DIR = Path(__file__).resolve().parent.parent
ROOT = GAME_DIR.parent
WEB_DIR = GAME_DIR / "web"
DEFAULT_DATA_DIR = ROOT / "data"
TRACK_KEYS = ("track_x", "track_z", "track_heading", "track_curvature")
IMAGE_BYTES = 64 * 64 * 3


def series_name(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "", str(raw))[:40] or "default"


class EpisodeStore:
    def __init__(self, directory: Path):
        self.directory = directory
        self.lock = threading.Lock()
        self.next_index: dict[str, int] = {}

    def counts(self) -> dict[str, int]:
        if not self.directory.exists():
            return {}
        return {d.name: len(list(d.glob("ep_*.npz"))) for d in sorted(self.directory.iterdir()) if d.is_dir()}

    def reserve(self, series: str) -> Path:
        folder = self.directory / series
        with self.lock:
            if series not in self.next_index:
                folder.mkdir(parents=True, exist_ok=True)
                existing = [int(p.stem[3:]) for p in folder.glob("ep_*.npz") if p.stem[3:].isdigit()]
                self.next_index[series] = max(existing, default=0) + 1
            index = self.next_index[series]
            self.next_index[series] += 1
        return folder / f"ep_{index:06d}.npz"

    def save(self, payload: bytes) -> tuple[Path, dict]:
        header, arrays = decode_episode(payload)
        path = self.reserve(series_name(header.get("series", "default")))
        np.savez_compressed(
            path,
            meta=np.array(json.dumps(header)),
            state_fields=np.array(header["state_fields"]),
            **arrays,
        )
        return path, header


def decode_episode(payload: bytes) -> tuple[dict, dict]:
    (header_size,) = struct.unpack_from("<I", payload, 0)
    header = json.loads(payload[4 : 4 + header_size].decode("utf-8"))
    length = int(header["length"])
    size = int(header["image_size"])
    fields = len(header["state_fields"])
    sizes = {"images": length * size * size * 3, "actions": length * 3 * 4, "states": length * fields * 4}
    offset = 4 + header_size
    expected = offset + sum(sizes.values())
    if len(payload) != expected:
        raise ValueError(f"payload has {len(payload)} bytes, expected {expected}")
    images = np.frombuffer(payload, np.uint8, sizes["images"], offset).reshape(length, size, size, 3)
    offset += sizes["images"]
    actions = np.frombuffer(payload, "<f4", length * 3, offset).reshape(length, 3)
    offset += sizes["actions"]
    states = np.frombuffer(payload, "<f4", length * fields, offset).reshape(length, fields)
    track = {key: np.asarray(header.pop(key), np.float32) for key in TRACK_KEYS}
    return header, {"images": images, "actions": actions, "states": states, **track}


class VaeService:
    def __init__(self, checkpoint: Path):
        import torch

        sys.path.insert(0, str(ROOT / "algorithms"))
        from vae import VAE

        torch.set_num_threads(2)
        self.torch = torch
        self.model = VAE()
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.model.eval()
        self.lock = threading.Lock()

    def run(self, payload: bytes) -> bytes:
        if len(payload) != IMAGE_BYTES:
            raise ValueError(f"expected a 64 x 64 RGB image ({IMAGE_BYTES} bytes), got {len(payload)} bytes")
        torch = self.torch
        image = np.frombuffer(payload, np.uint8).reshape(1, 64, 64, 3)
        x = torch.from_numpy(image.copy()).permute(0, 3, 1, 2).float().div(255)
        with self.lock, torch.no_grad():
            code, _ = self.model.encode(x)
            reconstruction = self.model.decode(code)
        pixels = (reconstruction.clamp(0, 1).permute(0, 2, 3, 1) * 255).round().to(torch.uint8).numpy()
        return pixels.tobytes() + code.numpy().astype("<f4").tobytes()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, store: EpisodeStore, vae: VaeService | None, **kwargs):
        self.store = store
        self.vae = vae
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, code: int, body: dict):
        data = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_bytes(self, body: bytes):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0] == "/status":
            return self.send_json(200, {"series": self.store.counts(), "data_dir": str(self.store.directory), "vae": self.vae is not None})
        return super().do_GET()

    def do_POST(self):
        if self.path == "/vae":
            return self.run_vae()
        if self.path != "/episode":
            return self.send_json(404, {"error": "not found"})
        try:
            payload = self.rfile.read(int(self.headers["Content-Length"]))
            path, header = self.store.save(payload)
        except Exception as error:
            return self.send_json(400, {"error": f"{type(error).__name__}: {error}"})
        relative = path.relative_to(self.store.directory)
        print(f"{relative}  {header['length']:4d} steps  driver={header.get('driver')}  end={header.get('end_reason')}", flush=True)
        return self.send_json(200, {"ok": True, "file": str(relative)})

    def run_vae(self):
        if self.vae is None:
            return self.send_json(404, {"error": "no VAE loaded (start the server with --vae)"})
        try:
            body = self.vae.run(self.rfile.read(int(self.headers["Content-Length"])))
        except Exception as error:
            return self.send_json(400, {"error": f"{type(error).__name__}: {error}"})
        return self.send_bytes(body)

    def log_message(self, format, *args):
        pass


class EpisodeServer(ThreadingHTTPServer):
    request_queue_size = 128


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR, help="where episodes are stored")
    parser.add_argument("--vae", type=Path, help="vae.pt checkpoint to run on the camera image (needs PyTorch)")
    args = parser.parse_args()
    store = EpisodeStore(args.data.resolve())
    vae = VaeService(args.vae) if args.vae else None
    server = EpisodeServer((args.host, args.port), partial(Handler, store=store, vae=vae))
    print(f"CarWorld on http://localhost:{args.port}/  (episodes -> {store.directory})", flush=True)
    if vae:
        print(f"VAE loaded from {args.vae}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
