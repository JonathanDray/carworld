# CarWorld: the game

A web app simulates the cars and draws the 3D view. A small Python server serves it and stores the recorded episodes.

![CarWorld](../docs/screenshot.png)

## Run

Requirements: Python 3.10+ with NumPy, and Chrome.

```bash
game/run.sh                    # drive with the keyboard (C switches camera)
game/run.sh "mode=collect"     # 16 autopilot cars record episodes
game/run.sh --stop
```

Each car sees the road through a 64 × 64 camera on its hood. Episodes are saved to `data/<series>/`, at the root of the repository, as `.npz` files with the camera images, the actions and the true state of the car.

To collect without a window (Linux or WSL), `collect/collect.sh` runs headless Chrome until a series has enough frames:

```bash
game/collect/collect.sh signs_160 200000 "signs=1&distance=160"
```

![Model input](../docs/model-input.png)

## Files

| folder | role |
|---|---|
| `web/` | the simulation and the 3D view, with Three.js in `web/vendor/` |
| `server/` | serves the app, stores the episodes and can run a trained VAE on the camera image |
| `collect/` | collection with headless Chrome |
| `tests/` | `node tests/smoke.mjs` checks the simulation |
