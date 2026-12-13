# CarWorld

A small 3D driving environment for testing reinforcement learning and world-model algorithms.

![CarWorld](docs/screenshot.png)

Each car sees the road through a 64 × 64 camera on its hood. Episodes (images, actions, true physical state) are recorded to `.npz` files and loaded in Python. The good-looking view is for humans only. It never enters the data.

![Model input](docs/model-input.png)

## Quick start

Requirements: Python 3.10+ with NumPy, and a WebGL 2 browser (tested in Chrome).

```bash
./run.sh                    # drive with the keyboard
./run.sh "mode=collect"     # 16 autopilot cars record episodes in parallel
./run.sh --stop
```

Controls: `W`/`Z` or `↑` throttle, `S` or `↓` brake, `A`/`Q`/`D` or `←`/`→` steer, `C` camera, `R` record, `Enter` new track, `Space` pause collection.

URL options: `mode=drive|collect`, `series=NAME`, `cars=1..16`, `fog=METERS`, `signs=1`, `distance=METERS`, `seed=N`, `camera=model`.

## Load episodes

```python
import sys; sys.path.append("python")
from episodes import load_series

data = load_series("default")
data["images"]          # (N, 64, 64, 3) uint8
data["actions"]         # (N, 3) steer in [-1, 1], throttle and brake in [0, 1]
data["state"]["speed"]  # (N,) m/s
data["episode"]         # (N,) episode index of each step
```

```bash
python python/episodes.py default --sheet sheet.png
```

## Episode format

One file per episode: `data/<series>/ep_000001.npz`.

| key | shape | content |
| --- | --- | --- |
| `images` | (T, 64, 64, 3) uint8 | camera image before the action |
| `actions` | (T, 3) float32 | steer, throttle, brake |
| `states` | (T, 14) float32 | true state, columns named in `state_fields` |
| `track_x`, `track_z`, `track_heading`, `track_curvature` | (L,) float32 | track centerline, one point per meter |
| `meta` | JSON string | seed, driver, end reason, fog, signs, turns |

State fields: `x`, `z`, `heading`, `speed`, `s`, `offset`, `heading_error`, `on_road`, `slipping`, `track_curvature`, `next_turn_direction`, `next_turn_distance`, `sign_direction`, `sign_distance`.

Step `t` holds the image and state seen before `actions[t]`. Physics runs at 20 steps per second (`dt = 0.05`). Direction `-1` is left, `+1` is right. A positive `offset` is right of the centerline.

## Memory test

With `signs=1`, a sign placed `distance` meters before each turn shows its direction (orange left, blue right). Turns are left or right with equal probability. With `fog=35`, the turn itself only becomes visible 35 m ahead. When `distance` is larger than the fog, a model can only predict the turn by remembering the sign. The autopilots never look past the fog, so their actions do not leak the direction (checked by `npm test`).

## Layout

```
web/src/sim/        track, car physics, drivers (no rendering, runs in Node)
web/src/model/      64 × 64 model camera and batched capture
web/src/showcase/   human view: car model, landscape, sky
server/server.py    static server and episode recorder
python/episodes.py  episode loader
tests/smoke.mjs     physics and driver checks
```
