# CarWorld

A 3D driving environment for testing reinforcement learning and world-model algorithms.

![CarWorld](docs/screenshot.png)

## Run

Requirements: Python 3.10+ with NumPy, and Chrome.

```bash
./run.sh                    # drive with the keyboard (C switches camera)
./run.sh "mode=collect"     # 16 autopilot cars record episodes
./run.sh --stop
```

Each car sees the road through a 64 × 64 camera on its hood. Episodes are saved to `data/<series>/` as `.npz` files with the camera images, the actions and the true state of the car.

To collect without a window (Linux or WSL), `collect/collect.sh` runs headless Chrome until a series has enough frames:

```bash
collect/collect.sh signs_160 200000 "signs=1&distance=160"
```

![Model input](docs/model-input.png)

## First test: a VAE

Requirements: PyTorch and Matplotlib.

```bash
python algorithms/vae.py SERIES
```

The VAE compresses each camera image into 32 numbers. The script checks what these numbers keep and saves reconstructions to `algorithms/runs/vae/`.
