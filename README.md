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
python algorithms/vae.py SERIES...
```

The VAE compresses each camera image into 32 numbers and draws it back. Trained on 400,000 frames with a sign 160 m or 10 m before each turn (88 s on an RTX 4060), it keeps the road but loses the signs.

![VAE reconstructions](docs/vae-signs.png)

Top: camera. Middle: image drawn back from the 32 numbers. Bottom: image drawn from 32 random numbers.

A linear classifier reads the turn direction of the sign ahead (chance = 50 %):

| sign ahead | from the pixels | from the 32 numbers |
|---|---|---|
| 10-15 m | 95.8 % | 68.3 % |
| 15-20 m | 96.5 % | 61.8 % |
| 20-25 m | 95.0 % | 56.0 % |

From the same 32 numbers, a small network still recovers the car's lateral offset (R² = 0.99) and heading (R² = 0.89).

To watch the VAE while driving, start the server with a checkpoint and a Python that has PyTorch:

```bash
PYTHON=path/to/python VAE=algorithms/runs/vae/vae.pt ./run.sh "signs=1&distance=160"
```

The side panel then shows the camera next to the image the VAE draws back from its 32 numbers.

Follow-up: [experiments/sign-tokens](experiments/sign-tokens) asks why the sign is lost. It is rare, and discrete tokens (a VQ-VAE, as in IRIS) keep it without labels, while a VAE with as many bits does not.
