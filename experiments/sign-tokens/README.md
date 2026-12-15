# Keeping a rare sign: VAE vs VQ-VAE

A sign 160 m before each turn gives its direction. The [VAE of the main README](../../README.md#first-test-a-vae) keeps the road but loses the sign. This experiment asks why, and finds that a VQ-VAE keeps it without labels.

## Setup

- Data: series `scenic_160` and `scenic_10`, 401,513 frames of 64 x 64 pixels. A sign 5-30 m ahead is in 16.4 % of the frames and covers about 1 % of the image (about 50 pixels at 10 m).
- Every model trains for 6,000 steps of 256 frames. Frames come at their natural frequency, unless a row says "labels".
- **Probe**: a linear classifier reads the sign direction from the code, with 5-fold cross-validation over episodes. Chance is 50 %. The same probe on the raw pixels reaches 95 % at 10-15 m.
- **Sign bits**: 1 - H(error rate), the information about the direction that the probe accuracy implies.
- **Right color**: on 228 frames with a sign 8.5-11.5 m ahead, the chance that a right sign (blue) comes out bluer than a left sign (orange) once redrawn. The camera gets 100 %. A model that knows nothing still gets about 60-73 % in our runs, because left and right signs do not sit at exactly the same place in the image.
- **Code bits**: the KL at the end of training for a VAE, the entropy of the 16 token positions added up for a VQ-VAE. Both are upper bounds.

## 1. The VAE loses the sign because it is rare

| run | code bits | probe 10-15 m | sign bits | right color | image error |
|---|---|---|---|---|---|
| VAE, 32 gaussian numbers | 25 | 67.1 % | 0.09 | 69.8 % | 13.6/255 |
| same VAE, seed 1 | 26 | 67.8 % | 0.09 | 71.1 % | 13.6/255 |
| VAE, decoder twice as wide | 26 | 69.1 % | 0.11 | 77.2 % | 12.9/255 |
| VAE, KL tolerance 64 nats | 89 | 60.3 % | 0.03 | 76.3 % | 11.7/255 |
| VAE, 58 % sign frames per batch (labels) | 26 | 79.8 % | 0.27 | 86.5 % | 13.6/255 |

- A wider decoder gains 2 points: neurons are not the limit.
- 64 free nats make it worse. The extra bits go to the trees.
- Showing sign frames 58 % of the time gains 13 points, but it needs to know where the signs are.

## 2. A VQ-VAE keeps it, without labels

The VQ-VAE cuts the frame into 4 x 4 cells of 16 x 16 pixels. For each cell, the encoder output is replaced by the closest of 512 learned vectors, its token, and the decoder draws the frame back from the 16 tokens. This is the kind of tokenizer that feeds the GPT of IRIS.

| run | code bits | probe 10-15 m | sign bits | right color | image error |
|---|---|---|---|---|---|
| VAE, 32 gaussian numbers | 25 | 67.1 % | 0.09 | 69.8 % | 13.6/255 |
| VAE, 58 % sign frames per batch (labels) | 26 | 79.8 % | 0.27 | 86.5 % | 13.6/255 |
| **VQ-VAE, 512 tokens** | 119 | **87.2 %** | **0.45** | **99.5 %** | 12.0/255 |

The VQ-VAE keeps 5 times more information about the sign than the VAE, beats the VAE trained with labels, and redraws the frame better.

![Signs redrawn](figures/signs.png)

Top: camera, with a sign about 10 m ahead. Then: VAE, VAE with 64 free nats, VQ-VAE with 3, 64 and 512 tokens.

![Close-up on the sign](figures/zoom.png)

The sign is not drawn. In its place, the VQ-VAE draws a blob: dark blue for a blue sign, yellow-green for a yellow sign, dark green for a dark orange one. A pale blue sign becomes a tree. There is no rectangle and no arrow. The code keeps the direction, and the image only shows a hint of it. The VAE draws the same green blob for both directions.

## 3. Why

**The VQ-VAE has more bits.** One token out of 512 is 9 bits, so 16 tokens carry at most 144 bits, and the trained model uses up to 119. The VAE stops at 25 bits: noise is added to its numbers during training, so a number only carries what stands out of the noise, and each nat of KL above 16 costs as much as one unit of image error. The VQ-VAE has no noise and no KL. Only the size of the codebook limits it.

**Bits are needed.** With 3 tokens per cell, 21 bits, everything is lost. Each cell gets a fixed 1.1 to 1.6 bits, sky included, while the VAE puts its bits where it wants.

**Bits are not enough.** The VAE with 64 free nats has as many bits as a VQ-VAE with 64 tokens, and does worse than with 16 free nats.

| run | code bits | probe 10-15 m | sign bits | right color | image error |
|---|---|---|---|---|---|
| VQ-VAE, 3 tokens | 21 | 48.4 % | 0.00 | 58.6 % | 20.3/255 |
| VAE, KL tolerance 64 nats | 89 | 60.3 % | 0.03 | 76.3 % | 11.7/255 |
| **VQ-VAE, 64 tokens** | 86 | **80.2 %** | **0.28** | **96.2 %** | 12.5/255 |
| VQ-VAE, 512 tokens | 119 | 87.2 % | 0.45 | 99.5 % | 12.0/255 |

With about the same number of bits, the tokens keep 9 times more information about the sign: 0.28 bit against 0.03.

**Where.** The two top right tokens carry the sign: the token of one of them alone gives 80 % with 512 tokens (`reports/tokens512.txt`, last map).

**Still open.** Which part of the VQ-VAE does it is not settled. Three candidates:

- The VAE adds noise to its numbers, and a small rare detail must stand out of it. A token is exact.
- Unused tokens are replaced by recent encoder outputs during training, which may give a token to a rare pattern.
- A rare token costs nothing more than a common one.

Two runs would separate them: 32 numbers rounded to 7 values each, with no noise and no cells (FSQ, about 90 bits), and 64 tokens without the replacement.

## Limits

- One seed per run. The VAE moves by 0.7 point with another seed.
- The two kinds of code bits are upper bounds, so the comparison at equal bits is approximate.
- The numbers differ by about one point from the main README: it is another training run with other probe folds.

## Run

Requirements: PyTorch and Matplotlib, and the two series in `data/`.

```bash
PYTHON=path/to/python ./run.sh
```

It trains the 8 models one after the other (about 35 minutes on an RTX 4060), then draws the figures and the table. Set `LOCK=path/to/file` to run each training under `flock`.

| file | role |
|---|---|
| `vae_variants.py` | the VAE, with `--decoder-width`, `--kl-tolerance` and `--sign-share` |
| `tokens.py` | the VQ-VAE, with `--vocab` |
| `measures.py` | data split, probes and sample figure, shared by both |
| `show_signs.py` | redraws frames with a sign about 10 m ahead, measures the color, draws the figures |
| `summary.py` | writes `results.md` from `reports/` and the checkpoints |

Outputs: `reports/` (one report per model), `figures/`, `results.md`. Checkpoints go to `runs/`, which is not in git.
