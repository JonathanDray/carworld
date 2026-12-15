#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
SERIES=${SERIES:-"scenic_160 scenic_10"}

train() {
  local name=$1
  shift
  if [[ -n "${LOCK:-}" ]]; then
    flock "$LOCK" "$PYTHON" "$@" $SERIES --out "runs/$name"
  else
    "$PYTHON" "$@" $SERIES --out "runs/$name"
  fi
  mkdir -p reports
  cp "runs/$name/report.txt" "reports/$name.txt"
}

train vae vae_variants.py
train vae_seed1 vae_variants.py --seed 1
train vae_decoder_x2 vae_variants.py --decoder-width 2
train vae_kl64 vae_variants.py --kl-tolerance 64
train vae_signs58 vae_variants.py --sign-share 0.58
train tokens3 tokens.py --vocab 3
train tokens64 tokens.py --vocab 64
train tokens512 tokens.py --vocab 512

CUDA_VISIBLE_DEVICES= "$PYTHON" show_signs.py --out figures/signs.png --zoom figures/zoom.png \
  --model "VAE" runs/vae/vae.pt \
  --model "VAE, KL tolerance 64" runs/vae_kl64/vae.pt \
  --model "VQ-VAE, 3 tokens" runs/tokens3/model.pt \
  --model "VQ-VAE, 64 tokens" runs/tokens64/model.pt \
  --model "VQ-VAE, 512 tokens" runs/tokens512/model.pt
CUDA_VISIBLE_DEVICES= "$PYTHON" summary.py
