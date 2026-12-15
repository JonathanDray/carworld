"""The CarWorld VAE with three settings for the sign experiments: decoder width, KL tolerance and share of sign frames per batch."""

import argparse
import time

import numpy as np
import torch
import torch.nn as nn

from measures import (
    DEVICE,
    FOLDS,
    RUNS_DIR,
    Report,
    add_common_arguments,
    code_shape,
    load_split,
    pixel_error,
    save_samples,
    sign_probe,
    state_probe,
    to_device,
)

LATENT = 32
KL_TOLERANCE = 0.5 * LATENT


class VAE(nn.Module):
    def __init__(self, latent=LATENT, decoder_width=1):
        super().__init__()
        w = decoder_width
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2), nn.ReLU(),
            nn.Flatten(),
        )
        self.mean = nn.Linear(1024, latent)
        self.log_var = nn.Linear(1024, latent)
        self.expand = nn.Linear(latent, 1024)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(1024, 128 * w, 5, 2), nn.ReLU(),
            nn.ConvTranspose2d(128 * w, 64 * w, 5, 2), nn.ReLU(),
            nn.ConvTranspose2d(64 * w, 32 * w, 6, 2), nn.ReLU(),
            nn.ConvTranspose2d(32 * w, 3, 6, 2), nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.mean(h), self.log_var(h)

    def decode(self, z):
        return self.decoder(self.expand(z).view(-1, 1024, 1, 1))


def vae_loss(x, reconstruction, mean, log_var, kl_tolerance=KL_TOLERANCE):
    error = ((reconstruction - x) ** 2).sum(dim=(1, 2, 3)).mean()
    kl = (-0.5 * (1 + log_var - mean**2 - log_var.exp()).sum(dim=1)).mean()
    return error + torch.clamp(kl, min=kl_tolerance), error, kl


def train(model, images, batches, steps, kl_tolerance, rng, log):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-4)
    start = time.time()
    for step in range(1, steps + 1):
        x = to_device(images, batches.draw(rng))
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            mean, log_var = model.encode(x)
        mean, log_var = mean.float(), log_var.float()
        z = mean + torch.randn_like(mean) * (0.5 * log_var).exp()
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            reconstruction = model.decode(z)
        loss, error, kl = vae_loss(x, reconstruction.float(), mean, log_var, kl_tolerance)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step == 1 or step % 500 == 0:
            log(f"  step {step:5d}  error {error.item():7.1f} ({pixel_error(error.item()):4.1f}/255 per channel)  KL {kl.item():5.1f}  {time.time() - start:4.0f} s")
    model.eval()
    return time.time() - start


@torch.no_grad()
def held_out_error(model, images, test_idx, batch, rng, rounds=40):
    errors = []
    for _ in range(rounds):
        x = to_device(images, rng.choice(test_idx, batch))
        mean, _ = model.encode(x)
        errors.append(((model.decode(mean) - x) ** 2).sum(dim=(1, 2, 3)).mean().item())
    return float(np.mean(errors))


@torch.no_grad()
def encode_all(model, images, chunk=4096):
    codes = np.empty((len(images), LATENT), np.float32)
    for start in range(0, len(images), chunk):
        x = to_device(images, np.arange(start, min(start + chunk, len(images))))
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            mean, _ = model.encode(x)
        codes[start : start + len(x)] = mean.float().cpu().numpy()
    return codes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, RUNS_DIR / "vae")
    parser.add_argument("--decoder-width", type=int, default=1, help="multiply the decoder channels")
    parser.add_argument("--kl-tolerance", type=float, default=KL_TOLERANCE, help="nats of KL left unpenalized")
    parser.add_argument("--sign-share", type=float, default=None, help="exact share of each batch drawn from frames with a sign 5-30 m ahead, which needs to know where the signs are (default: as in the data)")
    args = parser.parse_args()
    log = Report(args.out)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    split = load_split(args.series, args.data, args.held_out, args.batch, args.sign_share, rng, log)
    frames, held_out = split.frames, split.held_out

    model = VAE(decoder_width=args.decoder_width).to(DEVICE)
    log(f"VAE: {sum(p.numel() for p in model.parameters()):,} parameters (decoder width x{args.decoder_width}), KL tolerance {args.kl_tolerance:g} nats, {args.steps} steps of {args.batch} frames")
    seconds = train(model, frames["images"], split.batches, args.steps, args.kl_tolerance, rng, log)
    error = held_out_error(model, frames["images"], np.flatnonzero(held_out), args.batch, rng)
    log(f"  held-out episodes: error {error:.1f} ({pixel_error(error):.1f}/255 per channel)")
    log(f"Training: {seconds:.0f} s")
    torch.save(model.state_dict(), args.out / "vae.pt")

    start = time.time()
    codes = encode_all(model, frames["images"])
    np.savez(args.out / "codes.npz", codes=codes, episode=frames["episode"], series=frames["series"], step=frames["step"], series_names=np.array(args.series))
    log(f"Encoded {len(codes)} frames in {time.time() - start:.0f} s")

    log(f"\nSign direction from a single frame (linear probe, {FOLDS}-fold cross-validation over episodes, chance = 50 %)")
    sign_probe(frames, codes, split.sign_folds(args.seed), log)

    log("\nCar state from the code (small MLP probe, on-road frames, held-out episodes)")
    state_probe(frames, codes, held_out, rng, log)

    log("\nShape of the code")
    code_shape(frames, codes, log)

    save_samples(frames, held_out, args.out / "samples.png", args.seed + 1, lambda x: model.decode(model.encode(x)[0]), lambda n: model.decode(torch.randn(n, LATENT, device=DEVICE)))
    log(f"\nSamples: {args.out / 'samples.png'}")
    log.save()


if __name__ == "__main__":
    main()
