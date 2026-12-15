"""A VQ-VAE for CarWorld frames: each frame becomes 4 x 4 tokens, one per cell of 16 x 16 pixels, each picked from a codebook
(512 vectors by default, as in front of the GPT world model of IRIS)."""

import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from measures import (
    DEVICE,
    FOLDS,
    RUNS_DIR,
    Report,
    add_common_arguments,
    linear_probe_accuracy,
    load_split,
    pixel_error,
    probe_signs,
    save_samples,
    sign_probe,
    state_probe,
    to_device,
)

GRID = 4
CELLS = GRID * GRID


def make_encoder(out_channels):
    return nn.Sequential(
        nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(),
        nn.Conv2d(256, out_channels, 1),
    )


def make_decoder(in_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, 256, 1), nn.ReLU(),
        nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(),
        nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(128, 128, 3, 1, 1), nn.ReLU(),
        nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
    )


def squared_error(reconstruction, x):
    return ((reconstruction.float() - x) ** 2).sum(dim=(1, 2, 3)).mean()


class VQTokens(nn.Module):
    kind = "vq"

    def __init__(self, vocab=512, dim=32, beta=0.25):
        super().__init__()
        self.config = {"vocab": vocab, "dim": dim, "beta": beta}
        self.vocab, self.dim, self.beta = vocab, dim, beta
        self.encoder = make_encoder(dim)
        self.decoder = make_decoder(dim)
        self.codebook = nn.Parameter(torch.randn(vocab, dim))
        self.register_buffer("usage", torch.zeros(vocab))
        self.recent = None
        self.token_frequency = None

    def book(self):
        return F.normalize(self.codebook, dim=1)

    def quantize(self, x):
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=x.is_cuda):
            h = self.encoder(x)
        flat = F.normalize(h.float().permute(0, 2, 3, 1).reshape(-1, self.dim), dim=1)
        book = self.book()
        tokens = (flat @ book.T).argmax(dim=1)
        return flat, book[tokens], tokens.view(len(x), CELLS)

    def tokens(self, x):
        return self.quantize(x)[2]

    def decode_tokens(self, tokens):
        z = self.book()[tokens].view(-1, GRID, GRID, self.dim).permute(0, 3, 1, 2)
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=z.is_cuda):
            return self.decoder(z).float()

    def reconstruct(self, x):
        return self.decode_tokens(self.tokens(x))

    def sample(self, n):
        frequency = self.token_frequency if self.token_frequency is not None else torch.ones(CELLS, self.vocab, device=DEVICE)
        return self.decode_tokens(torch.multinomial(frequency, n, replacement=True).T)

    def forward(self, x):
        flat, quantized, tokens = self.quantize(x)
        codebook_loss = ((quantized - flat.detach()) ** 2).sum(dim=1)
        commitment = ((flat - quantized.detach()) ** 2).sum(dim=1)
        straight = flat + (quantized - flat).detach()
        z = straight.view(-1, GRID, GRID, self.dim).permute(0, 3, 1, 2)
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            reconstruction = self.decoder(z)
        error = squared_error(reconstruction, x)
        vq = (codebook_loss + self.beta * commitment).view(len(x), CELLS).sum(dim=1).mean()
        self.usage += torch.bincount(tokens.flatten(), minlength=self.vocab).float()
        self.recent = flat.detach()
        return error + vq, error, vq.item()

    @torch.no_grad()
    def restart_unused(self):
        dead = torch.nonzero(self.usage == 0).flatten()
        if len(dead):
            pick = torch.randint(0, len(self.recent), (len(dead),), device=DEVICE)
            self.codebook.data[dead] = self.recent[pick] + 0.01 * torch.randn(len(dead), self.dim, device=DEVICE)
        self.usage.zero_()
        return len(dead)


def load_checkpoint(path, device="cpu"):
    saved = torch.load(path, map_location=device)
    model = VQTokens(**saved["config"])
    model.load_state_dict(saved["state"])
    model.token_frequency = saved.get("token_frequency")
    return model.to(device).eval()


def train(model, images, batches, steps, rng, log, restart_every=100):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-4)
    start = time.time()
    restarted = 0
    used = 0
    for step in range(1, steps + 1):
        x = to_device(images, batches.draw(rng))
        loss, error, vq = model(x)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % restart_every == 0:
            used = int((model.usage > 0).sum())
            if step <= 0.8 * steps:
                restarted += model.restart_unused()
            else:
                model.usage.zero_()
        if step == 1 or step % 500 == 0:
            log(f"  step {step:5d}  error {error.item():7.1f} ({pixel_error(error.item()):4.1f}/255 per channel)  VQ {vq:5.1f}  used {used}  {time.time() - start:4.0f} s")
    log(f"  unused tokens restarted during training: {restarted}")
    model.eval()
    return time.time() - start


@torch.no_grad()
def held_out_error(model, images, test_idx, batch, rng, rounds=40):
    return float(np.mean([squared_error(model.reconstruct(x), x).item() for x in (to_device(images, rng.choice(test_idx, batch)) for _ in range(rounds))]))


@torch.no_grad()
def encode_all(model, images, chunk=4096):
    return np.concatenate([model.tokens(to_device(images, np.arange(start, min(start + chunk, len(images))))).short().cpu().numpy() for start in range(0, len(images), chunk)])


class TokenFeatures:
    """Token ids seen as features: the chosen codebook vectors, or one-hot over the vocabulary."""

    def __init__(self, tokens, table=None, vocab=None, cells=None):
        self.tokens, self.table, self.vocab = tokens, table, vocab
        self.cells = np.arange(CELLS) if cells is None else np.asarray(cells)

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        tokens = self.tokens[index][:, self.cells].astype(np.int64)
        if self.table is not None:
            return self.table[tokens].reshape(len(tokens), -1)
        features = np.zeros((len(tokens), len(self.cells) * self.vocab), np.float32)
        features[np.arange(len(tokens))[:, None], np.arange(len(self.cells)) * self.vocab + tokens] = 1
        return features


def cell_map(frames, tokens, vocab, fold, low=10, high=15):
    """Sign probe at low-high m using only the token of one cell, for each cell."""
    distance = frames["sign_ahead_distance"]
    selected = np.flatnonzero(probe_signs(frames) & (distance >= low) & (distance < high))
    target = torch.from_numpy((frames["sign_ahead_direction"] == 1).astype(np.float32)).to(DEVICE)
    accuracy = np.zeros(CELLS)
    for cell in range(CELLS):
        one_hot = TokenFeatures(tokens, vocab=vocab, cells=[cell])
        features = lambda i: torch.from_numpy(one_hot[i]).to(DEVICE)
        for k in range(FOLDS):
            train_idx, test_idx = selected[fold[selected] != k], selected[fold[selected] == k]
            accuracy[cell] += len(test_idx) * linear_probe_accuracy(features(train_idx), target[train_idx], features(test_idx), target[test_idx])
    return 100 * accuracy.reshape(GRID, GRID) / len(selected)


def log_map(title, values, log, fmt):
    log(f"  {title}")
    for row in values:
        log("    " + " ".join(fmt.format(v) for v in row))


def entropy_bits(counts):
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def describe_tokens(model, frames, tokens, fold, log):
    counts = np.stack([np.bincount(tokens[:, c], minlength=model.vocab) for c in range(CELLS)])
    bits = np.array([entropy_bits(c) for c in counts])
    log(f"  tokens used at least once: {(counts.sum(0) > 0).sum()} of {model.vocab}")
    log(f"  entropy summed over cells: {bits.sum():.1f} bits (upper bound on what the tokens carry; max {CELLS * math.log2(model.vocab):.0f})")
    log_map("entropy per cell in bits (top row = top of the image):", bits.reshape(GRID, GRID), log, "{:5.1f}")
    log_map("sign probe at 10-15 m from the token of one cell only, one-hot (%):", cell_map(frames, tokens, model.vocab, fold), log, "{:6.1f}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, RUNS_DIR / "tokens")
    parser.add_argument("--vocab", type=int, default=512, help="vectors in the codebook")
    parser.add_argument("--dim", type=int, default=32, help="size of a codebook vector")
    args = parser.parse_args()
    log = Report(args.out)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    split = load_split(args.series, args.data, args.held_out, args.batch, None, rng, log)
    frames, held_out = split.frames, split.held_out

    model = VQTokens(args.vocab, args.dim).to(DEVICE)
    log(f"VQ tokens: {CELLS} tokens on a {GRID} x {GRID} grid, codebook of {args.vocab} vectors of size {args.dim}, at most {CELLS * math.log2(args.vocab):.0f} bits")
    log(f"  {sum(p.numel() for p in model.parameters()):,} parameters, {args.steps} steps of {args.batch} frames")
    seconds = train(model, frames["images"], split.batches, args.steps, rng, log)
    error = held_out_error(model, frames["images"], np.flatnonzero(held_out), args.batch, rng)
    log(f"  held-out episodes: error {error:.1f} ({pixel_error(error):.1f}/255 per channel)")
    log(f"Training: {seconds:.0f} s")

    start = time.time()
    tokens = encode_all(model, frames["images"])
    log(f"Encoded {len(tokens)} frames in {time.time() - start:.0f} s")
    np.savez(log.out / "codes.npz", codes=tokens, episode=frames["episode"], series=frames["series"], step=frames["step"], series_names=np.array(args.series))
    vectors = TokenFeatures(tokens, table=model.book().detach().cpu().numpy())
    fold = split.sign_folds(args.seed)

    log(f"\nSign direction from a single frame (linear probe, {FOLDS}-fold cross-validation over episodes, chance = 50 %)")
    sign_probe(frames, {"vectors": vectors, "one-hot": TokenFeatures(tokens, vocab=model.vocab)}, fold, log)

    log("\nCar state from the code (small MLP probe, on-road frames, held-out episodes)")
    state_probe(frames, vectors, held_out, rng, log)

    log("\nWhere the information sits")
    counts = describe_tokens(model, frames, tokens, fold, log)
    model.token_frequency = torch.from_numpy(counts).float().to(DEVICE)
    torch.save({"kind": model.kind, "config": model.config, "state": model.state_dict(), "token_frequency": model.token_frequency.cpu()}, log.out / "model.pt")

    with torch.no_grad():
        save_samples(frames, held_out, log.out / "samples.png", args.seed + 1, model.reconstruct, model.sample)
    log(f"\nSamples: {log.out / 'samples.png'}")
    log.save()


if __name__ == "__main__":
    main()
