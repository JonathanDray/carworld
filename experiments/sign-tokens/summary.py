"""One table for every run of run.sh, read from reports/ and, for the color of the redrawn sign, from the checkpoints in runs/."""

import math
import os
import re
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from measures import RUNS_DIR
from show_signs import SignTest, load_reconstruct

HERE = Path(__file__).resolve().parent
RUNS = [
    ("vae", "VAE, 32 gaussian numbers"),
    ("vae_seed1", "same VAE, seed 1"),
    ("vae_decoder_x2", "VAE, decoder twice as wide"),
    ("vae_kl64", "VAE, KL tolerance 64 nats"),
    ("vae_signs58", "VAE, 58 % sign frames per batch (labels)"),
    ("tokens3", "VQ-VAE, 3 tokens"),
    ("tokens64", "VQ-VAE, 64 tokens"),
    ("tokens512", "VQ-VAE, 512 tokens"),
]


def probe(report, distance):
    line = re.search(rf"^  {distance} m .*$", report, re.M).group(0)
    return float(re.findall(r"([\d.]+) %", line)[1])


def sign_bits(accuracy):
    wrong = 1 - accuracy / 100
    if wrong <= 0 or wrong >= 1:
        return 1.0
    return max(0.0, 1 + wrong * math.log2(wrong) + (1 - wrong) * math.log2(1 - wrong))


def code_bits(report):
    for pattern in (r"entropy summed over cells: ([\d.]+) bits", r"KL over the data: [\d.]+ nats = ([\d.]+) bits"):
        found = re.search(pattern, report)
        if found:
            return float(found.group(1))
    return float(re.findall(r"KL +([\d.]+)", report)[-1]) / math.log(2)


def main():
    test = SignTest()
    lines = [
        "| run | code bits | probe 10-15 m | sign bits | probe 15-20 m | right color | image error |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, title in RUNS:
        path = HERE / "reports" / f"{name}.txt"
        if not path.exists():
            continue
        report = path.read_text()
        checkpoint = next((p for p in (RUNS_DIR / name / "vae.pt", RUNS_DIR / name / "model.pt") if p.exists()), None)
        color = f"{test.measure(load_reconstruct(checkpoint))[2]:.1f} %" if checkpoint else "-"
        error = float(re.search(r"held-out episodes: error [\d.]+ \(([\d.]+)/255", report).group(1))
        near = probe(report, "10-15")
        lines.append(f"| {title} | {code_bits(report):.0f} | {near:.1f} % | {sign_bits(near):.2f} | {probe(report, '15-20'):.1f} % | {color} | {error:.1f}/255 |")
        print(lines[-1], flush=True)
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    print(f"Table: {HERE / 'results.md'}")


if __name__ == "__main__":
    main()
