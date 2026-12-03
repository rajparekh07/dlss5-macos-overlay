"""Check the app's Metal student against this PyTorch model on one frame.

usage: parity.py APP_BINARY RAW.png [SMOOTH.png] [--variant plain|refiner] [--work DIR]

Builds a model with random (non-identity) weights, exports it, runs the app's
`--student-apply` and the PyTorch model on the same frame and reports the MAE
between them. Expect < 1/255 (float16 grid storage and 8-bit output rounding).
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np
import torch
from PIL import Image

from model import Student


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("app"); parser.add_argument("raw"); parser.add_argument("smooth", nargs="?")
    parser.add_argument("--variant", default="plain"); parser.add_argument("--work")
    args = parser.parse_args()
    work = args.work or tempfile.mkdtemp()
    os.makedirs(work, exist_ok=True)
    torch.manual_seed(1)
    model = Student(args.variant)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith("head"):
                p.add_(torch.randn_like(p) * 0.02)
            elif name.startswith("guide.slopes"):
                p.add_(torch.randn_like(p) * 0.2)
            elif not name.startswith("guide"):
                p.mul_(1.5)
    path = os.path.join(work, "parity.safetensors")
    model.export(path, description="parity test")
    load = lambda p: torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), np.float32) / 255).permute(2, 0, 1)[None]
    raw = load(args.raw)
    smooth = load(args.smooth) if args.smooth else raw
    with torch.no_grad():
        ours = model(raw, smooth if model.refiner else None)
        effect = (ours - raw).abs().mean().item()
    ours = (ours[0].permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8).astype(np.float32)
    cmd = [args.app, "--student-apply", "--student", path, "--raw", args.raw, "--output", work]
    if args.smooth:
        cmd += ["--smooth", args.smooth]
    subprocess.run(cmd, check=True)
    theirs = np.asarray(Image.open(os.path.join(work, "student.png")).convert("RGB"), np.float32)
    diff = np.abs(ours - theirs) / 255
    print(f"{args.variant}: model changes the frame by {effect:.5f}; Metal vs PyTorch MAE {diff.mean():.6f}, "
          f"max {diff.max():.4f}, pixels off by more than 2/255: {(diff > 2.5 / 255).mean() * 100:.3f}%")


if __name__ == "__main__":
    main()
