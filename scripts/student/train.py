"""Train a Student Model on raw + teacher exports and write the app's weights file.

usage: train.py --train SESSION [SESSION ...] --test SESSION [SESSION ...] --out student.safetensors
                [--variant plain|refiner] [--steps 4000] [--crop 384] [--batch 6]

Sessions are folders written by `DLSS_5_APPLE_SILICON --export-teacher`
(optionally `DIR:START:END`). Keep test sessions strictly apart from training
ones: a different recording session, ideally a different level or area.

Loss per sample: L1 + lo-weight * L1(16 px low-pass of the error)
                    + hi-weight * L1(rest of the error)
                    + temporal-weight * |(out_t - out_t-1) - (teacher_t - teacher_t-1)|
on the same random crop of two consecutive captures.
"""
import argparse
import json
import random
import time

import numpy as np
import torch

from data import Session
from evaluate import evaluate, format_summary, lowpass
from model import Student


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--test", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant", choices=["plain", "refiner"], default="plain")
    parser.add_argument("--bins", type=int, default=8)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--crop", type=int, default=384)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lo-weight", type=float, default=1.0)
    parser.add_argument("--hi-weight", type=float, default=0.5)
    parser.add_argument("--temporal-weight", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--crops", help="write comparison crops of the held-out sessions here")
    parser.add_argument("--description", default="")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)

    train_roots = {s.split(":")[0] for s in args.train}
    overlap = train_roots & {s.split(":")[0] for s in args.test}
    if overlap:
        print(f"WARNING: train and test share recordings {sorted(overlap)}; this is not a held-out result.", flush=True)
    model = Student(args.variant, args.bins).to(args.device)
    train = [Session(s, model.lowres_long_edge) for s in args.train]
    test = [Session(s, model.lowres_long_edge) for s in args.test]
    if args.variant == "refiner" and not all(s.has_smooth for s in train + test):
        raise SystemExit("the refiner variant needs exports made with --smooth-latency")
    pool = [(s, t) for s in train for t in s.pairs()]
    print(f"{args.variant}: {len(pool)} training pairs from {', '.join(s.name for s in train)}; "
          f"testing on {', '.join(s.name for s in test)}; {sum(p.numel() for p in model.parameters())} parameters", flush=True)
    base = evaluate(model, test, args.device, quiet=True)
    print("held-out at initialisation (student = " + ("Smooth Motion" if model.refiner else "raw") + "):\n" + format_summary(base), flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    began = time.time()
    for step in range(1, args.steps + 1):
        lows, crops = [], []
        for _ in range(args.batch):
            session, t = random.choice(pool)
            w, h = session.size
            cw, ch = min(args.crop, w), min(args.crop, h)
            x0, y0 = random.randrange(0, w - cw + 1), random.randrange(0, h - ch + 1)
            for i in (t - 1, t):
                lows.append(session.low_input(i, model.refiner, model.residual_scale))
                streams = ["raw", "teacher"] + (["smooth"] if model.refiner else [])
                crops.append(([session.tensor(name, i, (x0, y0, cw, ch)) for name in streams], (x0, y0), session.size))
        grid = model.grid(torch.cat(lows).to(args.device))
        outputs, targets = [], []
        for j, (tensors, offset, size) in enumerate(crops):
            raw, teacher = tensors[0].to(args.device), tensors[1].to(args.device)
            smooth = tensors[2].to(args.device) if model.refiner else None
            outputs.append(model.apply(grid[j:j + 1], raw, smooth, offset, size)); targets.append(teacher)
        out, target = torch.cat(outputs), torch.cat(targets)
        d = out - target
        lo = lowpass(d)
        loss = d.abs().mean() + args.lo_weight * lo.abs().mean() + args.hi_weight * (d - lo).abs().mean()
        # Pairs are interleaved (t-1, t).
        motion = (out[1::2] - out[0::2]) - (target[1::2] - target[0::2])
        loss = loss + args.temporal_weight * motion.abs().mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.5f} ({time.time() - began:.0f} s)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            summary = evaluate(model, test, args.device, args.crops if step == args.steps else None,
                               label=f"{args.variant}-", quiet=False)
            print(f"held-out after {step} steps:\n" + format_summary(summary), flush=True)

    model.export(args.out, description=args.description or f"{args.variant} student",
                 train_sessions=[s.name for s in train], test_sessions=[s.name for s in test],
                 teacher=train[0].manifest.get("teacher", {}), steps=args.steps,
                 held_out=json.dumps(summary))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
