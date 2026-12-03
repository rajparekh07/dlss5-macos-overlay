"""Held-out evaluation of a student against the teacher, Smooth Motion and the raw capture.

usage: evaluate.py WEIGHTS.safetensors SESSION [SESSION ...] [--crops DIR] [--dump-frames i,j]

Metrics (all mean absolute error on 0..1 RGB, lower is better), per frame and
averaged over frames at or after 2 x the Smooth Motion latency (as --smooth-test):
  full      whole frame
  lo / hi   error split into a 16 px low-pass part (tone) and the rest (detail)
  edges     moving edges: pixels with a luma edge >= 12/255 that changed >= 16/255
            since the previous capture (Codex's mask)
  temporal  |(X_t - X_t-1) - (T_t - T_t-1)|: flicker or lag relative to the teacher
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import Session
from model import Student

LUMA = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)


def lowpass(x, k=16):
    y = F.avg_pool2d(x, k, k, ceil_mode=True)
    return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)


def moving_edges(raw, previous):
    lum = (raw * LUMA.to(raw.device)).sum(1, keepdim=True)
    lum_prev = (previous * LUMA.to(raw.device)).sum(1, keepdim=True)
    dx = (lum[..., :, 1:] - lum[..., :, :-1]).abs()
    dy = (lum[..., 1:, :] - lum[..., :-1, :]).abs()
    grad = torch.maximum(F.pad(dx, (1, 0, 0, 0)), F.pad(dy, (0, 0, 1, 0)))
    return ((lum - lum_prev).abs() >= 16 / 255) & (grad >= 12 / 255)


def frame_metrics(x, target, edges, x_prev=None, target_prev=None):
    d = x - target
    lo = lowpass(d)
    m = {"full": d.abs().mean().item(), "lo": lo.abs().mean().item(), "hi": (d - lo).abs().mean().item()}
    mask = edges.expand_as(d)
    m["edges"] = d.abs()[mask].mean().item() if mask.any() else float("nan")
    if x_prev is not None:
        m["temporal"] = ((x - x_prev) - (target - target_prev)).abs().mean().item()
    return m


def to_image(x):
    return (x[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)


@torch.no_grad()
def evaluate(model, sessions, device, crops=None, dump=(), label="", quiet=False):
    model.eval()
    rows = {"raw": [], "smooth": [], "student": []}
    for session in sessions:
        skip = 2 * session.latency
        previous = None
        frames = [t for t in session.indices if t >= skip]  # Smooth Motion warms up from the recording's start
        best_crop = None
        for t in session.indices:
            raw = session.tensor("raw", t).to(device)
            teacher = session.tensor("teacher", t).to(device)
            smooth = session.tensor("smooth", t).to(device) if session.has_smooth else None
            if model.refiner and smooth is None:
                raise SystemExit(f"{session.name}: the refiner needs an export with --smooth-latency")
            grid = model.grid(session.low_input(t, model.refiner, model.residual_scale).to(device))
            out = model.apply(grid, raw, smooth).clamp(0, 1)
            current = {"raw": raw, "smooth": smooth, "student": out, "teacher": teacher}
            if t in frames and previous is not None:
                edges = moving_edges(raw, previous["raw"])
                for name in rows:
                    if current[name] is None:
                        continue
                    rows[name].append(frame_metrics(current[name], teacher, edges, previous[name], previous["teacher"]))
                if crops and session.has_smooth:
                    # The 384 px window with the largest Smooth Motion error on moving edges.
                    err = ((smooth - teacher).abs().mean(1, keepdim=True) * edges).float()
                    score = F.avg_pool2d(err, 384, 64)
                    v, idx = score.flatten().max(0)
                    if best_crop is None or v.item() > best_crop[0]:
                        sy, sx = divmod(idx.item(), score.shape[-1])
                        best_crop = (v.item(), t, sx * 64, sy * 64)
            if t in dump and crops:
                os.makedirs(crops, exist_ok=True)
                Image.fromarray(to_image(out)).save(os.path.join(crops, f"{label}{session.name}-{t:06d}-student-torch.png"))
            previous = current
        if crops and best_crop:
            _, t, x0, y0 = best_crop
            raw = session.tensor("raw", t).to(device)
            teacher = session.tensor("teacher", t).to(device)
            smooth = session.tensor("smooth", t).to(device)
            grid = model.grid(session.low_input(t, model.refiner, model.residual_scale).to(device))
            out = model.apply(grid, raw, smooth).clamp(0, 1)
            sl = (slice(None), slice(None), slice(y0, y0 + 384), slice(x0, x0 + 384))
            tiles = [raw[sl], smooth[sl], out[sl], teacher[sl]]
            errs = [((x - teacher[sl]).abs() * 12).clamp(0, 1) for x in tiles[:3]]
            top = np.concatenate([to_image(x) for x in tiles], 1)
            bottom = np.concatenate([to_image(x) for x in errs] + [np.zeros_like(to_image(raw[sl]))], 1)
            os.makedirs(crops, exist_ok=True)
            path = os.path.join(crops, f"{label}{session.name}-{t:06d}-x{x0}-y{y0}.png")
            Image.fromarray(np.concatenate([top, bottom], 0)).save(path)
            if not quiet:
                print(f"  crop {path}: raw | smooth | student | teacher, below: error x12", flush=True)
    model.train()
    summary = {}
    for name, values in rows.items():
        if values:
            summary[name] = {k: float(np.nanmean([v[k] for v in values])) for k in values[0]}
    summary["frames"] = len(rows["raw"])
    return summary


def format_summary(summary):
    lines = []
    for name in ("student", "smooth", "raw"):
        if name in summary:
            m = summary[name]
            lines.append(f"{name:8s} full {m['full']:.5f}  lo {m['lo']:.5f}  hi {m['hi']:.5f}  "
                         f"edges {m['edges']:.5f}  temporal {m.get('temporal', float('nan')):.5f}")
    return "\n".join(lines) + f"\n({summary['frames']} frames)"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights")
    parser.add_argument("sessions", nargs="+")
    parser.add_argument("--crops")
    parser.add_argument("--dump-frames", default="")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    model, meta = Student.load(args.weights, args.device)
    sessions = [Session(s, model.lowres_long_edge) for s in args.sessions]
    dump = {int(i) for i in args.dump_frames.split(",") if i}
    summary = evaluate(model, sessions, args.device, args.crops, dump)
    print(f"{meta.get('description', '')} on {', '.join(s.name for s in sessions)}")
    print(format_summary(summary))


if __name__ == "__main__":
    main()
