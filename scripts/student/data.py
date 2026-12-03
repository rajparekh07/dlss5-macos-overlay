"""Raw + teacher frame pairs written by the app's `--export-teacher` tool.

An export folder holds manifest.json (with the absolute path of the raw frames),
teacher/%06d.png and optionally smooth/%06d.png. The first use of a folder
builds an uncompressed cache next to it (cache/*.u8, about 6.2 MB per 1080p
frame and stream) so training can read random crops without decoding PNGs.

A session spec is `EXPORT_DIR` or `EXPORT_DIR:START:END` (frame range, END
exclusive) to split one recording by time.
"""
import json
import os

import numpy as np
import torch
from PIL import Image

from model import area_resize, lowres_size


def load_png(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


class Session:
    def __init__(self, spec, lowres_long_edge=480, gap_seconds=0.1):
        parts = spec.split(":")
        self.root = parts[0]
        self.name = os.path.basename(os.path.normpath(self.root)) + ("" if len(parts) == 1 else f"[{parts[1]}:{parts[2]}]")
        with open(os.path.join(self.root, "manifest.json")) as f:
            self.manifest = json.load(f)
        if not self.manifest.get("complete"):
            raise SystemExit(f"{self.root}: export is incomplete; rerun --export-teacher")
        frames = self.manifest["frames"]
        total = len(frames)
        start, end = (int(parts[1]), int(parts[2])) if len(parts) == 3 else (0, total)
        self.indices = list(range(max(0, start), min(total, end)))
        self.latency = int(self.manifest.get("smoothLatencyFrames", 0))
        self.has_smooth = self.latency > 0 and os.path.isdir(os.path.join(self.root, "smooth"))
        self.times = self.manifest["captureTimes"]
        self.gap_seconds = gap_seconds
        self._open_cache(lowres_long_edge)

    def _open_cache(self, long_edge):
        cache = os.path.join(self.root, "cache")
        os.makedirs(cache, exist_ok=True)
        frames, outputs, source = self.manifest["frames"], self.manifest["outputs"], self.manifest["source"]
        first = load_png(os.path.join(source, frames[0]))
        h, w = first.shape[0] // 2 * 2, first.shape[1] // 2 * 2
        self.size = (w, h)
        self.low_size = lowres_size(w, h, long_edge)
        n = len(frames)
        streams = {"raw": [os.path.join(source, f) for f in frames],
                   "teacher": [os.path.join(self.root, "teacher", o) for o in outputs]}
        if self.has_smooth:
            streams["smooth"] = [os.path.join(self.root, "smooth", o) for o in outputs]
        self.arrays = {}
        for name, paths in streams.items():
            path = os.path.join(cache, f"{name}.u8")
            done = path + ".done"
            mode = "r" if os.path.exists(done) else "w+"
            array = np.memmap(path, dtype=np.uint8, mode=mode, shape=(n, h, w, 3))
            if mode == "w+":
                print(f"caching {self.root} {name} ({n} frames)", flush=True)
                for i, p in enumerate(paths):
                    array[i] = load_png(p)[:h, :w]
                array.flush()
                open(done, "w").close()
            self.arrays[name] = array
        # Guide inputs at low resolution: raw and (smooth - raw), float16.
        low_path = os.path.join(cache, f"low-{long_edge}.npy")
        if os.path.exists(low_path):
            self.low = np.load(low_path, mmap_mode="r")
        else:
            channels = 6 if self.has_smooth else 3
            low = np.zeros((n, channels, self.low_size[1], self.low_size[0]), np.float16)
            for i in range(n):
                raw = self.tensor("raw", i)
                low[i, :3] = area_resize(raw, self.low_size)[0].numpy()
                if self.has_smooth:
                    low[i, 3:] = area_resize(self.tensor("smooth", i) - raw, self.low_size)[0].numpy()
            np.save(low_path, low)
            self.low = low

    def tensor(self, stream, i, crop=None):
        """[1,3,h,w] float in [0,1]; crop = (x0, y0, w, h)."""
        a = self.arrays[stream][i]
        if crop:
            x0, y0, cw, ch = crop
            a = a[y0:y0 + ch, x0:x0 + cw]
        return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().unsqueeze(0) / 255

    def low_input(self, i, refiner, residual_scale):
        low = torch.from_numpy(np.asarray(self.low[i], dtype=np.float32)).unsqueeze(0)
        if refiner:
            return torch.cat([low[:, :3], low[:, 3:6] * residual_scale], 1)
        return low[:, :3]

    def pairs(self):
        """Indices t whose predecessor t-1 is in range and not across a capture gap."""
        return [t for t in self.indices[1:] if self.times[t] - self.times[t - 1] <= self.gap_seconds]
