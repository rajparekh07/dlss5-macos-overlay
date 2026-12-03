"""Student Model: HDRNet-style bilateral grid of local affine colour transforms.

A guide network sees a 480 px copy of the capture (plus, for the "refiner"
variant, the Smooth Motion residual) and predicts a grid of coefficients with
cells of about 32 px at 1080p and `bins` brightness bins. A pointwise guide
picks the bin of each native pixel; the grid is sliced trilinearly and applied:

    out_c = rgb_c + sum_j A_cj * rgb_j + b_c            (plain, 12 coefficients)
          + w_c * (smooth_c - rgb_c)                     (refiner, 16 coefficients)

The Metal implementation in Sources/NeuralScreenMac/StudentModel.swift mirrors
this file exactly (layer names, shapes, sizes, sampling conventions). Change
both together and bump the format version.
"""
import json
import math

import torch
import torch.nn.functional as F
from torch import nn

FORMAT = "dlss5-student-bgrid"
VERSION = "1"
KNOTS = 16


def lowres_size(width, height, long_edge):
    """Guide input size; matches StudentModel.lowSize (round half up)."""
    scale = long_edge / max(width, height)
    return max(8, int(math.floor(width * scale + 0.5))), max(8, int(math.floor(height * scale + 0.5)))


def area_resize(x, size):
    """Adaptive average pooling; bins match the Metal studentDownsample kernel."""
    return F.adaptive_avg_pool2d(x, (size[1], size[0]))


class Guide(nn.Module):
    """Pointwise guidance: colour matrix, per-channel piecewise-linear curve, channel mix."""

    def __init__(self):
        super().__init__()
        self.ccm = nn.Parameter(torch.eye(3))
        self.ccm_bias = nn.Parameter(torch.zeros(3))
        slopes = torch.zeros(3, KNOTS)
        slopes[:, 0] = 1
        self.slopes = nn.Parameter(slopes)
        self.mix = nn.Parameter(torch.full((3,), 1 / 3))
        self.mix_bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("knots", torch.arange(KNOTS, dtype=torch.float32) / KNOTS, persistent=False)

    def forward(self, rgb):
        v = torch.einsum("cj,njhw->nchw", self.ccm, rgb) + self.ccm_bias.view(1, 3, 1, 1)
        curve = (torch.relu(v.unsqueeze(2) - self.knots.view(1, 1, KNOTS, 1, 1)) * self.slopes.view(1, 3, KNOTS, 1, 1)).sum(2)
        return ((curve * self.mix.view(1, 3, 1, 1)).sum(1, keepdim=True) + self.mix_bias).clamp(0, 1)


class Student(nn.Module):
    def __init__(self, variant="plain", bins=8, lowres_long_edge=480, residual_scale=4.0):
        super().__init__()
        assert variant in ("plain", "refiner")
        self.variant, self.bins, self.lowres_long_edge, self.residual_scale = variant, bins, lowres_long_edge, residual_scale
        self.refiner = variant == "refiner"
        self.input_channels = 6 if self.refiner else 3
        self.coefficients = 16 if self.refiner else 12
        self.c1 = nn.Conv2d(self.input_channels, 16, 3, 2, 1)
        self.c2 = nn.Conv2d(16, 32, 3, 2, 1)
        self.c3 = nn.Conv2d(32, 64, 3, 2, 1)
        self.l1 = nn.Conv2d(64, 64, 3, 1, 1)
        self.l2 = nn.Conv2d(64, 64, 3, 1, 1)
        self.g1 = nn.Conv2d(64, 64, 3, 2, 1)
        self.g2 = nn.Conv2d(64, 64, 3, 2, 1)
        self.fc1 = nn.Linear(64, 64)
        self.fc2 = nn.Linear(64, 64)
        self.head = nn.Conv2d(64, bins * self.coefficients, 1)
        # Start as the identity (plain) or as plain Smooth Motion (refiner).
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.zero_()
            if self.refiner:
                for k in (12, 13, 14):
                    self.head.bias[k * bins:(k + 1) * bins] = 1
        self.guide = Guide()

    def low_input(self, raw, smooth=None):
        """Full-resolution [N,3,H,W] in [0,1] -> guide network input."""
        size = lowres_size(raw.shape[-1], raw.shape[-2], self.lowres_long_edge)
        low = area_resize(raw, size)
        if self.refiner:
            low = torch.cat([low, area_resize(smooth - raw, size) * self.residual_scale], 1)
        return low

    def grid(self, low):
        a = torch.relu(self.c3(torch.relu(self.c2(torch.relu(self.c1(low))))))
        g = torch.relu(self.g2(torch.relu(self.g1(a)))).mean((2, 3))
        g = self.fc2(torch.relu(self.fc1(g)))
        local = torch.relu(self.l2(torch.relu(self.l1(a))) + g[:, :, None, None])
        out = self.head(local)
        n, _, h, w = out.shape
        return out.view(n, self.coefficients, self.bins, h, w)

    def apply(self, grid, rgb, smooth=None, offset=(0, 0), frame_size=None):
        """Slice and apply the grid to `rgb`, a crop at `offset` (x, y) of a frame of `frame_size` (w, h)."""
        n, _, h, w = rgb.shape
        width, height = frame_size or (w, h)
        dev = rgb.device
        xs = ((torch.arange(w, device=dev, dtype=torch.float32) + offset[0] + 0.5) / width) * 2 - 1
        ys = ((torch.arange(h, device=dev, dtype=torch.float32) + offset[1] + 0.5) / height) * 2 - 1
        z = self.guide(rgb)[:, 0] * 2 - 1
        coords = torch.stack([xs.view(1, 1, w).expand(n, h, w), ys.view(1, h, 1).expand(n, h, w), z], -1)
        coef = F.grid_sample(grid, coords.unsqueeze(1), mode="bilinear", padding_mode="border", align_corners=False)[:, :, 0]
        out = []
        for c in range(3):
            row = coef[:, 4 * c:4 * c + 4]
            out.append(rgb[:, c] + (row[:, :3] * rgb).sum(1) + row[:, 3])
        out = torch.stack(out, 1)
        if self.refiner:
            out = out + coef[:, 12:15] * (smooth - rgb)
        return out

    def forward(self, raw, smooth=None):
        return self.apply(self.grid(self.low_input(raw, smooth)), raw, smooth).clamp(0, 1)

    # ---- weights file shared with the app ----
    def metadata(self, **extra):
        meta = {"format": FORMAT, "version": VERSION, "variant": self.variant, "bins": str(self.bins),
                "lowres_long_edge": str(self.lowres_long_edge), "input_channels": str(self.input_channels),
                "residual_scale": repr(float(self.residual_scale))}
        meta.update({k: v if isinstance(v, str) else json.dumps(v) for k, v in extra.items()})
        return meta

    def export(self, path, **extra):
        from safetensors.torch import save_file
        tensors = {k: v.detach().float().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(tensors, path, metadata=self.metadata(**extra))

    @classmethod
    def load(cls, path, device="cpu"):
        from safetensors import safe_open
        with safe_open(path, "pt") as f:
            meta = f.metadata()
            assert meta.get("format") == FORMAT and meta.get("version") == VERSION, f"{path}: not a {FORMAT} v{VERSION} file"
            model = cls(meta["variant"], int(meta["bins"]), int(meta["lowres_long_edge"]), float(meta["residual_scale"]))
            model.load_state_dict({k: f.get_tensor(k) for k in f.keys()})
        return model.to(device), meta
