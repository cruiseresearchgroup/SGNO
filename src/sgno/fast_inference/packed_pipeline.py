"""Immutable FP32 SGNO inference: fuse post-update and next source packing."""
import math
import torch
from torch import nn
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from .fast_pipeline import PipelinePredictor, _head
from .fast_kernels import optimize as original_optimize, _spectral


@triton.jit
def _pack(X, S, BW, BB, W1, B1, W2, B2, O,
          N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, T: tl.constexpr,
          BP: tl.constexpr, BC: tl.constexpr, BH: tl.constexpr,
          POST: tl.constexpr, SOURCE: tl.constexpr, ACT: tl.constexpr):
    p = tl.program_id(0) * BP + tl.arange(0, BP)
    c = tl.arange(0, BC)
    h = tl.arange(0, BH)
    b = p // N
    t = p % N
    stride = 2 * C if POST else C
    x = tl.load(X + (b[:, None] * stride + c[None, :]) * N + t[:, None],
                (p[:, None] < T) & (c[None, :] < C), other=0)
    if POST:
        w = tl.load(BW + c[None, :] * C + c[:, None],
                    (c[None, :] < C) & (c[:, None] < C), other=0)
        x = tl.dot(x, w, input_precision="ieee") + tl.load(BB + c, c < C, other=0)[None, :]
        x = x + tl.load(S + (b[:, None] * C + c[None, :]) * N + t[:, None],
                        (p[:, None] < T) & (c[None, :] < C), other=0)
        if ACT:
            x = 0.5 * x * (1 + libdevice.erf(x * 0.7071067811865476))
    out_stride = 2 * C if SOURCE else C
    tl.store(O + (b[:, None] * out_stride + c[None, :]) * N + t[:, None], x,
             (p[:, None] < T) & (c[None, :] < C))
    if SOURCE:
        w1 = tl.load(W1 + h[None, :] * C + c[:, None],
                     (h[None, :] < H) & (c[:, None] < C), other=0)
        z = tl.dot(x, w1, input_precision="ieee") + tl.load(B1 + h, h < H, other=0)[None, :]
        z = 0.5 * z * (1 + libdevice.erf(z * 0.7071067811865476))
        w2 = tl.load(W2 + c[None, :] * H + h[:, None],
                     (c[None, :] < C) & (h[:, None] < H), other=0)
        g = tl.dot(z, w2, input_precision="ieee") + tl.load(B2 + c, c < C, other=0)[None, :]
        tl.store(O + (b[:, None] * 2 * C + C + c[None, :]) * N + t[:, None], g,
                 (p[:, None] < T) & (c[None, :] < C))


class PackedCore(nn.Module):
    def __init__(self, core, ndim):
        super().__init__()
        self.source = core
        self.ndim = ndim

    def packed(self, x, g, skip=None, pointwise=None, last=False):
        c = self.source.c
        n = math.prod(x.shape[2:])
        total = x.shape[0] * n
        out = x.new_empty((x.shape[0], c if last else 2*c, *x.shape[2:]))
        _pack[(triton.cdiv(total, 32),)](
            x, x if skip is None else skip,
            g.w1 if pointwise is None else pointwise.w,
            g.b1 if pointwise is None else pointwise.b,
            g.w1, g.b1, g.w2, g.b2, out, n, c, g.h, total, 32,
            triton.next_power_of_2(max(16, c)), triton.next_power_of_2(max(16, g.h)),
            skip is not None, not last, not last, num_warps=4)
        return out

    def spectral(self, packed, layer):
        d = self.ndim
        dims = tuple(range(-d, 0))
        shape = packed.shape[-d:]
        c = layer.ci
        h = torch.fft.rfftn(packed, dim=dims).contiguous()
        v = h[:, :c]
        g = h[:, c:]
        out = torch.empty((packed.shape[0], c, *h.shape[2:]), device=h.device, dtype=h.dtype)
        f = math.prod(h.shape[2:])
        modes = layer.m + [1] * (3-d)
        _spectral[(triton.cdiv(out.numel(), 128),)](
            torch.view_as_real(v), torch.view_as_real(g), layer.M, layer.E, layer.P, layer.B,
            torch.view_as_real(out), c, c, f, layer.k, shape[-3] if d == 3 else 1,
            shape[-2] if d >= 2 else 1, shape[-1]//2+1, *modes, d, True,
            2*c*f, 2*c*f, out.numel(), 128, num_warps=4, enable_fp_fusion=False)
        return torch.fft.irfftn(out, s=shape, dim=dims).contiguous()

    def forward(self, x, grid):
        core = self.source
        x = core.fc0(torch.cat((x, grid), -1)).movedim(-1, 1).contiguous()
        packed = self.packed(x, core.gs[0])
        for i in range(core.blocks):
            skip = self.spectral(packed, core.etds[i])
            last = i == core.blocks - 1
            packed = self.packed(packed, core.gs[0] if last else core.gs[i+1],
                                 skip, core.bs[i], last)
        x = packed
        n = math.prod(x.shape[2:]); total = x.shape[0] * n
        y = x.new_empty((x.shape[0], 1, *x.shape[2:]))
        _head[(triton.cdiv(total, 32),)](
            x, core.w1, core.b1, core.w2, core.b2, y, n, core.c, core.h, total, 32,
            triton.next_power_of_2(max(16, core.c)), triton.next_power_of_2(max(16, core.h)), num_warps=4)
        return y.movedim(1, -1).unsqueeze(-2)


@torch.no_grad()
def optimize(model, ndim):
    work = PipelinePredictor(original_optimize(model, ndim, "SGNO", "spectral_paired_full"))
    work.core = PackedCore(work.core, ndim)
    return work.eval().requires_grad_(False)
