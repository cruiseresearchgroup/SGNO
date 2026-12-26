"""Validated 2D inference configuration. Input: immutable frozen SGNO model."""
from .nodot_2d import optimize as _optimize

def optimize(model, ndim=2):
    return _optimize(model, ndim, tile=8, warps=1, rowwarps=1, colwarps=1, entry_bp=4, fma=True)
