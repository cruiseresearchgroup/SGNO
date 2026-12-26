"""Accelerated fixed-weight SGNO inference used for the paper's timing study.

Architecture, trained weights, and FP32/complex64 precision are unchanged.
Three levels are available:

``cached``  weight-dependent constants are precomputed;
``graph``   ``cached`` replayed as a CUDA graph (also applicable to FNO);
``fused``   SGNO-specific Triton kernels on top of ``graph``. In 1D and 2D these
            replace the correction layers' FFTs by truncated DFTs over the
            retained modes. In 3D they fuse the pointwise and spectral paths.

The accelerated predictors accept only the grid, dtype, device, and (for
``graph`` and ``fused``) batch size of ``template``. The tensor returned by a
CUDA-graph predictor is overwritten by the next call; clone it to keep it.
"""

import torch

LEVELS = ("cached", "graph", "fused")


@torch.no_grad()
def accelerate(model, template, level="fused"):
    """Return an inference-only predictor for a trained SGNO ``model``."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    from .frozen import FrozenPredictor, GraphPredictor

    predictor = FrozenPredictor(model, template)
    if level == "cached":
        return predictor
    if not template.is_cuda:
        raise ValueError(f"level={level!r} requires a CUDA template")
    if level == "fused":
        if model.ndim == 1:
            from .direct_1d import optimize
        elif model.ndim == 2:
            from .optimized_2d import optimize
        else:
            from .packed_pipeline import optimize
        predictor = optimize(predictor, model.ndim)
    return GraphPredictor(predictor, template)
