import gc

import pytest
import torch

from sgno import build_model
from sgno._spec import SPATIAL_SIZES
from sgno.fast_inference import accelerate


def example(ndim, device="cpu"):
    model = build_model(ndim, 0)
    head = model.residual.predictor.base.core.fc2
    with torch.no_grad():
        head.weight.normal_(0, 1e-3)
        head.bias.normal_(0, 1e-3)
    model = model.to(device).eval().requires_grad_(False)
    x = torch.randn((1, 1) + (SPATIAL_SIZES[ndim],) * ndim, device=device)
    return model, x


def assert_same(model, predictor, x):
    with torch.no_grad():
        expected, actual = model(x), predictor(x)
    error = torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)
    assert error < 5e-5


@pytest.mark.parametrize("ndim", (1, 2, 3))
def test_cached_matches_model(ndim):
    model, x = example(ndim)
    assert_same(model, accelerate(model, x, "cached"), x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("ndim", (1, 2, 3))
@pytest.mark.parametrize("level", ("graph", "fused"))
def test_gpu_levels_match_model(ndim, level):
    if level == "fused":
        pytest.importorskip("triton")
    model, x = example(ndim, "cuda")
    predictor = accelerate(model, x, level)
    gc.collect()
    torch.cuda.empty_cache()
    for _ in range(3):  # replay on inputs that differ from the template
        assert_same(model, predictor, torch.randn_like(x))
