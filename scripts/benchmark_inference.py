"""Time one SGNO prediction step and a parameter-matched FNO at each optimization level.

IS-FNO is not vendored; its recorded timings are in results/paper/inference_timing.csv.
"""

import argparse
import json
from pathlib import Path
import statistics

import torch

from sgno import build_model
from sgno._spec import SPATIAL_SIZES
from sgno.baselines.fno_1d import build_apebench_fno_1d
from sgno.baselines.fno_nd import build_apebench_fno_nd
from sgno.fast_inference import accelerate
from sgno.fast_inference.fast_kernels import optimize as fuse
from sgno.fast_inference.frozen import GraphPredictor
from sgno.fast_inference.frozen_extension import freeze_fno

FNO = {1: (23, 12, 4), 2: (8, 10, 4), 3: (10, 5, 4)}  # width, modes, blocks


def build_fno(ndim):
    width, modes, blocks = FNO[ndim]
    common = dict(num_channels=1, num_points=SPATIAL_SIZES[ndim], width=width,
                  modes=modes, n_blocks=blocks, outer_residual=False)
    if ndim == 1:
        return build_apebench_fno_1d(**common)
    return build_apebench_fno_nd(num_spatial_dims=ndim, activation="gelu", **common)


def real_parameters(model):
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())


def relative_l2(a, b):
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(a))


def milliseconds(fn, x, warmup=20, repeats=7, calls=100):
    for _ in range(warmup):
        fn(x)
    torch.cuda.synchronize()
    values = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(calls):
            fn(x)
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / calls)
    return statistics.median(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ndim", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--checkpoint", type=Path, help="checkpoint from scripts/train.py")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    n = SPATIAL_SIZES[args.ndim]
    x = torch.randn((1, 1) + (n,) * args.ndim, device="cuda")

    sgno = build_model(args.ndim, 0)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        sgno.load_state_dict(state["model"])
    else:  # a nonzero readout, so that the output checks exercise the correction
        head = sgno.residual.predictor.base.core.fc2
        with torch.no_grad():
            head.weight.normal_(0, 1e-3)
            head.bias.normal_(0, 1e-3)
    sgno = sgno.cuda().eval().requires_grad_(False)
    fno = build_fno(args.ndim).cuda().eval().requires_grad_(False)

    with torch.no_grad():
        frozen_fno = freeze_fno(fno, args.ndim)
        predictors = {
            ("SGNO", "released"): sgno,
            ("SGNO", "graph"): accelerate(sgno, x, "graph"),
            ("SGNO", "fused"): accelerate(sgno, x, "fused"),
            ("FNO", "released"): fno,
            ("FNO", "graph"): GraphPredictor(frozen_fno, x),
            ("FNO", "fused"): GraphPredictor(
                fuse(frozen_fno, args.ndim, "FNO_real", "spectral_full"), x),
        }
        reference = {"SGNO": sgno(x).clone(), "FNO": fno(x).clone()}
        differences = {k: relative_l2(reference[k[0]], fn(x)) for k, fn in predictors.items()}
        if max(differences.values()) > 5e-5:
            raise RuntimeError(f"accelerated output differs from the model: {differences}")
        records = {k: [] for k in predictors}
        order = list(predictors)
        for r in range(args.rounds):  # rotate the order between rounds
            shift = r % len(order)
            for key in order[shift:] + order[:shift]:
                records[key].append(milliseconds(predictors[key], x))

    rows = [dict(method=m, level=level, ndim=args.ndim, ms=statistics.median(v),
                 rounds=v, relative_l2=differences[m, level],
                 real_parameters=real_parameters(sgno if m == "SGNO" else fno))
            for (m, level), v in records.items()]
    for row in rows:
        print(f"{row['method']:5s} {row['level']:9s} {row['ms']:.4f} ms  diff {row['relative_l2']:.1e}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(
            gpu=torch.cuda.get_device_name(), torch=torch.__version__, results=rows), indent=2))


if __name__ == "__main__":
    main()
