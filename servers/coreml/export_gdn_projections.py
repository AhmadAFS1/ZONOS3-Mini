"""Measure Core ML placement and parity for the recurrent layers' standalone projections."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import coremltools as ct
import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from zonos3_mlx.models.lm import Zonos3MLX

from export_gdn import fixture, planned_placement
from gdn import FloatWeights


class Projection(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.out_features, self.in_features = weights.shape
        self.register_buffer("weight", weights)

    def forward(self, row):
        return F.linear(row, self.weight)


def export(model, weights, layer, direction, rows, output):
    gguf_key = f"blk.{layer}.{'gdn_in' if direction == 'in' else 'attn_output'}"
    linear = Projection(weights(gguf_key + ".weight")).eval()
    stem = f"gdn-{layer}-{direction}"
    size = linear.in_features
    with torch.inference_mode():
        traced = torch.jit.trace(linear, torch.zeros((1, size)), check_trace=False)
    converted = ct.convert(
        traced,
        inputs=[ct.TensorType(name="row", shape=(1, size), dtype=np.float32)],
        outputs=[ct.TensorType(name="projected", dtype=np.float32)],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        convert_to="mlprogram",
        skip_model_load=True,
    )
    path = output / f"{stem}.mlpackage"
    converted.save(str(path))
    with TemporaryDirectory(prefix="zonos-gdn-") as compile_dir:
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(path), compile_dir], check=True)
        compiled_path = str(Path(compile_dir) / f"{stem}.mlmodelc")
        units = ct.ComputeUnit.CPU_AND_NE
        native = ct.models.CompiledMLModel(compiled_path, compute_units=units)
        expected = np.array(model._lin(gguf_key, mx.array(rows)))
        errors = []
        timings = []
        for row, target in zip(rows, expected, strict=True):
            start = time.perf_counter()
            result = native.predict({"row": row[None]})["projected"][0]
            timings.append(time.perf_counter() - start)
            errors.append(float(np.linalg.norm(result - target) / max(np.linalg.norm(target), 1e-9)))
        placement = planned_placement(compiled_path, units)
    report = {
        "layer": layer,
        "direction": direction,
        "gguf_projection": gguf_key,
        "input_shape": [1, size],
        "output_shape": [1, linear.out_features],
        "rows": len(rows),
        "max_relative_l2": max(errors),
        "median_warm_ms": 1000 * statistics.median(timings[1:] or timings),
        "compute_plan": placement,
    }
    if not np.isfinite(errors).all() or max(errors) > 0.015:
        raise RuntimeError(f"Projection error exceeds qualification bound: {report}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--case", default="es-long")
    parser.add_argument("--embedding", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", default="all", help="Comma-separated layer numbers or all recurrent layers")
    parser.add_argument("--rows", type=int, default=24)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be at least one")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    weights = FloatWeights(args.backbone)
    model = Zonos3MLX.load(args.backbone)
    cases = json.loads(args.fixtures.read_text())["cases"]
    case = next(row for row in cases if row["id"] == args.case)
    capture, row_count = fixture(model, case, args.embedding, args.rows)
    config = weights.config
    layers = (
        [i for i in range(config.n_layers) if config.uses_gdn(i)]
        if args.layers == "all" else [int(i) for i in args.layers.split(",")]
    )
    records = []
    for layer in layers:
        if not config.uses_gdn(layer):
            parser.error(f"layer {layer} is not a GDN layer")
        for direction, rows in (
            ("in", capture[f"attn_in_{layer}"]),
            ("out", capture[f"gdn_gated_{layer}"]),
        ):
            record = export(model, weights, layer, direction, rows, args.output)
            records.append(record)
            print(json.dumps(record), flush=True)
    (args.output / "projections.json").write_text(
        json.dumps({"case": args.case, "rows": row_count, "models": records}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
