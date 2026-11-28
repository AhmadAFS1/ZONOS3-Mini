"""Compare one released ZONOS3 MoE layer against MLX and report Core ML placement."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import statistics
import time

import coremltools as ct
from coremltools.converters.mil.mil import Builder as mb, types
from coremltools.models.compute_plan import MLComputePlan
from gguf import GGUFReader
import mlx.core as mx
import numpy as np
from zonos3_mlx.gguf_io import GGUFFile
from zonos3_mlx.models.lm import LMConfig, Zonos3MLX

from moe import dense_ffn, sparse_ffn


def export_layer(tensors, config, layer, path):
    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, config.dim), dtype=types.fp16)],
        opset_version=ct.target.iOS18,
    )
    def program(x):
        result = (
            dense_ffn(x, tensors) if layer == 0
            else sparse_ffn(x, tensors, layer, config.norm_eps, config.moe_topk)
        )
        return mb.identity(x=result, name="result")

    model = ct.convert(
        program,
        source="milinternal",
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT32,
        skip_model_load=True,
    )
    model.save(str(path))


def reference_model(file, config, layer):
    prefix = f"blk.{layer}."
    weights = {
        name: file.weight(name)
        for name in file.names()
        if name.startswith(prefix + "ffn_") or name == prefix + "router.weight"
    }
    tables = {
        prefix + name: file.f32(prefix + name)
        for name in ["router_norm.weight", "router_bias"]
        if prefix + name in file
    }
    return Zonos3MLX(config, weights, tables, file.path)


def compare(model, reference, dim, layer, repeat):
    values = np.random.default_rng(15).normal(size=(repeat, dim)).astype(np.float16)
    samples = []
    for row in values:
        value = row[None, :]
        expected = np.asarray(reference._feed_forward(mx.array(value).astype(mx.float32), layer))
        start = time.perf_counter()
        actual = model.predict({"x": value})["result"].astype(np.float32)
        elapsed_ms = (time.perf_counter() - start) * 1000
        max_abs_error = np.max(np.abs(actual - expected))
        cosine = (actual.ravel() @ expected.ravel()) / (np.linalg.norm(actual) * np.linalg.norm(expected))
        samples.append((float(elapsed_ms), float(max_abs_error), float(cosine)))
    return {
        "samples": len(samples),
        "median_warm_ms": statistics.median(row[0] for row in samples[1:]),
        "max_abs_error": max(row[1] for row in samples),
        "min_cosine": min(row[2] for row in samples),
    }


def placement(compiled_path, units):
    plan = MLComputePlan.load_from_path(compiled_path, compute_units=units)
    devices = defaultdict(Counter)
    estimated_costs = defaultdict(float)
    def operations(block):
        for operation in block.operations:
            yield operation
            for child in operation.blocks:
                yield from operations(child)

    for operation in operations(plan.model_structure.program.functions["main"].block):
        usage = plan.get_compute_device_usage_for_mlprogram_operation(operation)
        if usage is None:
            continue
        key = type(usage.preferred_compute_device).__name__
        devices[key][operation.operator_name] += 1
        cost = plan.get_estimated_cost_for_mlprogram_operation(operation)
        if cost is not None:
            estimated_costs[key] += cost.weight
    return dict(devices), dict(estimated_costs)


def main(args):
    file = GGUFFile(args.gguf)
    config = LMConfig.from_gguf(file)
    reader = GGUFReader(str(args.gguf))
    tensors = {item.name: item for item in reader.tensors}
    if args.export_all:
        args.export_all.mkdir(parents=True, exist_ok=True)
        for layer in range(config.n_layers):
            package = args.export_all / f"moe-{layer}.mlpackage"
            if not package.exists():
                if shutil.disk_usage(args.export_all).free < (args.reserve_free_mib + 150) * 2**20:
                    raise SystemExit(f"Insufficient disk space to export another layer and retain {args.reserve_free_mib} MiB.")
                print(f"Exporting layer {layer}", flush=True)
                export_layer(tensors, config, layer, package)
        return

    if not args.package.is_dir():
        args.package.parent.mkdir(parents=True, exist_ok=True)
        export_layer(tensors, config, args.layer, args.package)

    units = getattr(ct.ComputeUnit, args.compute_units)
    model = ct.models.MLModel(str(args.package), compute_units=units)
    print("Loaded Core ML package", flush=True)
    result = compare(model, reference_model(file, config, args.layer), config.dim, args.layer, args.repeat)
    print(json.dumps(result), flush=True)
    if args.placement:
        counts, costs = placement(model.get_compiled_model_path(), units)
        result["preferred_compute_devices"] = counts
        result["relative_costs"] = costs

    output = json.dumps(result, indent=2)
    print(output)
    if args.receipt:
        args.receipt.write_text(output + "\n")
    if result["min_cosine"] < 0.995:
        raise SystemExit("Quantized MoE parity fell below 0.995 cosine")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--package", type=Path, help="Export and validate one layer")
    mode.add_argument("--export-all", type=Path, help="Export the dense layer and all sparse layers to this directory")
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--reserve-free-mib", type=int, default=0)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--compute-units", choices=["CPU_AND_NE", "CPU_ONLY"], default="CPU_AND_NE")
    parser.add_argument("--placement", action="store_true")
    args = parser.parse_args()
    if args.repeat < 2 or args.reserve_free_mib < 0:
        parser.error("--repeat must be at least two and --reserve-free-mib must be nonnegative")
    main(args)
