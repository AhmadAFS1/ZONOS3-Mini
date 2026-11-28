"""Export recurrent mixers from ZONOS3 GGUF and verify them against the official MLX runtime."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import torch
from zonos3.tts.plan import Speaker
from zonos3_mlx.engine import Engine, plan_request
from zonos3_mlx.models.lm import LMState, Zonos3MLX

from gdn import FirstBlock, FloatWeights, GatedDelta


def fixture(model, case, embedding, rows):
    engine = Engine(model, [SimpleNamespace(id="fixture", hop=1470)], paths={})
    plan = plan_request(
        engine, {"text": case["text"], "language": case["language"], "speaker_mode": "embedding", "seed": 20261104},
        Speaker("embedding", torch.from_numpy(np.load(embedding).astype(np.float32))),
    )
    branch = plan.cond
    capture = {}
    ids = branch.input_ids[:rows]
    model.forward(ids, LMState(), speaker_rows=branch.speaker_rows(), condition_rows=branch.condition_rows(), capture=capture)
    return capture, len(ids)


def reference(model, capture, layer, block_zero):
    attention_input = capture[f"attn_in_{layer}"]
    inputs = capture["emb_cond"] if block_zero else attention_input
    state = LMState()
    for index, row in enumerate(inputs):
        attention = model._gdn(mx.array(attention_input[index:index + 1]), layer, state)
        outputs = (np.array(attention),)
        if block_zero:
            # The upstream batched-prefill kernel and one-row recurrent kernel use different reduction orders.
            epsilon = model.config.norm_eps
            bank = mx.stack((mx.array(capture["emb_norm"][index:index + 1]), attention))
            keys = mx.fast.rms_norm(bank, None, epsilon)
            scores = (keys * model.t["attnres_q.weight"][1]).sum(axis=-1)
            mixed = (bank * mx.softmax(scores, axis=0)[..., None]).sum(axis=0)
            feed_input = mx.fast.rms_norm(mixed, model.t["blk.0.ffn_norm.weight"], epsilon)
            outputs += (np.array(model._feed_forward(feed_input, 0)),)
        yield row[None], (*outputs, np.array(state.gdn_state[layer]), np.array(state.conv_state[layer]))


def compare(predict, reference_rows, recurrent, history, precision):
    differences = None
    timings = []
    for row, expected in reference_rows:
        start = time.perf_counter()
        actual = predict(row, recurrent, history)
        timings.append(time.perf_counter() - start)
        if differences is None:
            differences = [[] for _ in expected]
        for name, (obtained, target) in enumerate(zip(actual, expected, strict=True)):
            if not np.isfinite(obtained).all():
                raise RuntimeError(
                    f"Non-finite {precision} output {name} at prompt row {len(timings)-1}: "
                    f"{np.count_nonzero(~np.isfinite(obtained))} of {obtained.size} values"
                )
            delta = obtained.astype(np.float64) - target
            error = np.linalg.norm(delta) / max(np.linalg.norm(target), 1e-9)
            differences[name].append((float(error), float(np.abs(delta).max())))
        recurrent, history = (np.array(array, copy=True, order="C") for array in actual[-2:])

    results = {
        "rows": len(timings),
        "maximum_relative_l2_per_output": [max(x[0] for x in entries) for entries in differences],
        "maximum_absolute_error_per_output": [max(x[1] for x in entries) for entries in differences],
        "median_warm_prediction_ms": 1000 * statistics.median(timings[1:] or timings),
        "first_prediction_ms": 1000 * timings[0],
    }
    tolerance = 0.05 if precision == "fp16" else 1e-4
    results["tolerance"] = tolerance
    results["passes"] = max(results["maximum_relative_l2_per_output"]) <= tolerance
    return results


def planned_placement(path, units):
    from coremltools.models.compute_plan import MLComputePlan

    plan = MLComputePlan.load_from_path(str(path), units)
    devices = Counter()
    weights = Counter()
    for function in plan.model_structure.program.functions.values():
        for op in function.block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage is None:
                continue
            device = type(usage.preferred_compute_device).__name__
            devices[device] += 1
            cost = plan.get_estimated_cost_for_mlprogram_operation(op)
            if cost is not None:
                weights[device] += cost.weight
    return {"preferred_op_counts": dict(devices), "estimated_cost_weights": dict(weights)}


def check_compiled(args, ct, package, input_names, output_names, mlx_model, capture, layer, block_zero, recurrent, history):
    reports = {}
    with TemporaryDirectory(prefix="zonos-gdn-") as directory:
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), directory], check=True)
        compiled = Path(directory) / (package.stem + ".mlmodelc")
        for label in args.evaluate.split(","):
            units = getattr(ct.ComputeUnit, label)
            model = ct.models.CompiledMLModel(str(compiled), compute_units=units)

            def predict(*arrays):
                out = model.predict(dict(zip(input_names, arrays, strict=True)))
                return tuple(out[key] for key in output_names)

            stats = compare(predict, reference(mlx_model, capture, layer, block_zero), recurrent, history, args.precision)
            if args.compute_plan:
                stats["compute_plan"] = planned_placement(compiled, units)
            reports[label] = stats
    return reports


def export_one(args, ct, weights, mlx_model, capture, layer, block_zero):
    config = weights.config
    module = FirstBlock(weights) if block_zero else GatedDelta(weights, config, layer)
    module.eval()
    name = "block-0" if block_zero else f"gdn-{layer}"
    input_names = ["embedding" if block_zero else "hidden", "recurrent_state", "conv_history"]
    output_names = (["attention", "feed_forward"] if block_zero else ["mixed"]) + ["next_state", "next_history"]
    shapes = (
        (1, config.dim),
        (config.gdn_heads, config.gdn_head_dim, config.gdn_head_dim),
        (3 * config.gdn_inner, config.gdn_kernel - 1),
    )
    examples = tuple(torch.zeros(shape) for shape in shapes)
    recurrent, history = (tensor.numpy() for tensor in examples[1:])
    with torch.inference_mode():
        checked = compare(
            lambda *x: tuple(t.numpy() for t in module(*(torch.from_numpy(np.array(arr)) for arr in x))),
            reference(mlx_model, capture, layer, block_zero), recurrent, history, "fp32",
        )
        if not checked["passes"]:
            raise RuntimeError(f"{name} failed Torch/MLX parity: {checked}")
        traced = torch.jit.trace(module, examples, check_trace=False)

    package = args.output / f"{name}.mlpackage"
    spec = ct.convert(
        traced,
        inputs=[ct.TensorType(name=n, shape=s, dtype=np.float32) for n, s in zip(input_names, shapes, strict=True)],
        outputs=[ct.TensorType(name=n, dtype=np.float32) for n in output_names],
        convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16 if args.precision == "fp16" else ct.precision.FLOAT32,
        skip_model_load=True,
    )
    spec.save(str(package))
    summary = {
        "package": package.name, "inputs": dict(zip(input_names, shapes, strict=True)), "outputs": output_names,
        "precision": args.precision, "torch_mlx_parity": checked, "coreml": {},
    }
    if args.evaluate:
        summary["coreml"] = check_compiled(
            args, ct, package, input_names, output_names, mlx_model, capture, layer, block_zero, recurrent, history,
        )
    (args.output / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if any(not check["passes"] for check in summary["coreml"].values()):
        raise RuntimeError(f"{name} failed Core ML parity")


def main():
    import coremltools as ct

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--case", default="es-long")
    parser.add_argument("--embedding", type=Path, required=True)
    parser.add_argument("--layers", default="", help="Comma-separated layer numbers or all recurrent layers")
    parser.add_argument("--block-zero", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--evaluate", default="", help="Comma-separated Core ML compute units, e.g. CPU_ONLY,CPU_AND_NE")
    parser.add_argument("--compute-plan", action="store_true")
    args = parser.parse_args()
    if not args.layers and not args.block_zero:
        parser.error("specify --layers or --block-zero")
    if args.rows < 1:
        parser.error("--rows must be at least one")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    cases = json.loads(args.fixtures.read_text())["cases"]
    case = next(row for row in cases if row["id"] == args.case)
    weights = FloatWeights(args.backbone)
    mlx_model = Zonos3MLX.load(args.backbone)
    capture, row_count = fixture(mlx_model, case, args.embedding, args.rows)
    (args.output / "fixture.json").write_text(
        json.dumps({"case": case, "embedding": str(args.embedding), "tested_prefill_rows": row_count}, indent=2) + "\n"
    )
    layers = [i for i in range(weights.config.n_layers) if weights.config.uses_gdn(i)] if args.layers == "all" else [
        int(value) for value in args.layers.split(",") if value
    ]
    if args.block_zero:
        export_one(args, ct, weights, mlx_model, capture, 0, True)
    for layer in layers:
        export_one(args, ct, weights, mlx_model, capture, layer, False)


if __name__ == "__main__":
    main()
