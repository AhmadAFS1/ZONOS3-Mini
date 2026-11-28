"""Report the Core ML compute plan for an exported model on this machine."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan


def placement(path, units):
    package = None
    if path.suffix == ".mlpackage":
        package = ct.models.MLModel(str(path), compute_units=units)
        path = package.get_compiled_model_path()
    plan = MLComputePlan.load_from_path(str(path), compute_units=units)
    operations = defaultdict(Counter)
    estimated_costs = Counter()
    for name, function in plan.model_structure.program.functions.items():
        for operation in function.block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(operation)
            if usage is None:
                continue
            device = type(usage.preferred_compute_device).__name__
            operations[device][f"{name}/{operation.operator_name}"] += 1
            cost = plan.get_estimated_cost_for_mlprogram_operation(operation)
            if cost is not None:
                estimated_costs[device] += cost.weight
    return {"preferred_operations": dict(operations), "estimated_cost_share": dict(estimated_costs)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="+")
    parser.add_argument("--compute-units", choices=("CPU_AND_NE", "CPU_ONLY", "ALL"), default="CPU_AND_NE")
    args = parser.parse_args()
    units = ct.ComputeUnit[args.compute_units]
    print(json.dumps({path.name: placement(path, units) for path in args.model}, indent=2))
