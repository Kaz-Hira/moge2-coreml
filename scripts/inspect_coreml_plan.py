"""Output MIL op breakdown of an mlpackage and MLComputePlan estimated cost/placement as JSON.

Op counts are read from the spec (same on any Mac). Estimated costs and placement are from
this Mac's Core ML compiler, not an iPhone.
"""
import argparse
import collections
import json
from pathlib import Path

import coremltools as ct


def count_ops(path):
    spec = ct.models.MLModel(str(path), skip_model_load=True).get_spec()
    function = spec.mlProgram.functions["main"]
    block = function.block_specializations[function.opset]
    counts = collections.Counter(op.type for op in block.operations)
    shapes = {}
    for op in block.operations:
        for out in op.outputs:
            shapes[out.name] = [d.constant.size for d in out.type.tensorType.dimensions]
    resizes = []
    for op in block.operations:
        if op.type in ("upsample_bilinear", "upsample_nearest_neighbor", "resize_bilinear", "conv_transpose",
                       "pixel_shuffle", "depth_to_space"):
            x = op.inputs["x"].arguments[0].name
            resizes.append({"type": op.type, "input": shapes.get(x), "output": shapes[op.outputs[0].name]})
    return dict(counts), resizes


def compute_plan(path, units):
    from coremltools.models.compute_plan import MLComputePlan
    compiled = ct.models.utils.compile_model(str(path))
    plan = MLComputePlan.load_from_path(compiled, compute_units=getattr(ct.ComputeUnit, units))
    cost = collections.Counter()
    devices = collections.Counter()
    for op in plan.model_structure.program.functions["main"].block.operations:
        estimate = plan.get_estimated_cost_for_mlprogram_operation(op)
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if estimate is not None:
            cost[op.operator_name] += estimate.weight
        if usage is not None:
            device = type(usage.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
            devices[f"{op.operator_name}@{device}"] += 1
    return {"units": units, "estimated_cost_by_op": dict(sorted(cost.items(), key=lambda kv: -kv[1])),
            "ops_by_preferred_device": dict(sorted(devices.items()))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--plan", action="store_true", help="Also collect MLComputePlan (requires compilation)")
    parser.add_argument("--units", default="ALL")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = {}
    for path in args.models:
        counts, resizes = count_ops(path)
        entry = {"ops": dict(sorted(counts.items())), "total_ops": sum(counts.values()),
                 "total_ops_without_const": sum(v for k, v in counts.items() if k != "const"),
                 "resize_like_ops": resizes,
                 "bytes": sum(p.stat().st_size for p in path.rglob("*") if p.is_file())}
        if args.plan:
            entry["compute_plan"] = compute_plan(path, args.units)
        report[str(path)] = entry
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
