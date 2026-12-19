#!/usr/bin/env python3
"""Opt-in integration check. Build the Swift probe first and pass its path as argv[1]."""
import json
import math
from collections import Counter
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def fixture(directory):
    """Tiny FP16 MIL program using the same v9 archive layout as src/ane/ane_builder.mm."""
    bundle = directory / "gate.mlmodelc"
    (bundle / "weights").mkdir(parents=True)
    (bundle / "weights/weight.bin").write_bytes(struct.pack("<II56x", 0, 2))
    (bundle / "model.mil").write_text("""program(1.3)
[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3600.16.1"}, {"coremlc-version", "3600.25.2"}})]
{
    func main<ios18>(tensor<fp16, [1, 16, 1, 32]> x) {
        tensor<fp16, [1, 16, 1, 32]> s = silu(x = x)[name = string("s")];
        tensor<fp16, [1, 16, 1, 32]> y = mul(x = s, y = x)[name = string("y")];
    } -> (y);
}
""", encoding="utf-8")

    def field(index, value):
        # All length fields in this fixture fit in one byte.
        assert index < 16 and len(value) < 128
        return bytes((index * 8 + 2, len(value))) + value

    array = field(1, bytes([1, 16, 1, 32])) + bytes([16, 144, 128, 4])  # FLOAT16 = 65552
    feature = field(3, field(5, array))
    proto = field(1, field(1, b"x") + feature) + field(10, field(1, b"y") + feature)
    header = struct.pack("<II20xQ7sI28xQ", 502, 9, 7, b"generic", 9, len(proto))
    (bundle / "coremldata.bin").write_bytes(header + proto + struct.pack("<I12x", 502))
    return bundle


def main(binary):
    def invoke(expected, *args):
        result = subprocess.run([binary, *args], capture_output=True, text=True, timeout=60)
        if result.returncode != expected:
            raise AssertionError((result.returncode, result.stdout, result.stderr))
        return json.loads(result.stdout)

    with tempfile.TemporaryDirectory() as tmp:
        path = fixture(Path(tmp))
        for options in (["--runs", "1"], ["--compare", "--runs", "0"],
                        ["--compare", "--warmup", "-1"], ["--compare", "--compare"]):
            assert invoke(64, path, *options)["status"] == "invalid_arguments"
        result = invoke(0, path, "--compare", "--warmup", "1", "--runs", "2")
        assert path.is_dir() and result["status"] == "ok"
        assert result["hardware_utilization_measured"] is False
        plan = result["plan"]
        ops = plan["operations"]
        assert ops and Counter(op["preferred"] for op in ops) == plan["preferred_counts"]
        assert all("estimated_cost_weight" in op and "supported" in op for op in ops)
        assert sum(op["estimated_cost_weight"] is None for op in ops) == plan["missing_cost_count"]
        cpu_despite_ane = sum(op["preferred"] == "cpu" and "ane" in (op["supported"] or []) for op in ops)
        assert cpu_despite_ane == plan["cpu_preferred_despite_ane_support"]
        if set(plan["preferred_counts"]) == {"cpu"}:
            assert plan["placement"] == "cpu_only_plan"
        for device, cost in plan["estimated_cost_weight_by_preference"].items():
            assert math.isclose(cost, sum(op["estimated_cost_weight"] or 0.0
                                          for op in ops if op["preferred"] == device))
        compare = result["comparison"]
        assert compare["inputs"][0]["shape"] == [1, 16, 1, 32]
        for key in ("cpuOnly", "cpuAndNeuralEngine"):
            times = compare[key]
            assert len(times["warmup_ms"]) == 1 and len(times["samples_ms"]) == 2
            assert all(t >= 0 for t in times["warmup_ms"] + times["samples_ms"])
            assert math.isclose(times["median_ms"], sum(times["samples_ms"]) / 2)
        output, = compare["outputs"]
        assert output["name"] == "y" and output["count"] == 512
        assert output["nonfinite_pairs"] == 0 and output["max_abs_error"] < 0.001
        # silu(x)*x for x in [-1/8, 1/8) is small and nonzero for this seed.
        assert 0.007 < output["max_abs_cpu"] < 0.009
        print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
