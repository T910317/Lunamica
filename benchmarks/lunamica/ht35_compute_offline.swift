// Compile together with ht35_compute.swift and -D HT35_OFFLINE_TEST. No model or predictions.
import CoreML
import Foundation

@main
struct HT35Offline {
    static func main() throws {
        for (counts, expected) in [
            ([:], "incomplete"),
            (["unknown": 2], "unknown"),
            (["cpu": 2], "cpu_only_plan"),
            (["cpu": 2, "unknown": 1], "cpu_preferred_with_unknown"),
            (["ane": 1], "ane_preferred"),
            (["cpu": 2, "ane": 1], "mixed_cpu_ane"),
            (["gpu": 1], "unexpected_gpu_preference"),
        ] {
            precondition(PlanSummary.placement(counts, incomplete: false) == expected)
            precondition(PlanSummary.placement(counts, incomplete: true) == "incomplete")
        }

        let a = try MLMultiArray(shape: [2, 2], dataType: .float32)
        let b = MLMultiArray(shape: [2, 2], dataType: .float32, strides: [4, 1])
        for n in 0..<4 {
            let indices = [NSNumber(value: n / 2), NSNumber(value: n % 2)]
            a[indices] = NSNumber(value: n)
            b[indices] = NSNumber(value: n + (n == 2 ? 1 : 0))
        }
        let changed = try difference("y", a, b)
        precondition(changed["max_abs_error"] as? Double == 1)
        precondition(changed["mean_abs_error"] as? Double == 0.25)
        precondition(changed["different_finite_pairs"] as? Int == 1)
        b[[1, 1]] = NSNumber(value: Float.nan)
        let invalid = try difference("y", a, b)
        precondition(invalid["nonfinite_pairs"] as? Int == 1)
        precondition(JSONSerialization.isValidJSONObject(invalid))

        do {
            let other = try MLMultiArray(shape: [4], dataType: .float32)
            _ = try difference("y", a, other)
            preconditionFailure("Accepted a shape mismatch")
        } catch Failure.mismatch {}
        do {
            let indices = try MLMultiArray(shape: [2], dataType: .int32)
            _ = try difference("y", indices, indices)
            preconditionFailure("Accepted non-floating-point features")
        } catch Failure.unsupported {}
        print("PASS placement, missing usage, strides, numerical error, NaN, shape and type checks")
    }
}
