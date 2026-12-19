// Standalone macOS 15+ probe. See ht35_compute.md for the measurement boundaries.
import CoreML
import Foundation

typealias JSON = [String: Any]
private let usage = "ht35_compute MODEL.{mlmodel,mlpackage,mlmodelc} [--compare [--warmup N] [--runs N]]"

enum Failure: Error {
    case invalid(String), unsupported(String), mismatch(String)
}

private struct Options {
    let url: URL
    let compare: Bool
    var warmup = 2
    var runs = 5

    init(_ args: [String]) throws {
        guard let path = args.first, !path.hasPrefix("--") else { throw Failure.invalid(usage) }
        url = URL(fileURLWithPath: path)
        compare = args.contains("--compare")
        var rest = args.dropFirst()
        var seen = Set<String>()
        while let flag = rest.popFirst() {
            guard seen.insert(flag).inserted else { throw Failure.invalid("Duplicate option: \(flag)") }
            if flag == "--compare" { continue }
            guard compare, let value = rest.popFirst(), let n = Int(value) else { throw Failure.invalid(usage) }
            switch flag {
            case "--warmup" where (0...1000).contains(n): warmup = n
            case "--runs" where (1...1000).contains(n): runs = n
            default: throw Failure.invalid(usage)
            }
        }
        let ext = url.pathExtension.lowercased()
        guard ["mlmodel", "mlpackage", "mlmodelc"].contains(ext) else { throw Failure.invalid(usage) }
        var directory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &directory),
              directory.boolValue == (ext != "mlmodel") else {
            throw Failure.invalid("Expected a local .mlmodel file or .mlpackage / .mlmodelc directory")
        }
    }
}

private func configuration(_ units: MLComputeUnits) -> MLModelConfiguration {
    let config = MLModelConfiguration()
    config.computeUnits = units
    return config
}

private func device(_ device: MLComputeDevice) -> String {
    switch device {
    case .cpu: return "cpu"
    case .neuralEngine: return "ane"
    case .gpu: return "gpu"
    @unknown default: return "unknown"
    }
}

// The structure includes nested blocks and can contain operations without a device
// assignment (e.g. constants). Missing usage is never counted as CPU fallback.
struct PlanSummary {
    let plan: MLComputePlan
    var operations: [JSON] = []
    var counts: [String: Int] = [:]
    var costs: [String: Double] = [:]
    var cpuDespiteANESupport = 0
    var missingCost = 0
    var unsupported: [String] = []

    mutating func add(_ path: String, _ op: String, _ outputs: [String],
                      _ usage: MLComputePlan.DeviceUsage?, _ cost: Double?) {
        let preferred = usage.map { device($0.preferred) } ?? "unknown"
        counts[preferred, default: 0] += 1
        var row: JSON = ["path": path, "op": op, "outputs": outputs, "preferred": preferred,
                         "supported": NSNull(), "estimated_cost_weight": NSNull()]
        if let usage {
            let supported = usage.supported.map(device).sorted()
            row["supported"] = supported
            if preferred == "cpu" && supported.contains("ane") { cpuDespiteANESupport += 1 }
        }
        if let cost, cost.isFinite, cost >= 0 {
            row["estimated_cost_weight"] = cost
            costs[preferred, default: 0] += cost
        } else {
            missingCost += 1
        }
        operations.append(row)
    }

    mutating func visit(_ block: MLModelStructure.Program.Block, _ path: String) {
        for (i, op) in block.operations.enumerated() {
            let id = "\(path)/op\(i)"
            add(id, op.operatorName, op.outputs.map(\.name), plan.deviceUsage(for: op),
                plan.estimatedCost(of: op)?.weight)
            for (j, nested) in op.blocks.enumerated() { visit(nested, "\(id)/block\(j)") }
        }
    }

    mutating func visit(_ structure: MLModelStructure, _ path: String) {
        switch structure {
        case .program(let program):
            for (name, function) in program.functions.sorted(by: { $0.key < $1.key }) {
                visit(function.block, "\(path)/\(name)")
            }
        case .neuralNetwork(let network):
            for (i, layer) in network.layers.enumerated() {
                add("\(path)/layer\(i)/\(layer.name)", layer.type, layer.outputNames,
                    plan.deviceUsage(for: layer), nil)
            }
        case .pipeline(let pipeline):
            for (i, model) in pipeline.subModels.enumerated() { visit(model, "\(path)/model\(i)") }
        case .unsupported: unsupported.append(path)
        @unknown default: unsupported.append(path)
        }
    }

    static func placement(_ counts: [String: Int], incomplete: Bool) -> String {
        if counts.isEmpty || incomplete { return "incomplete" }
        if counts["gpu"] != nil { return "unexpected_gpu_preference" }
        if counts["ane"] != nil {
            return counts["cpu"] == nil ? "ane_preferred" : "mixed_cpu_ane"
        }
        if counts["cpu"] != nil {
            return counts["unknown"] == nil ? "cpu_only_plan" : "cpu_preferred_with_unknown"
        }
        return "unknown"
    }

    var json: JSON {
        ["compute_units": "cpuAndNeuralEngine", "scope": "all_reported_functions_and_blocks",
         "placement": Self.placement(counts, incomplete: !unsupported.isEmpty),
         "cpu_preferred_despite_ane_support": cpuDespiteANESupport,
         "preferred_counts": counts, "estimated_cost_weight_by_preference": costs,
         "missing_cost_count": missingCost, "unsupported_paths": unsupported,
         "operations": operations]
    }
}

private func dtype(_ type: MLMultiArrayDataType) throws -> String {
    switch type {
    case .float16: return "float16"
    case .float32: return "float32"
    case .double: return "float64"
    default: throw Failure.unsupported("Expected a floating-point MLMultiArray")
    }
}

private func fixed(_ c: MLMultiArrayConstraint) -> Bool {
    guard !c.shape.isEmpty, c.shape.allSatisfy({ $0.intValue > 0 }) else { return false }
    switch c.shapeConstraint.type {
    case .unspecified: return true // Declared shape with no explicit range or enumeration.
    case .enumerated: return c.shapeConstraint.enumeratedShapes == [c.shape]
    case .range:
        let ranges = c.shapeConstraint.sizeRangeForDimension.map(\.rangeValue)
        return ranges.count == c.shape.count && zip(ranges, c.shape).allSatisfy {
            $0.length == 1 && $0.location == $1.intValue
        }
    @unknown default: return false
    }
}

private func fill<T: BinaryFloatingPoint & MLShapedArrayScalar>(_ array: MLMultiArray,
                                                                _ type: T.Type, seed: UInt32) {
    // Newly allocated MLMultiArrays are contiguous. Values are exactly representable in FP16.
    array.withUnsafeMutableBufferPointer(ofType: type) { buffer, _ in
        var state = seed
        for i in buffer.indices {
            state = state &* 1_664_525 &+ 1_013_904_223
            buffer[i] = T(Int(state >> 24) - 128) / 1024
        }
    }
}

private func synthetic(_ description: MLModelDescription) throws -> (MLDictionaryFeatureProvider, [JSON]) {
    let inputs = description.inputDescriptionsByName
    let outputs = description.outputDescriptionsByName
    guard description.stateDescriptionsByName.isEmpty, !inputs.isEmpty, !outputs.isEmpty else {
        throw Failure.unsupported("Need a stateless model with inputs and outputs")
    }
    var features: [String: MLFeatureValue] = [:]
    var specs: [JSON] = []
    for (name, feature) in inputs.sorted(by: { $0.key < $1.key }) {
        guard let c = feature.multiArrayConstraint, fixed(c) else {
            throw Failure.unsupported("Input \(name) needs one fixed MLMultiArray shape")
        }
        let type = try dtype(c.dataType)
        let array = try MLMultiArray(shape: c.shape, dataType: c.dataType)
        let seed = UInt32(specs.count + 35)
        switch c.dataType {
        case .float16: fill(array, Float16.self, seed: seed)
        case .float32: fill(array, Float.self, seed: seed)
        case .double: fill(array, Double.self, seed: seed)
        default: throw Failure.unsupported("Input \(name) must be floating point")
        }
        specs.append(["name": name, "shape": c.shape, "dtype": type, "seed": seed])
        features[name] = MLFeatureValue(multiArray: array)
    }
    for (name, output) in outputs {
        guard let c = output.multiArrayConstraint else {
            throw Failure.unsupported("Output \(name) must be an MLMultiArray")
        }
        _ = try dtype(c.dataType)
    }
    return (try MLDictionaryFeatureProvider(dictionary: features), specs)
}

private func trial(_ model: MLModel, _ input: MLFeatureProvider, _ options: Options)
    throws -> (timing: JSON, outputs: MLFeatureProvider) {
    var warmup: [Double] = []
    var samples: [Double] = []
    var last: MLFeatureProvider?
    for i in 0..<(options.warmup + options.runs) {
        try autoreleasepool {
            let start = DispatchTime.now().uptimeNanoseconds
            let result = try model.prediction(from: input)
            let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
            if i < options.warmup { warmup.append(ms) } else { samples.append(ms) }
            if samples.count == options.runs { last = result }
        }
    }
    guard let last else { throw Failure.mismatch("No prediction returned") }
    let sorted = samples.sorted()
    let median = (sorted[(sorted.count - 1) / 2] + sorted[sorted.count / 2]) / 2
    return (["warmup_ms": warmup, "samples_ms": samples, "median_ms": median], last)
}

func difference(_ name: String, _ a: MLMultiArray, _ b: MLMultiArray) throws -> JSON {
    guard a.shape == b.shape, a.dataType == b.dataType, a.count > 0 else {
        throw Failure.mismatch("Different or empty output \(name)")
    }
    let type = try dtype(a.dataType)
    // Core ML can return padded layouts. Transfer using the actual strides before comparison.
    let left = try MLMultiArray(shape: a.shape, dataType: .double)
    let right = try MLMultiArray(shape: b.shape, dataType: .double)
    a.transfer(to: left)
    b.transfer(to: right)
    var maxAbs = 0.0, meanAbs = 0.0, maxCPU = 0.0
    var invalid = 0, changed = 0
    left.withUnsafeBufferPointer(ofType: Double.self) { x in
        right.withUnsafeBufferPointer(ofType: Double.self) { y in
            for i in x.indices {
                let delta = abs(x[i] - y[i])
                guard delta.isFinite else { invalid += 1; continue }
                maxCPU = max(maxCPU, abs(x[i]))
                maxAbs = max(maxAbs, delta)
                meanAbs += (delta - meanAbs) / Double(i + 1 - invalid)
                if delta != 0 { changed += 1 }
            }
        }
    }
    var row: JSON = ["name": name, "shape": a.shape, "dtype": type, "count": a.count,
                     "nonfinite_pairs": invalid, "different_finite_pairs": changed]
    if invalid < a.count {
        row["max_abs_cpu"] = maxCPU
        row["max_abs_error"] = maxAbs
        row["mean_abs_error"] = meanAbs
    }
    return row
}

private func compare(_ url: URL, _ options: Options, _ report: inout JSON, _ stage: inout String) throws {
    let (input, specs, cpu) = try autoreleasepool {
        stage = "load_cpuOnly"
        let model = try MLModel(contentsOf: url, configuration: configuration(.cpuOnly))
        stage = "synthetic_inputs"
        let (input, specs) = try synthetic(model.modelDescription)
        stage = "predict_cpuOnly"
        return (input, specs, try trial(model, input, options))
    }
    report["inputs"] = specs
    report["cpuOnly"] = cpu.timing
    let mixed = try autoreleasepool {
        stage = "load_cpuAndNeuralEngine"
        let model = try MLModel(contentsOf: url, configuration: configuration(.cpuAndNeuralEngine))
        stage = "predict_cpuAndNeuralEngine"
        return try trial(model, input, options)
    }
    report["cpuAndNeuralEngine"] = mixed.timing
    stage = "compare_outputs"
    let names = cpu.outputs.featureNames
    guard !names.isEmpty, names == mixed.outputs.featureNames else {
        throw Failure.mismatch("Different or empty output name sets")
    }
    var results: [JSON] = []
    for name in names.sorted() {
        guard let a = cpu.outputs.featureValue(for: name)?.multiArrayValue,
              let b = mixed.outputs.featureValue(for: name)?.multiArrayValue else {
            throw Failure.unsupported("Missing array output \(name)")
        }
        results.append(try autoreleasepool { try difference(name, a, b) })
    }
    report["outputs"] = results
    if results.contains(where: { ($0["nonfinite_pairs"] as? Int) != 0 }) {
        throw Failure.mismatch("Non-finite output or difference")
    }
}

private func run() async -> Int32 {
    var report: JSON = ["schema": 1, "hardware_utilization_measured": false]
    var comparison: JSON = [:]
    var stage = "arguments"
    var status = "ok"
    var code: Int32 = 0
    do {
        let options = try Options(Array(CommandLine.arguments.dropFirst()))
        report["model"] = options.url.lastPathComponent
        report["available_devices"] = MLModel.availableComputeDevices.map(device).sorted()
        stage = "compile"
        let compiled = options.url.pathExtension.lowercased() == "mlmodelc"
        let url = compiled ? options.url : try await MLModel.compileModel(at: options.url)
        defer {
            // Core ML returns a temporary build for source models. Never remove caller-owned bundles.
            if !compiled { try? FileManager.default.removeItem(at: url) }
        }
        stage = "compute_plan"
        let plan = try await MLComputePlan.load(contentsOf: url, configuration: configuration(.cpuAndNeuralEngine))
        var summary = PlanSummary(plan: plan)
        summary.visit(plan.modelStructure, "root")
        report["plan"] = summary.json
        guard summary.unsupported.isEmpty, !summary.operations.isEmpty else {
            throw Failure.unsupported("Model structure is unsupported or has no inspectable operations")
        }
        if options.compare {
            try compare(url, options, &comparison, &stage)
        }
    } catch Failure.invalid(let reason) {
        status = "invalid_arguments"
        code = 64
        report["reason"] = reason
    } catch Failure.unsupported(let reason) {
        status = "unsupported"
        code = 2
        report["reason"] = reason
    } catch Failure.mismatch(let reason) {
        status = "invalid_output"
        code = 3
        report["reason"] = reason
    } catch {
        status = "error"
        code = 1
        let e = error as NSError
        report["error"] = ["domain": e.domain, "code": e.code, "description": e.localizedDescription]
    }
    report["status"] = status
    if code != 0 { report["failed_stage"] = stage }
    if !comparison.isEmpty { report["comparison"] = comparison }
    do {
        let data = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys, .withoutEscapingSlashes])
        FileHandle.standardOutput.write(data + Data([10]))
    } catch {
        print(#"{"status":"error","failed_stage":"json_encoding"}"#)
        return 1
    }
    return code
}

#if !HT35_OFFLINE_TEST
@main
private struct HT35Compute {
    static func main() async {
        if CommandLine.arguments.dropFirst().elementsEqual(["--help"]) {
            print(usage)
            return
        }
        exit(await run())
    }
}
#endif
