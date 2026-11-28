import CoreML
import Foundation

#if os(iOS)
import SwiftUI
import UIKit
#endif

struct BenchFailure: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

struct Fixture: Decodable {
    struct Stage: Decodable {
        let dModel: Int
        let nHead: Int
        let nLayer: Int
        let context: Int
        let patch: Int

        enum CodingKeys: String, CodingKey {
            case dModel = "d_model", nHead = "n_head", nLayer = "n_layer"
            case context, patch
        }
    }

    let packages: [String]
    let stages: [Stage]
    let frames: Int
    let semanticWidth: Int
    let residualWidth: Int
    let residualTables: Int
    let spectrumCounts: [Int]
    let selectedFrames: [Int]
    let sourceCodesSHA256: String

    enum CodingKeys: String, CodingKey {
        case packages, stages, frames
        case semanticWidth = "semantic_width", residualWidth = "residual_width"
        case residualTables = "residual_tables", spectrumCounts = "spectrum_counts"
        case selectedFrames = "selected_frames", sourceCodesSHA256 = "source_codes_sha256"
    }
}

func tensor(_ shape: [Int]) throws -> MLMultiArray {
    let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
    array.withUnsafeMutableBytes { bytes, _ in
        _ = bytes.initializeMemory(as: UInt8.self, repeating: 0)
    }
    return array
}

func modelInputShape(_ model: MLModel, _ name: String) throws -> [Int] {
    guard let shape = model.modelDescription.inputDescriptionsByName[name]?.multiArrayConstraint?.shape else {
        throw BenchFailure("Missing shape for \(name)")
    }
    return shape.map(\.intValue)
}

func predict(_ model: MLModel, _ inputs: [String: MLMultiArray]) throws -> MLFeatureProvider {
    try model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
}

func output(_ result: MLFeatureProvider, _ name: String) throws -> MLMultiArray {
    guard let value = result.featureValue(for: name)?.multiArrayValue else {
        throw BenchFailure("Missing output \(name)")
    }
    return value
}

func values(_ array: MLMultiArray) throws -> [Float] {
    guard array.dataType == .float32 else { throw BenchFailure("Unexpected Core ML datatype") }
    let shape = array.shape.map(\.intValue)
    let strides = array.strides.map(\.intValue)
    return array.withUnsafeBytes { raw in
        let source = raw.bindMemory(to: Float.self)
        var stride = 1
        let dense = shape.indices.reversed().allSatisfy { axis in
            let matches = shape[axis] == 1 || strides[axis] == stride
            stride *= shape[axis]
            return matches
        }
        if dense { return Array(source.prefix(array.count)) }
        return (0..<array.count).map { index in
            var linear = index
            var offset = 0
            for axis in shape.indices.reversed() {
                offset += (linear % shape[axis]) * strides[axis]
                linear /= shape[axis]
            }
            return source[offset]
        }
    }
}

final class StageState {
    var cache: MLMultiArray
    private let model: MLModel
    private let rows: Int
    private let context: Int
    private let frequencies: [Float]
    private let cosine: MLMultiArray
    private let sine: MLMultiArray
    private let mask: MLMultiArray

    init(model: MLModel, spec: Fixture.Stage, rows: Int) throws {
        self.model = model
        self.rows = rows
        self.context = spec.context
        let dims = spec.dModel / spec.nHead
        frequencies = (0..<dims / 2).map { exp(-log(Float(10_000)) * Float($0 * 2) / Float(dims)) }
        cache = try tensor([spec.nLayer * 2, spec.nHead, spec.context - 1, dims])
        cosine = try tensor([1, rows, dims / 2])
        sine = try tensor([1, rows, dims / 2])
        mask = try tensor([1, rows, spec.context - 1 + rows])
    }

    func evaluate(_ latent: MLMultiArray, frame: Int) throws -> MLMultiArray {
        let firstPosition = frame * rows
        cosine.withUnsafeMutableBytes { raw, _ in
            let storage = raw.bindMemory(to: Float.self)
            for row in 0..<rows {
                let position = Float(firstPosition + row)
                for (bin, frequency) in frequencies.enumerated() {
                    storage[row * frequencies.count + bin] = cos(position * frequency)
                }
            }
        }
        sine.withUnsafeMutableBytes { raw, _ in
            let storage = raw.bindMemory(to: Float.self)
            for row in 0..<rows {
                let position = Float(firstPosition + row)
                for (bin, frequency) in frequencies.enumerated() {
                    storage[row * frequencies.count + bin] = sin(position * frequency)
                }
            }
        }
        mask.withUnsafeMutableBytes { raw, _ in
            let storage = raw.bindMemory(to: Float.self)
            let columns = context - 1 + rows
            for row in 0..<rows {
                for column in 0..<columns {
                    let key = column - (context - 1)
                    let difference = row - key
                    let visible = difference >= 0 && difference < context && firstPosition + key >= 0
                    storage[row * columns + column] = visible ? 0 : -10_000
                }
            }
        }
        let result = try predict(model, ["x": latent, "cache": cache, "cosine": cosine, "sine": sine, "mask": mask])
        cache = try output(result, "next_cache")
        return try output(result, "latent")
    }
}

final class CodecModels {
    let urls: [String: URL]
    let semantic: MLModel
    let stages: [MLModel]
    let head: MLModel

    init(directory: URL, fixture: Fixture, config: MLModelConfiguration) throws {
        let stages = fixture.stages.indices.map { "stage\($0)" }
        guard fixture.packages == ["sem_head"] + stages + ["head"] else {
            throw BenchFailure("Unexpected model names in the keep2 manifest")
        }
        func modelURL(_ name: String) -> URL { directory.appendingPathComponent(name + ".mlmodelc") }
        urls = Dictionary(uniqueKeysWithValues: fixture.packages.map { ($0, modelURL($0)) })
        semantic = try MLModel(contentsOf: modelURL("sem_head"), configuration: config)
        self.stages = try stages.map { try MLModel(contentsOf: modelURL($0), configuration: config) }
        head = try MLModel(contentsOf: modelURL("head"), configuration: config)
    }
}

final class CodecStream {
    private let models: CodecModels
    private let stages: [StageState]
    private let semanticInput: MLMultiArray
    private let residualInput: MLMultiArray
    private var semanticHistory: MLMultiArray
    private var headHistory: MLMultiArray
    private var frame = 0

    init(models: CodecModels, fixture: Fixture) throws {
        self.models = models
        var rows = 1
        stages = try zip(models.stages, fixture.stages).map { model, spec in
            let state = try StageState(model: model, spec: spec, rows: rows)
            rows *= spec.patch
            return state
        }
        semanticInput = try tensor([1, fixture.semanticWidth])
        residualInput = try tensor([1, fixture.residualWidth])
        semanticHistory = try tensor(modelInputShape(models.semantic, "history"))
        headHistory = try tensor(modelInputShape(models.head, "history"))
    }

    func step(_ input: UnsafeBufferPointer<Float>, fixture: Fixture) throws -> MLFeatureProvider {
        semanticInput.withUnsafeMutableBytes { raw, _ in
            let target = raw.bindMemory(to: Float.self)
            for index in 0..<fixture.semanticWidth { target[index] = input[index] }
        }
        let semanticResult = try predict(models.semantic, ["x": semanticInput, "history": semanticHistory])
        semanticHistory = try output(semanticResult, "next_history")
        let base = try values(output(semanticResult, "latent"))
        guard base.count == fixture.residualWidth else { throw BenchFailure("Residual input shape mismatch") }
        residualInput.withUnsafeMutableBytes { raw, _ in
            let target = raw.bindMemory(to: Float.self)
            for index in 0..<fixture.residualWidth {
                var value = base[index]
                for table in 0..<fixture.residualTables {
                    value += input[fixture.semanticWidth + table * fixture.residualWidth + index]
                }
                target[index] = value
            }
        }
        var latent = residualInput
        for state in stages { latent = try state.evaluate(latent, frame: frame) }
        let result = try predict(models.head, ["x": latent, "history": headHistory])
        headHistory = try output(result, "next_history")
        frame += 1
        return result
    }
}

struct Parity: Encodable {
    let frame: Int
    let branch: String
    let cosine: Double
    let rmse: Double
    let maxAbsoluteError: Double
}

struct Trial: Encodable {
    let firstFrameSeconds: Double
    let allFramesSeconds: Double
    let parity: [Parity]
    let thermalStateBefore: Int
    let thermalStateAfter: Int
}

struct Report: Encodable {
    let operatingSystem: String
    let computeUnits: String
    let frames: Int
    let sourceCodesSHA256: String
    let loadSeconds: Double
    let trials: [Trial]
    let preferredDevices: [String: [String: Int]]?
    let placementError: String?
}

struct Options {
    let folder: URL
    let models: URL
    let name: String
    let units: MLComputeUnits
    let rounds: Int
    let placement: Bool

    init(defaultFolder: URL) throws {
        let args = CommandLine.arguments
        func argument(_ flag: String) -> String? {
            guard let index = args.firstIndex(of: flag), index + 1 < args.count else { return nil }
            return args[index + 1]
        }
        folder = argument("--assets").map { URL(fileURLWithPath: $0, isDirectory: true) } ?? defaultFolder
        models = argument("--models").map { URL(fileURLWithPath: $0, isDirectory: true) } ?? folder
        name = argument("--units") ?? "cpu-and-ne"
        switch name {
        case "cpu-and-ne": units = .cpuAndNeuralEngine
        case "cpu-only": units = .cpuOnly
        case "all": units = .all
        default: throw BenchFailure("Unknown Core ML units: \(name)")
        }
        guard let rounds = Int(argument("--rounds") ?? "3"), (1...12).contains(rounds) else {
            throw BenchFailure("--rounds must be 1...12")
        }
        self.rounds = rounds
        placement = args.contains("--placement")
    }
}

func readFloats(_ path: URL) throws -> [Float] {
    let data = try Data(contentsOf: path)
    guard data.count % MemoryLayout<UInt32>.stride == 0 else { throw BenchFailure("Invalid float file") }
    return data.withUnsafeBytes { raw in
        (0..<data.count / 4).map { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) }
    }
}

func compare(_ candidate: [Float], _ baseline: ArraySlice<Float>, frame: Int, branch: String) throws -> Parity {
    guard candidate.count == baseline.count, candidate.allSatisfy(\.isFinite) else {
        throw BenchFailure("Nonfinite or differently shaped \(branch) output at \(frame)")
    }
    var dot = 0.0, candidatePower = 0.0, baselinePower = 0.0, errorPower = 0.0, peak = 0.0
    for (value, expected) in zip(candidate, baseline) {
        let x = Double(value), y = Double(expected)
        dot += x * y
        candidatePower += x * x
        baselinePower += y * y
        errorPower += (x - y) * (x - y)
        peak = max(peak, abs(x - y))
    }
    return Parity(frame: frame, branch: branch, cosine: dot / max(1e-12, sqrt(candidatePower * baselinePower)),
                  rmse: sqrt(errorPower / Double(candidate.count)), maxAbsoluteError: peak)
}

func preferredDevices(_ urls: [String: URL], config: MLModelConfiguration) async throws -> [String: [String: Int]] {
    var comparisons: [String: [String: Int]] = [:]
    for (name, url) in urls.sorted(by: { $0.key < $1.key }) {
        let plan = try await MLComputePlan.load(contentsOf: url, configuration: config)
        guard case let .program(program) = plan.modelStructure else { continue }
        var counts: [String: Int] = [:]
        for function in program.functions.values {
            for operation in function.block.operations {
                if let usage = plan.deviceUsage(for: operation) {
                    let device: String
                    switch usage.preferred {
                    case .cpu: device = "CPU"
                    case .gpu: device = "GPU"
                    case .neuralEngine: device = "ANE"
                    @unknown default: device = "unknown"
                    }
                    counts[device, default: 0] += 1
                }
            }
        }
        comparisons[name] = counts
    }
    return comparisons
}

func run(_ options: Options) async throws -> String {
    let folder = options.folder
    let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: folder.appendingPathComponent("fixture.json")))
    let inputs = try readFloats(folder.appendingPathComponent("inputs.f32"))
    let golden = try readFloats(folder.appendingPathComponent("golden.f32"))
    let width = fixture.semanticWidth + fixture.residualTables * fixture.residualWidth
    let specs = fixture.spectrumCounts
    guard fixture.frames > 1, width > 0, inputs.count == fixture.frames * width,
          specs.count == 2, specs.allSatisfy({ $0 > 0 }),
          fixture.selectedFrames.allSatisfy({ (0..<fixture.frames).contains($0) }),
          golden.count == fixture.selectedFrames.count * specs.reduce(0, +) else {
        throw BenchFailure("Fixture byte counts do not match the manifest")
    }
    let config = MLModelConfiguration()
    config.computeUnits = options.units
    let startLoad = ProcessInfo.processInfo.systemUptime
    let models = try CodecModels(directory: options.models, fixture: fixture, config: config)
    let loadSeconds = ProcessInfo.processInfo.systemUptime - startLoad

    var trials: [Trial] = []
    // Prime each stage once, then reset all causal state before collecting each trial.
    let warmup = try CodecStream(models: models, fixture: fixture)
    try inputs.withUnsafeBufferPointer { data in
        _ = try warmup.step(UnsafeBufferPointer(rebasing: data[0..<width]), fixture: fixture)
    }
    for _ in 0..<options.rounds {
        let stream = try CodecStream(models: models, fixture: fixture)
        let thermalBefore = ProcessInfo.processInfo.thermalState.rawValue
        var first = 0.0
        var elapsed = 0.0
        var parity: [Parity] = []
        try inputs.withUnsafeBufferPointer { data in
            for frame in 0..<fixture.frames {
                try autoreleasepool {
                    let started = ProcessInfo.processInfo.systemUptime
                    let prediction = try stream.step(UnsafeBufferPointer(rebasing: data[frame * width ..< (frame + 1) * width]), fixture: fixture)
                    let seconds = ProcessInfo.processInfo.systemUptime - started
                    elapsed += seconds
                    if frame == 0 { first = seconds }
                    if let index = fixture.selectedFrames.firstIndex(of: frame) {
                        var offset = index * specs.reduce(0, +)
                        for (branch, count) in zip(["short_spec", "long_spec"], specs) {
                            let flattened = try values(output(prediction, branch))
                            parity.append(try compare(flattened, golden[offset ..< offset + count], frame: frame, branch: branch))
                            offset += count
                        }
                    }
                }
            }
        }
        trials.append(Trial(firstFrameSeconds: first, allFramesSeconds: elapsed, parity: parity,
                            thermalStateBefore: thermalBefore, thermalStateAfter: ProcessInfo.processInfo.thermalState.rawValue))
    }
    var placement: [String: [String: Int]]?
    var placementError: String?
    if options.placement {
        do { placement = try await preferredDevices(models.urls, config: config) }
        catch { placementError = error.localizedDescription }
    }
    let report = Report(operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString, computeUnits: options.name,
                        frames: fixture.frames, sourceCodesSHA256: fixture.sourceCodesSHA256,
                        loadSeconds: loadSeconds, trials: trials, preferredDevices: placement, placementError: placementError)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let encoded = try encoder.encode(report)
    try encoded.write(to: folder.appendingPathComponent("codec-swift-\(options.name).json"), options: .atomic)
    return String(decoding: encoded, as: UTF8.self)
}

#if os(iOS)
@main
struct CodecBenchApp: App {
    @State private var status = "Running ZONOS3 keep2 Core ML benchmark…"

    var body: some Scene {
        WindowGroup {
            ScrollView { Text(status).font(.system(.body, design: .monospaced)).padding() }
                .task {
                    let folder = URL.documentsDirectory.appendingPathComponent("CodecBench")
                    UIApplication.shared.isIdleTimerDisabled = true
                    defer { UIApplication.shared.isIdleTimerDisabled = false }
                    do {
                        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                        let options = try Options(defaultFolder: folder)
                        status = try await Task.detached { try await run(options) }.value
                        print(status)
                    } catch {
                        status = error.localizedDescription
                        print("CODEC BENCH ERROR: \(error.localizedDescription)")
                    }
                }
        }
    }
}
#else
@main
struct CodecBenchCLI {
    static func main() async throws {
        let folder = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        try await print(run(Options(defaultFolder: folder)))
    }
}
#endif
