import CryptoKit
import Foundation
import SwiftUI
import UIKit

private struct Case: Codable {
    let id: String
    let language: String
    let text: String
    let text_sha256: String
}

private struct Input: Codable {
    let cases: [Case]
    let references: [String: String]
}

private struct Chunk: Codable {
    let arrivedMs: Double
    let samples: Int
}

private struct Measurement: Codable {
    let fixture: Case
    let repeatIndex: Int
    let stats: SynthesisStats
    let elapsedMs: Double
    let chunks: [Chunk]
    let estimatedFirstAudibleMs: Double?
    let thermalState: Int
    let wave: String
    let sha256: String
}

private struct Run: Codable {
    let backend: String
    let modelRevision: String
    let systemVersion: String
    let loadMs: Double
    let seed: UInt32
    let references: [String: String]
    let enrollments: [String: VoicePreset]
    var measurements: [Measurement]
}

private final class Delivery: @unchecked Sendable {
    let dispatch = ProcessInfo.processInfo.systemUptime
    var chunks = [Chunk]()
    var samples = 0

    func accept(_ pcm: [Float]) {
        samples += pcm.count
        let elapsedMs = (ProcessInfo.processInfo.systemUptime - dispatch) * 1_000
        chunks.append(Chunk(arrivedMs: elapsedMs, samples: samples))
    }

    func firstAudibleMs(_ pcm: [Float]) -> Double? {
        let window = ZonosEngine.sampleRate / 50
        let threshold: Float = 0.00003162
        var firstSignal: Int?
        for start in stride(from: 0, to: pcm.count - window, by: window) {
            let power = pcm[start..<(start+window)].reduce(0) { $0 + $1 * $1 }
            if power / Float(window) >= threshold {
                firstSignal = start
                break
            }
        }
        guard let firstSignal else { return nil }
        var received = 0
        var startMs = 0.0
        for chunk in chunks {
            startMs = max(startMs, chunk.arrivedMs - Double(received) * 1_000 / Double(ZonosEngine.sampleRate))
            received = chunk.samples
        }
        return startMs + Double(firstSignal) * 1_000 / Double(ZonosEngine.sampleRate)
    }
}

private func hexSHA(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

@main struct MetalBench: App {
    @State private var status = "Ready"
    @State private var ran = false

    var body: some Scene {
        WindowGroup {
            VStack(spacing: 16) {
                Text("ZONOS3 benchmark").font(.headline)
                Text(status).monospaced().textSelection(.enabled)
            }.padding().task {
                guard !ran else { return }
                ran = true
                await run()
            }
        }
    }

    @MainActor private func run() async {
        UIApplication.shared.isIdleTimerDisabled = true
        defer { UIApplication.shared.isIdleTimerDisabled = false }

        let docs = URL.documentsDirectory
        let results = docs.appending(path: "BenchResults")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]

        do {
            try FileManager.default.createDirectory(at: results, withIntermediateDirectories: true)
            guard let url = Bundle.main.url(forResource: "Cases", withExtension: "json") else {
                throw ZonosError("Benchmark inputs missing")
            }
            let input = try JSONDecoder().decode(Input.self, from: Data(contentsOf: url))
            let engine = try ZonosEngine(modelsDirectory: docs)
            guard engine.modelsPresent else {
                throw ZonosError("Copy the three verified GGUF files to this app’s Documents folder")
            }
            status = "Validating and loading Metal models"
            let loadMs = try await engine.prepare()

            var presets: [String: VoicePreset] = [:]
            for (language, hash) in input.references.sorted(by: { $0.key < $1.key }) {
                status = "Encoding Luna \(language)"
                guard let ref = Bundle.main.url(forResource: "luna-\(language)", withExtension: "wav"),
                      try hexSHA(Data(contentsOf: ref)) == hash else {
                    throw ZonosError("Reference hash mismatch for \(language)")
                }
                presets[language] = try await engine.registerVoice(from: ref)
            }

            let seed: UInt32 = 20_261_104
            var run = Run(backend: ZonosEngine.usesMetal ? "ggml-metal" : "ggml-cpu",
                          modelRevision: engine.modelRevision, systemVersion: UIDevice.current.systemVersion,
                          loadMs: loadMs, seed: seed, references: input.references, enrollments: presets,
                          measurements: [])

            for fixture in input.cases where fixture.id.hasSuffix("-card") {
                status = "Warm-up \(fixture.id)"
                _ = try await engine.synthesize(
                    SynthesisRequest(text: fixture.text, language: fixture.language, seed: seed),
                    voice: presets[fixture.language]
                )
            }

            let selected = ProcessInfo.processInfo.environment["BENCH_CASES"]?.split(separator: ",").map(String.init)
            let rounds = Int(ProcessInfo.processInfo.environment["BENCH_ROUNDS"] ?? "3") ?? 3
            let selectedCases = input.cases.filter { selected?.contains($0.id) ?? true }
            guard !selectedCases.isEmpty, (1...10).contains(rounds) else { throw ZonosError("Invalid benchmark setup") }

            for index in 1...rounds {
                let order = index.isMultiple(of: 2) ? Array(selectedCases.reversed()) : selectedCases
                for fixture in order {
                    guard hexSHA(Data(fixture.text.utf8)) == fixture.text_sha256 else {
                        throw ZonosError("Text hash mismatch for \(fixture.id)")
                    }
                    status = "\(fixture.id) · \(index)/\(rounds)"
                    let thermal = ProcessInfo.processInfo.thermalState.rawValue
                    let request = SynthesisRequest(text: fixture.text, language: fixture.language, seed: seed)
                    let delivery = Delivery()
                    let output = try await engine.synthesize(request, voice: presets[fixture.language]) { delivery.accept($0) }
                    let elapsed = (ProcessInfo.processInfo.systemUptime - delivery.dispatch) * 1_000
                    let wav = output.wav()
                    let filename = "\(fixture.id)-r\(index).wav"
                    try wav.write(to: results.appending(path: filename), options: .atomic)
                    let entry = Measurement(fixture: fixture, repeatIndex: index, stats: output.stats,
                                            elapsedMs: elapsed, chunks: delivery.chunks,
                                            estimatedFirstAudibleMs: delivery.firstAudibleMs(output.samples),
                                            thermalState: thermal, wave: filename, sha256: hexSHA(wav))
                    run.measurements.append(entry)
                    try encoder.encode(run).write(to: results.appending(path: "measurements.json"), options: .atomic)
                    print("ZONOS_BENCH \(fixture.id) run \(index) first \(output.stats.firstPCMms) ms complete \(output.stats.synthesisMs) ms")
                }
            }
            await engine.release()
            try Data("complete".utf8).write(to: results.appending(path: "status.txt"), options: .atomic)
            status = "Finished · \(run.measurements.count) samples"
        } catch {
            status = error.localizedDescription
            try? Data(status.utf8).write(to: results.appending(path: "status.txt"), options: .atomic)
            print("ZONOS_BENCH_FAILED \(error)")
        }
    }
}
