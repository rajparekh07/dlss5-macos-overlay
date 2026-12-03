// Added for the macOS overlay: opt-in timings of the matrix-unit path on the real weights.
import Foundation
import MLX
import XCTest

@testable import DLSSMLX

/// `MLXDLSS_MATRIX_TIMING=1 MLXDLSS_LOGICAL_WEIGHTS=…/dlssnr-weights-logical.safetensors`
/// (optionally `MLXDLSS_MATRIX_TIMING_SIZES=1088x1920,…`): the whole network with
/// the matrix-unit kernels, and each block family at the extent it runs at.
/// Block timings chain several applications in one evaluation, so launch and
/// synchronisation costs are spread over them. Diagnostics only; no assertions.
final class NeuralRenderingMatrixTimingTests: XCTestCase {
  private var environment: [String: String] { ProcessInfo.processInfo.environment }

  private func milliseconds(_ body: () -> MLXArray, warm: Int = 2, runs: Int = 7) -> (min: Double, median: Double) {
    for _ in 0..<warm { eval(Device.withDefaultDevice(.gpu) { body() }) }
    var samples = [Double]()
    for _ in 0..<runs {
      let clock = ContinuousClock(); let start = clock.now
      eval(Device.withDefaultDevice(.gpu) { body() })
      let d = start.duration(to: clock.now)
      samples.append(Double(d.components.seconds) * 1000 + Double(d.components.attoseconds) / 1e15)
    }
    samples.sort()
    return (samples[0], samples[samples.count / 2])
  }

  private func report(_ label: String, _ t: (min: Double, median: Double), per: Int = 1) {
    print(String(format: "matrix-timing %@: min %.3f ms, median %.3f ms", label, t.min / Double(per), t.median / Double(per)))
  }

  private func sizes() -> [(Int, Int)] {
    (environment["MLXDLSS_MATRIX_TIMING_SIZES"] ?? "1088x1920").split(separator: ",").map {
      let parts = $0.split(separator: "x").compactMap { Int($0) }
      return (parts[0], parts[1])
    }
  }

  private func weights() throws -> ValidatedWeights {
    guard environment["MLXDLSS_MATRIX_TIMING"] == "1", let path = environment["MLXDLSS_LOGICAL_WEIGHTS"] else {
      throw XCTSkip("set MLXDLSS_MATRIX_TIMING=1 and MLXDLSS_LOGICAL_WEIGHTS")
    }
    try XCTSkipUnless(NeuralRenderingMatrixWindowBlock.isSupported, "needs a GPU with matrix units")
    return ValidatedWeights(arrays: try loadArrays(url: URL(fileURLWithPath: path), stream: .cpu)).cast(to: .float16)
  }

  private func features(_ height: Int, _ width: Int, channels: Int, seed: UInt64 = 1) -> MLXArray {
    MLXRandom.seed(seed)
    let value = (MLXRandom.normal([1, height, width, channels]) * 0.5).asType(.float16)
    eval(value)
    return value
  }

  func testWholeNetwork() throws {
    let weights = try weights()
    let previous = NeuralRenderingMatrixWindowBlock.isEnabled
    NeuralRenderingMatrixWindowBlock.isEnabled = true
    defer { NeuralRenderingMatrixWindowBlock.isEnabled = previous }
    let model = try NeuralRenderingTransformerModel(weights: weights, compileBlocks: true)
    for (height, width) in sizes() {
      let input = features(height, width, channels: 16)
      report("network \(height)x\(width)", milliseconds({ model(input) }, warm: 3, runs: Int(environment["MLXDLSS_MATRIX_TIMING_RUNS"] ?? "9") ?? 9))
    }
  }

  /// `MLXDLSS_MATRIX_DUMP=DIR`: the network output (float32, raw) for a fixed input
  /// with the matrix-unit kernels (`matrix-HxW.f32`) and the reference kernels
  /// (`reference-HxW.f32`), for comparing builds.
  func testDumpNetworkOutput() throws {
    let weights = try weights()
    guard let directory = environment["MLXDLSS_MATRIX_DUMP"] else { throw XCTSkip("set MLXDLSS_MATRIX_DUMP") }
    let previous = NeuralRenderingMatrixWindowBlock.isEnabled
    defer { NeuralRenderingMatrixWindowBlock.isEnabled = previous }
    let model = try NeuralRenderingTransformerModel(weights: weights, compileBlocks: true)
    for (height, width) in sizes() {
      MLXRandom.seed(42)
      // Smooth colour-like structure plus noise channels, in the range the adapter sees.
      let ramp = MLXArray(0..<(height * width)).asType(.float32).reshaped([1, height, width, 1])
      let smooth = sin(ramp * MLXArray(Float(0.0007)) + MLXArray((0..<16).map { Float($0) }).reshaped([1, 1, 1, 16]))
      let input = (smooth * 0.6 + MLXRandom.normal([1, height, width, 16]) * 0.15).asType(.float16)
      eval(input)
      for (name, matrix) in [("matrix", true), ("reference", false)] {
        NeuralRenderingMatrixWindowBlock.isEnabled = matrix
        let output = Device.withDefaultDevice(.gpu) { model(input) }.asType(.float32)
        eval(output)
        let data = output.asData(access: .copy).data
        try data.write(to: URL(fileURLWithPath: directory).appendingPathComponent("\(name)-\(height)x\(width).f32"))
        print("matrix-dump \(name) \(height)x\(width) shape \(output.shape)")
      }
    }
  }

  func testBlockFamilies() throws {
    let weights = try weights()
    let previous = NeuralRenderingMatrixWindowBlock.isEnabled
    NeuralRenderingMatrixWindowBlock.isEnabled = true
    defer { NeuralRenderingMatrixWindowBlock.isEnabled = previous }
    let chain = Int(environment["MLXDLSS_MATRIX_TIMING_CHAIN"] ?? "8") ?? 8
    for (height, width) in sizes() {
      let stem = try NeuralRenderingPreBlock(weights: weights, compileBlocks: true)
      let networkInput = features(height, width, channels: 16)
      report("stem (adapter, block 0, pool) \(height)x\(width)", milliseconds({
        var sum = MLXArray(Float16(0))
        for _ in 0..<chain { let out = stem.publishedAndPooled(networkInput)!; sum = sum + out.pooled[0, 0, 0, 0] }
        return sum
      }), per: chain)
      let post = try NeuralRenderingPostBlock(weights: weights, compileBlocks: true)
      let low = features(height / 2, width / 2, channels: 32, seed: 2), skip = features(height, width, channels: 32, seed: 3)
      report("post (merge, block 70, head) \(height)x\(width)", milliseconds({
        var sum = MLXArray(Float16(0))
        for _ in 0..<chain { sum = sum + post(low + sum, skip: skip)[0, 0, 0, 0] }
        return sum
      }), per: chain)
      for (index, channels, hidden, heads, scale) in [
        (1, 32, 128, 1, 2), (5, 64, 224, 2, 4), (9, 128, 384, 4, 8), (15, 256, 704, 8, 16),
      ] {
        let block = try NeuralRenderingWindowBlock(weights: weights, blockIndex: index, channels: channels,
          hiddenChannels: hidden, headCount: heads, compileBlock: true)
        let input = features(height / scale, width / scale, channels: channels, seed: UInt64(index))
        report("window block \(index) \(channels)ch \(height / scale)x\(width / scale)", milliseconds({
          var value = input
          for _ in 0..<chain { value = block(value) }
          return value
        }), per: chain)
      }
      for (index, channels, hidden, heads, scale) in [
        (4, 32, 128, 1, 2), (8, 64, 224, 2, 4), (14, 128, 384, 4, 8), (22, 256, 704, 8, 16),
      ] {
        let block = try NeuralRenderingDownsampleBlock(weights: weights, blockIndex: index, channels: channels,
          hiddenChannels: hidden, headCount: heads, compileBlocks: true)
        let input = features(height / scale, width / scale, channels: channels, seed: UInt64(index))
        report("downsample block \(index) \(channels)ch \(height / scale)x\(width / scale)", milliseconds({
          var sum = MLXArray(Float16(0))
          for _ in 0..<chain { sum = sum + block(input + sum)[0, 0, 0, 0] }
          return sum
        }), per: chain)
      }
    }
  }
}
