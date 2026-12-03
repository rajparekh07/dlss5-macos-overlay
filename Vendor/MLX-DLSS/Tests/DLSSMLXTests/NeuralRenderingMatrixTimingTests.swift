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
        guard heads > 1, environment["MLXDLSS_MATRIX_TIMING_SPLIT"] == "1" else { continue }
        // The multi-head block's passes one by one.
        let prefix = "block\(index).layer0"
        let qkv = try weights.required("\(prefix).qkv_weight"), projection = try weights.required("\(prefix).projection_weight")
        let scaleWeight = try weights.required("\(prefix).attn_scale")
        let bias = NeuralRenderingAttentionBiasLayout.recoverFragmentSwizzle(try weights.required("\(prefix).attn_bias"))
        let cosine = try weights.required("\(prefix).attn_cos_skip")
        let dense = NeuralRenderingTransformerOperations.denseExpansionWeight(try weights.required("\(prefix).ffn_expand_weight"))
        let grouped = try weights.required("\(prefix).ffn_branch_projection_weight").reshaped([channels / 32, 128, 32])
        let outputProjection = try weights.required("\(prefix).ffn_output_projection_weight")
        let ffnCosine = try weights.required("\(prefix).ffn_cos_skip")
        let origin = NeuralRenderingGraphContract.windowOrigin(for: index)
        let projected = matmul(input, qkv), attended = NeuralRenderingMatrixWindowAttention.apply(qkv: projected,
          attentionScale: scaleWeight, attentionBias: bias, headCount: heads, windowOrigin: origin)
        eval(projected, attended)
        let tag = "\(channels)ch \(height / scale)x\(width / scale)"
        report("  feed-forward kernel \(tag)", milliseconds({
          var value = input
          for _ in 0..<chain { value = NeuralRenderingMatrixFeedForward.apply(value, denseExpansionWeight: dense,
            groupedProjection: grouped, outputProjectionWeight: outputProjection, cosine: ffnCosine) }
          return value
        }), per: chain)
        report("  qkv GEMM \(tag)", milliseconds({
          var sum = MLXArray(Float16(0))
          for _ in 0..<chain { sum = sum + matmul(input + sum, qkv)[0, 0, 0, 0] }
          return sum
        }), per: chain)
        report("  attention core \(tag)", milliseconds({
          var sum = MLXArray(Float16(0))
          for _ in 0..<chain { sum = sum + NeuralRenderingMatrixWindowAttention.apply(qkv: projected + sum,
            attentionScale: scaleWeight, attentionBias: bias, headCount: heads, windowOrigin: origin)[0, 0, 0, 0] }
          return sum
        }), per: chain)
        report("  output GEMM + residual \(tag)", milliseconds({
          var value = input
          for _ in 0..<chain { value = NeuralRenderingFusedWindowAttention.cosineResidual(skip: value,
            branch: matmul(attended, projection), cosine: cosine, publish: true) }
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

/// Scratch probes of matrix-unit throughput against threadgroup memory use.
final class NeuralRenderingMatrixProbeTests: XCTestCase {
  private static let probe = MLXFast.metalKernel(
    name: "mlxdlss_probe_ffn",
    inputNames: ["input", "expansion", "projection"],
    outputNames: ["output"],
    source: #"""
      using namespace mpp::tensor_ops;
      typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> window_matrix;
      typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> weight_matrix;
      threadgroup half4 arena4[ARENA / 4];
      threadgroup half* X = (threadgroup half*)arena4;
      threadgroup half* H = X + 2048;
      const uint tid = thread_position_in_threadgroup.x;
      const device half4* input4 = (const device half4*)input;
      const uint window = threadgroup_position_in_grid.x;
      for (uint i = tid; i < 512; i += 128) { ((threadgroup half4*)X)[i] = input4[window * 512 + i]; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint rep = 0; rep < REPS; ++rep) {
      for (uint chunk = 0; chunk < 128 / CHUNK; ++chunk) {
        constexpr auto descriptor = matmul2d_descriptor(64, CHUNK, 32);
        matmul2d<descriptor, metal::execution_simdgroups<4>> product;
        window_matrix left(X, dextents<int32_t, 2>(32, 64));
        const array<int32_t, 2> strides = {1, 128};
        weight_matrix right((device half*)expansion + chunk * CHUNK, dextents<int32_t, 2>(CHUNK, 32), strides);
        auto hidden = product.template get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
        for (ushort i = 0; i < hidden.get_capacity(); ++i) { hidden[i] = 0.0h; }
        product.run(left, right, hidden);
        for (ushort i = 0; i < hidden.get_capacity(); ++i) { hidden[i] = hidden[i] * 0.5h; }
        window_matrix store(H + chunk * CHUNK, dextents<int32_t, 2>(CHUNK, 64), array<int32_t, 2>{1, 128});
        hidden.store(store);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      device half4* output4 = (device half4*)output;
      for (uint i = tid; i < 512; i += 128) { output4[window * 512 + i] = ((threadgroup half4*)H)[i]; }
      """#,
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n")

  func testProbeOccupancy() throws {
    guard ProcessInfo.processInfo.environment["MLXDLSS_MATRIX_PROBE"] == "1" else { throw XCTSkip("MLXDLSS_MATRIX_PROBE=1") }
    let windows = 8160
    let input = (MLXRandom.normal([windows * 64, 32]) * 0.5).asType(.float16)
    let expansion = (MLXRandom.normal([32, 128]) * 0.2).asType(.float16)
    let projection = (MLXRandom.normal([128, 32]) * 0.2).asType(.float16)
    eval(input, expansion, projection)
    for (arena, chunk, reps) in [(16384, 128, 1), (16384, 128, 4), (12288, 128, 4), (10240, 128, 4), (16384, 64, 4), (16384, 32, 4)] {
      // ARENA halfs; H needs 2048 + 8192 = 10240.
      var best = Double.infinity
      for _ in 0..<7 {
        let clock = ContinuousClock(); let start = clock.now
        var outs = [MLXArray]()
        for _ in 0..<8 {
          outs.append(Self.probe([input, expansion, projection],
            template: [("ARENA", arena), ("CHUNK", chunk), ("REPS", reps)],
            grid: (windows * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[windows * 64, 32]], outputDTypes: [.float16])[0])
        }
        eval(outs)
        let d = start.duration(to: clock.now)
        best = min(best, (Double(d.components.seconds) * 1000 + Double(d.components.attoseconds) / 1e15) / 8)
      }
      print(String(format: "matrix-timing probe arena %d halfs chunk %d reps %d: min %.3f ms", arena, chunk, reps, best))
    }
  }
}
