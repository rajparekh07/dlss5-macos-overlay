// Added for the macOS overlay: the matrix-unit kernels against the kernels they stand in for.
import Foundation
import MLX
import XCTest

@testable import DLSSMLX

final class NeuralRenderingMatrixKernelTests: XCTestCase {
  private func normal(_ shape: [Int], scale: Float) -> MLXArray {
    (MLXRandom.normal(shape) * scale).asType(.float16)
  }

  private func difference(_ a: MLXArray, _ b: MLXArray) -> (mean: Float, equal: Float) {
    let delta = abs(a.asType(.float32) - b.asType(.float32))
    return (delta.mean().item(Float.self), (delta .== 0).asType(.float32).mean().item(Float.self))
  }

  func testMatrixE4M3PublicationIsBitExactForEveryHalf() throws {
    typealias Ops = NeuralRenderingTransformerOperations
    let header = Ops.e4m3ReferenceMetalHeaderText + "\n" + Ops.e4m3MatrixFunctionsText
    let kernel = MLXFast.metalKernel(
      name: "mlxdlss_test_matrix_e4m3_exhaustive", inputNames: ["input"], outputNames: ["mismatch"],
      source: #"""
        const uint i = thread_position_in_grid.x;
        if (i >= 65536) { return; }
        const half h = as_type<half>(ushort(input[i]));
        const ushort reference = as_type<ushort>(half(float(mlxdlss_e4m3(float(h)))));
        uint result = uint(as_type<ushort>(mlxdlss_e4m3_half(h)) != reference);
        const half4 four = mlxdlss_e4m3_half(half4(h, -h, h, h));
        result += 2u * uint(as_type<ushort>(four.x) != reference);
        // The unit variant covers non-negative values up to 448 (and no NaN).
        if ((i & 0x8000u) == 0u && h <= 448.0h) {
          result += 4u * uint(as_type<ushort>(mlxdlss_e4m3_unit(h)) != reference);
          result += 8u * uint(as_type<ushort>(mlxdlss_e4m3_unit(half4(h)).w) != reference);
        }
        mismatch[i] = result;
        """#,
      header: header)
    let input = MLXArray((0..<65536).map { UInt32($0) })
    let out = kernel([input], grid: (65536, 1, 1), threadGroup: (256, 1, 1), outputShapes: [[65536]],
      outputDTypes: [.uint32])[0]
    eval(out)
    let values = out.asArray(UInt32.self)
    let bad = values.enumerated().filter { $0.element != 0 }
    XCTAssertTrue(bad.isEmpty, "mismatches at \(bad.prefix(8).map { (String($0.offset, radix: 16), $0.element) })")
  }

  func testWindowBlockMatchesTheSIMDGroupKernelToRounding() throws {
    try XCTSkipUnless(NeuralRenderingMatrixWindowBlock.isSupported, "needs a GPU with matrix units")
    MLXRandom.seed(3)
    let expansion = normal([32, 128], scale: 0.2), projection = normal([128, 32], scale: 0.2)
    let qkv = normal([32, 96], scale: 0.2), output = normal([32, 32], scale: 0.2)
    let feedForwardCosine = MLXRandom.uniform(low: 0.5, high: 1.0, [32]).asType(.float16)
    let attentionCosine = MLXRandom.uniform(low: 0.5, high: 1.0, [32]).asType(.float16)
    let scale = MLXArray([Float(3)]).asType(.float16), bias = normal([1, 64, 64], scale: 0.3)
    // Whole windows, ragged edges, and both shifted origins.
    for (height, width, origin, publish) in [
      (16, 24, NeuralRenderingWindowOrigin.zero, true), (19, 13, NeuralRenderingWindowOrigin(y: -4, x: 0), false),
      (40, 33, NeuralRenderingWindowOrigin(y: -4, x: -4), true),
    ] {
      let input = normal([1, height, width, 32], scale: 0.5)
      let reference = NeuralRenderingFusedWindowBlock.apply(input, expansionWeight: expansion,
        feedForwardProjectionWeight: projection, feedForwardCosine: feedForwardCosine, qkvWeight: qkv,
        attentionScale: scale, attentionBias: bias, attentionProjectionWeight: output,
        attentionCosine: attentionCosine, windowOrigin: origin, publish: publish)
      let weights = NeuralRenderingMatrixWindowBlock.Weights(expansion: expansion, feedForwardProjection: projection,
        feedForwardCosine: feedForwardCosine, qkv: qkv, attentionScale: scale, attentionBias: bias,
        attentionProjection: output, attentionCosine: attentionCosine, windowOrigin: origin)
      let matrix = NeuralRenderingMatrixWindowBlock.apply(input, weights: weights, publish: publish)
      XCTAssertEqual(matrix.shape, reference.shape)
      XCTAssertTrue(all(isFinite(matrix)).item(Bool.self))
      let scaleOfValues = abs(reference.asType(.float32)).mean().item(Float.self)
      // The products are rounded once instead of in eight-wide half steps: values move by a rounding step.
      XCTAssertLessThan(difference(matrix, reference).mean, 0.02 * scaleOfValues, "\(height)x\(width)")
    }
  }

  func testEndBlocksMatchTheSeparatePasses() throws {
    try XCTSkipUnless(NeuralRenderingMatrixWindowBlock.isSupported, "needs a GPU with matrix units")
    MLXRandom.seed(11)
    func weights(_ origin: NeuralRenderingWindowOrigin) -> NeuralRenderingMatrixWindowBlock.Weights {
      NeuralRenderingMatrixWindowBlock.Weights(expansion: normal([32, 128], scale: 0.2),
        feedForwardProjection: normal([128, 32], scale: 0.2),
        feedForwardCosine: MLXRandom.uniform(low: 0.5, high: 1.0, [32]).asType(.float16), qkv: normal([32, 96], scale: 0.2),
        attentionScale: MLXArray([Float(3)]).asType(.float16), attentionBias: normal([1, 64, 64], scale: 0.3),
        attentionProjection: normal([32, 32], scale: 0.2),
        attentionCosine: MLXRandom.uniform(low: 0.5, high: 1.0, [32]).asType(.float16), windowOrigin: origin)
    }
    // Block 0: adapter, block, publication and pool against the same steps one by one.
    for (height, width) in [(16, 24), (22, 14)] {
      let stem = weights(.zero)
      let features = normal([1, height, width, 16], scale: 0.5), adapter = normal([16, 32], scale: 0.3)
      let block = NeuralRenderingMatrixWindowBlock.apply(matmul(features, adapter), weights: stem, publish: false)
      let separate = NeuralRenderingFusedGlue.publishAndPool(block, emitFull: true)
      let fused = NeuralRenderingMatrixWindowBlock.applyStem(features: features, adapter: adapter, weights: stem)
      XCTAssertGreaterThan(difference(fused.full, separate.full).equal, 0.999, "full \(height)x\(width)")
      XCTAssertGreaterThan(difference(fused.pooled, separate.pooled).equal, 0.999, "pooled \(height)x\(width)")
    }
    // Block 4: block, pool, publication, projection and publication against the same steps one by one.
    for (height, width, origin) in [(16, 24, NeuralRenderingWindowOrigin.zero), (22, 14, NeuralRenderingWindowOrigin(y: -4, x: 0)),
      (18, 20, NeuralRenderingWindowOrigin(y: -4, x: -4))] {
      let down = weights(origin)
      let input = normal([1, height, width, 32], scale: 0.5), projection = normal([32, 64], scale: 0.2)
      let block = NeuralRenderingMatrixWindowBlock.apply(input, weights: down, publish: false)
      let pooled = NeuralRenderingFusedGlue.publishAndPool(block, emitFull: false).pooled
      let separate = NeuralRenderingTransformerOperations.e4m3RoundTrip(matmul(pooled, projection))
      let fused = NeuralRenderingMatrixWindowBlock.applyDownsample(input, weights: down, projection: projection)
      XCTAssertEqual(fused.shape, separate.shape)
      // The projection's float sums may round the other way than MLX's GEMM on a rare value.
      XCTAssertGreaterThan(difference(fused, separate).equal, 0.99, "downsample \(height)x\(width)")
    }
    // Block 66: published merge and block against the same steps one by one.
    for (height, width, origin) in [(16, 24, NeuralRenderingWindowOrigin.zero), (21, 13, NeuralRenderingWindowOrigin(y: 0, x: -4))] {
      let up = weights(origin)
      let low = normal([1, (height + 1) / 2, (width + 1) / 2, 32], scale: 0.5), skip = normal([1, height, width, 32], scale: 0.5)
      let sine = MLXRandom.uniform(low: 0.3, high: 0.9, [32]).asType(.float16)
      let merged = NeuralRenderingFusedGlue.upsampleMerge(low: low, skip: skip, lowScale: nil, skipScale: sine, publish: true)
      let separate = NeuralRenderingMatrixWindowBlock.apply(merged, weights: up, publish: true)
      let fused = NeuralRenderingMatrixWindowBlock.applyUpsampled(low: low, skip: skip, skipScale: sine, weights: up, publish: true)
      XCTAssertGreaterThan(difference(fused, separate).equal, 0.999, "upsample \(height)x\(width)")
    }
    // Block 70: merge, block and head against the same steps one by one.
    for (height, width, origin) in [(16, 24, NeuralRenderingWindowOrigin.zero), (22, 14, NeuralRenderingWindowOrigin(y: -4, x: -4))] {
      let post = weights(origin)
      let low = normal([1, (height + 1) / 2, (width + 1) / 2, 32], scale: 0.5), skip = normal([1, height, width, 32], scale: 0.5)
      let sine = MLXRandom.uniform(low: 0.3, high: 0.9, [32]).asType(.float16)
      let cosine = MLXRandom.uniform(low: 0.3, high: 0.9, [32]).asType(.float16)
      let head = normal([32, 8], scale: 0.3)
      let merged = NeuralRenderingFusedGlue.upsampleMerge(low: low, skip: skip, lowScale: sine, skipScale: cosine, publish: false)
      let features = NeuralRenderingMatrixWindowBlock.apply(merged, weights: post, publish: false)
      let projected = matmul(features, head)
      let separate = projected[0..., 0..., 0..., 0..<4] + projected[0..., 0..., 0..., 4..<8]
      let fused = NeuralRenderingMatrixWindowBlock.applyPost(low: low, skip: skip, lowScale: sine, skipScale: cosine,
        head: head, weights: post)
      XCTAssertEqual(fused.shape, separate.shape)
      // Half products summed in a different order: equal to a rounding step.
      XCTAssertLessThan(difference(fused, separate).mean, 0.002, "\(height)x\(width)")
    }
  }

  func testBranchedFeedForwardMatchesTheGEMMPath() throws {
    try XCTSkipUnless(NeuralRenderingMatrixWindowBlock.isSupported, "needs a GPU with matrix units")
    MLXRandom.seed(5)
    for (channels, height, width) in [(64, 16, 24), (128, 9, 13), (256, 8, 9)] {
      let groups = channels / 32
      let expansion = normal([groups, 4, groups, 32, 32], scale: 0.1), branch = normal([groups, 4, 32, 32], scale: 0.2)
      let output = normal([channels, channels], scale: 0.1)
      let cosine = MLXRandom.uniform(low: 0.5, high: 1.0, [channels]).asType(.float16)
      let input = normal([1, height, width, channels], scale: 0.5)
      let dense = NeuralRenderingTransformerOperations.denseExpansionWeight(expansion)
      let reference = NeuralRenderingFusedWindowAttention.cosineResidual(skip: input,
        branch: NeuralRenderingTransformerOperations.denseBranchedFeedForward(input, denseExpansionWeight: dense,
          groupedProjectionWeight: NeuralRenderingTransformerOperations.groupedProjectionWeight(branch),
          outputProjectionWeight: output), cosine: cosine, publish: true)
      let matrix = NeuralRenderingMatrixFeedForward.apply(input, denseExpansionWeight: dense,
        groupedProjection: branch.reshaped([groups, 128, 32]), outputProjectionWeight: output, cosine: cosine)
      XCTAssertEqual(matrix.shape, reference.shape)
      // Both accumulate in float; a different summation order moves a rare value across an E4M3 boundary.
      XCTAssertGreaterThan(difference(matrix, reference).equal, 0.99, "\(channels) channels")
    }
  }

  func testFusedAttentionBlockMatchesTheSeparatePasses() throws {
    try XCTSkipUnless(NeuralRenderingMatrixWindowBlock.isSupported, "needs a GPU with matrix units")
    MLXRandom.seed(13)
    for heads in NeuralRenderingMatrixWindowAttention.blockHeadCounts.sorted() {
      let channels = heads * 32
      for (height, width, origin, publish) in [
        (16, 24, NeuralRenderingWindowOrigin.zero, true), (19, 13, NeuralRenderingWindowOrigin(y: -4, x: -4), true),
        (11, 20, NeuralRenderingWindowOrigin(y: 0, x: -4), false), (40, 33, NeuralRenderingWindowOrigin(y: -4, x: 0), true),
        (18, 22, NeuralRenderingWindowOrigin(y: -4, x: -4), true),
      ] {
        // The block input is a published tensor.
        let input = NeuralRenderingTransformerOperations.e4m3RoundTrip(normal([1, height, width, channels], scale: 0.5))
        let qkv = normal([channels, channels * 3], scale: 0.15), projection = normal([channels, channels], scale: 0.15)
        let scale = MLXRandom.uniform(low: 2.0, high: 4.0, [heads]).asType(.float16), bias = normal([heads, 64, 64], scale: 0.3)
        let cosine = MLXRandom.uniform(low: 0.5, high: 1.0, [channels]).asType(.float16)
        let attended = NeuralRenderingMatrixWindowAttention.apply(qkv: matmul(input, qkv), attentionScale: scale,
          attentionBias: bias, headCount: heads, windowOrigin: origin)
        let separate = NeuralRenderingFusedWindowAttention.cosineResidual(skip: input,
          branch: matmul(attended, projection), cosine: cosine, publish: publish)
        let fused = NeuralRenderingMatrixWindowAttention.applyBlock(input,
          headMajorQKVWeight: NeuralRenderingMatrixWindowAttention.headMajorQKVWeight(qkv, headCount: heads),
          attentionScale: scale, attentionBias: bias, projectionWeight: projection, cosine: cosine,
          headCount: heads, windowOrigin: origin, publish: publish)
        XCTAssertEqual(fused.shape, separate.shape)
        let (mean, equal) = difference(fused, separate)
        let scaleOfValues = abs(separate.asType(.float32)).mean().item(Float.self)
        // Float accumulation in both (bit-identical on these inputs); allow a rare value to round the other way.
        XCTAssertGreaterThan(equal, 0.98, "\(heads) heads \(height)x\(width)")
        XCTAssertLessThan(mean, 0.002 * scaleOfValues, "\(heads) heads \(height)x\(width)")
        // The downsample transition: pool, publication, projection, publication.
        guard height.isMultiple(of: 2), width.isMultiple(of: 2) else { continue }
        let downWeight = normal([channels, channels * 2], scale: 0.1)
        let unpublished = NeuralRenderingMatrixWindowAttention.applyBlock(input,
          headMajorQKVWeight: NeuralRenderingMatrixWindowAttention.headMajorQKVWeight(qkv, headCount: heads),
          attentionScale: scale, attentionBias: bias, projectionWeight: projection, cosine: cosine,
          headCount: heads, windowOrigin: origin, publish: false)
        let pooled = NeuralRenderingFusedGlue.publishAndPool(unpublished, emitFull: false).pooled
        let separateDown = NeuralRenderingTransformerOperations.e4m3RoundTrip(matmul(pooled, downWeight))
        let fusedDown = NeuralRenderingMatrixWindowAttention.applyBlock(input,
          headMajorQKVWeight: NeuralRenderingMatrixWindowAttention.headMajorQKVWeight(qkv, headCount: heads),
          attentionScale: scale, attentionBias: bias, projectionWeight: projection, cosine: cosine,
          headCount: heads, windowOrigin: origin, publish: false, downsampleWeight: downWeight)
        XCTAssertEqual(fusedDown.shape, separateDown.shape)
        XCTAssertGreaterThan(difference(fusedDown, separateDown).equal, 0.99, "downsample \(heads) heads \(height)x\(width)")
      }
    }
  }

  func testSplitFeedForwardMatchesThePerOperationPath() throws {
    try XCTSkipUnless(NeuralRenderingMatrixWindowBlock.isSupported, "needs a GPU with matrix units")
    let previous = NeuralRenderingMatrixWindowBlock.isEnabled
    NeuralRenderingMatrixWindowBlock.isEnabled = true
    defer { NeuralRenderingMatrixWindowBlock.isEnabled = previous }
    MLXRandom.seed(17)
    typealias Ops = NeuralRenderingTransformerOperations
    for (height, width) in [(4, 4), (5, 7), (9, 12)] {
      let input = Ops.e4m3RoundTrip(normal([1, height, width, 512], scale: 0.5))
      let first = normal([512, 512], scale: 0.05), expand = normal([8, 64, 256], scale: 0.15)
      let project = normal([8, 256, 64], scale: 0.08), output = normal([512, 512], scale: 0.05)
      let cosine = MLXRandom.uniform(low: 0.5, high: 1.0, [512]).asType(.float16)
      let separate = Ops.cosineResidual(skip: input,
        branch: matmul(Ops.splitGroupFeedForward(input, firstProjectionWeight: first, expandWeight: expand,
          projectWeight: project), output), cosine: cosine)
      let fused = NeuralRenderingMatrixSplitFeedForward.apply(input, firstProjection: first, expand: expand,
        project: project, outputProjection: output, cosine: cosine)
      XCTAssertEqual(fused.shape, separate.shape)
      // Float accumulation in both; a different summation order may round a rare value the other way.
      XCTAssertGreaterThan(difference(fused, separate).equal, 0.99, "\(height)x\(width)")
    }
  }

  func testWindowAttentionMatchesTheSIMDGroupKernel() throws {
    try XCTSkipUnless(NeuralRenderingMatrixWindowBlock.isSupported, "needs a GPU with matrix units")
    MLXRandom.seed(9)
    for (heads, height, width, origin) in [
      (2, 16, 24, NeuralRenderingWindowOrigin.zero), (4, 19, 13, NeuralRenderingWindowOrigin(y: -4, x: -4)),
      (8, 11, 20, NeuralRenderingWindowOrigin(y: 0, x: -4)),
    ] {
      let qkv = normal([1, height, width, heads * 96], scale: 0.5)
      let scale = MLXRandom.uniform(low: 2.0, high: 4.0, [heads]).asType(.float16), bias = normal([heads, 64, 64], scale: 0.3)
      let reference = NeuralRenderingFusedWindowAttention.apply(qkv: qkv, attentionScale: scale, attentionBias: bias,
        headCount: heads, windowOrigin: origin)
      let matrix = NeuralRenderingMatrixWindowAttention.apply(qkv: qkv, attentionScale: scale, attentionBias: bias,
        headCount: heads, windowOrigin: origin)
      // Float accumulation in both; the summation order differs, so a value in tens of thousands may round the other way.
      XCTAssertGreaterThan(difference(matrix, reference).equal, 0.9995, "\(heads) heads")
    }
  }
}
