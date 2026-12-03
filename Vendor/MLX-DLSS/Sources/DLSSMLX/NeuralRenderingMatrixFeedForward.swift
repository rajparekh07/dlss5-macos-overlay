// Added for the macOS overlay: the multi-head blocks' feed-forward on Metal 4 tensor operations.
import Foundation
import MLX

/// The branched feed-forward of the 64-, 128- and 256-channel window blocks and
/// its residual, in one kernel on the GPU's matrix units.
///
/// A threadgroup owns a run of consecutive tokens. Per 32-channel group it
/// expands to that group's 128 hidden values, gates and publishes them in
/// registers, and projects them to the group's 32 outputs; the output
/// projection, the residual with the input and the E4M3 publication follow.
/// Hidden values never leave the threadgroup, where the per-operation path
/// writes and re-reads them (four times the input size) through device memory.
/// The products are rounded once, like the float-accumulating GEMMs they replace.
enum NeuralRenderingMatrixFeedForward {
  private static let kernel = MLXFast.metalKernel(
    name: "mlxdlss_matrix_branched_feed_forward",
    inputNames: ["input", "expansion", "projection", "outputProjection", "cosine", "params"],
    outputNames: ["output"],
    source: #"""
      using namespace mpp::tensor_ops;
      typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> local_matrix;
      typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> device_matrix;
      typedef metal::execution_simdgroups<SIMDGROUPS> scope;

      // Threadgroup memory: one group's hidden values (TOKENS×128; later a
      // 64-column slice of the output), then the projected values (TOKENS×CHANNELS).
      threadgroup half4 arena4[(TOKENS * 128 + TOKENS * CHANNELS) / 4];
      threadgroup half* hiddenStore = (threadgroup half*)arena4;
      threadgroup half4* hiddenStore4 = arena4;
      threadgroup half* projectedStore = hiddenStore + TOKENS * 128;
      const uint tid = thread_position_in_threadgroup.x;
      const uint threads = SIMDGROUPS * 32;
      const uint rows = params[0];
      // The last threadgroup overlaps the one before it instead of running past the end.
      const uint first = min(threadgroup_position_in_grid.x * TOKENS, rows - TOKENS);
      device half* tokens = (device half*)input + first * CHANNELS;
      const device half4* tokens4 = (const device half4*)input + first * (CHANNELS / 4);
      const device half4* cosine4 = (const device half4*)cosine;
      device half4* output4 = (device half4*)output + first * (CHANNELS / 4);
      const array<int32_t, 2> expansionStrides = {1, 4 * CHANNELS};
      const array<int32_t, 2> channelStrides = {1, CHANNELS};

      for (uint group = 0; group < CHANNELS / 32; ++group) {
        {
          constexpr auto descriptor = matmul2d_descriptor(TOKENS, 128, CHANNELS);
          matmul2d<descriptor, scope> product;
          device_matrix left(tokens, dextents<int32_t, 2>(CHANNELS, TOKENS));
          device_matrix right((device half*)expansion + group * 128, dextents<int32_t, 2>(128, CHANNELS), expansionStrides);
          auto hidden = product.template get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
          for (ushort i = 0; i < hidden.get_capacity(); ++i) { hidden[i] = 0.0h; }
          product.run(left, right, hidden);
          for (ushort i = 0; i < hidden.get_capacity(); ++i) {
            half value = hidden[i];
            half clamped = clamp(value, half(-4.0), half(4.0));
            half linear = fma(abs(clamped), half(-0.055908203125), half(0.447265625));
            half gate = fma(clamped, linear, half(0.89453125));
            hidden[i] = half(float(mlxdlss_e4m3(value * gate)));
          }
          local_matrix store(hiddenStore, dextents<int32_t, 2>(128, TOKENS));
          hidden.store(store);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
          constexpr auto descriptor = matmul2d_descriptor(TOKENS, 32, 128);
          matmul2d<descriptor, scope> product;
          local_matrix left(hiddenStore, dextents<int32_t, 2>(128, TOKENS));
          device_matrix right((device half*)projection + group * 128 * 32, dextents<int32_t, 2>(32, 128));
          auto projected = product.template get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
          for (ushort i = 0; i < projected.get_capacity(); ++i) { projected[i] = 0.0h; }
          product.run(left, right, projected);
          for (ushort i = 0; i < projected.get_capacity(); ++i) { projected[i] = half(float(mlxdlss_e4m3(projected[i]))); }
          local_matrix store(projectedStore + group * 32, dextents<int32_t, 2>(32, TOKENS), channelStrides);
          projected.store(store);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      for (uint column = 0; column < CHANNELS; column += 64) {
        {
          constexpr auto descriptor = matmul2d_descriptor(TOKENS, 64, CHANNELS);
          matmul2d<descriptor, scope> product;
          local_matrix left(projectedStore, dextents<int32_t, 2>(CHANNELS, TOKENS));
          device_matrix right((device half*)outputProjection + column, dextents<int32_t, 2>(64, CHANNELS), channelStrides);
          auto branch = product.template get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
          for (ushort i = 0; i < branch.get_capacity(); ++i) { branch[i] = 0.0h; }
          product.run(left, right, branch);
          local_matrix store(hiddenStore, dextents<int32_t, 2>(64, TOKENS));
          branch.store(store);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Residual with the input and E4M3 publication.
        for (uint i = tid; i < TOKENS * 16; i += threads) {
          const uint at = (i / 16) * (CHANNELS / 4) + column / 4 + i % 16;
          half4 value = hiddenStore4[i] + tokens4[at] * cosine4[column / 4 + i % 16];
          output4[at] = half4(
            half(float(mlxdlss_e4m3(value.x))), half(float(mlxdlss_e4m3(value.y))),
            half(float(mlxdlss_e4m3(value.z))), half(float(mlxdlss_e4m3(value.w))));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      """#,
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
      + NeuralRenderingTransformerOperations.e4m3MetalHeaderText
  )

  /// `E4M3(branchedFeedForward(input) + input · cosine)` for `[1, H, W, C]` half input.
  /// `denseExpansionWeight` is `[C, 4C]`, `groupedProjection` `[C/32, 128, 32]`.
  static func apply(
    _ input: MLXArray,
    denseExpansionWeight: MLXArray,
    groupedProjection: MLXArray,
    outputProjectionWeight: MLXArray,
    cosine: MLXArray
  ) -> MLXArray {
    let channels = input.shape[input.ndim - 1]
    precondition(input.dtype == .float16 && [64, 128, 256].contains(channels))
    let rows = input.size / channels
    // The largest run of tokens whose hidden and projected values fit the 32 KB of threadgroup memory.
    let tokens = channels == 256 ? 32 : 64
    precondition(rows >= tokens)
    let simdgroups = tokens / 16
    let half = { (array: MLXArray) in array.asType(.float16) }
    return kernel(
      [input, half(denseExpansionWeight), half(groupedProjection), half(outputProjectionWeight), half(cosine),
       NeuralRenderingKernelParameters.array([UInt32(rows)])],
      template: [("CHANNELS", channels), ("TOKENS", tokens), ("SIMDGROUPS", simdgroups)],
      grid: ((rows + tokens - 1) / tokens * simdgroups * 32, 1, 1),
      threadGroup: (simdgroups * 32, 1, 1),
      outputShapes: [input.shape],
      outputDTypes: [.float16]
    )[0]
  }
}
