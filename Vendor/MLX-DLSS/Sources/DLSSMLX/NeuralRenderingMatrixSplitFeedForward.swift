// Added for the macOS overlay: the split (512-channel) blocks' feed-forward on Metal 4 tensor operations.
import Foundation
import MLX

/// The feed-forward of the split window blocks (23–30, 40–47) and its residual
/// in one kernel on the GPU's matrix units: the first projection and its E4M3
/// publication, the eight 64 → 256 → 64 group MLPs (gated in half precision,
/// published per group), the output projection and the cosine residual with
/// the block input. The per-operation path runs a dozen small passes at these
/// extents (a few thousand tokens), each writing and re-reading its result.
/// The rounding points are those passes': every product rounds once to half
/// (float accumulation), the gate and the residual are half arithmetic.
enum NeuralRenderingMatrixSplitFeedForward {
  /// `MLXDLSS_MATRIX_SPLIT_FFN=0` keeps the per-operation path.
  nonisolated(unsafe) static var isEnabled: Bool =
    ProcessInfo.processInfo.environment["MLXDLSS_MATRIX_SPLIT_FFN"] != "0"

  static let channels = 512
  static let tokens = 16

  private static let kernel = MLXFast.metalKernel(
    name: "mlxdlss_matrix_split_feed_forward",
    inputNames: ["input", "firstProjection", "expand", "project", "outputProjection", "cosine", "params"],
    outputNames: ["output"],
    source: #"""
      using namespace mpp::tensor_ops;
      typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> local_matrix;
      typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> device_matrix;
      typedef metal::execution_simdgroups<4> scope;
      constexpr uint T = 16;
      constexpr uint C = 512;

      // Threadgroup memory (halfs): H the published first projection T×C (the
      // group outputs replace each group's columns; the output projection at the
      // end), E one group's gated expansion T×256.
      threadgroup half4 arena4[(T * C + T * 256) / 4];
      threadgroup half* H = (threadgroup half*)arena4;
      threadgroup half* E = H + T * C;
      threadgroup half4* H4 = arena4;
      const uint tid = thread_position_in_threadgroup.x;
      const uint rows = params[0];
      // The last threadgroup overlaps the one before it instead of running past the end.
      const uint first = min(threadgroup_position_in_grid.x * T, rows - T);
      device half* tokens = (device half*)input + first * C;
      const device half4* tokens4 = (const device half4*)input + first * (C / 4);
      const device half4* cosine4 = (const device half4*)cosine;
      device half4* output4 = (device half4*)output + first * (C / 4);
      const array<int32_t, 2> hiddenStrides = {1, C};

      // First projection, E4M3.
      {
        constexpr auto descriptor = matmul2d_descriptor(T, C, C);
        matmul2d<descriptor, scope> product;
        device_matrix left(tokens, dextents<int32_t, 2>(C, T));
        device_matrix right((device half*)firstProjection, dextents<int32_t, 2>(C, C));
        auto hidden = product.template get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
        for (ushort i = 0; i < hidden.get_capacity(); ++i) { hidden[i] = 0.0h; }
        product.run(left, right, hidden);
        for (ushort i = 0; i < hidden.get_capacity(); ++i) { hidden[i] = mlxdlss_e4m3_half(hidden[i]); }
        local_matrix store(H, dextents<int32_t, 2>(C, T));
        hidden.store(store);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint group = 0; group < C / 64; ++group) {
        // 64 → 256, gated in half precision.
        {
          constexpr auto descriptor = matmul2d_descriptor(T, 256, 64);
          matmul2d<descriptor, scope> product;
          local_matrix left(H + group * 64, dextents<int32_t, 2>(64, T), hiddenStrides);
          device_matrix right((device half*)expand + group * 64 * 256, dextents<int32_t, 2>(256, 64));
          auto expanded = product.template get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
          for (ushort i = 0; i < expanded.get_capacity(); ++i) { expanded[i] = 0.0h; }
          product.run(left, right, expanded);
          for (ushort i = 0; i < expanded.get_capacity(); ++i) {
            half value = expanded[i];
            half clamped = clamp(value, half(-4.0), half(4.0));
            half linear = fma(abs(clamped), half(-0.055908203125), half(0.447265625));
            half gate = fma(clamped, linear, half(0.89453125));
            expanded[i] = value * gate;
          }
          local_matrix store(E, dextents<int32_t, 2>(256, T));
          expanded.store(store);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 256 → 64, E4M3, into this group's columns of H.
        {
          constexpr auto descriptor = matmul2d_descriptor(T, 64, 256);
          matmul2d<descriptor, scope> product;
          local_matrix left(E, dextents<int32_t, 2>(256, T));
          device_matrix right((device half*)project + group * 256 * 64, dextents<int32_t, 2>(64, 256));
          auto projected = product.template get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
          for (ushort i = 0; i < projected.get_capacity(); ++i) { projected[i] = 0.0h; }
          product.run(left, right, projected);
          for (ushort i = 0; i < projected.get_capacity(); ++i) { projected[i] = mlxdlss_e4m3_half(projected[i]); }
          local_matrix store(H + group * 64, dextents<int32_t, 2>(64, T), hiddenStrides);
          projected.store(store);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      // Output projection (stored over H once every simdgroup has read it), residual.
      {
        constexpr auto descriptor = matmul2d_descriptor(T, C, C);
        matmul2d<descriptor, scope> product;
        local_matrix left(H, dextents<int32_t, 2>(C, T));
        device_matrix right((device half*)outputProjection, dextents<int32_t, 2>(C, C));
        auto branch = product.template get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
        for (ushort i = 0; i < branch.get_capacity(); ++i) { branch[i] = 0.0h; }
        product.run(left, right, branch);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        local_matrix store(H, dextents<int32_t, 2>(C, T));
        branch.store(store);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < T * C / 4; i += 128) {
        half4 scaled = tokens4[i] * cosine4[i % (C / 4)];
        output4[i] = H4[i] + scaled;
      }
      """#,
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
      + NeuralRenderingTransformerOperations.e4m3MatrixMetalHeaderText
  )

  static func applies(_ input: MLXArray) -> Bool {
    isEnabled && NeuralRenderingMatrixWindowBlock.isEnabled && NeuralRenderingMatrixWindowBlock.isSupported
      && input.ndim == 4 && input.shape[0] == 1 && input.shape[3] == channels && input.dtype == .float16
      && input.shape[1] * input.shape[2] >= tokens
  }

  /// `input · cosine + W3 · E4M3(groupMLP(E4M3(input · W1)))` for `[1, H, W, 512]`
  /// half input; `expand` is `[8, 64, 256]`, `project` `[8, 256, 64]`.
  static func apply(
    _ input: MLXArray, firstProjection: MLXArray, expand: MLXArray, project: MLXArray,
    outputProjection: MLXArray, cosine: MLXArray
  ) -> MLXArray {
    precondition(applies(input))
    precondition(firstProjection.shape == [512, 512] && expand.shape == [8, 64, 256] && project.shape == [8, 256, 64])
    precondition(outputProjection.shape == [512, 512] && cosine.shape == [512])
    let rows = input.shape[1] * input.shape[2]
    let half = { (array: MLXArray) in array.asType(.float16) }
    return kernel(
      [input, half(firstProjection), half(expand), half(project), half(outputProjection), half(cosine),
       NeuralRenderingKernelParameters.array([UInt32(rows)])],
      grid: ((rows + tokens - 1) / tokens * 128, 1, 1),
      threadGroup: (128, 1, 1),
      outputShapes: [input.shape],
      outputDTypes: [.float16]
    )[0]
  }
}
