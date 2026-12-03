// Added for the macOS overlay: the multi-head window attention core on Metal 4 tensor operations.
import Foundation
import MLX

/// `NeuralRenderingFusedWindowAttention` on the GPU's matrix units: one
/// threadgroup per (8×8 window, head), the two matrix products as one `matmul2d`
/// each over the window's 64 tokens, the same rounding points otherwise.
enum NeuralRenderingMatrixWindowAttention {
  private static let kernel = MLXFast.metalKernel(
    name: "mlxdlss_matrix_window_attention_core",
    inputNames: ["qkv", "attentionScale", "attentionBias", "params"],
    outputNames: ["output"],
    source: #"""
      using namespace mpp::tensor_ops;
      typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> window_matrix;

      // Threadgroup memory (halfs): P 0..6144 q|k|v per token (row stride 96),
      // S 6144..10240 scores then probabilities 64×64, R 10240..10368 reciprocals.
      threadgroup half4 arena4[(6144 + 4096 + 128) / 4];
      threadgroup half* P = (threadgroup half*)arena4;
      threadgroup half4* P4 = arena4;
      threadgroup half* S = P + 6144;
      threadgroup half4* S4 = (threadgroup half4*)S;
      threadgroup half* R = S + 4096;
      const uint tid = thread_position_in_threadgroup.x;

      const uint height = params[0];
      const uint width = params[1];
      const uint padTop = params[2];
      const uint padLeft = params[3];
      const uint headCount = params[4];
      const uint channels = headCount * 32;
      const uint rowStride = channels * 3;
      const uint windowsX = (width + padLeft + 7) / 8;
      const uint head = threadgroup_position_in_grid.x % headCount;
      const uint windowIndex = threadgroup_position_in_grid.x / headCount;
      const int rowY0 = int((windowIndex / windowsX) * 8) - int(padTop);
      const int colX0 = int((windowIndex % windowsX) * 8) - int(padLeft);
      const device half4* qkv4 = (const device half4*)qkv;
      device half4* output4 = (device half4*)output;
      const device half4* attentionBias4 = (const device half4*)attentionBias + head * 1024;
      const half scale = attentionScale[head];

      // This head's q, k and v of the window's tokens (zeros outside the image).
      for (uint i = tid; i < 1536; i += 128) {
        const uint token = i / 24, part = (i % 24) / 8;
        const int y = rowY0 + int(token / 8), x = colX0 + int(token % 8);
        const bool in = y >= 0 && y < int(height) && x >= 0 && x < int(width);
        P4[i] = in ? qkv4[((uint(y) * width + uint(x)) * rowStride + part * channels + head * 32) / 4 + i % 8] : half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // Vendor cosine normalisation of q (scaled) and k: one thread per token sums
      // the norm in the recovered order, then all lanes normalise and publish.
      if (tid < 64) {
        for (uint part = 0; part < 2; ++part) {
          threadgroup half* vec = P + tid * 96 + part * 32;
          half value[32];
          for (uint c = 0; c < 32; ++c) { value[c] = vec[c]; }
          half partial[4][2];
          for (uint l = 0; l < 4; ++l) {
            for (uint parity = 0; parity < 2; ++parity) {
              uint c = l * 2 + parity;
              half first = fma(value[c + 8], value[c + 8], value[c] * value[c]);
              half second = fma(value[c + 24], value[c + 24], value[c + 16] * value[c + 16]);
              partial[l][parity] = first + second;
            }
          }
          half xorTwo[4][2];
          for (uint l = 0; l < 4; ++l) {
            for (uint parity = 0; parity < 2; ++parity) { xorTwo[l][parity] = partial[l][parity] + partial[l ^ 2][parity]; }
          }
          half xorOne[4][2];
          for (uint l = 0; l < 4; ++l) {
            for (uint parity = 0; parity < 2; ++parity) { xorOne[l][parity] = xorTwo[l][parity] + xorTwo[l ^ 1][parity]; }
          }
          half norm = max(xorOne[0][0] + xorOne[0][1], half(0.00006198883056640625));
          R[part * 64 + tid] = half(metal::fast::rsqrt(float(norm)));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < 1536; i += 128) {
        const uint token = i / 24, part = (i % 24) / 8;
        half4 value = P4[i];
        if (part < 2) {
          value *= R[part * 64 + token];
          if (part == 0) { value *= scale; }
        }
        P4[i] = half4(
          half(float(mlxdlss_e4m3(value.x))), half(float(mlxdlss_e4m3(value.y))),
          half(float(mlxdlss_e4m3(value.z))), half(float(mlxdlss_e4m3(value.w))));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const array<int32_t, 2> strides = {1, 96};
      // Scores = q · kᵀ.
      {
        constexpr auto descriptor = matmul2d_descriptor(64, 64, 32, false, true);
        matmul2d<descriptor, metal::execution_simdgroups<4>> product;
        window_matrix left(P, dextents<int32_t, 2>(32, 64), strides);
        window_matrix right(P + 32, dextents<int32_t, 2>(32, 64), strides);
        auto scores = product.get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
        for (ushort i = 0; i < scores.get_capacity(); ++i) { scores[i] = 0.0h; }
        product.run(left, right, scores);
        window_matrix store(S, dextents<int32_t, 2>(64, 64));
        scores.store(store);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // Bias and the bit-affine softmax weights by all lanes; the total of each
      // row in the recovered sequential order by one thread; E4M3 probabilities
      // by all lanes.
      for (uint i = tid; i < 1024; i += 128) {
        half4 scores = S4[i] + attentionBias4[i];
        half4 weights;
        for (uint q = 0; q < 2; ++q) {
          half2 score = q == 0 ? scores.xy : scores.zw;
          half2 affine = fma(score, half2(0.044921875h), half2(1.30078125h));
          affine = clamp(affine, half2(1.03125h), half2(1.5693359375h));
          ushort2 bits = as_type<ushort2>(affine);
          uint packed = uint(bits.x) | (uint(bits.y) << 16);
          uint transformed = (packed << 5) + 0x7FF88000;
          half2 weight = as_type<half2>(ushort2(ushort(transformed), ushort(transformed >> 16)));
          if (q == 0) { weights.xy = weight; } else { weights.zw = weight; }
        }
        S4[i] = weights;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 64) {
        threadgroup half* row = S + tid * 64;
        half total = 0.0h;
        for (uint j = 0; j < 64; ++j) { total += row[j]; }
        R[tid] = half(1.0f / float(total));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < 1024; i += 128) {
        half4 probability = S4[i] * R[i / 16];
        S4[i] = half4(
          half(float(mlxdlss_e4m3(probability.x))), half(float(mlxdlss_e4m3(probability.y))),
          half(float(mlxdlss_e4m3(probability.z))), half(float(mlxdlss_e4m3(probability.w))));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Attended = E4M3(P · v), kept where q was.
      {
        constexpr auto descriptor = matmul2d_descriptor(64, 32, 64);
        matmul2d<descriptor, metal::execution_simdgroups<4>> product;
        window_matrix left(S, dextents<int32_t, 2>(64, 64));
        window_matrix right(P + 64, dextents<int32_t, 2>(32, 64), strides);
        auto attended = product.get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
        for (ushort i = 0; i < attended.get_capacity(); ++i) { attended[i] = 0.0h; }
        product.run(left, right, attended);
        for (ushort i = 0; i < attended.get_capacity(); ++i) { attended[i] = half(float(mlxdlss_e4m3(attended[i]))); }
        window_matrix store(P, dextents<int32_t, 2>(32, 64), strides);
        attended.store(store);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < 512; i += 128) {
        const uint token = i / 8;
        const int y = rowY0 + int(token / 8), x = colX0 + int(token % 8);
        if (y < 0 || y >= int(height) || x < 0 || x >= int(width)) { continue; }
        output4[((uint(y) * width + uint(x)) * channels + head * 32) / 4 + i % 8] = P4[token * 24 + i % 8];
      }
      """#,
    header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
      + NeuralRenderingTransformerOperations.e4m3MetalHeaderText
  )

  /// E4M3-published attended values `[1, H, W, channels]` for projected rows
  /// `qkv` of shape `[1, H, W, 3 * channels]` (half precision).
  static func apply(
    qkv: MLXArray,
    attentionScale: MLXArray,
    attentionBias: MLXArray,
    headCount: Int,
    windowOrigin: NeuralRenderingWindowOrigin
  ) -> MLXArray {
    precondition(qkv.ndim == 4 && qkv.shape[0] == 1 && qkv.dtype == .float16)
    let channels = qkv.shape[3] / 3
    precondition(channels == headCount * 32 && qkv.shape[3] == channels * 3)
    let height = qkv.shape[1]
    let width = qkv.shape[2]
    let padTop = -windowOrigin.y
    let padLeft = -windowOrigin.x
    let windowsY = (height + padTop + 7) / 8
    let windowsX = (width + padLeft + 7) / 8
    let params = NeuralRenderingKernelParameters.array([UInt32(height), UInt32(width), UInt32(padTop), UInt32(padLeft), UInt32(headCount)])
    return kernel(
      [qkv, attentionScale.asType(.float16), attentionBias.asType(.float16).reshaped([headCount * 64 * 64]), params],
      // As in the SIMD-group kernel: MLX passes inputs under eight elements as
      // constants, so the two scale signatures need separate pipelines.
      template: [("constantAttentionScale", headCount < 8)],
      grid: (windowsY * windowsX * headCount * 128, 1, 1),
      threadGroup: (128, 1, 1),
      outputShapes: [[1, height, width, channels]],
      outputDTypes: [.float16]
    )[0]
  }
}
