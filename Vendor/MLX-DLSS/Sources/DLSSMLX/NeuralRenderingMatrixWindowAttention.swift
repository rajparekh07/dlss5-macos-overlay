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
        P4[i] = mlxdlss_e4m3_half(value);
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
        S4[i] = mlxdlss_e4m3_unit(probability);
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
        for (ushort i = 0; i < attended.get_capacity(); ++i) { attended[i] = mlxdlss_e4m3_half(attended[i]); }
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
      + NeuralRenderingTransformerOperations.e4m3MatrixMetalHeaderText
  )

  /// The whole attention half of a multi-head window block in one kernel: the
  /// q|k|v projection of the window's tokens, the core above per head, the
  /// output projection (accumulated over the heads in float, rounded once, like
  /// the float-accumulating GEMM it replaces) and the cosine residual with its
  /// optional E4M3 publication. The projected rows never reach device memory,
  /// where the separate passes write and re-read three times the block's
  /// tensor. Threadgroup memory (halfs): X the window's input tokens (64×C,
  /// the block output at the end), P one head's q|k|v (64×PSTRIDE; the scores
  /// and probabilities take the q|k columns once q·kᵀ is in registers, the
  /// attended values the q columns), R reciprocals.
  private static let blockBodySource = #"""
      using namespace mpp::tensor_ops;
      typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> window_matrix;
      typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> weight_matrix;
      constexpr uint C = HEADS * 32;
      threadgroup half4 arena4[(64 * C + 64 * PSTRIDE + 128) / 4];
      threadgroup half* X = (threadgroup half*)arena4;
      threadgroup half* P = X + 64 * C;
      threadgroup half* R = P + 64 * PSTRIDE;
      threadgroup half4* X4 = (threadgroup half4*)X;
      threadgroup half4* P4 = (threadgroup half4*)P;
      const uint tid = thread_position_in_threadgroup.x;

      const uint height = params[0];
      const uint width = params[1];
      const uint padTop = params[2];
      const uint padLeft = params[3];
      const bool publish = params[4] != 0u;
      const uint windowsX = (width + padLeft + 7) / 8;
      const uint windowIndex = threadgroup_position_in_grid.x;
      const int rowY0 = int((windowIndex / windowsX) * 8) - int(padTop);
      const int colX0 = int((windowIndex % windowsX) * 8) - int(padLeft);
      const device half4* input4 = (const device half4*)input;
      const device half* cosineValues = (const device half*)cosine;

      // The window's tokens (zeros outside the image, like the padded path).
      for (uint i = tid; i < 16 * C; i += 128) {
        const uint token = i / (C / 4);
        const int y = rowY0 + int(token / 8), x = colX0 + int(token % 8);
        const bool in = y >= 0 && y < int(height) && x >= 0 && x < int(width);
        X4[i] = in ? input4[(uint(y) * width + uint(x)) * (C / 4) + i % (C / 4)] : half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const array<int32_t, 2> pStrides = {1, PSTRIDE};
      constexpr auto outputDescriptor = matmul2d_descriptor(64, C, 32, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
      matmul2d<outputDescriptor, metal::execution_simdgroups<4>> outputProduct;
      window_matrix attendedView(P, dextents<int32_t, 2>(32, 64), pStrides);
      weight_matrix projectionView((device half*)projection, dextents<int32_t, 2>(C, 32));
      auto branch = outputProduct.template get_destination_cooperative_tensor<decltype(attendedView), decltype(projectionView), float>();
      for (ushort i = 0; i < branch.get_capacity(); ++i) { branch[i] = 0.0f; }

      for (uint head = 0; head < HEADS; ++head) {
        // This head's q|k|v rows (the previous head's output projection may still read P).
        {
          constexpr auto descriptor = matmul2d_descriptor(64, 96, C);
          matmul2d<descriptor, metal::execution_simdgroups<4>> product;
          window_matrix left(X, dextents<int32_t, 2>(C, 64));
          const array<int32_t, 2> weightStrides = {1, HEADS * 96};
          weight_matrix right((device half*)qkvWeight + head * 96, dextents<int32_t, 2>(96, C), weightStrides);
          auto projected = product.template get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
          for (ushort i = 0; i < projected.get_capacity(); ++i) { projected[i] = 0.0h; }
          product.run(left, right, projected);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          window_matrix store(P, dextents<int32_t, 2>(96, 64), pStrides);
          projected.store(store);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Vendor cosine normalisation of q (scaled) and k, one thread per (token, part).
        {
          const uint token = tid % 64, part = tid / 64;
          threadgroup half4* vec4 = (threadgroup half4*)(P + token * PSTRIDE + part * 32);
          half value[32];
          for (uint c = 0; c < 8; ++c) {
            half4 v = vec4[c];
            value[c * 4] = v.x; value[c * 4 + 1] = v.y; value[c * 4 + 2] = v.z; value[c * 4 + 3] = v.w;
          }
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
          R[part * 64 + token] = half(metal::fast::rsqrt(float(norm)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const half scale = attentionScale[head];
        for (uint i = tid; i < 1536; i += 128) {
          const uint token = i / 24, part = (i % 24) / 8;
          threadgroup half4* at = P4 + token * (PSTRIDE / 4) + (i % 24);
          half4 value = *at;
          if (part < 2) {
            value *= R[part * 64 + token];
            if (part == 0) { value *= scale; }
          }
          *at = mlxdlss_e4m3_half(value);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Scores = q · kᵀ, stored over q|k once every simdgroup has read them.
        {
          constexpr auto descriptor = matmul2d_descriptor(64, 64, 32, false, true);
          matmul2d<descriptor, metal::execution_simdgroups<4>> product;
          window_matrix left(P, dextents<int32_t, 2>(32, 64), pStrides);
          window_matrix right(P + 32, dextents<int32_t, 2>(32, 64), pStrides);
          auto scores = product.template get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
          for (ushort i = 0; i < scores.get_capacity(); ++i) { scores[i] = 0.0h; }
          product.run(left, right, scores);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          window_matrix store(P, dextents<int32_t, 2>(64, 64), pStrides);
          scores.store(store);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Bias and the bit-affine softmax weights by all lanes; the total of each
        // row in the recovered sequential order by one thread; E4M3 probabilities.
        const device half4* attentionBias4 = (const device half4*)attentionBias + head * 1024;
        for (uint i = tid; i < 1024; i += 128) {
          threadgroup half4* at = P4 + (i / 16) * (PSTRIDE / 4) + i % 16;
          half4 scores = *at + attentionBias4[i];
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
          *at = weights;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64) {
          threadgroup half4* row = P4 + tid * (PSTRIDE / 4);
          half total = 0.0h;
          for (uint j = 0; j < 16; ++j) {
            half4 w = row[j];
            total += w.x; total += w.y; total += w.z; total += w.w;
          }
          R[tid] = half(1.0f / float(total));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 1024; i += 128) {
          threadgroup half4* at = P4 + (i / 16) * (PSTRIDE / 4) + i % 16;
          *at = mlxdlss_e4m3_unit(*at * R[i / 16]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Attended = E4M3(probabilities · v), stored over q once every simdgroup has read P.
        {
          constexpr auto descriptor = matmul2d_descriptor(64, 32, 64);
          matmul2d<descriptor, metal::execution_simdgroups<4>> product;
          window_matrix left(P, dextents<int32_t, 2>(64, 64), pStrides);
          window_matrix right(P + 64, dextents<int32_t, 2>(32, 64), pStrides);
          auto attended = product.template get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
          for (ushort i = 0; i < attended.get_capacity(); ++i) { attended[i] = 0.0h; }
          product.run(left, right, attended);
          for (ushort i = 0; i < attended.get_capacity(); ++i) { attended[i] = mlxdlss_e4m3_half(attended[i]); }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          attended.store(attendedView);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // This head's share of the output projection.
        {
          weight_matrix right((device half*)projection + head * 32 * C, dextents<int32_t, 2>(C, 32));
          outputProduct.run(attendedView, right, branch);
        }
      }

      // The projected attention rounded once to half plus the input times the
      // cosine, in place of the input (each element has one owner), then
      // publication and the store.
      for (ushort i = 0; i < branch.get_capacity(); ++i) {
        if (branch.is_valid_element(i)) {
          auto at = branch.get_multidimensional_index(i);
          threadgroup half* x = X + at[1] * C + at[0];
          half scaled = *x * cosineValues[at[0]];
          *x = half(branch[i]) + scaled;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      """#

  private static let blockSinkSource = #"""
      device half4* output4 = (device half4*)output;
      for (uint i = tid; i < 16 * C; i += 128) {
        const uint token = i / (C / 4), c4 = i % (C / 4);
        const int y = rowY0 + int(token / 8), x = colX0 + int(token % 8);
        if (y < 0 || y >= int(height) || x < 0 || x >= int(width)) { continue; }
        half4 value = X4[i];
        if (publish) { value = mlxdlss_e4m3_half(value); }
        output4[(uint(y) * width + uint(x)) * (C / 4) + c4] = value;
      }
      """#

  /// Downsample transitions (blocks 8 and 14): the 2×2 average pool of the
  /// unpublished output in X (half sums in row-major order, like the pool
  /// kernel), published, projected to 2C channels and published again.
  /// Threadgroup memory: the pooled 16×C and the projected 16×2C in P.
  private static let blockDownSinkSource = #"""
      device half4* output4 = (device half4*)output;
      threadgroup half* pooled = P;
      threadgroup half* projectedRows = P + 16 * C;
      for (uint i = tid; i < 4 * C; i += 128) {
        const uint group = i / (C / 4), c4 = i % (C / 4);
        const uint first = (group / 4) * 16 + (group % 4) * 2;
        half4 sum = X4[first * (C / 4) + c4];
        sum = sum + X4[(first + 1) * (C / 4) + c4];
        sum = sum + X4[(first + 8) * (C / 4) + c4];
        sum = sum + X4[(first + 9) * (C / 4) + c4];
        ((threadgroup half4*)pooled)[i] = mlxdlss_e4m3_half(sum * half4(0.25h));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      {
        constexpr auto descriptor = matmul2d_descriptor(16, 2 * C, C);
        matmul2d<descriptor, metal::execution_simdgroups<4>> product;
        window_matrix left(pooled, dextents<int32_t, 2>(C, 16));
        weight_matrix right((device half*)downWeight, dextents<int32_t, 2>(2 * C, C));
        auto projected = product.template get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
        for (ushort i = 0; i < projected.get_capacity(); ++i) { projected[i] = 0.0h; }
        product.run(left, right, projected);
        for (ushort i = 0; i < projected.get_capacity(); ++i) { projected[i] = mlxdlss_e4m3_half(projected[i]); }
        window_matrix store(projectedRows, dextents<int32_t, 2>(2 * C, 16));
        projected.store(store);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < 8 * C; i += 128) {
        const uint group = i / (C / 2), c4 = i % (C / 2);
        const int y = rowY0 + int(group / 4) * 2, x = colX0 + int(group % 4) * 2;
        if (y < 0 || y >= int(height) || x < 0 || x >= int(width)) { continue; }
        output4[((uint(y) / 2) * (width / 2) + uint(x) / 2) * (C / 2) + c4] = ((threadgroup half4*)projectedRows)[i];
      }
      """#

  private static let blockInputNames = ["input", "qkvWeight", "attentionScale", "attentionBias", "projection", "cosine"]
  private static let blockHeader = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    + NeuralRenderingTransformerOperations.e4m3MatrixMetalHeaderText

  private static let blockKernel = MLXFast.metalKernel(
    name: "mlxdlss_matrix_window_attention_block",
    inputNames: blockInputNames + ["params"],
    outputNames: ["output"],
    source: blockBodySource + blockSinkSource,
    header: blockHeader
  )

  private static let blockDownKernel = MLXFast.metalKernel(
    name: "mlxdlss_matrix_window_attention_block_down",
    inputNames: blockInputNames + ["downWeight", "params"],
    outputNames: ["output"],
    source: blockBodySource + blockDownSinkSource,
    header: blockHeader
  )

  /// `MLXDLSS_MATRIX_ATTENTION_BLOCK=0` keeps the projection GEMMs and the
  /// residual as separate passes around the attention core.
  nonisolated(unsafe) static var blockEnabled: Bool =
    ProcessInfo.processInfo.environment["MLXDLSS_MATRIX_ATTENTION_BLOCK"] != "0"
  /// `MLXDLSS_MATRIX_ATTENTION_DOWNSAMPLE=0` keeps the pool and projection of the
  /// 64- and 128-channel downsample transitions as separate passes.
  nonisolated(unsafe) static var fusesDownsample: Bool =
    ProcessInfo.processInfo.environment["MLXDLSS_MATRIX_ATTENTION_DOWNSAMPLE"] != "0"
  /// Head counts the fused attention block serves: the window input (64×C)
  /// and one head's q|k|v must fit the threadgroup memory, which rules out
  /// eight heads; `MLXDLSS_MATRIX_ATTENTION_BLOCK_HEADS=2` narrows it (diagnostics).
  nonisolated(unsafe) static var blockHeadCounts: Set<Int> =
    Set((ProcessInfo.processInfo.environment["MLXDLSS_MATRIX_ATTENTION_BLOCK_HEADS"] ?? "2,4")
      .split(separator: ",").compactMap { Int($0) }.filter { [2, 4].contains($0) })

  /// The q|k|v weight `[C, 3C]` (columns q | k | v, heads of 32 inside each) as
  /// `[C, H·96]` with each head's q|k|v adjacent, for `applyBlock`.
  static func headMajorQKVWeight(_ qkvWeight: MLXArray, headCount: Int) -> MLXArray {
    let channels = qkvWeight.shape[0]
    let value = qkvWeight.asType(.float16).reshaped([channels, 3, headCount, 32]).transposed(0, 2, 1, 3)
      .reshaped([channels, headCount * 96])
    eval(value)
    return value
  }

  /// `E4M3?(input · cosine + windowAttention(input) · projection)` for the
  /// published feed-forward output `input` (`[1, H, W, 32·heads]`, half).
  static func applyBlock(
    _ input: MLXArray,
    headMajorQKVWeight: MLXArray,
    attentionScale: MLXArray,
    attentionBias: MLXArray,
    projectionWeight: MLXArray,
    cosine: MLXArray,
    headCount: Int,
    windowOrigin: NeuralRenderingWindowOrigin,
    publish: Bool,
    downsampleWeight: MLXArray? = nil
  ) -> MLXArray {
    precondition(input.ndim == 4 && input.shape[0] == 1 && input.dtype == .float16)
    let channels = headCount * 32
    precondition(input.shape[3] == channels && headMajorQKVWeight.shape == [channels, headCount * 96])
    let height = input.shape[1], width = input.shape[2]
    let padTop = -windowOrigin.y, padLeft = -windowOrigin.x
    let windowsY = (height + padTop + 7) / 8
    let windowsX = (width + padLeft + 7) / 8
    let params = NeuralRenderingKernelParameters.array(
      [UInt32(height), UInt32(width), UInt32(padTop), UInt32(padLeft), publish ? UInt32(1) : UInt32(0)])
    let half = { (array: MLXArray) in array.asType(.float16) }
    let inputs = [input, headMajorQKVWeight, half(attentionScale), half(attentionBias).reshaped([headCount * 64 * 64]),
      half(projectionWeight), half(cosine)]
    let template: [(String, any KernelTemplateArg)] = [
      ("HEADS", headCount), ("PSTRIDE", 96), ("constantAttentionScale", headCount < 8)]
    if let downsampleWeight {
      // The pooled 2×2 cells must lie inside the windows.
      precondition(height.isMultiple(of: 2) && width.isMultiple(of: 2) && padTop.isMultiple(of: 2) && padLeft.isMultiple(of: 2))
      precondition(downsampleWeight.shape == [channels, channels * 2])
      return blockDownKernel(
        inputs + [half(downsampleWeight), params],
        template: template,
        grid: (windowsY * windowsX * 128, 1, 1),
        threadGroup: (128, 1, 1),
        outputShapes: [[1, height / 2, width / 2, channels * 2]],
        outputDTypes: [.float16]
      )[0]
    }
    return blockKernel(
      inputs + [params],
      template: template,
      grid: (windowsY * windowsX * 128, 1, 1),
      threadGroup: (128, 1, 1),
      outputShapes: [input.shape],
      outputDTypes: [.float16]
    )[0]
  }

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
