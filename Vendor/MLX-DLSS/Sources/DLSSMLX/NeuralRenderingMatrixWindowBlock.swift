// Added for the macOS overlay: the 32-channel window block on Metal 4 tensor operations.
import Foundation
import MLX
import Metal

/// The single-head 32-channel window block (blocks 0–4, 66–70) on the GPU's
/// matrix units (Metal 4 tensor operations, M5 and later).
///
/// One threadgroup of four simdgroups owns one 8×8 window. Each of the block's
/// six matrix products runs as one `matmul2d` over the window's 64 tokens, with
/// its result in registers; the element-wise steps (gate, residuals, E4M3
/// publication) are applied there, and the per-token steps (cosine norms,
/// softmax totals) read the window from threadgroup memory. The rounding points
/// are those of `NeuralRenderingFusedWindowBlock`; only the order in which each
/// product is accumulated differs, which moves results by a half-precision ulp.
enum NeuralRenderingMatrixWindowBlock {
  /// The tensor operations need Metal 4 on a GPU with matrix units (M5 family and later).
  static let isSupported: Bool = {
    guard #available(macOS 26.2, *), let device = MTLCreateSystemDefaultDevice() else { return false }
    // "applegpu_g17s": generation 17 on Mac-class GPUs, 18 on phone-class ("p") ones.
    let name = device.architecture.name
    guard let marker = name.range(of: "_g") else { return false }
    let generation = Int(name[marker.upperBound...].prefix { $0.isNumber }) ?? 0
    return generation >= (name.hasSuffix("p") ? 18 : 17)
  }()
  /// Set by the host per use: live rendering may trade bit-identity with the
  /// SIMD-group kernels for speed, exports keep the reference kernels.
  nonisolated(unsafe) static var isEnabled = false

  static let channels = 32
  static let hiddenChannels = 128
  static let windowSize = 8

  // The kernel source in four parts, so the blocks at the two ends of the
  // network can take their input and deliver their output without separate
  // full-resolution passes: shared set-up, how the window's tokens are read,
  // the block itself (which leaves the projected attention in X and the
  // feed-forward output in F), and what is written.
  private static let preludeSource = #"""
      using namespace mpp::tensor_ops;
      typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> window_matrix;
      typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> weight_matrix;

      // 16.25 KB of threadgroup memory, in halfs:
      //   F 0..2048       feed-forward output 64×32
      //   P 2048..8192    q|k|v 64×96 (row stride 96). Before it: a 64×64 chunk of
      //                   the hidden layer (H) and the window input 64×32 (X, the
      //                   last 2048). After it: the scores, then probabilities, in
      //                   the q|k columns (S), the attended values in the q columns
      //                   (A), and the projected attention 64×32 back in X.
      //   R 8192..8320    reciprocals (norms, softmax totals)
      threadgroup half4 arena4[8320 / 4];
      threadgroup half* F = (threadgroup half*)arena4;
      threadgroup half* P = F + 2048;
      threadgroup half* X = P + 4096;
      threadgroup half* R = P + 6144;
      threadgroup half* H = P;
      threadgroup half* A = P;
      threadgroup half* S = P;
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
      const device half4* feedForwardCosine4 = (const device half4*)feedForwardCosine;
      const device half4* attentionCosine4 = (const device half4*)attentionCosine;
      const device half4* attentionBias4 = (const device half4*)attentionBias;
      threadgroup half4* X4 = (threadgroup half4*)X;
      threadgroup half4* F4 = (threadgroup half4*)F;
      threadgroup half4* P4 = (threadgroup half4*)P;
      threadgroup half4* S4 = (threadgroup half4*)S;
      const half scale = attentionScale[0];

      """#

  private static let gatherSource = #"""
      const device half4* input4 = (const device half4*)input;
      // Window tokens into threadgroup memory (zeros outside the image).
      for (uint i = tid; i < 512; i += 128) {
        const uint token = i / 8;
        const int y = rowY0 + int(token / 8), x = colX0 + int(token % 8);
        const bool in = y >= 0 && y < int(height) && x >= 0 && x < int(width);
        X4[i] = in ? input4[(uint(y) * width + uint(x)) * 8 + i % 8] : half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      """#

  private static let coreSource = #"""
      // Feed-forward: expansion, gate, E4M3 and projection per HIDDEN_CHUNK hidden
      // columns (the projection accumulates in float over the chunks and rounds
      // once, like one product over all 128); residual.
      {
        constexpr auto projectionDescriptor = matmul2d_descriptor(64, 32, HIDDEN_CHUNK, false, false, false,
          matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<projectionDescriptor, metal::execution_simdgroups<4>> projectionProduct;
        window_matrix hiddenView(H, dextents<int32_t, 2>(HIDDEN_CHUNK, 64));
        weight_matrix projectionView((device half*)projection, dextents<int32_t, 2>(32, HIDDEN_CHUNK));
        auto branch = projectionProduct.template get_destination_cooperative_tensor<decltype(hiddenView), decltype(projectionView), float>();
        for (ushort i = 0; i < branch.get_capacity(); ++i) { branch[i] = 0.0f; }
        for (uint chunk = 0; chunk < 128 / HIDDEN_CHUNK; ++chunk) {
          constexpr auto descriptor = matmul2d_descriptor(64, HIDDEN_CHUNK, 32);
          matmul2d<descriptor, metal::execution_simdgroups<4>> product;
          window_matrix left(X, dextents<int32_t, 2>(32, 64));
          const array<int32_t, 2> expansionStrides = {1, 128};
          weight_matrix right((device half*)expansion + chunk * HIDDEN_CHUNK, dextents<int32_t, 2>(HIDDEN_CHUNK, 32), expansionStrides);
          auto hidden = product.template get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
          for (ushort i = 0; i < hidden.get_capacity(); ++i) { hidden[i] = 0.0h; }
          product.run(left, right, hidden);
          for (ushort i = 0; i < hidden.get_capacity(); ++i) {
            half value = hidden[i];
            half clamped = clamp(value, half(-4.0), half(4.0));
            half linear = fma(abs(clamped), half(-0.055908203125), half(0.447265625));
            half gate = fma(clamped, linear, half(0.89453125));
            hidden[i] = mlxdlss_e4m3_half(value * gate);
          }
          // The previous chunk's projection may still read H.
          if (chunk > 0) { threadgroup_barrier(mem_flags::mem_threadgroup); }
          hidden.store(hiddenView);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          weight_matrix right2((device half*)projection + chunk * HIDDEN_CHUNK * 32, dextents<int32_t, 2>(32, HIDDEN_CHUNK));
          projectionProduct.run(hiddenView, right2, branch);
        }
        for (ushort i = 0; i < branch.get_capacity(); ++i) {
          if (branch.is_valid_element(i)) {
            auto at = branch.get_multidimensional_index(i);
            F[at[1] * 32 + at[0]] = half(branch[i]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // Residual: F = branch + X · cos.
      for (uint i = tid; i < 512; i += 128) { F4[i] = F4[i] + X4[i] * feedForwardCosine4[i % 8]; }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // QKV projection, q|k|v per token.
      {
        constexpr auto descriptor = matmul2d_descriptor(64, 96, 32);
        matmul2d<descriptor, metal::execution_simdgroups<4>> product;
        window_matrix left(F, dextents<int32_t, 2>(32, 64));
        weight_matrix right((device half*)qkvWeight, dextents<int32_t, 2>(96, 32));
        auto projected = product.get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
        for (ushort i = 0; i < projected.get_capacity(); ++i) { projected[i] = 0.0h; }
        product.run(left, right, projected);
        window_matrix store(P, dextents<int32_t, 2>(96, 64));
        projected.store(store);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // Vendor cosine normalisation of q (scaled) and k: one thread per (token,
      // part) sums the norm in the recovered order, then all lanes normalise and publish.
      {
        {
          const uint part = tid / 64, token = tid % 64;
          threadgroup half4* vec4 = (threadgroup half4*)(P + token * 96 + part * 32);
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

      // Scores = q · kᵀ.
      {
        constexpr auto descriptor = matmul2d_descriptor(64, 64, 32, false, true);
        matmul2d<descriptor, metal::execution_simdgroups<4>> product;
        const array<int32_t, 2> strides = {1, 96};
        window_matrix left(P, dextents<int32_t, 2>(32, 64), strides);
        window_matrix right(P + 32, dextents<int32_t, 2>(32, 64), strides);
        auto scores = product.get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
        for (ushort i = 0; i < scores.get_capacity(); ++i) { scores[i] = 0.0h; }
        product.run(left, right, scores);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        window_matrix store(S, dextents<int32_t, 2>(64, 64), strides);
        scores.store(store);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // Bias and the bit-affine softmax weights by all lanes; the total of each
      // row in the recovered sequential order by one thread; E4M3 probabilities
      // by all lanes.
      for (uint i = tid; i < 1024; i += 128) {
        threadgroup half4* at = S4 + (i / 16) * 24 + i % 16;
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
        threadgroup half4* row = S4 + tid * 24;
        half total = 0.0h;
        for (uint j = 0; j < 16; ++j) {
          half4 w = row[j];
          total += w.x; total += w.y; total += w.z; total += w.w;
        }
        R[tid] = half(1.0f / float(total));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < 1024; i += 128) {
        threadgroup half4* at = S4 + (i / 16) * 24 + i % 16;
        *at = mlxdlss_e4m3_unit(*at * R[i / 16]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Attended = E4M3(P · v).
      {
        constexpr auto descriptor = matmul2d_descriptor(64, 32, 64);
        matmul2d<descriptor, metal::execution_simdgroups<4>> product;
        const array<int32_t, 2> strides = {1, 96};
        window_matrix left(S, dextents<int32_t, 2>(64, 64), strides);
        window_matrix right(P + 64, dextents<int32_t, 2>(32, 64), strides);
        auto attended = product.get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
        for (ushort i = 0; i < attended.get_capacity(); ++i) { attended[i] = 0.0h; }
        product.run(left, right, attended);
        for (ushort i = 0; i < attended.get_capacity(); ++i) { attended[i] = mlxdlss_e4m3_half(attended[i]); }
        // Over the q columns, once every simdgroup has read the probabilities.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        window_matrix store(A, dextents<int32_t, 2>(32, 64), strides);
        attended.store(store);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Output projection, residual, publication, store.
      {
        constexpr auto descriptor = matmul2d_descriptor(64, 32, 32);
        matmul2d<descriptor, metal::execution_simdgroups<4>> product;
        const array<int32_t, 2> strides = {1, 96};
        window_matrix left(A, dextents<int32_t, 2>(32, 64), strides);
        weight_matrix right((device half*)attentionProjection, dextents<int32_t, 2>(32, 32));
        auto projected = product.get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
        for (ushort i = 0; i < projected.get_capacity(); ++i) { projected[i] = 0.0h; }
        product.run(left, right, projected);
        // X overlaps the attended values' last rows.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        window_matrix store(X, dextents<int32_t, 2>(32, 64));
        projected.store(store);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      """#

  private static let sinkSource = #"""
      device half4* output4 = (device half4*)output;
      for (uint i = tid; i < 512; i += 128) {
        const uint token = i / 8;
        const int y = rowY0 + int(token / 8), x = colX0 + int(token % 8);
        if (y < 0 || y >= int(height) || x < 0 || x >= int(width)) { continue; }
        half4 value = X4[i] + F4[i] * attentionCosine4[i % 8];
        if (publish) {
          value = mlxdlss_e4m3_half(value);
        }
        output4[(uint(y) * width + uint(x)) * 8 + i % 8] = value;
      }
      """#

  // Block 0: the tokens are the 16 input features times the input adapter.
  private static let stemGatherSource = #"""
      const device half4* features4 = (const device half4*)features;
      for (uint i = tid; i < 256; i += 128) {
        const uint token = i / 4;
        const int y = rowY0 + int(token / 8), x = colX0 + int(token % 8);
        const bool in = y >= 0 && y < int(height) && x >= 0 && x < int(width);
        F4[i] = in ? features4[(uint(y) * width + uint(x)) * 4 + i % 4] : half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      {
        constexpr auto descriptor = matmul2d_descriptor(64, 32, 16);
        matmul2d<descriptor, metal::execution_simdgroups<4>> product;
        window_matrix left(F, dextents<int32_t, 2>(16, 64));
        weight_matrix right((device half*)adapter, dextents<int32_t, 2>(32, 16));
        auto adapted = product.get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
        for (ushort i = 0; i < adapted.get_capacity(); ++i) { adapted[i] = 0.0h; }
        product.run(left, right, adapted);
        window_matrix store(X, dextents<int32_t, 2>(32, 64));
        adapted.store(store);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      """#

  // Block 0: the published output, and its 2×2 average pool taken before
  // publication (half sums in row-major order, like the pool kernel).
  private static let stemSinkSource = #"""
      device half4* full4 = (device half4*)full;
      device half4* pooled4 = (device half4*)pooled;
      for (uint i = tid; i < 512; i += 128) { X4[i] = X4[i] + F4[i] * attentionCosine4[i % 8]; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < 512; i += 128) {
        const uint token = i / 8;
        const int y = rowY0 + int(token / 8), x = colX0 + int(token % 8);
        if (y < 0 || y >= int(height) || x < 0 || x >= int(width)) { continue; }
        half4 value = X4[i];
        full4[(uint(y) * width + uint(x)) * 8 + i % 8] = mlxdlss_e4m3_half(value);
      }
      {
        // 16 pooled pixels of 8 half4 each: one per thread.
        const uint group = tid / 8, piece = tid % 8;
        const uint first = (group / 4) * 16 + (group % 4) * 2;
        const int y = rowY0 + int(group / 4) * 2, x = colX0 + int(group % 4) * 2;
        if (y >= 0 && y < int(height) && x >= 0 && x < int(width)) {
          half4 sum = X4[first * 8 + piece];
          sum = sum + X4[(first + 1) * 8 + piece];
          sum = sum + X4[(first + 8) * 8 + piece];
          sum = sum + X4[(first + 9) * 8 + piece];
          half4 mean = sum * half4(0.25h);
          pooled4[((uint(y) / 2) * (width / 2) + uint(x) / 2) * 8 + piece] = mlxdlss_e4m3_half(mean);
        }
      }
      """#

  // Block 4 (the first downsample transition): the 2×2 average pool of the
  // unpublished output (half sums in row-major order, like the pool kernel),
  // published, projected to 64 channels and published again.
  private static let downSinkSource = #"""
      device half4* output4 = (device half4*)output;
      for (uint i = tid; i < 512; i += 128) { X4[i] = X4[i] + F4[i] * attentionCosine4[i % 8]; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      {
        // 16 pooled pixels of 8 half4 each: one per thread, into F (16×32).
        const uint group = tid / 8, piece = tid % 8;
        const uint first = (group / 4) * 16 + (group % 4) * 2;
        half4 sum = X4[first * 8 + piece];
        sum = sum + X4[(first + 1) * 8 + piece];
        sum = sum + X4[(first + 8) * 8 + piece];
        sum = sum + X4[(first + 9) * 8 + piece];
        F4[group * 8 + piece] = mlxdlss_e4m3_half(sum * half4(0.25h));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      {
        constexpr auto descriptor = matmul2d_descriptor(16, 64, 32);
        matmul2d<descriptor, metal::execution_simdgroups<4>> product;
        window_matrix left(F, dextents<int32_t, 2>(32, 16));
        weight_matrix right((device half*)downWeight, dextents<int32_t, 2>(64, 32));
        auto projected = product.get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
        for (ushort i = 0; i < projected.get_capacity(); ++i) { projected[i] = 0.0h; }
        product.run(left, right, projected);
        for (ushort i = 0; i < projected.get_capacity(); ++i) { projected[i] = mlxdlss_e4m3_half(projected[i]); }
        window_matrix store(P, dextents<int32_t, 2>(64, 16));
        projected.store(store);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < 256; i += 128) {
        const uint group = i / 16, c4 = i % 16;
        const int y = rowY0 + int(group / 4) * 2, x = colX0 + int(group % 4) * 2;
        if (y < 0 || y >= int(height) || x < 0 || x >= int(width)) { continue; }
        output4[((uint(y) / 2) * (width / 2) + uint(x) / 2) * 16 + c4] = P4[i];
      }
      """#

  // Block 66 (the last upsample block): the tokens are the projected decoder
  // output, nearest-upsampled, plus the scaled skip, published (like the
  // upsample merge kernel).
  private static let upGatherSource = #"""
      const device half4* low4 = (const device half4*)low;
      const device half4* skip4 = (const device half4*)skip;
      const device half4* skipScale4 = (const device half4*)skipScale;
      const uint lowWidth = params[5];
      for (uint i = tid; i < 512; i += 128) {
        const uint token = i / 8;
        const int y = rowY0 + int(token / 8), x = colX0 + int(token % 8);
        half4 value = half4(0.0h);
        if (y >= 0 && y < int(height) && x >= 0 && x < int(width)) {
          half4 upsampled = low4[((uint(y) / 2) * lowWidth + uint(x) / 2) * 8 + i % 8];
          half4 scaledSkip = skip4[(uint(y) * width + uint(x)) * 8 + i % 8] * skipScale4[i % 8];
          value = mlxdlss_e4m3_half(upsampled + scaledSkip);
        }
        X4[i] = value;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      """#

  // Block 70: the tokens are the decoder output, nearest-upsampled and scaled,
  // plus the scaled full-resolution skip.
  private static let postGatherSource = #"""
      const device half4* low4 = (const device half4*)low;
      const device half4* skip4 = (const device half4*)skip;
      const device half4* lowScale4 = (const device half4*)lowScale;
      const device half4* skipScale4 = (const device half4*)skipScale;
      const uint lowWidth = params[5];
      for (uint i = tid; i < 512; i += 128) {
        const uint token = i / 8;
        const int y = rowY0 + int(token / 8), x = colX0 + int(token % 8);
        half4 value = half4(0.0h);
        if (y >= 0 && y < int(height) && x >= 0 && x < int(width)) {
          half4 upsampled = low4[((uint(y) / 2) * lowWidth + uint(x) / 2) * 8 + i % 8] * lowScale4[i % 8];
          half4 scaledSkip = skip4[(uint(y) * width + uint(x)) * 8 + i % 8] * skipScale4[i % 8];
          value = upsampled + scaledSkip;
        }
        X4[i] = value;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      """#

  // Block 70: the output head, a 32 → 8 product whose two halves are added.
  private static let postSinkSource = #"""
      device half4* output4 = (device half4*)output;
      for (uint i = tid; i < 512; i += 128) { X4[i] = X4[i] + F4[i] * attentionCosine4[i % 8]; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      {
        constexpr auto descriptor = matmul2d_descriptor(64, 16, 32);
        matmul2d<descriptor, metal::execution_simdgroups<4>> product;
        window_matrix left(X, dextents<int32_t, 2>(32, 64));
        weight_matrix right((device half*)head, dextents<int32_t, 2>(16, 32));
        auto colour = product.get_destination_cooperative_tensor<decltype(left), decltype(right), half>();
        for (ushort i = 0; i < colour.get_capacity(); ++i) { colour[i] = 0.0h; }
        product.run(left, right, colour);
        window_matrix store(S, dextents<int32_t, 2>(16, 64));
        colour.store(store);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 64) {
        const int y = rowY0 + int(tid / 8), x = colX0 + int(tid % 8);
        if (y >= 0 && y < int(height) && x >= 0 && x < int(width)) {
          output4[uint(y) * width + uint(x)] = S4[tid * 4] + S4[tid * 4 + 1];
        }
      }
      """#

  private static let header = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    + NeuralRenderingTransformerOperations.e4m3MatrixMetalHeaderText
  private static let blockInputs = [
    "expansion", "projection", "feedForwardCosine", "qkvWeight",
    "attentionScale", "attentionBias", "attentionProjection", "attentionCosine", "params",
  ]

  private static let kernel = MLXFast.metalKernel(
    name: "mlxdlss_matrix_window_block_1h32",
    inputNames: ["input"] + blockInputs,
    outputNames: ["output"],
    source: preludeSource + gatherSource + coreSource + sinkSource,
    header: header
  )

  private static let stemKernel = MLXFast.metalKernel(
    name: "mlxdlss_matrix_window_block_stem",
    inputNames: ["features", "adapter"] + blockInputs,
    outputNames: ["full", "pooled"],
    source: preludeSource + stemGatherSource + coreSource + stemSinkSource,
    header: header
  )

  private static let downKernel = MLXFast.metalKernel(
    name: "mlxdlss_matrix_window_block_down",
    inputNames: ["input", "downWeight"] + blockInputs,
    outputNames: ["output"],
    source: preludeSource + gatherSource + coreSource + downSinkSource,
    header: header
  )

  private static let upKernel = MLXFast.metalKernel(
    name: "mlxdlss_matrix_window_block_up",
    inputNames: ["low", "skip", "skipScale"] + blockInputs,
    outputNames: ["output"],
    source: preludeSource + upGatherSource + coreSource + sinkSource,
    header: header
  )

  private static let postKernel = MLXFast.metalKernel(
    name: "mlxdlss_matrix_window_block_post",
    inputNames: ["low", "skip", "lowScale", "skipScale", "head"] + blockInputs,
    outputNames: ["output"],
    source: preludeSource + postGatherSource + coreSource + postSinkSource,
    header: header
  )

  /// The weights of one 32-channel block.
  struct Weights {
    let expansion: MLXArray
    let feedForwardProjection: MLXArray
    let feedForwardCosine: MLXArray
    let qkv: MLXArray
    let attentionScale: MLXArray
    let attentionBias: MLXArray
    let attentionProjection: MLXArray
    let attentionCosine: MLXArray
    let windowOrigin: NeuralRenderingWindowOrigin

    fileprivate var inputs: [MLXArray] {
      let half = { (array: MLXArray) in array.asType(.float16) }
      return [
        half(expansion), half(feedForwardProjection), half(feedForwardCosine), half(qkv), half(attentionScale),
        half(attentionBias.reshaped([64 * 64])), half(attentionProjection), half(attentionCosine),
      ]
    }
  }

  /// `MLXDLSS_MATRIX_ENDS=0` keeps the input adapter, the pool after block 0, the
  /// merge before block 70 and the output head as separate passes (diagnostics).
  nonisolated(unsafe) static var fusesEnds: Bool = ProcessInfo.processInfo.environment["MLXDLSS_MATRIX_ENDS"] != "0"

  private static func dispatch(
    _ kernel: MLXFast.MLXFastKernel, leading: [MLXArray], weights: Weights, height: Int, width: Int,
    extraParameters: [UInt32] = [], publish: Bool, outputShapes: [[Int]]
  ) -> [MLXArray] {
    let padTop = -weights.windowOrigin.y
    let padLeft = -weights.windowOrigin.x
    precondition(padTop >= 0 && padLeft >= 0)
    let windowsY = (height + padTop + windowSize - 1) / windowSize
    let windowsX = (width + padLeft + windowSize - 1) / windowSize
    let params = NeuralRenderingKernelParameters.array(
      [UInt32(height), UInt32(width), UInt32(padTop), UInt32(padLeft), publish ? UInt32(1) : UInt32(0)] + extraParameters)
    return kernel(
      leading + weights.inputs + [params],
      template: [("HIDDEN_CHUNK", 64)],
      grid: (windowsY * windowsX * 128, 1, 1),
      threadGroup: (128, 1, 1),
      outputShapes: outputShapes,
      outputDTypes: outputShapes.map { _ in .float16 }
    )
  }

  /// Whole window block for a `[1, H, W, 32]` half-precision input.
  static func apply(_ input: MLXArray, weights: Weights, publish: Bool) -> MLXArray {
    precondition(input.ndim == 4 && input.shape[0] == 1 && input.shape[3] == channels && input.dtype == .float16)
    return dispatch(kernel, leading: [input], weights: weights, height: input.shape[1], width: input.shape[2],
      publish: publish, outputShapes: [input.shape])[0]
  }

  /// Block 0 from the network's `[1, H, W, 16]` input features: the input adapter,
  /// the block, its E4M3 publication (`full`) and the published 2×2 average pool
  /// of its unpublished output (`pooled`). H and W must be even and the window origin zero.
  static func applyStem(features: MLXArray, adapter: MLXArray, weights: Weights) -> (full: MLXArray, pooled: MLXArray) {
    precondition(features.ndim == 4 && features.shape[0] == 1 && features.shape[3] == 16 && features.dtype == .float16)
    let height = features.shape[1], width = features.shape[2]
    precondition(height.isMultiple(of: 2) && width.isMultiple(of: 2) && weights.windowOrigin == .zero)
    let outputs = dispatch(stemKernel, leading: [features, adapter.asType(.float16)], weights: weights,
      height: height, width: width, publish: false,
      outputShapes: [[1, height, width, channels], [1, height / 2, width / 2, channels]])
    return (outputs[0], outputs[1])
  }

  /// `MLXDLSS_MATRIX_DOWNSAMPLE=0` keeps the pool and projection after the first
  /// downsample block as separate passes.
  nonisolated(unsafe) static var fusesDownsample: Bool =
    ProcessInfo.processInfo.environment["MLXDLSS_MATRIX_DOWNSAMPLE"] != "0"

  /// The first downsample transition (block 4) from its `[1, H, W, 32]` input:
  /// the block, the 2×2 average pool of its unpublished output, the E4M3
  /// publication, the `[32, 64]` projection and the second publication,
  /// `[1, H/2, W/2, 64]`. H and W must be even and the window origin even.
  static func applyDownsample(_ input: MLXArray, weights: Weights, projection: MLXArray) -> MLXArray {
    precondition(input.ndim == 4 && input.shape[0] == 1 && input.shape[3] == channels && input.dtype == .float16)
    let height = input.shape[1], width = input.shape[2]
    precondition(height.isMultiple(of: 2) && width.isMultiple(of: 2) && projection.shape == [32, 64])
    precondition(weights.windowOrigin.y.isMultiple(of: 2) && weights.windowOrigin.x.isMultiple(of: 2))
    return dispatch(downKernel, leading: [input, projection.asType(.float16)], weights: weights,
      height: height, width: width, publish: false, outputShapes: [[1, height / 2, width / 2, 64]])[0]
  }

  /// `MLXDLSS_MATRIX_UPSAMPLE=0` keeps the merge before the last upsample block as a separate pass.
  nonisolated(unsafe) static var fusesUpsample: Bool =
    ProcessInfo.processInfo.environment["MLXDLSS_MATRIX_UPSAMPLE"] != "0"

  /// The last upsample block (66) from the projected decoder output `low`
  /// (`[1, h, w, 32]`, nearest-upsampled) and the `[1, H, W, 32]` skip: the
  /// published merge `E4M3(up(low) + skip · skipScale)` and the block.
  static func applyUpsampled(low: MLXArray, skip: MLXArray, skipScale: MLXArray, weights: Weights, publish: Bool) -> MLXArray {
    precondition(low.dtype == .float16 && skip.dtype == .float16 && skip.shape[3] == channels && low.shape[3] == channels)
    let height = skip.shape[1], width = skip.shape[2]
    precondition(low.shape[1] * 2 >= height && low.shape[2] * 2 >= width && skip.shape[0] == 1 && low.shape[0] == 1)
    return dispatch(upKernel, leading: [low, skip, skipScale.asType(.float16)], weights: weights,
      height: height, width: width, extraParameters: [UInt32(low.shape[2])], publish: publish,
      outputShapes: [skip.shape])[0]
  }

  /// Block 70 and the output head from the decoder output `low` (`[1, h, w, 32]`,
  /// nearest-upsampled) and the full-resolution `skip`: `[1, H, W, 4]`.
  /// `head` is the `[32, 8]` head weight.
  static func applyPost(
    low: MLXArray, skip: MLXArray, lowScale: MLXArray, skipScale: MLXArray, head: MLXArray, weights: Weights
  ) -> MLXArray {
    precondition(low.dtype == .float16 && skip.dtype == .float16 && skip.shape[3] == channels && low.shape[3] == channels)
    let height = skip.shape[1], width = skip.shape[2]
    precondition(low.shape[1] * 2 >= height && low.shape[2] * 2 >= width && head.shape == [32, 8])
    // The product's tile is 16 columns wide; the unused eight are zero.
    let wideHead = concatenated([head.asType(.float16), MLXArray.zeros([32, 8], dtype: .float16)], axis: 1)
    return dispatch(postKernel,
      leading: [low, skip, lowScale.asType(.float16), skipScale.asType(.float16), wideHead], weights: weights,
      height: height, width: width, extraParameters: [UInt32(low.shape[2])], publish: false,
      outputShapes: [[1, height, width, 4]])[0]
  }
}

/// Host control of the kernels that run on the GPU's matrix units. They are
/// faster than the SIMD-group kernels and round each matrix product once, where
/// those accumulate in half precision, so outputs differ by rounding only.
public enum MLXMatrixUnits {
  public static var isSupported: Bool { NeuralRenderingMatrixWindowBlock.isSupported }
  /// Not thread-safe by itself: set it from the actor that submits frames, before each frame.
  public static var isEnabled: Bool {
    get { NeuralRenderingMatrixWindowBlock.isEnabled }
    set { NeuralRenderingMatrixWindowBlock.isEnabled = newValue }
  }
}
