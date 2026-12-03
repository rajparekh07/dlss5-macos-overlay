#include <metal_stdlib>
using namespace metal;

constexpr sampler imageSampler(coord::normalized, address::clamp_to_edge, filter::linear);

kernel void resizeFrame(texture2d<float, access::sample> source [[texture(0)]],
                        texture2d<float, access::write> output [[texture(1)]],
                        uint2 p [[thread_position_in_grid]]) {
    if (p.x >= output.get_width() || p.y >= output.get_height()) return;
    float2 uv = (float2(p) + 0.5f) / float2(output.get_width(), output.get_height());
    output.write(float4(source.sample(imageSampler, uv).rgb, 1), p);
}

// The delta belongs to this exact original frame. Never apply a previous
// frame's neural result to a newer capture: that ghosts moving windows/text.
kernel void compositeFrame(texture2d<float, access::sample> original [[texture(0)]],
                           texture2d<float, access::sample> networkInput [[texture(1)]],
                           texture2d<float, access::sample> networkOutput [[texture(2)]],
                           texture2d<float, access::write> output [[texture(3)]],
                           constant float &split [[buffer(0)]],
                           uint2 p [[thread_position_in_grid]]) {
    if (p.x >= output.get_width() || p.y >= output.get_height()) return;
    float2 uv = (float2(p) + 0.5f) / float2(output.get_width(), output.get_height());
    float3 native = original.sample(imageSampler, uv).rgb;
    float3 delta = networkOutput.sample(imageSampler, uv).rgb - networkInput.sample(imageSampler, uv).rgb;
    float3 color = uv.x < split ? native : clamp(native + delta, 0.0f, 1.0f);
    if (split > 0 && split < 1 && abs(float(p.x) - split * output.get_width()) < 1)
        color = float3(0.35, 0.9, 0.7);
    output.write(float4(color, 1), p);
}

// ---- Smooth Motion ----
// The network refreshes a few times per second. Between refreshes every captured
// frame is shown at once, with the latest enhancement residual carried along the
// scene motion. `map` holds, for each pixel of the current frame, the UV offset
// to the same surface point in the frame the residual was computed from.

constexpr sampler mipSampler(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);

kernel void neuralResidual(texture2d<float, access::read> networkInput [[texture(0)]],
                           texture2d<float, access::read> networkOutput [[texture(1)]],
                           texture2d<float, access::write> residual [[texture(2)]],
                           uint2 p [[thread_position_in_grid]]) {
    if (p.x >= residual.get_width() || p.y >= residual.get_height()) return;
    residual.write(float4(networkOutput.read(p).rgb - networkInput.read(p).rgb, 1), p);
}

kernel void motionMapReset(texture2d<float, access::write> map [[texture(0)]],
                           uint2 p [[thread_position_in_grid]]) {
    if (p.x >= map.get_width() || p.y >= map.get_height()) return;
    map.write(float4(0, 0, 1, 1), p);
}

// xy: UV offset to the reference frame, z: accumulated flow agreement,
// w: z gated by how well the reference frame matches the current one there.
kernel void motionMapAdvance(texture2d<float, access::sample> backward [[texture(0)]],
                             texture2d<float, access::sample> forward [[texture(1)]],
                             texture2d<float, access::sample> previousMap [[texture(2)]],
                             texture2d<float, access::sample> current [[texture(3)]],
                             texture2d<float, access::sample> reference [[texture(4)]],
                             texture2d<float, access::write> nextMap [[texture(5)]],
                             uint2 p [[thread_position_in_grid]]) {
    if (p.x >= nextMap.get_width() || p.y >= nextMap.get_height()) return;
    float2 extent = float2(nextMap.get_width(), nextMap.get_height());
    float2 uv = (float2(p) + 0.5f) / extent;
    float2 flowGrid = float2(backward.get_width(), backward.get_height());
    float2 working = float2(current.get_width(), current.get_height());
    float2 step = backward.sample(imageSampler, uv).rg / flowGrid;
    if (!all(isfinite(step))) { nextMap.write(float4(0), p); return; }
    float2 previousUV = uv + step;
    float2 reverse = forward.sample(imageSampler, previousUV).rg / flowGrid;
    bool inside = all(previousUV >= 0.0f) && all(previousUV <= 1.0f) && all(isfinite(reverse));
    float mismatch = length((step + reverse) * working);
    float tolerance = 0.75f + 0.1f * length(step * working);
    float agreement = inside ? 1.0f - smoothstep(tolerance, 2.0f * tolerance + 0.5f, mismatch) : 0.0f;
    float4 previous = previousMap.sample(imageSampler, previousUV);
    float2 offset = step + previous.xy;
    float confidence = min(agreement, previous.z);
    float2 referenceUV = uv + offset;
    bool insideReference = all(referenceUV >= 0.0f) && all(referenceUV <= 1.0f);
    float3 difference = abs(current.sample(imageSampler, uv).rgb - reference.sample(imageSampler, referenceUV).rgb);
    float photo = clamp((0.12f - dot(difference, float3(1.0f / 3.0f))) / 0.09f, 0.0f, 1.0f);
    nextMap.write(float4(offset, confidence, insideReference ? confidence * photo : 0.0f), p);
}

struct ReprojectParameters { float split; float softLevel; float fresh; };

static inline float lumaAt(texture2d<float, access::sample> image, float2 uv) {
    return dot(image.sample(imageSampler, uv).rgb, float3(0.299f, 0.587f, 0.114f));
}

// Optical flow comes on a coarse grid (one vector per ~8×8 output pixels), so a
// single cell often straddles a moving edge. Each pixel therefore tries the
// vectors of its own and neighbouring cells and prefers the ones whose source
// patch in the reference frame best matches the current frame.
//
// The work is split by the resolution each part needs, so its cost does not
// grow with the capture size:
//   1. reprojectCosts, flow working size: matching cost of the nine candidates.
//   2. reprojectResidual, processing size: blend the candidates' residuals.
//   3. presentFrame, capture size: add the carried residual to the capture.

// The nine candidates are this pixel's vector and those one cell away,
// interpolated so the set slides smoothly instead of jumping at cell borders.
kernel void reprojectCosts(texture2d<float, access::sample> map [[texture(0)]],
                           texture2d<float, access::sample> reference [[texture(1)]],
                           texture2d<float, access::sample> current [[texture(2)]],
                           texture2d<float, access::write> costsA [[texture(3)]],
                           texture2d<float, access::write> costsB [[texture(4)]],
                           texture2d<float, access::write> costsC [[texture(5)]],
                           uint2 p [[thread_position_in_grid]]) {
    if (p.x >= costsA.get_width() || p.y >= costsA.get_height()) return;
    float2 uv = (float2(p) + 0.5f) / float2(costsA.get_width(), costsA.get_height());
    float2 cell = 1.0f / float2(map.get_width(), map.get_height());
    float2 pixel = 1.0f / float2(current.get_width(), current.get_height());
    const float2 taps[5] = {float2(0), float2(1, 0), float2(-1, 0), float2(0, 1), float2(0, -1)};
    float here[5];
    for (int t = 0; t < 5; t++) here[t] = lumaAt(current, uv + taps[t] * pixel);
    float costs[9];
    for (int k = 0; k < 9; k++) {
        int2 d = int2(k % 3 - 1, k / 3 - 1);
        float2 referenceUV = uv + map.sample(imageSampler, uv + float2(d) * cell).xy;
        float cost = 0.0f;
        for (int t = 0; t < 5; t++)
            cost += abs(lumaAt(reference, referenceUV + taps[t] * pixel) - here[t]);
        cost = cost * 0.2f + 0.002f * float(abs(d.x) + abs(d.y));
        if (any(referenceUV < 0.0f) || any(referenceUV > 1.0f)) cost += 1.0f;
        costs[k] = cost;
    }
    costsA.write(float4(costs[0], costs[1], costs[2], costs[3]), p);
    costsB.write(float4(costs[4], costs[5], costs[6], costs[7]), p);
    costsC.write(float4(costs[8], 0, 0, 1), p);
}

// Blend the candidates' residuals by how well each source matches, instead of
// a hard pick, so the choice can't flip in 8-pixel blocks.
kernel void reprojectResidual(texture2d<float, access::sample> residual [[texture(0)]],
                              texture2d<float, access::sample> map [[texture(1)]],
                              texture2d<float, access::sample> costsA [[texture(2)]],
                              texture2d<float, access::sample> costsB [[texture(3)]],
                              texture2d<float, access::sample> costsC [[texture(4)]],
                              texture2d<float, access::write> carried [[texture(5)]],
                              texture2d<float, access::sample> shown [[texture(6)]],
                              texture2d<float, access::sample> step [[texture(7)]],
                              constant ReprojectParameters &parameters [[buffer(0)]],
                              uint2 p [[thread_position_in_grid]]) {
    if (p.x >= carried.get_width() || p.y >= carried.get_height()) return;
    float2 uv = (float2(p) + 0.5f) / float2(carried.get_width(), carried.get_height());
    float2 cell = 1.0f / float2(map.get_width(), map.get_height());
    float4 a = costsA.sample(imageSampler, uv), b = costsB.sample(imageSampler, uv);
    float costs[9] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, costsC.sample(imageSampler, uv).x};
    float bestCost = costs[0];
    for (int k = 1; k < 9; k++) bestCost = min(bestCost, costs[k]);
    float3 sharp = 0.0f, soft = 0.0f;
    float confidence = 0.0f, total = 0.0f;
    for (int k = 0; k < 9; k++) {
        int2 d = int2(k % 3 - 1, k / 3 - 1);
        float4 candidate = map.sample(imageSampler, uv + float2(d) * cell);
        float weight = exp((bestCost - costs[k]) * 150.0f);
        float2 referenceUV = uv + candidate.xy;
        sharp += weight * residual.sample(mipSampler, referenceUV, level(0.0f)).rgb;
        soft += weight * residual.sample(mipSampler, referenceUV, level(parameters.softLevel)).rgb;
        confidence += weight * candidate.z;
        total += weight;
    }
    sharp /= total; soft /= total; confidence /= total;
    // Fine-scale check: if even the best vector's source doesn't look like this
    // pixel, it's newly revealed or mis-tracked, and the detail would be stale.
    float match = 1.0f - smoothstep(0.025f, 0.07f, bestCost);
    float scene = smoothstep(0.10f, 0.35f, map.sample(mipSampler, float2(0.5f), level(16.0f)).w);
    float3 delta = mix(soft * scene, sharp, confidence * match);
    // A residual that has just arrived fades in over what was on screen, which
    // follows the last flow step, so its extra detail does not pop.
    if (parameters.fresh < 1.0f) {
        float2 back = step.sample(imageSampler, uv).rg / float2(step.get_width(), step.get_height());
        delta = mix(shown.sample(imageSampler, uv + back).rgb, delta, parameters.fresh);
    }
    carried.write(float4(delta, 1), p);
}

kernel void presentFrame(texture2d<float, access::sample> original [[texture(0)]],
                         texture2d<float, access::sample> carried [[texture(1)]],
                         texture2d<float, access::write> output [[texture(2)]],
                         constant ReprojectParameters &parameters [[buffer(0)]],
                         uint2 p [[thread_position_in_grid]]) {
    if (p.x >= output.get_width() || p.y >= output.get_height()) return;
    float2 uv = (float2(p) + 0.5f) / float2(output.get_width(), output.get_height());
    float3 native = original.sample(imageSampler, uv).rgb;
    float3 color = uv.x < parameters.split ? native
        : clamp(native + carried.sample(imageSampler, uv).rgb, 0.0f, 1.0f);
    if (parameters.split > 0 && parameters.split < 1 && abs(float(p.x) - parameters.split * output.get_width()) < 1)
        color = float3(0.35, 0.9, 0.7);
    output.write(float4(color, 1), p);
}

struct VertexOutput { float4 position [[position]]; float2 uv; };
vertex VertexOutput screenVertex(uint id [[vertex_id]]) {
    float2 positions[] = {float2(-1,-1), float2(3,-1), float2(-1,3)};
    float2 uvs[] = {float2(0,1), float2(2,1), float2(0,-1)};
    return {float4(positions[id], 0, 1), uvs[id]};
}
fragment float4 screenFragment(VertexOutput in [[stage_in]], texture2d<float> frame [[texture(0)]]) {
    return float4(frame.sample(imageSampler, in.uv).rgb, 1);
}
