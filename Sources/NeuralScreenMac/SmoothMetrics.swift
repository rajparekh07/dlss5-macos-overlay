import Foundation
import CoreVideo

/// Image metrics for the Smooth Motion harness, on the CPU in float RGB (0…1).
///
/// - Low/high split: the error is split at a 16-pixel box low-pass (at 1080p),
///   because the network's effect is mostly broad tone and the fine part is
///   what warping mistakes damage.
/// - Moving edges: pixels with a spatial luma edge that also changed since the
///   previous source frame (Codex's mask), where ghosting and smear show.
/// - Landing step: how much the low-pass residual on screen changes from one
///   displayed frame to the next along the motion, on frames where a new
///   network result lands against the others (Fable's flicker metric).
struct RGBImage {
    let width: Int, height: Int
    var values: [Float]

    init(width: Int, height: Int, values: [Float]? = nil) {
        self.width = width; self.height = height
        self.values = values ?? [Float](repeating: 0, count: width * height * 3)
    }

    /// Reads a BGRA buffer, averaging `factor`×`factor` blocks.
    init(_ buffer: CVPixelBuffer, factor: Int = 1) {
        CVPixelBufferLockBaseAddress(buffer, .readOnly); defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let base = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        let w = CVPixelBufferGetWidth(buffer) / factor, h = CVPixelBufferGetHeight(buffer) / factor
        self.init(width: w, height: h)
        let scale = 1 / (255 * Float(factor * factor))
        values.withUnsafeMutableBufferPointer { out in
            for y in 0..<h { for x in 0..<w {
                var r = 0, g = 0, b = 0
                for dy in 0..<factor {
                    let row = base + (y * factor + dy) * stride + x * factor * 4
                    for dx in 0..<factor { b += Int(row[4 * dx]); g += Int(row[4 * dx + 1]); r += Int(row[4 * dx + 2]) }
                }
                let o = 3 * (y * w + x)
                out[o] = Float(r) * scale; out[o + 1] = Float(g) * scale; out[o + 2] = Float(b) * scale
            } }
        }
    }

    static func - (a: RGBImage, b: RGBImage) -> RGBImage {
        var out = a
        for k in 0..<out.values.count { out.values[k] -= b.values[k] }
        return out
    }

    var meanAbs: Double {
        var total: Double = 0
        for v in values { total += Double(abs(v)) }
        return total / Double(max(1, values.count))
    }

    /// Means over `block`×`block` cells (partial cells at the edges average what they hold).
    func pooled(_ block: Int) -> RGBImage {
        let w = (width + block - 1) / block, h = (height + block - 1) / block
        var out = RGBImage(width: w, height: h)
        var counts = [Float](repeating: 0, count: w * h)
        for y in 0..<height { for x in 0..<width {
            let cell = (y / block) * w + x / block, i = 3 * (y * width + x)
            out.values[3 * cell] += values[i]; out.values[3 * cell + 1] += values[i + 1]; out.values[3 * cell + 2] += values[i + 2]
            counts[cell] += 1
        } }
        for cell in 0..<(w * h) { for c in 0..<3 { out.values[3 * cell + c] /= counts[cell] } }
        return out
    }

    /// Bilinear resampling to `width`×`height` (pixel centres aligned, edges clamped).
    func resized(_ width: Int, _ height: Int) -> RGBImage {
        var out = RGBImage(width: width, height: height)
        let sx = Float(self.width) / Float(width), sy = Float(self.height) / Float(height)
        for y in 0..<height { for x in 0..<width {
            let pixel = sample((Float(x) + 0.5) * sx - 0.5, (Float(y) + 0.5) * sy - 0.5)
            let o = 3 * (y * width + x)
            out.values[o] = pixel.0; out.values[o + 1] = pixel.1; out.values[o + 2] = pixel.2
        } }
        return out
    }

    /// Bilinear sample at pixel coordinates (0 is the first pixel's centre), edges clamped.
    func sample(_ fx: Float, _ fy: Float) -> (Float, Float, Float) {
        let cx = min(Float(width - 1), max(0, fx)), cy = min(Float(height - 1), max(0, fy))
        let x0 = Int(cx), y0 = Int(cy), x1 = min(width - 1, x0 + 1), y1 = min(height - 1, y0 + 1)
        let tx = cx - Float(x0), ty = cy - Float(y0)
        func at(_ x: Int, _ y: Int, _ c: Int) -> Float { values[3 * (y * width + x) + c] }
        func channel(_ c: Int) -> Float {
            (at(x0, y0, c) * (1 - tx) + at(x1, y0, c) * tx) * (1 - ty) + (at(x0, y1, c) * (1 - tx) + at(x1, y1, c) * tx) * ty
        }
        return (channel(0), channel(1), channel(2))
    }

    /// Each pixel x takes this image at x + flow(x); `flow` may be on a coarser grid,
    /// in that grid's pixels.
    func warped(by flow: DISFlow.Flow) -> RGBImage {
        var out = RGBImage(width: width, height: height)
        let gx = Float(flow.width) / Float(width), gy = Float(flow.height) / Float(height)
        for y in 0..<height { for x in 0..<width {
            let (u, v) = flow.sample((Float(x) + 0.5) * gx - 0.5, (Float(y) + 0.5) * gy - 0.5)
            let pixel = sample(Float(x) + u / gx, Float(y) + v / gy)
            let o = 3 * (y * width + x)
            out.values[o] = pixel.0; out.values[o + 1] = pixel.1; out.values[o + 2] = pixel.2
        } }
        return out
    }
}

extension DISFlow.Flow {
    func sample(_ fx: Float, _ fy: Float) -> (Float, Float) {
        let cx = min(Float(width - 1), max(0, fx)), cy = min(Float(height - 1), max(0, fy))
        let x0 = Int(cx), y0 = Int(cy), x1 = min(width - 1, x0 + 1), y1 = min(height - 1, y0 + 1)
        let tx = cx - Float(x0), ty = cy - Float(y0)
        func mix(_ a: [Float]) -> Float {
            (a[y0 * width + x0] * (1 - tx) + a[y0 * width + x1] * tx) * (1 - ty) + (a[y1 * width + x0] * (1 - tx) + a[y1 * width + x1] * tx) * ty
        }
        return (mix(u), mix(v))
    }

    /// Reads a two-channel half-float flow buffer (VideoToolbox's format).
    init(buffer: CVPixelBuffer) {
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        self.init(width: w, height: h)
        CVPixelBufferLockBaseAddress(buffer, .readOnly); defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let base = CVPixelBufferGetBaseAddress(buffer)!, stride = CVPixelBufferGetBytesPerRow(buffer)
        for y in 0..<h {
            let row = (base + y * stride).assumingMemoryBound(to: Float16.self)
            for x in 0..<w {
                let a = Float(row[2 * x]), b = Float(row[2 * x + 1])
                u[y * w + x] = a.isFinite ? a : 0; v[y * w + x] = b.isFinite ? b : 0
            }
        }
    }

    /// The motion from this frame two steps back: `self` then `earlier` (which lives
    /// on the frame `self` points into), on this flow's grid.
    func chained(with earlier: DISFlow.Flow) -> DISFlow.Flow {
        var out = self
        let sx = Float(earlier.width) / Float(width), sy = Float(earlier.height) / Float(height)
        for y in 0..<height { for x in 0..<width {
            let k = y * width + x
            // Where this pixel lands in the earlier flow's grid.
            let px = (Float(x) + 0.5 + u[k]) * sx - 0.5, py = (Float(y) + 0.5 + v[k]) * sy - 0.5
            let (a, b) = earlier.sample(px, py)
            out.u[k] += a / sx; out.v[k] += b / sy
        } }
        return out
    }
}

enum SmoothMetrics {
    /// Motion on `current` pointing into `previous` at 960×540, with DIS's slow
    /// reference preset: independent of what either presentation estimator does.
    static func motion(current: CVPixelBuffer, previous: CVPixelBuffer) throws -> DISFlow.Flow {
        let preset = DISFlow.reference
        let a = try DISFlow.Pyramid(buffer: downscaled(current), finestLevel: 0, patch: preset.patch)
        let b = try DISFlow.Pyramid(buffer: downscaled(previous), finestLevel: 0, patch: preset.patch)
        return DISFlow.estimate(from: a, to: b, preset: preset)
    }

    /// 960×540-class BGRA copy by block averaging.
    private static func downscaled(_ buffer: CVPixelBuffer) throws -> CVPixelBuffer {
        let factor = max(1, CVPixelBufferGetWidth(buffer) / 960)
        let image = RGBImage(buffer, factor: factor)
        var out: CVPixelBuffer?
        CVPixelBufferCreate(nil, image.width, image.height, kCVPixelFormatType_32BGRA, nil, &out)
        guard let out else { throw PortError.message("Could not allocate a metrics buffer.") }
        CVPixelBufferLockBaseAddress(out, []); defer { CVPixelBufferUnlockBaseAddress(out, []) }
        let base = CVPixelBufferGetBaseAddress(out)!.assumingMemoryBound(to: UInt8.self), stride = CVPixelBufferGetBytesPerRow(out)
        for y in 0..<image.height { for x in 0..<image.width {
            let i = 3 * (y * image.width + x), p = base + y * stride + 4 * x
            p[0] = UInt8(min(255, max(0, image.values[i + 2] * 255 + 0.5)))
            p[1] = UInt8(min(255, max(0, image.values[i + 1] * 255 + 0.5)))
            p[2] = UInt8(min(255, max(0, image.values[i] * 255 + 0.5))); p[3] = 255
        } }
        return out
    }

    /// Error split at a box low-pass of `block` pixels: (low-pass part, high-pass part).
    static func split(_ difference: RGBImage, block: Int) -> (low: Double, high: Double) {
        let low = difference.pooled(block).resized(difference.width, difference.height)
        var lowTotal: Double = 0, highTotal: Double = 0
        for k in 0..<difference.values.count {
            lowTotal += Double(abs(low.values[k])); highTotal += Double(abs(difference.values[k] - low.values[k]))
        }
        let n = Double(max(1, difference.values.count))
        return (lowTotal / n, highTotal / n)
    }

    /// Codex's moving-edge mask on 8-bit luma: a spatial edge (backward difference ≥ 12)
    /// that also changed by ≥ 16 since the previous source frame.
    static func movingEdges(current: CVPixelBuffer, previous: CVPixelBuffer) -> [Bool] {
        let a = luma(current), b = luma(previous)
        let w = CVPixelBufferGetWidth(current), h = CVPixelBufferGetHeight(current)
        var mask = [Bool](repeating: false, count: w * h)
        for y in 0..<h { for x in 0..<w {
            let k = y * w + x
            let dy = y > 0 ? abs(a[k] - a[k - w]) : 0, dx = x > 0 ? abs(a[k] - a[k - 1]) : 0
            mask[k] = abs(a[k] - b[k]) >= 16 && max(dx, dy) >= 12
        } }
        return mask
    }

    private static func luma(_ buffer: CVPixelBuffer) -> [Int] {
        CVPixelBufferLockBaseAddress(buffer, .readOnly); defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let base = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
        var out = [Int](repeating: 0, count: w * h)
        for y in 0..<h { for x in 0..<w {
            let p = base + y * stride + 4 * x
            out[y * w + x] = (77 * Int(p[2]) + 150 * Int(p[1]) + 29 * Int(p[0])) >> 8
        } }
        return out
    }

    /// Mean absolute RGB error (0…1) over the masked pixels; nil if none are.
    static func maskedError(_ a: CVPixelBuffer, _ b: CVPixelBuffer, mask: [Bool]) -> Double? {
        CVPixelBufferLockBaseAddress(a, .readOnly); CVPixelBufferLockBaseAddress(b, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(a, .readOnly); CVPixelBufferUnlockBaseAddress(b, .readOnly) }
        let pa = CVPixelBufferGetBaseAddress(a)!.assumingMemoryBound(to: UInt8.self)
        let pb = CVPixelBufferGetBaseAddress(b)!.assumingMemoryBound(to: UInt8.self)
        let sa = CVPixelBufferGetBytesPerRow(a), sb = CVPixelBufferGetBytesPerRow(b)
        let w = CVPixelBufferGetWidth(a), h = CVPixelBufferGetHeight(a)
        var total = 0, count = 0
        for y in 0..<h { for x in 0..<w where mask[y * w + x] {
            for c in 0..<3 { total += abs(Int(pa[y * sa + 4 * x + c]) - Int(pb[y * sb + 4 * x + c])) }
            count += 1
        } }
        return count > 0 ? Double(total) / Double(count * 3 * 255) : nil
    }
}

/// Collects the harness metrics frame by frame.
struct SmoothMetricsAccumulator {
    private var lowError = [Double](), highError = [Double](), edgeError = [Double](), edgeUnprocessed = [Double]()
    private var edgeFraction = [Double]()
    private var byAge = [Int: [Double]]()
    private var stepLanding = [Double](), stepOther = [Double](), stepIdeal = [Double]()
    private var highStepLanding = [Double](), highStepOther = [Double]()
    private var previous: (index: Int, original: RGBImage, ideal: RGBImage, shown: RGBImage, age: Double)?

    /// `age` is the residual age in milliseconds; `sourceFrameMilliseconds` turns it into frames.
    /// `motion` is `SmoothMetrics.motion(current: original, previous: previousOriginal)`.
    mutating func add(index: Int, original: CVPixelBuffer, previousOriginal: CVPixelBuffer?, ideal: CVPixelBuffer,
                      shown: CVPixelBuffer, smoothError: Double, age: Double, sourceFrameMilliseconds: Double,
                      motion: DISFlow.Flow?) throws {
        let full = RGBImage(shown) - RGBImage(ideal)
        let parts = SmoothMetrics.split(full, block: 16 * CVPixelBufferGetWidth(shown) / 1920)
        lowError.append(parts.low); highError.append(parts.high)
        byAge[Int((age / sourceFrameMilliseconds).rounded()), default: []].append(smoothError)
        if let previousOriginal {
            let mask = SmoothMetrics.movingEdges(current: original, previous: previousOriginal)
            if let error = SmoothMetrics.maskedError(shown, ideal, mask: mask) { edgeError.append(error) }
            if let error = SmoothMetrics.maskedError(original, ideal, mask: mask) { edgeUnprocessed.append(error) }
            edgeFraction.append(Double(mask.filter { $0 }.count) / Double(mask.count))
        }
        // Landing step at 960×540, low-pass over 8×8 there (16 px at 1080p).
        let factor = max(1, CVPixelBufferGetWidth(original) / 960)
        let o = RGBImage(original, factor: factor), n = RGBImage(ideal, factor: factor), s = RGBImage(shown, factor: factor)
        if let last = previous, last.index == index - 1, let flow = motion {
            let idealStep = (n - o) - (last.ideal - last.original).warped(by: flow)
            let shownStep = (s - o) - (last.shown - last.original).warped(by: flow)
            stepIdeal.append(idealStep.pooled(8).meanAbs)
            let low = shownStep.pooled(8).meanAbs
            let high = SmoothMetrics.split(shownStep, block: 8).high
            if age < last.age { stepLanding.append(low); highStepLanding.append(high) }
            else { stepOther.append(low); highStepOther.append(high) }
        }
        previous = (index, o, n, s, age)
    }

    private func mean(_ values: [Double]) -> Double { values.reduce(0, +) / Double(max(1, values.count)) }

    var report: [String: Any] {
        var ages = [String: Double]()
        for (age, values) in byAge { ages["\(age)"] = mean(values) }
        return ["lowPassMAE": mean(lowError), "highPassMAE": mean(highError), "movingEdgeMAE": mean(edgeError),
                "movingEdgeUnprocessedMAE": mean(edgeUnprocessed), "movingEdgeFraction": mean(edgeFraction),
                "landingStepLowPass": mean(stepLanding), "otherStepLowPass": mean(stepOther), "idealStepLowPass": mean(stepIdeal),
                "landingStepHighPass": mean(highStepLanding), "otherStepHighPass": mean(highStepOther),
                "maeByResidualAgeFrames": ages]
    }

    func printSummary() {
        print(String(format: "SPLIT smooth error at a 16 px low-pass (1080p): low-pass %.5f, high-pass %.5f", mean(lowError), mean(highError)))
        print(String(format: "EDGES moving-edge MAE: smooth %.5f, unprocessed %.5f (%.2f%% of pixels)",
                     mean(edgeError), mean(edgeUnprocessed), mean(edgeFraction) * 100))
        print(String(format: "STEP low-pass residual change along motion: landing %.5f (%d), other %.5f (%d), network on every frame %.5f; high-pass: landing %.5f, other %.5f",
                     mean(stepLanding), stepLanding.count, mean(stepOther), stepOther.count, mean(stepIdeal),
                     mean(highStepLanding), mean(highStepOther)))
        let ages = byAge.keys.sorted().map { String(format: "%d: %.5f (%d)", $0, mean(byAge[$0]!), byAge[$0]!.count) }
        print("AGE smooth MAE by residual age in source frames: " + ages.joined(separator: ", "))
    }
}
