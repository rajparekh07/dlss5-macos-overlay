import Foundation
import CoreVideo
import simd

/// Dense inverse search optical flow (Kroeger et al., ECCV 2016) on the CPU.
///
/// Coarse to fine over a luma pyramid: at every level a grid of overlapping
/// patches each finds its own translation by inverse-compositional
/// Lucas–Kanade on mean-normalised intensities, starting from the coarser
/// level's flow or a neighbour's when that matches better, and the patch
/// vectors are then blended per pixel, weighted by how well each one fits.
///
/// It takes the presenter's 960×540 working frames and returns flow on the
/// grid of its finest level, in that grid's pixels, as VideoToolbox does.
/// Both directions run in parallel on two cores, off the GPU queue.
final class DISFlow: @unchecked Sendable {
    struct Preset: Sendable {
        /// Finest level computed; level 0 is the 960×540 input.
        var finestLevel: Int
        var patch: Int
        var stride: Int
        /// Gauss–Newton steps per patch, split over the two propagation passes.
        var iterations: Int
        /// Smoothing passes over the finest flow (0: none).
        var smoothing: Int
        /// Parallel stripes of patch rows per direction.
        var stripes = 1
    }
    /// The presenter's setting: 960×540 flow from 8×8 patches that tile each level
    /// (a stride over the patch size leaves pixels without a vector), on three
    /// stripes per direction. Round 3 measured it against VideoToolbox in the
    /// harness: better residual transfer and moving-edge error on real footage.
    static let realtime = Preset(finestLevel: 0, patch: 8, stride: 8, iterations: 8, smoothing: 0, stripes: 3)
    /// Slower, for measuring motion offline in the harness.
    static let reference = Preset(finestLevel: 0, patch: 8, stride: 3, iterations: 16, smoothing: 2)

    let preset: Preset
    private var cached: (buffer: CVPixelBuffer, pyramid: Pyramid)?

    init(preset: Preset = DISFlow.presentation) { self.preset = preset }
    /// The presenter's preset; diagnostics may override it with
    /// `DIS_PRESET=level,stride,iterations,smoothing,stripes`.
    static var presentation: Preset {
        let v = (ProcessInfo.processInfo.environment["DIS_PRESET"] ?? "").split(separator: ",").compactMap { Int($0) }
        guard v.count == 5 else { return realtime }
        return Preset(finestLevel: v[0], patch: 8, stride: v[1], iterations: v[2], smoothing: v[3], stripes: v[4])
    }
    static let profiling = ProcessInfo.processInfo.environment["DIS_PROFILE"] != nil

    /// Grid size of the returned flow for a working frame of `width`×`height`.
    func gridSize(width: Int, height: Int) -> (width: Int, height: Int) {
        var w = width, h = height
        for _ in 0..<preset.finestLevel { w /= 2; h /= 2 }
        return (w, h)
    }

    /// `backward` lives on `current` and points into `previous`; `forward` the other way.
    func process(previous: CVPixelBuffer, current: CVPixelBuffer) throws -> (forward: Flow, backward: Flow) {
        let previousPyramid: Pyramid
        if let cached, cached.buffer === previous { previousPyramid = cached.pyramid }
        else { previousPyramid = try Pyramid(buffer: previous, finestLevel: preset.finestLevel, patch: preset.patch) }
        let t0 = Self.profiling ? ProcessInfo.processInfo.systemUptime : 0
        let currentPyramid = try Pyramid(buffer: current, finestLevel: preset.finestLevel, patch: preset.patch)
        cached = (current, currentPyramid)
        let t1 = ProcessInfo.processInfo.systemUptime
        defer { if Self.profiling { print(String(format: "DISPROFILE pyramid %.2f ms, both directions %.2f ms", (t1 - t0) * 1000, (ProcessInfo.processInfo.systemUptime - t1) * 1000)) } }
        var results = [Flow?](repeating: nil, count: 2)
        let preset = self.preset
        results.withUnsafeMutableBufferPointer { slots in
            let slots = UnsafeMutableBufferPointerBox(slots)
            DispatchQueue.concurrentPerform(iterations: 2) { direction in
                slots.pointer[direction] = direction == 0
                    ? Self.estimate(from: previousPyramid, to: currentPyramid, preset: preset)
                    : Self.estimate(from: currentPyramid, to: previousPyramid, preset: preset)
            }
        }
        return (results[0]!, results[1]!)
    }

    /// Writes a flow into a two-channel half-float buffer, the format VideoToolbox returns.
    static func write(_ flow: Flow, to buffer: CVPixelBuffer) {
        CVPixelBufferLockBaseAddress(buffer, []); defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let base = CVPixelBufferGetBaseAddress(buffer)!
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        for y in 0..<flow.height {
            let row = (base + y * stride).assumingMemoryBound(to: Float16.self)
            for x in 0..<flow.width {
                row[2 * x] = Float16(flow.u[y * flow.width + x])
                row[2 * x + 1] = Float16(flow.v[y * flow.width + x])
            }
        }
    }

    // MARK: - Data

    struct Flow {
        let width: Int, height: Int
        var u: [Float], v: [Float]
        init(width: Int, height: Int) {
            self.width = width; self.height = height
            u = [Float](repeating: 0, count: width * height); v = u
        }
    }

    final class Plane {
        let width: Int, height: Int
        var pixels: [Float]
        init(width: Int, height: Int) {
            self.width = width; self.height = height
            pixels = [Float](repeating: 0, count: width * height)
        }
        func halved() -> Plane {
            let next = Plane(width: max(1, width / 2), height: max(1, height / 2))
            pixels.withUnsafeBufferPointer { source in
                next.pixels.withUnsafeMutableBufferPointer { target in
                    for y in 0..<next.height {
                        let a = 2 * y * width, b = a + width
                        for x in 0..<next.width {
                            target[y * next.width + x] = 0.25 * (source[a + 2 * x] + source[a + 2 * x + 1] + source[b + 2 * x] + source[b + 2 * x + 1])
                        }
                    }
                }
            }
            return next
        }
    }

    /// Luma (0…255) and its Sobel gradients per level, finest first.
    final class Pyramid {
        let levels: [Plane]
        let gradientX: [Plane]
        let gradientY: [Plane]
        let finestLevel: Int

        init(buffer: CVPixelBuffer, finestLevel: Int, patch: Int) throws {
            let base = try Self.luma(buffer)
            var plane = base
            for _ in 0..<finestLevel { plane = plane.halved() }
            var levels = [plane]
            // Stop while a level still holds a few patches across.
            while min(plane.width, plane.height) / 2 >= 2 * patch, levels.count < 6 {
                plane = plane.halved(); levels.append(plane)
            }
            self.levels = levels; self.finestLevel = finestLevel
            gradientX = levels.map { Self.sobel($0, horizontal: true) }
            gradientY = levels.map { Self.sobel($0, horizontal: false) }
        }

        /// Luma of an RGBA half-float or BGRA buffer.
        static func luma(_ buffer: CVPixelBuffer) throws -> Plane {
            let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
            CVPixelBufferLockBaseAddress(buffer, .readOnly); defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
            guard let base = CVPixelBufferGetBaseAddress(buffer) else { throw PortError.message("Cannot read the frame for motion estimation.") }
            let stride = CVPixelBufferGetBytesPerRow(buffer)
            let plane = Plane(width: width, height: height)
            switch CVPixelBufferGetPixelFormatType(buffer) {
            case kCVPixelFormatType_64RGBAHalf:
                plane.pixels.withUnsafeMutableBufferPointer { target in
                    for y in 0..<height {
                        let row = (base + y * stride).assumingMemoryBound(to: Float16.self)
                        for x in 0..<width {
                            let r = Float(row[4 * x]), g = Float(row[4 * x + 1]), b = Float(row[4 * x + 2])
                            target[y * width + x] = (0.299 * r + 0.587 * g + 0.114 * b) * 255
                        }
                    }
                }
            case kCVPixelFormatType_32BGRA:
                plane.pixels.withUnsafeMutableBufferPointer { target in
                    for y in 0..<height {
                        let row = (base + y * stride).assumingMemoryBound(to: UInt8.self)
                        for x in 0..<width {
                            target[y * width + x] = 0.114 * Float(row[4 * x]) + 0.587 * Float(row[4 * x + 1]) + 0.299 * Float(row[4 * x + 2])
                        }
                    }
                }
            default: throw PortError.message("Unsupported frame format for motion estimation.")
            }
            return plane
        }

        static func sobel(_ plane: Plane, horizontal: Bool) -> Plane {
            let w = plane.width, h = plane.height
            let out = Plane(width: w, height: h)
            plane.pixels.withUnsafeBufferPointer { p in
                out.pixels.withUnsafeMutableBufferPointer { o in
                    for y in 0..<h {
                        let ym = max(0, y - 1) * w, y0 = y * w, yp = min(h - 1, y + 1) * w
                        for x in 0..<w {
                            let xm = max(0, x - 1), xp = min(w - 1, x + 1)
                            if horizontal {
                                o[y0 + x] = ((p[ym + xp] - p[ym + xm]) + 2 * (p[y0 + xp] - p[y0 + xm]) + (p[yp + xp] - p[yp + xm])) * 0.125
                            } else {
                                o[y0 + x] = ((p[yp + xm] - p[ym + xm]) + 2 * (p[yp + x] - p[ym + x]) + (p[yp + xp] - p[ym + xp])) * 0.125
                            }
                        }
                    }
                }
            }
            return out
        }
    }

    // MARK: - Estimation

    /// Flow on `source`'s finest level such that source(x) ≈ target(x + flow(x)).
    static func estimate(from source: Pyramid, to target: Pyramid, preset: Preset) -> Flow {
        let count = min(source.levels.count, target.levels.count)
        var flow: Flow?
        var marks = [Double]()
        for level in stride(from: count - 1, through: 0, by: -1) {
            let i0 = source.levels[level], i1 = target.levels[level]
            var initial = Flow(width: i0.width, height: i0.height)
            if let coarse = flow { initial = upsample(coarse, to: i0.width, i0.height) }
            marks.append(ProcessInfo.processInfo.systemUptime)
            flow = refine(initial, i0: i0, gx: source.gradientX[level], gy: source.gradientY[level], i1: i1, preset: preset)
            marks.append(ProcessInfo.processInfo.systemUptime)
        }
        var result = flow!
        for _ in 0..<preset.smoothing { result = smooth(result, guide: source.levels[0]) }
        if profiling {
            marks.append(ProcessInfo.processInfo.systemUptime)
            print("DISLEVELS " + stride(from: 1, to: marks.count, by: 1).map { String(format: "%.2f", (marks[$0] - marks[$0 - 1]) * 1000) }.joined(separator: " "))
        }
        return result
    }

    private static func upsample(_ flow: Flow, to width: Int, _ height: Int) -> Flow {
        var out = Flow(width: width, height: height)
        let sx = Float(flow.width) / Float(width), sy = Float(flow.height) / Float(height)
        for y in 0..<height {
            let fy = max(0, (Float(y) + 0.5) * sy - 0.5)
            let y0 = min(flow.height - 1, Int(fy)), y1 = min(flow.height - 1, y0 + 1), ty = fy - Float(y0)
            for x in 0..<width {
                let fx = max(0, (Float(x) + 0.5) * sx - 0.5)
                let x0 = min(flow.width - 1, Int(fx)), x1 = min(flow.width - 1, x0 + 1), tx = fx - Float(x0)
                let a = y0 * flow.width, b = y1 * flow.width
                let u = (flow.u[a + x0] * (1 - tx) + flow.u[a + x1] * tx) * (1 - ty) + (flow.u[b + x0] * (1 - tx) + flow.u[b + x1] * tx) * ty
                let v = (flow.v[a + x0] * (1 - tx) + flow.v[a + x1] * tx) * (1 - ty) + (flow.v[b + x0] * (1 - tx) + flow.v[b + x1] * tx) * ty
                out.u[y * width + x] = u / sx; out.v[y * width + x] = v / sy
            }
        }
        return out
    }

    /// Patch positions along one axis: every `stride`, plus one flush with the far edge.
    private static func positions(_ extent: Int, patch: Int, stride: Int) -> [Int] {
        guard extent > patch else { return [0] }
        var values = Array(Swift.stride(from: 0, through: extent - patch, by: stride))
        if values.last! != extent - patch { values.append(extent - patch) }
        return values
    }

    private static func refine(_ initial: Flow, i0: Plane, gx: Plane, gy: Plane, i1: Plane, preset: Preset) -> Flow {
        let patch = min(preset.patch, i0.width, i0.height)
        let xs = positions(i0.width, patch: patch, stride: preset.stride)
        let ys = positions(i0.height, patch: patch, stride: preset.stride)
        let nx = xs.count, ny = ys.count
        var su = [Float](repeating: 0, count: nx * ny), sv = su
        let w = i0.width, h = i0.height
        // Start from the dense flow at each patch centre.
        for j in 0..<ny { for i in 0..<nx {
            let cx = min(w - 1, xs[i] + patch / 2), cy = min(h - 1, ys[j] + patch / 2)
            su[j * nx + i] = initial.u[cy * w + cx]; sv[j * nx + i] = initial.v[cy * w + cx]
        } }
        // Rows of patches split into stripes searched in parallel, each with its own
        // propagation, as OpenCV does; small levels stay in one stripe.
        let stripes = max(1, min(preset.stripes, ny / 8))
        i0.pixels.withUnsafeBufferPointer { p0 in gx.pixels.withUnsafeBufferPointer { pgx in gy.pixels.withUnsafeBufferPointer { pgy in
        i1.pixels.withUnsafeBufferPointer { p1 in su.withUnsafeMutableBufferPointer { pu in sv.withUnsafeMutableBufferPointer { pv in
            let pointers = SearchPointers(i0: p0.baseAddress!, gx: pgx.baseAddress!, gy: pgy.baseAddress!, i1: p1.baseAddress!,
                                          u: pu.baseAddress!, v: pv.baseAddress!)
            DispatchQueue.concurrentPerform(iterations: stripes) { stripe in
                let rows = (ny * stripe / stripes)..<(ny * (stripe + 1) / stripes)
                let search = PatchSearch(patch: patch, width: w, i0: pointers.i0, gx: pointers.gx, gy: pointers.gy,
                                         i1: pointers.i1, targetWidth: i1.width, targetHeight: i1.height)
                defer { search.deallocate() }
                let first = (preset.iterations + 1) / 2, second = preset.iterations / 2
                for j in rows { for i in 0..<nx {
                    let k = j * nx + i
                    search.run(x0: xs[i], y0: ys[j], index: k, u: pointers.u, v: pointers.v,
                               left: i > 0 ? k - 1 : -1, up: j > rows.lowerBound ? k - nx : -1, iterations: first)
                } }
                for j in rows.reversed() { for i in stride(from: nx - 1, through: 0, by: -1) {
                    let k = j * nx + i
                    search.run(x0: xs[i], y0: ys[j], index: k, u: pointers.u, v: pointers.v,
                               left: i < nx - 1 ? k + 1 : -1, up: j < rows.upperBound - 1 ? k + nx : -1, iterations: second)
                } }
            }
        } } } } } }
        return densify(u: su, v: sv, xs: xs, ys: ys, patch: patch, i0: i0, i1: i1)
    }

    /// One 8×8 patch's inverse-compositional search; each patch row is one SIMD8.
    private struct PatchSearch {
        typealias Row = SIMD8<Float>
        let width: Int
        let i0: UnsafePointer<Float>, gx: UnsafePointer<Float>, gy: UnsafePointer<Float>, i1: UnsafePointer<Float>
        let targetWidth: Int, targetHeight: Int
        let template: UnsafeMutablePointer<Row>, tgx: UnsafeMutablePointer<Row>, tgy: UnsafeMutablePointer<Row>
        let warped: UnsafeMutablePointer<Row>

        init(patch: Int, width: Int, i0: UnsafePointer<Float>, gx: UnsafePointer<Float>, gy: UnsafePointer<Float>,
             i1: UnsafePointer<Float>, targetWidth: Int, targetHeight: Int) {
            precondition(patch == 8, "DISFlow patches are 8×8")
            self.width = width
            self.i0 = i0; self.gx = gx; self.gy = gy; self.i1 = i1
            self.targetWidth = targetWidth; self.targetHeight = targetHeight
            template = .allocate(capacity: 8); tgx = .allocate(capacity: 8); tgy = .allocate(capacity: 8); warped = .allocate(capacity: 8)
        }
        func deallocate() { template.deallocate(); tgx.deallocate(); tgy.deallocate(); warped.deallocate() }

        @inline(__always) static func load(_ pointer: UnsafePointer<Float>) -> Row {
            UnsafeRawPointer(pointer).loadUnaligned(as: Row.self)
        }

        /// Fills `warped` with the target patch at (x0, y0) moved by (u, v); false if (u, v) is unusable.
        @inline(__always) func sample(_ x0: Int, _ y0: Int, _ u: Float, _ v: Float) -> Bool {
            let fx = Float(x0) + u, fy = Float(y0) + v
            guard fx > -1e5, fx < 1e5, fy > -1e5, fy < 1e5 else { return false }
            let fix = fx.rounded(.down), fiy = fy.rounded(.down)
            let tx = fx - fix, ty = fy - fiy
            let w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty
            let ix = Int(fix), iy = Int(fiy)
            if ix >= 0, iy >= 0, ix + 9 <= targetWidth - 1, iy + 8 < targetHeight {
                var a = i1 + iy * targetWidth + ix
                var top0 = Self.load(a), top1 = Self.load(a + 1)
                for r in 0..<8 {
                    a += targetWidth
                    let bottom0 = Self.load(a), bottom1 = Self.load(a + 1)
                    warped[r] = w00 * top0 + w10 * top1 + w01 * bottom0 + w11 * bottom1
                    top0 = bottom0; top1 = bottom1
                }
            } else {
                for r in 0..<8 {
                    let ya = min(targetHeight - 1, max(0, iy + r)) * targetWidth, yb = min(targetHeight - 1, max(0, iy + r + 1)) * targetWidth
                    var row = Row()
                    for c in 0..<8 {
                        let xa = min(targetWidth - 1, max(0, ix + c)), xb = min(targetWidth - 1, max(0, ix + c + 1))
                        row[c] = w00 * i1[ya + xa] + w10 * i1[ya + xb] + w01 * i1[yb + xa] + w11 * i1[yb + xb]
                    }
                    warped[r] = row
                }
            }
            return true
        }

        @inline(__always) func meanDifference() -> Float {
            var sum = Row()
            for r in 0..<8 { sum += warped[r] - template[r] }
            return sum.sum() / 64
        }

        /// Mean-normalised SSD between the template and the target patch moved by (u, v).
        @inline(__always) func cost(_ x0: Int, _ y0: Int, _ u: Float, _ v: Float) -> Float {
            guard sample(x0, y0, u, v) else { return .infinity }
            let mean = meanDifference()
            var total = Row()
            for r in 0..<8 { let d = warped[r] - template[r] - mean; total += d * d }
            return total.sum()
        }

        /// Refines vector `index`, first trying the vectors at `left` and `up` (-1: none).
        func run(x0: Int, y0: Int, index: Int, u pu: UnsafeMutablePointer<Float>, v pv: UnsafeMutablePointer<Float>,
                 left: Int, up: Int, iterations: Int) {
            // Template, its centred gradients and their inverse Hessian.
            var sx = Row(), sy = Row()
            for r in 0..<8 {
                let s = (y0 + r) * width + x0
                template[r] = Self.load(i0 + s); tgx[r] = Self.load(gx + s); tgy[r] = Self.load(gy + s)
                sx += tgx[r]; sy += tgy[r]
            }
            let mgx = sx.sum() / 64, mgy = sy.sum() / 64
            var hxx = Row(), hxy = Row(), hyy = Row()
            for r in 0..<8 {
                tgx[r] -= mgx; tgy[r] -= mgy
                hxx += tgx[r] * tgx[r]; hxy += tgx[r] * tgy[r]; hyy += tgy[r] * tgy[r]
            }
            // Regularised so flat patches keep their starting vector.
            let xx = hxx.sum() + 0.64, xy = hxy.sum(), yy = hyy.sum() + 0.64
            let determinant = xx * yy - xy * xy
            guard determinant > 1e-6 else { return }
            let ixx = yy / determinant, ixy = -xy / determinant, iyy = xx / determinant
            var u = pu[index], v = pv[index]
            var best = cost(x0, y0, u, v)
            if left >= 0 {
                let candidate = cost(x0, y0, pu[left], pv[left])
                if candidate < best { best = candidate; u = pu[left]; v = pv[left] }
            }
            if up >= 0 {
                let candidate = cost(x0, y0, pu[up], pv[up])
                if candidate < best { best = candidate; u = pu[up]; v = pv[up] }
            }
            let startU = u, startV = v
            for _ in 0..<iterations {
                guard sample(x0, y0, u, v) else { break }
                let mean = meanDifference()
                var bx = Row(), by = Row()
                for r in 0..<8 {
                    let d = warped[r] - template[r] - mean
                    bx += tgx[r] * d; by += tgy[r] * d
                }
                let gx = bx.sum(), gy = by.sum()
                let du = ixx * gx + ixy * gy, dv = ixy * gx + iyy * gy
                u -= du; v -= dv
                if du * du + dv * dv < 1e-4 { break }
            }
            // A search that made the match worse keeps its starting vector.
            if !(u.isFinite && v.isFinite) || cost(x0, y0, u, v) > best { u = startU; v = startV }
            pu[index] = u; pv[index] = v
        }
    }

    /// Each pixel takes the vectors of the patches over it, weighted by how well each fits there.
    private static func densify(u su: [Float], v sv: [Float], xs: [Int], ys: [Int], patch: Int, i0: Plane, i1: Plane) -> Flow {
        typealias Row = SIMD8<Float>
        let w = i0.width, h = i0.height, nx = xs.count
        var flow = Flow(width: w, height: h)
        var weights = [Float](repeating: 0, count: w * h)
        i0.pixels.withUnsafeBufferPointer { p0 in i1.pixels.withUnsafeBufferPointer { p1 in
        flow.u.withUnsafeMutableBufferPointer { fu in flow.v.withUnsafeMutableBufferPointer { fv in
        weights.withUnsafeMutableBufferPointer { weight in
            let i0 = p0.baseAddress!, i1 = p1.baseAddress!
            let ou = fu.baseAddress!, ov = fv.baseAddress!, ow = weight.baseAddress!
            func load(_ p: UnsafePointer<Float>) -> Row { UnsafeRawPointer(p).loadUnaligned(as: Row.self) }
            func store(_ value: Row, _ p: UnsafeMutablePointer<Float>) { UnsafeMutableRawPointer(p).storeBytes(of: value, as: Row.self) }
            for (j, y0) in ys.enumerated() { for (i, x0) in xs.enumerated() {
                let u = su[j * nx + i], v = sv[j * nx + i]
                guard u.isFinite, v.isFinite, abs(u) < 1e5, abs(v) < 1e5 else { continue }
                let ix = Int((Float(x0) + u).rounded(.down)), iy = Int((Float(y0) + v).rounded(.down))
                let tx = Float(x0) + u - Float(ix), ty = Float(y0) + v - Float(iy)
                let w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty
                if patch == 8, ix >= 0, iy >= 0, ix + 9 <= w - 1, iy + 8 < h {
                    for r in 0..<8 {
                        let a = i1 + (iy + r) * w + ix, b = a + w
                        let warped = w00 * load(a) + w10 * load(a + 1) + w01 * load(b) + w11 * load(b + 1)
                        let o = (y0 + r) * w + x0
                        let difference = warped - load(i0 + o)
                        let magnitude = difference.replacing(with: -difference, where: difference .< 0)
                        let k = 1 / magnitude.replacing(with: 1, where: magnitude .< 1)
                        store(load(ou + o) + k * u, ou + o); store(load(ov + o) + k * v, ov + o); store(load(ow + o) + k, ow + o)
                    }
                    continue
                }
                for r in 0..<patch {
                    let y = y0 + r
                    let sy0 = min(h - 1, max(0, iy + r)), sy1 = min(h - 1, max(0, iy + r + 1))
                    for c in 0..<patch {
                        let x = x0 + c
                        let sx0 = min(w - 1, max(0, ix + c)), sx1 = min(w - 1, max(0, ix + c + 1))
                        let warped = w00 * i1[sy0 * w + sx0] + w10 * i1[sy0 * w + sx1] + w01 * i1[sy1 * w + sx0] + w11 * i1[sy1 * w + sx1]
                        let k = 1 / max(1, abs(warped - i0[y * w + x]))
                        ou[y * w + x] += k * u; ov[y * w + x] += k * v; ow[y * w + x] += k
                    }
                }
            } }
            for k in 0..<(w * h) where ow[k] > 0 { ou[k] /= ow[k]; ov[k] /= ow[k] }
        } } } } }
        return flow
    }

    /// Edge-aware 3×3 smoothing: neighbours with similar luma count more, so motion
    /// boundaries that follow image edges stay sharp.
    private static func smooth(_ flow: Flow, guide: Plane) -> Flow {
        let w = flow.width, h = flow.height
        guard guide.width == w, guide.height == h else { return flow }
        var out = flow
        for y in 0..<h { for x in 0..<w {
            let centre = guide.pixels[y * w + x]
            var su: Float = 0, sv: Float = 0, total: Float = 0
            for dy in -1...1 { for dx in -1...1 {
                let yy = min(h - 1, max(0, y + dy)), xx = min(w - 1, max(0, x + dx))
                let d = guide.pixels[yy * w + xx] - centre
                let k = 1 / (1 + d * d * 0.02)
                su += k * flow.u[yy * w + xx]; sv += k * flow.v[yy * w + xx]; total += k
            } }
            out.u[y * w + x] = su / total; out.v[y * w + x] = sv / total
        } }
        return out
    }
}

private struct SearchPointers: @unchecked Sendable {
    let i0: UnsafePointer<Float>, gx: UnsafePointer<Float>, gy: UnsafePointer<Float>, i1: UnsafePointer<Float>
    let u: UnsafeMutablePointer<Float>, v: UnsafeMutablePointer<Float>
}

private struct UnsafeMutableBufferPointerBox<Element>: @unchecked Sendable {
    let pointer: UnsafeMutableBufferPointer<Element>
    init(_ pointer: UnsafeMutableBufferPointer<Element>) { self.pointer = pointer }
}
