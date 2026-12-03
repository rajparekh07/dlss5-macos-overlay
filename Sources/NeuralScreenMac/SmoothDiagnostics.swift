import Foundation
import CoreGraphics
import CoreVideo
import ImageIO
import ScreenCore

/// `--smooth-test --sequence DIR`: measures Smooth Motion against the frames the
/// network would produce if it could run on every capture.
///
/// Quality runs in virtual time: each network result is used `--latency-frames`
/// presented frames after its capture, as in a live session, so the numbers do
/// not depend on machine load. Timing then replays the frames in real time.
enum SmoothDiagnostics {
    /// `size` rescales every frame, for example to the pixel size of a Retina capture.
    static func loadFrames(_ directory: URL, surfaces: MetalFrames, size: FrameSize? = nil) throws -> [CVPixelBuffer] {
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension.lowercased() == "png" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard files.count >= 8 else { throw PortError.message("--sequence needs a folder with at least 8 PNG frames.") }
        return try files.map { url in
            guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
                let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
                throw PortError.message("Cannot decode \(url.lastPathComponent).")
            }
            let buffer = try surfaces.allocate(size ?? FrameSize(image.width / 2 * 2, image.height / 2 * 2))
            CVPixelBufferLockBaseAddress(buffer, []); defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
            guard let context = CGContext(data: CVPixelBufferGetBaseAddress(buffer), width: CVPixelBufferGetWidth(buffer),
                height: CVPixelBufferGetHeight(buffer), bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue) else {
                throw PortError.message("Cannot draw \(url.lastPathComponent).")
            }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: CVPixelBufferGetWidth(buffer), height: CVPixelBufferGetHeight(buffer)))
            return buffer
        }
    }

    /// Mean Laplacian magnitude of the green channel: a measure of fine detail.
    static func detail(_ buffer: CVPixelBuffer) -> Double {
        CVPixelBufferLockBaseAddress(buffer, .readOnly); defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let base = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer), stride = CVPixelBufferGetBytesPerRow(buffer)
        var total = 0
        for y in 1..<(height - 1) {
            let row = base + y * stride + 1
            for x in 1..<(width - 1) {
                let p = row + x * 4
                total += abs(4 * Int(p[0]) - Int(p[-4]) - Int(p[4]) - Int(p[-stride]) - Int(p[stride]))
            }
        }
        return Double(total) / Double((width - 2) * (height - 2))
    }

    static func median(_ values: [Double]) -> Double {
        let sorted = values.sorted()
        return sorted.isEmpty ? 0 : sorted[sorted.count / 2]
    }

    @MainActor static func run(directory: URL, model: URL) async throws {
        guard let path = Diagnostics.argument("--sequence") else { throw PortError.message("--smooth-test requires --sequence DIR.") }
        let surfaces = try MetalFrames()
        // `--capture-size 2880x1620` replays the frames at the pixel size of a live window capture.
        let extent = (Diagnostics.argument("--capture-size") ?? "").split(separator: "x").compactMap { Int($0) }
        let captureSize = extent.count == 2 ? FrameSize(extent[0] / 2 * 2, extent[1] / 2 * 2) : nil
        let frames = try loadFrames(URL(fileURLWithPath: path, isDirectory: true), surfaces: surfaces, size: captureSize)
        // `--duplicates 2` delivers every source frame twice, as a 60 FPS capture of a 30 FPS game does.
        // The repeats are separate buffers with equal pixels, like consecutive captures of an unchanged window.
        let duplicates = max(1, Int(Diagnostics.argument("--duplicates") ?? "1") ?? 1)
        let repeats = duplicates > 1 ? try loadFrames(URL(fileURLWithPath: path, isDirectory: true), surfaces: surfaces, size: captureSize) : frames
        let latency = max(1, Int(Diagnostics.argument("--latency-frames") ?? "6") ?? 6)
        let dump = Set((Diagnostics.argument("--dump") ?? "").split(separator: ",").compactMap { Int($0) })
        var settings = RenderSettings()
        settings.processingLongEdge = Int(Diagnostics.argument("--width") ?? "1920") ?? 1920
        settings.temporal = !CommandLine.arguments.contains("--no-temporal")
        settings.intensity = Float(Diagnostics.argument("--intensity") ?? "1") ?? 1
        settings.tone = 0.7; settings.structure = 0.7
        settings.sanitize()
        // The ideal frames always come from the reference kernels.
        settings.matrixUnits = false
        var smoothSettings = settings; smoothSettings.smoothMotion = true
        smoothSettings.matrixUnits = !CommandLine.arguments.contains("--reference-kernels")
        // Presentation variants: `--no-tone-glide`, `--ambiguity`, `--estimator dis`.
        if CommandLine.arguments.contains("--no-tone-glide") { smoothSettings.toneGlide = false }
        if CommandLine.arguments.contains("--tone-glide") { smoothSettings.toneGlide = true }
        if CommandLine.arguments.contains("--ambiguity") { smoothSettings.ambiguityRejection = true }
        if CommandLine.arguments.contains("--no-ambiguity") { smoothSettings.ambiguityRejection = false }
        if let estimator = Diagnostics.argument("--estimator") {
            smoothSettings.motionEstimator = estimator == "dis" ? .dis : .videoToolbox
        }

        if CommandLine.arguments.contains("--flow-eval") {
            try await evaluateFlow(frames: frames, settings: settings, surfaces: surfaces, model: model)
            return
        }

        if CommandLine.arguments.contains("--kernel-compare") {
            // The network on every frame with the reference kernels and with the
            // matrix-unit kernels, each with its own temporal history.
            let exact = try RenderEngine(), fast = try RenderEngine()
            try await exact.loadModel(model); try await fast.loadModel(model)
            // `--same-kernels` gives the floor: two runs of the reference kernels differ too,
            // because the motion estimator is not bit-reproducible from run to run.
            var fastSettings = settings; fastSettings.matrixUnits = !CommandLine.arguments.contains("--same-kernels")
            var errors = [Double](), effect = [Double]()
            for (i, pixels) in frames.enumerated() {
                let captured = CapturedFrame(pixels: pixels, capturedAt: ProcessInfo.processInfo.systemUptime)
                let a = try await exact.process(captured, settings: settings)
                let b = try await fast.process(captured, settings: fastSettings)
                errors.append(Diagnostics.difference(a.pixels, b.pixels)); effect.append(Diagnostics.difference(pixels, a.pixels))
                if dump.contains(i) {
                    try ImageExport.writePNG(pixels, to: directory.appendingPathComponent("frame-\(i)-original.png"))
                    try ImageExport.writePNG(a.pixels, to: directory.appendingPathComponent("frame-\(i)-reference-kernels.png"))
                    try ImageExport.writePNG(b.pixels, to: directory.appendingPathComponent("frame-\(i)-matrix-kernels.png"))
                }
            }
            func mean(_ values: [Double]) -> Double { values.reduce(0, +) / Double(max(1, values.count)) }
            print(String(format: "KERNELS matrix units against reference kernels over %d frames: MAE %.5f (max frame %.5f); the network changes the capture by %.5f",
                frames.count, mean(errors), errors.max() ?? 0, mean(effect)))
            return
        }

        // Quality in virtual time, against the network run on every frame.
        // `--variants "name:opt,opt;…"` scores several presentation variants against
        // the same reference frames in one run (options: fade=N, glide, noglide,
        // ambiguity, dis, vt), so run-to-run noise in the reference cancels.
        struct Variant {
            let name: String
            var settings: RenderSettings
            var fade: Int?
            let engine: RenderEngine
            var metrics = SmoothMetricsAccumulator()
            var errors = [Double](), freshDetail = [Double](), agedDetail = [Double](), lastAge = 0.0, lastDetail = 0.0
        }
        var variants = [Variant]()
        let fadeArgument = Diagnostics.argument("--fade").flatMap { Int($0) }
        if let specs = Diagnostics.argument("--variants") {
            for spec in specs.split(separator: ";") {
                let parts = spec.split(separator: ":", maxSplits: 1)
                var variantSettings = smoothSettings, fade = fadeArgument
                for option in (parts.count > 1 ? parts[1] : "").split(separator: ",") {
                    switch option {
                    case "glide": variantSettings.toneGlide = true
                    case "noglide": variantSettings.toneGlide = false
                    case "ambiguity": variantSettings.ambiguityRejection = true
                    case "noambiguity": variantSettings.ambiguityRejection = false
                    case "dis": variantSettings.motionEstimator = .dis
                    case "vt": variantSettings.motionEstimator = .videoToolbox
                    default:
                        if option.hasPrefix("fade="), let frames = Int(option.dropFirst(5)) { fade = frames }
                        else { throw PortError.message("Unknown variant option \(option)") }
                    }
                }
                variants.append(Variant(name: String(parts[0]), settings: variantSettings, fade: fade, engine: try RenderEngine()))
            }
        } else {
            variants.append(Variant(name: "smooth", settings: smoothSettings, fade: fadeArgument, engine: try RenderEngine()))
        }
        let reference = try RenderEngine()
        try await reference.loadModel(model)
        let dumpMasks = CommandLine.arguments.contains("--dump-masks")
        for variant in variants {
            try await variant.engine.loadModel(model)
            // With duplicated captures a result still lands `latency` source frames after its capture.
            await variant.engine.setFixedNetworkLatency(frames: latency * duplicates)
            await variant.engine.setResidualFade(frames: variant.fade)
            await variant.engine.setDumpMasks(dumpMasks)
        }
        let smooth = variants[0].engine
        smoothSettings = variants[0].settings
        let epoch = ProcessInfo.processInfo.systemUptime
        var exact = [CVPixelBuffer]()
        var staleErrors = [Double](), originalErrors = [Double]()
        // Fine detail relative to the ideal frame, on the first frame a residual is
        // shown and on the last frame before the next one: a gap is a visible pulse.
        // `--timing-only` skips the quality pass; `--no-metrics` skips the slower metrics.
        let detailedMetrics = !CommandLine.arguments.contains("--no-metrics")
        for (i, pixels) in (CommandLine.arguments.contains("--timing-only") ? [] : frames).enumerated() {
            let captured = CapturedFrame(pixels: pixels, capturedAt: epoch + Double(i) / 30)
            let ideal = try await reference.process(captured, settings: settings)
            var shownFrames = [RenderedFrame]()
            for variant in variants {
                shownFrames.append(try await variant.engine.process(captured, settings: variant.settings))
                // The repeats of this source frame: nothing new to estimate, and unless a
                // result landed on them, the same buffer comes back.
                for copy in 1..<duplicates {
                    _ = try await variant.engine.process(CapturedFrame(pixels: repeats[i],
                        capturedAt: epoch + (Double(i) + Double(copy) / Double(duplicates)) / 30), settings: variant.settings)
                }
            }
            exact.append(ideal.pixels)
            guard i >= 2 * latency else { continue }
            // Without Smooth Motion the screen still shows the last frame the network finished.
            let staleIndex = (i / latency - 1) * latency
            let staleError = Diagnostics.difference(exact[staleIndex], ideal.pixels)
            let originalError = Diagnostics.difference(pixels, ideal.pixels)
            staleErrors.append(staleError); originalErrors.append(originalError)
            let motion = detailedMetrics ? try SmoothMetrics.motion(current: pixels, previous: frames[i - 1]) : nil
            var line = String(format: "frame %d:", i)
            for (index, shown) in shownFrames.enumerated() {
                let smoothError = Diagnostics.difference(shown.pixels, ideal.pixels)
                variants[index].errors.append(smoothError)
                let relativeDetail = detail(shown.pixels) / max(0.001, detail(ideal.pixels))
                let age = shown.smooth?.residualAgeMilliseconds ?? 0
                if detailedMetrics {
                    try variants[index].metrics.add(index: i, original: pixels, previousOriginal: frames[i - 1], ideal: ideal.pixels,
                        shown: shown.pixels, smoothError: smoothError, age: age, sourceFrameMilliseconds: 1000.0 / 30, motion: motion)
                }
                if age < variants[index].lastAge {
                    variants[index].freshDetail.append(relativeDetail)
                    if variants[index].lastDetail > 0 { variants[index].agedDetail.append(variants[index].lastDetail) }
                }
                variants[index].lastAge = age; variants[index].lastDetail = relativeDetail
                line += String(format: " %@ %.5f", variants[index].name, smoothError)
                if index == 0 { line += String(format: " (residual age %.0f ms, detail %.3f)", age, relativeDetail) }
            }
            print(line + String(format: "  held-frame %.5f  unprocessed %.5f", staleError, originalError))
            if dump.contains(i) {
                try ImageExport.writePNG(pixels, to: directory.appendingPathComponent("frame-\(i)-original.png"))
                try ImageExport.writePNG(ideal.pixels, to: directory.appendingPathComponent("frame-\(i)-network.png"))
                try ImageExport.writePNG(exact[staleIndex], to: directory.appendingPathComponent("frame-\(i)-held.png"))
                for (index, shown) in shownFrames.enumerated() {
                    let suffix = variants.count > 1 ? "-\(variants[index].name)" : ""
                    try ImageExport.writePNG(shown.pixels, to: directory.appendingPathComponent("frame-\(i)-smooth\(suffix).png"))
                    if dumpMasks, let mask = await variants[index].engine.lastMask() {
                        try ImageExport.writePNG(mask, to: directory.appendingPathComponent("frame-\(i)-mask\(suffix).png"))
                    }
                }
            }
        }
        func mean(_ values: [Double]) -> Double { values.reduce(0, +) / Double(max(1, values.count)) }
        for variant in variants {
            if variants.count > 1 { print("== VARIANT \(variant.name): glide \(variant.fade.map(String.init) ?? (variant.settings.toneGlide ? "2" : "0")) frames, ambiguity rejection \(variant.settings.ambiguityRejection), motion \(variant.settings.motionEstimator.rawValue)") }
            print(String(format: "QUALITY MAE against the network on every frame, residual held %d frames: smooth %.5f, held frame %.5f, unprocessed %.5f",
                latency, mean(variant.errors), mean(staleErrors), mean(originalErrors)))
            if !variant.freshDetail.isEmpty, !variant.agedDetail.isEmpty {
                print(String(format: "DETAIL relative to the ideal frame: %.3f on a fresh residual, %.3f on its last frame (pulse %.3f)",
                    mean(variant.freshDetail), mean(variant.agedDetail), mean(variant.freshDetail) - mean(variant.agedDetail)))
            }
            if !variant.errors.isEmpty, detailedMetrics { variant.metrics.printSummary() }
        }
        let smoothErrors = variants[0].errors, metrics = variants[0].metrics
        var variantReports = [String: Any]()
        for variant in variants { variantReports[variant.name] = ["smoothMAE": mean(variant.errors), "metrics": variant.metrics.report] }

        // Timing in real time: a capture arrives every 1/fps and, as in a live session,
        // the newest one waits while the engine is busy. Direct and Smooth Motion
        // segments alternate so background load affects both alike.
        await smooth.setFixedNetworkLatency(frames: nil)
        let fps = Double(Diagnostics.argument("--fps") ?? "30") ?? 30
        let seconds = Double(Diagnostics.argument("--seconds") ?? "8") ?? 8
        struct Timing { var displayed = 0.0, delivered = 0.0, frame = [Double](), latency = [Double](), network = [Double](), refresh = [Double](), age = [Double]() }
        func realtime(_ settings: RenderSettings) async throws -> Timing {
            await smooth.finish(); await smooth.invalidateHistory()
            var timing = Timing()
            let start = ProcessInfo.processInfo.systemUptime
            var presented = 0
            var lastShown: CVPixelBuffer?
            while ProcessInfo.processInfo.systemUptime - start < seconds + 2 {
                // Take the newest capture; if none is newer than the last one shown, wait for the next.
                var tick = Int((ProcessInfo.processInfo.systemUptime - start) * fps)
                if tick < presented {
                    let due = start + Double(presented) / fps
                    try await Task.sleep(for: .microseconds(Int(max(0, due - ProcessInfo.processInfo.systemUptime) * 1_000_000) + 200))
                    tick = presented
                }
                // Walk the sequence forwards and back so motion stays continuous.
                let cycle = (tick / duplicates) % (2 * frames.count - 2)
                let index = cycle < frames.count ? cycle : 2 * frames.count - 2 - cycle
                let pixels = (tick % duplicates == 0 ? frames : repeats)[index]
                let capturedAt = start + Double(tick) / fps
                let result = try await smooth.process(CapturedFrame(pixels: pixels, capturedAt: capturedAt), settings: settings)
                let shownAt = ProcessInfo.processInfo.systemUptime
                presented = tick + 1
                // The first two seconds include kernel compilation and the first network frame.
                guard shownAt - start > 2 else { lastShown = result.pixels; continue }
                // A capture answered with the buffer already on screen is not a new displayed frame.
                timing.delivered += 1
                if result.pixels !== lastShown { timing.displayed += 1 }
                lastShown = result.pixels
                timing.frame.append(result.milliseconds); timing.latency.append((shownAt - capturedAt) * 1000)
                if let statistics = result.smooth {
                    timing.network.append(statistics.neuralMilliseconds); timing.age.append(statistics.residualAgeMilliseconds)
                    if statistics.neuralFPS > 0 { timing.refresh.append(statistics.neuralFPS) }
                }
            }
            let elapsed = ProcessInfo.processInfo.systemUptime - start - 2
            timing.displayed /= elapsed; timing.delivered /= elapsed
            return timing
        }
        var report: [String: Any] = ["frames": frames.count, "latencyFrames": latency,
            "processingWidth": settings.processingLongEdge, "temporal": settings.temporal, "captureFPS": fps,
            "smoothMAE": mean(smoothErrors), "heldFrameMAE": mean(staleErrors), "unprocessedMAE": mean(originalErrors),
            "metrics": metrics.report, "variants": variantReports, "toneGlide": smoothSettings.toneGlide,
            "ambiguityRejection": smoothSettings.ambiguityRejection, "motionEstimator": smoothSettings.motionEstimator.rawValue]
        if seconds > 0 {
            var direct = [Timing](), smoothed = [Timing]()
            for _ in 0..<max(1, Int(Diagnostics.argument("--rounds") ?? "2") ?? 2) {
                direct.append(try await realtime(settings))
                await smooth.resetNetworkProfile()
                smoothed.append(try await realtime(smoothSettings))
            }
            let directFPS = mean(direct.map(\.displayed)), smoothFPS = mean(smoothed.map(\.displayed))
            let directFrame = median(direct.flatMap(\.frame)), smoothFrame = median(smoothed.flatMap(\.frame))
            let directLatency = median(direct.flatMap(\.latency)), smoothLatency = median(smoothed.flatMap(\.latency))
            print(String(format: "TIMING at %.0f FPS capture, direct: displayed %.1f FPS, %.0f ms per displayed frame, capture-to-display %.0f ms",
                fps, directFPS, directFrame, directLatency))
            print(String(format: "TIMING at %.0f FPS capture, Smooth Motion: displayed %.1f FPS (%.1f captures/s answered), %.1f ms per capture (max %.0f), capture-to-display %.0f ms; network %.0f ms per frame, refresh %.1f FPS; residual age median %.0f ms, max %.0f ms",
                fps, smoothFPS, mean(smoothed.map(\.delivered)), smoothFrame, smoothed.flatMap(\.frame).max() ?? 0, smoothLatency,
                median(smoothed.flatMap(\.network)), median(smoothed.flatMap(\.refresh)),
                median(smoothed.flatMap(\.age)), smoothed.flatMap(\.age).max() ?? 0))
            let passes = await smooth.networkProfile
            if passes.count > 0 {
                let n = Double(passes.count) / 1000
                print(String(format: "  network pass: motion %.1f ms, network %.1f ms, output %.1f ms (mean per Smooth Motion pass)",
                    passes.motion / n, passes.render / n, passes.write / n))
            }
            let stages = await smooth.smoothProfile()
            for (label, entry) in stages.sorted(by: { $0.key < $1.key }) where entry.count > 0 {
                print(String(format: "  stage %@: %d runs, GPU %.2f ms, wall %.2f ms each", label, entry.count,
                    entry.gpu * 1000 / Double(entry.count), entry.wall * 1000 / Double(entry.count)))
            }
            for (round, pair) in zip(direct, smoothed).enumerated() {
                print(String(format: "  round %d: direct %.1f FPS / Smooth Motion %.1f FPS displayed", round + 1, pair.0.displayed, pair.1.displayed))
            }
            report["directDisplayedFPS"] = directFPS; report["smoothDisplayedFPS"] = smoothFPS
            report["directFrameMilliseconds"] = directFrame; report["smoothFrameMilliseconds"] = smoothFrame
            report["directCaptureToDisplayMilliseconds"] = directLatency; report["smoothCaptureToDisplayMilliseconds"] = smoothLatency
            report["smoothNetworkMilliseconds"] = median(smoothed.flatMap(\.network))
            report["smoothNetworkRefreshFPS"] = median(smoothed.flatMap(\.refresh))
            report["smoothResidualAgeMilliseconds"] = median(smoothed.flatMap(\.age))
        }
        await smooth.finish(); await smooth.invalidateHistory()

        // Live changes while the network is busy: none may fail, stall or leak an old result.
        var live = smoothSettings
        var shown = 0
        func show(_ count: Int) async throws -> RenderedFrame {
            var last: RenderedFrame?
            for _ in 0..<count {
                shown += 1
                last = try await smooth.process(CapturedFrame(pixels: frames[shown % frames.count],
                    capturedAt: ProcessInfo.processInfo.systemUptime), settings: live)
                try await Task.sleep(for: .milliseconds(20))
            }
            return last!
        }
        guard try await show(6).smooth != nil else { throw PortError.message("Smooth Motion did not present") }
        live.split = 1
        let untouched = try await show(2)
        guard untouched.smooth != nil, Diagnostics.difference(frames[shown % frames.count], untouched.pixels) <= 1.0 / 255 else {
            throw PortError.message("Before/after split=1 altered original pixels in Smooth Motion")
        }
        live.split = 0; live.tone = 0.4
        guard try await show(3).smooth != nil else { throw PortError.message("Smooth Motion did not restart after a control change") }
        live.smoothMotion = false
        let direct = try await show(2)
        guard direct.neural, direct.smooth == nil else { throw PortError.message("Direct rendering did not resume") }
        live.smoothMotion = true
        _ = try await show(4)
        try await Task.sleep(for: .milliseconds(700))
        guard try await show(3).smooth != nil else { throw PortError.message("Smooth Motion did not recover from a capture gap") }
        live.neuralEnabled = false
        let bypass = try await show(2)
        guard !bypass.neural, Diagnostics.difference(frames[shown % frames.count], bypass.pixels) == 0 else {
            throw PortError.message("Bypass altered the frame while a network job was running")
        }
        live.neuralEnabled = true; live.temporal.toggle()
        guard try await show(4).smooth != nil else { throw PortError.message("Smooth Motion did not resume after bypass") }
        await smooth.finish()
        print("PASS Smooth Motion survives split, control changes, direct mode, a capture gap and bypass")
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
            .write(to: directory.appendingPathComponent("smooth.json"))
    }

    /// `--flow-eval`: scores the presentation motion estimators on their own, as
    /// Fable's floweval.py did: the photometric error of one warped step, and how
    /// well the network's residual from three source frames back, carried along
    /// the chained motion without any gating, predicts the current residual.
    @MainActor static func evaluateFlow(frames: [CVPixelBuffer], settings: RenderSettings,
                                        surfaces: MetalFrames, model: URL) async throws {
        let reference = try RenderEngine()
        try await reference.loadModel(model)
        let grid = PresentationFlow.workingSize
        let work = FrameSize(CVPixelBufferGetWidth(frames[0]), CVPixelBufferGetHeight(frames[0]))
            .processing(longEdge: settings.processingLongEdge)
        var working = [CVPixelBuffer](), images = [RGBImage](), residuals = [RGBImage]()
        let epoch = ProcessInfo.processInfo.systemUptime
        for (i, pixels) in frames.enumerated() {
            let ideal = try await reference.process(CapturedFrame(pixels: pixels, capturedAt: epoch + Double(i) / 30), settings: settings)
            let small = try await surfaces.resize(pixels, to: work)
            working.append(try await surfaces.resize(small.buffer, to: grid, half: true).buffer)
            images.append(RGBImage(try await surfaces.resize(small.buffer, to: grid).buffer))
            let factor = max(1, CVPixelBufferGetWidth(pixels) / grid.width)
            residuals.append(RGBImage(ideal.pixels, factor: factor) - RGBImage(pixels, factor: factor))
        }
        let span = 3
        func score(_ name: String, _ flows: [DISFlow.Flow?], milliseconds: [Double]) {
            var photometric = [Double](), transfer = [Double]()
            for i in 1..<frames.count {
                guard let step = flows[i] else { continue }
                photometric.append((images[i - 1].warped(by: step) - images[i]).meanAbs)
                guard i >= span, let start = flows[i] else { continue }
                var chain = start
                for k in 1..<span { if let earlier = flows[i - k] { chain = chain.chained(with: earlier) } }
                transfer.append((residuals[i - span].warped(by: chain) - residuals[i]).meanAbs)
            }
            func mean(_ values: [Double]) -> Double { values.reduce(0, +) / Double(max(1, values.count)) }
            let sorted = milliseconds.sorted()
            print(String(format: "FLOW %@: photometric 1-step %.5f, residual transfer over %d frames %.5f; %.2f ms per pair (median %.2f, max %.2f)",
                name, mean(photometric), span, mean(transfer), mean(milliseconds),
                sorted.isEmpty ? 0 : sorted[sorted.count / 2], sorted.last ?? 0))
        }
        // No motion at all, for scale.
        score("none", [nil] + (1..<frames.count).map { _ in DISFlow.Flow(width: 240, height: 135) }, milliseconds: [])
        let flow = try PresentationFlow()
        var flows: [DISFlow.Flow?] = [nil], times = [Double]()
        for i in 1..<frames.count {
            let began = ProcessInfo.processInfo.systemUptime
            let vectors = try await flow.process(previous: working[i - 1], current: working[i], index: i, sequential: i > 1)
            times.append((ProcessInfo.processInfo.systemUptime - began) * 1000)
            flows.append(DISFlow.Flow(buffer: vectors.backward))
        }
        score("VideoToolbox", flows, milliseconds: times)
        var presets: [(String, DISFlow.Preset)] = [("DIS realtime", DISFlow.realtime)]
        // `--dis-presets level,stride,iterations,smoothing[,stripes];…` adds variants to compare.
        for spec in (Diagnostics.argument("--dis-presets") ?? "").split(separator: ";") {
            let v = spec.split(separator: ",").compactMap { Int($0) }
            guard v.count >= 4 else { continue }
            presets.append(("DIS \(spec)", DISFlow.Preset(finestLevel: v[0], patch: 8, stride: v[1], iterations: v[2],
                                                          smoothing: v[3], stripes: v.count > 4 ? v[4] : 1)))
        }
        if CommandLine.arguments.contains("--dis-reference") { presets.append(("DIS reference", DISFlow.reference)) }
        for (name, preset) in presets {
            let estimator = DISFlow(preset: preset)
            flows = [nil]; times = []
            for i in 1..<frames.count {
                let began = ProcessInfo.processInfo.systemUptime
                let vectors = try estimator.process(previous: working[i - 1], current: working[i])
                times.append((ProcessInfo.processInfo.systemUptime - began) * 1000)
                flows.append(vectors.backward)
            }
            score(name, flows, milliseconds: times)
        }
    }
}
