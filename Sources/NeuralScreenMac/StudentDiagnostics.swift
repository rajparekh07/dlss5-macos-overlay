import Foundation
import CoreGraphics
import CoreVideo
import ImageIO
import ScreenCore

/// Offline tools for the Student Model.
///
/// `--export-teacher --sequence DIR --output DIR [--width 1920] [--smooth-latency N]`
///   runs the full NR network on every frame of a raw-frame folder and writes its
///   output losslessly, as training targets for scripts/student. DIR is either a
///   "Record Raw Frames" session (DIR/frames/%06d.png + DIR/frames.csv) or a plain
///   folder of PNG frames. With `--smooth-latency N` it also writes what Smooth
///   Motion shows when each network result lands N frames after its capture
///   (input for the refiner variant).
///
/// `--student-test --sequence DIR --student FILE [--width 1920] [--latency-frames 3]`
///   measures a trained student in the app: quality against the network on every
///   frame (virtual time, like --smooth-test), the student pass alone in GPU and
///   wall milliseconds, and alternating Smooth Motion rounds without and with it.
enum StudentDiagnostics {
    static var requested: Bool {
        ["--export-teacher", "--student-test", "--student-apply"].contains { CommandLine.arguments.contains($0) }
    }

    @MainActor static func run() async throws {
        let directory = URL(fileURLWithPath: Diagnostics.argument("--output") ?? "/private/tmp/dlss-mac-diagnostics", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        if CommandLine.arguments.contains("--student-apply") { try await studentApply(output: directory) }
        else if CommandLine.arguments.contains("--export-teacher") { try await exportTeacher(output: directory, model: try Diagnostics.modelURL()) }
        else { try await studentTest(directory: directory, model: try Diagnostics.modelURL()) }
    }

    /// `--student-apply --student FILE --raw PNG [--smooth PNG]`: one student pass
    /// written to student.png, to check the Metal port against scripts/student.
    @MainActor static func studentApply(output: URL) async throws {
        guard let weights = Diagnostics.argument("--student"), let raw = Diagnostics.argument("--raw") else {
            throw PortError.message("--student-apply requires --student FILE and --raw PNG.")
        }
        let surfaces = try MetalFrames()
        let runtime = StudentRuntime(surfaces: surfaces)
        runtime.weightsURL = URL(fileURLWithPath: weights)
        let original = try loadFrame(URL(fileURLWithPath: raw), surfaces: surfaces)
        let smooth = try Diagnostics.argument("--smooth").map { try loadFrame(URL(fileURLWithPath: $0), surfaces: surfaces) } ?? original
        let result = try await runtime.enhance(original: original, smooth: smooth, split: 0)
        try ImageExport.writePNG(result, to: output.appendingPathComponent("student.png"))
        print("PASS student pass written to \(output.appendingPathComponent("student.png").path)")
    }

    /// Frames of a raw capture session or a plain PNG folder, in order, with
    /// capture times (from frames.csv when present, otherwise 30 FPS).
    static func frameList(_ path: String) throws -> (folder: URL, files: [String], times: [Double]) {
        var folder = URL(fileURLWithPath: path, isDirectory: true)
        var times = [String: Double]()
        let session = folder.appendingPathComponent("frames", isDirectory: true)
        if FileManager.default.fileExists(atPath: session.path) {
            if let csv = try? String(contentsOf: folder.appendingPathComponent("frames.csv"), encoding: .utf8) {
                for line in csv.split(whereSeparator: \.isNewline).dropFirst() {
                    let fields = line.split(separator: ",")
                    if fields.count >= 2, let index = Int(fields[0]), let time = Double(fields[1]) {
                        times[String(format: "%06d.png", index)] = time
                    }
                }
            }
            folder = session
        }
        let files = try FileManager.default.contentsOfDirectory(atPath: folder.path)
            .filter { $0.lowercased().hasSuffix(".png") }.sorted()
        guard files.count >= 2 else { throw PortError.message("\(folder.path) holds fewer than two PNG frames.") }
        let base = times[files[0]] ?? 0
        return (folder, files, files.enumerated().map { times[$1].map { $0 - base } ?? Double($0) / 30 })
    }

    /// Loads the stored 8-bit RGB values as they are, without colour management:
    /// a recorded capture holds the values the live app processes, whatever ICC
    /// profile its PNG carries, and scripts/student reads them the same way.
    /// An odd width or height loses its last column or row.
    static func loadFrame(_ url: URL, surfaces: MetalFrames) throws -> CVPixelBuffer {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw PortError.message("Cannot decode \(url.lastPathComponent).")
        }
        let alpha = image.alphaInfo
        let channels = image.bitsPerPixel / 8
        let alphaFirst = [.first, .premultipliedFirst, .noneSkipFirst].contains(alpha)
        guard image.bitsPerComponent == 8, channels == 3 || channels == 4, image.colorSpace?.model == .rgb,
            image.bitmapInfo.intersection(.byteOrderMask) == [] || image.bitmapInfo.intersection(.byteOrderMask) == .byteOrder32Big,
            let data = image.dataProvider?.data, let bytes = CFDataGetBytePtr(data) else {
            throw PortError.message("\(url.lastPathComponent) must be an 8-bit RGB or RGBA PNG.")
        }
        let width = image.width / 2 * 2, height = image.height / 2 * 2
        let buffer = try surfaces.allocate(FrameSize(width, height))
        CVPixelBufferLockBaseAddress(buffer, []); defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let target = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
        let stride = CVPixelBufferGetBytesPerRow(buffer), sourceStride = image.bytesPerRow
        let offset = channels == 4 && alphaFirst ? 1 : 0
        for y in 0..<height {
            let row = bytes + y * sourceStride + offset, out = target + y * stride
            for x in 0..<width {
                let p = row + x * channels, q = out + x * 4
                q[0] = p[2]; q[1] = p[1]; q[2] = p[0]; q[3] = 255
            }
        }
        return buffer
    }

    /// The network settings shared by the teacher export and the student test.
    /// Defaults match --smooth-test.
    static func teacherSettings() -> RenderSettings {
        var settings = RenderSettings()
        settings.processingLongEdge = Int(Diagnostics.argument("--width") ?? "1920") ?? 1920
        settings.temporal = !CommandLine.arguments.contains("--no-temporal")
        settings.intensity = Float(Diagnostics.argument("--intensity") ?? "1") ?? 1
        settings.tone = Float(Diagnostics.argument("--tone") ?? "0.7") ?? 0.7
        settings.structure = Float(Diagnostics.argument("--structure") ?? "0.7") ?? 0.7
        settings.profile = Diagnostics.argument("--profile") ?? "natural"
        settings.sanitize()
        settings.matrixUnits = CommandLine.arguments.contains("--matrix-units")
        return settings
    }

    @MainActor static func exportTeacher(output: URL, model: URL) async throws {
        guard let path = Diagnostics.argument("--sequence") else { throw PortError.message("--export-teacher requires --sequence DIR.") }
        let list = try frameList(path)
        let start = max(0, Int(Diagnostics.argument("--start") ?? "0") ?? 0)
        let count = min(list.files.count - start, Int(Diagnostics.argument("--limit") ?? "") ?? Int.max)
        guard count > 0 else { throw PortError.message("--start is past the last frame.") }
        let latency = Int(Diagnostics.argument("--smooth-latency") ?? "0") ?? 0
        let settings = teacherSettings()
        var smoothSettings = settings; smoothSettings.smoothMotion = true
        let surfaces = try MetalFrames()
        let teacher = try RenderEngine(); try await teacher.loadModel(model)
        let smooth = latency > 0 ? try RenderEngine() : nil
        if let smooth { try await smooth.loadModel(model); await smooth.setFixedNetworkLatency(frames: latency) }
        let fm = FileManager.default
        for name in ["teacher"] + (latency > 0 ? ["smooth"] : []) {
            try fm.createDirectory(at: output.appendingPathComponent(name), withIntermediateDirectories: true)
        }
        let names = (0..<count).map { String(format: "%06d.png", $0) }
        let manifest: [String: Any] = [
            "format": "dlss5-teacher-export", "version": 1,
            "source": list.folder.standardizedFileURL.path,
            "frames": Array(list.files[start..<(start + count)]), "captureTimes": Array(list.times[start..<(start + count)]),
            "outputs": names, "smoothLatencyFrames": latency,
            "teacher": ["processingLongEdge": settings.processingLongEdge, "temporal": settings.temporal,
                        "intensity": settings.intensity, "tone": settings.tone, "structure": settings.structure,
                        "profile": settings.profile, "matrixUnits": settings.matrixUnits],
            "created": ISO8601DateFormatter().string(from: Date()),
        ]
        try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
            .write(to: output.appendingPathComponent("manifest.json"))
        let began = ProcessInfo.processInfo.systemUptime
        let epoch = began
        var size: FrameSize?
        for i in 0..<count {
            let pixels = try loadFrame(list.folder.appendingPathComponent(list.files[start + i]), surfaces: surfaces)
            let frameSize = FrameSize(CVPixelBufferGetWidth(pixels), CVPixelBufferGetHeight(pixels))
            if let size, size != frameSize { throw PortError.message("Frame \(list.files[start + i]) changes size; export one session at a time.") }
            size = frameSize
            // Capture gaps over 0.5 s restart the network's history, as in a live session.
            let captured = CapturedFrame(pixels: pixels, capturedAt: epoch + list.times[start + i])
            let result = try await teacher.process(captured, settings: settings)
            try ImageExport.writePNG(result.pixels, to: output.appendingPathComponent("teacher/\(names[i])"))
            if let smooth {
                let shown = try await smooth.process(captured, settings: smoothSettings)
                try ImageExport.writePNG(shown.pixels, to: output.appendingPathComponent("smooth/\(names[i])"))
            }
            if i % 25 == 24 || i == count - 1 {
                let elapsed = ProcessInfo.processInfo.systemUptime - began
                print(String(format: "exported %d/%d frames (%.2f s per frame)", i + 1, count, elapsed / Double(i + 1)))
                fflush(stdout)
            }
        }
        await teacher.finish(); await smooth?.finish()
        var done = manifest; done["complete"] = true
        try JSONSerialization.data(withJSONObject: done, options: [.prettyPrinted, .sortedKeys])
            .write(to: output.appendingPathComponent("manifest.json"))
        print("PASS teacher export: \(count) frames of \(size.map { "\($0.width)x\($0.height)" } ?? "?") to \(output.path)")
    }

    static func percentile(_ values: [Double], _ fraction: Double) -> Double {
        let sorted = values.sorted()
        return sorted.isEmpty ? 0 : sorted[min(sorted.count - 1, Int(Double(sorted.count) * fraction))]
    }

    @MainActor static func studentTest(directory: URL, model: URL) async throws {
        guard let path = Diagnostics.argument("--sequence") else { throw PortError.message("--student-test requires --sequence DIR.") }
        let weights = URL(fileURLWithPath: Diagnostics.argument("--student") ?? StudentFiles.defaultWeights.path)
        let list = try frameList(path)
        let surfaces = try MetalFrames()
        let frames = try list.files.prefix(Int(Diagnostics.argument("--limit") ?? "") ?? Int.max)
            .map { try loadFrame(list.folder.appendingPathComponent($0), surfaces: surfaces) }
        let runtime = StudentRuntime(surfaces: surfaces)
        runtime.weightsURL = weights
        guard let student = try runtime.current() else { throw PortError.message("No student weights at \(weights.path).") }
        print("Student: \(student.description) (variant \(student.variant), \(student.bins) bins, \(student.lowLongEdge) px guide input)")
        let latency = max(1, Int(Diagnostics.argument("--latency-frames") ?? "3") ?? 3)
        let dump = Set((Diagnostics.argument("--dump") ?? "").split(separator: ",").compactMap { Int($0) })
        let settings = teacherSettings()
        var smoothSettings = settings; smoothSettings.smoothMotion = true
        smoothSettings.matrixUnits = !CommandLine.arguments.contains("--reference-kernels")
        let reference = try RenderEngine(), smooth = try RenderEngine()
        try await reference.loadModel(model); try await smooth.loadModel(model)
        func mean(_ values: [Double]) -> Double { values.reduce(0, +) / Double(max(1, values.count)) }

        // 1. Quality in virtual time against the network on every frame.
        if !CommandLine.arguments.contains("--timing-only") {
            await smooth.setFixedNetworkLatency(frames: latency)
            var raw = [Double](), shown = [Double](), enhanced = [Double]()
            let epoch = ProcessInfo.processInfo.systemUptime
            for (i, pixels) in frames.enumerated() {
                let captured = CapturedFrame(pixels: pixels, capturedAt: epoch + Double(i) / 30)
                let ideal = try await reference.process(captured, settings: settings)
                let motion = try await smooth.process(captured, settings: smoothSettings)
                let output = try await runtime.enhance(original: pixels, smooth: motion.pixels, split: 0)
                guard i >= 2 * latency else { continue }
                raw.append(Diagnostics.difference(pixels, ideal.pixels))
                shown.append(Diagnostics.difference(motion.pixels, ideal.pixels))
                enhanced.append(Diagnostics.difference(output, ideal.pixels))
                print(String(format: "frame %d: student %.5f  smooth %.5f  unprocessed %.5f", i, enhanced.last!, shown.last!, raw.last!))
                if dump.contains(i) {
                    try ImageExport.writePNG(pixels, to: directory.appendingPathComponent("frame-\(i)-original.png"))
                    try ImageExport.writePNG(ideal.pixels, to: directory.appendingPathComponent("frame-\(i)-network.png"))
                    try ImageExport.writePNG(motion.pixels, to: directory.appendingPathComponent("frame-\(i)-smooth.png"))
                    try ImageExport.writePNG(output, to: directory.appendingPathComponent("frame-\(i)-student.png"))
                }
            }
            print(String(format: "QUALITY MAE against the network on every frame (%d frames, residual held %d): student %.5f, smooth %.5f, unprocessed %.5f",
                raw.count, latency, mean(enhanced), mean(shown), mean(raw)))
            await smooth.setFixedNetworkLatency(frames: nil)
            await smooth.finish(); await smooth.invalidateHistory()
        }

        // 2. The student pass alone, back to back, on an otherwise idle engine.
        runtime.resetProfile()
        var walls = [Double](), gpus = [Double]()
        for round in 0..<(Int(Diagnostics.argument("--passes") ?? "60") ?? 60) {
            let before = runtime.profile
            _ = try await runtime.enhance(original: frames[round % frames.count], smooth: frames[(round + 1) % frames.count], split: 0)
            guard round >= 5 else { continue }
            walls.append((runtime.profile.wall - before.wall) * 1000); gpus.append((runtime.profile.gpu - before.gpu) * 1000)
        }
        let size = FrameSize(CVPixelBufferGetWidth(frames[0]), CVPixelBufferGetHeight(frames[0]))
        for (stage, label) in [(1, "guide network"), (2, "slice and apply")] {
            student.stages = stage
            var stageGPU = [Double]()
            for round in 0..<40 {
                let before = runtime.profile
                _ = try await runtime.enhance(original: frames[round % frames.count], smooth: frames[(round + 1) % frames.count], split: 0)
                if round >= 5 { stageGPU.append((runtime.profile.gpu - before.gpu) * 1000) }
            }
            print(String(format: "  %@ alone: GPU %.2f ms median", label, percentile(stageGPU, 0.5)))
        }
        student.stages = 3
        print(String(format: "STUDENT PASS at %dx%d, idle GPU: GPU %.2f ms median (p95 %.2f), wall %.2f ms median (p95 %.2f)",
            size.width, size.height, percentile(gpus, 0.5), percentile(gpus, 0.95), percentile(walls, 0.5), percentile(walls, 0.95)))

        // 3. Live-like Smooth Motion with the network running behind it: rounds
        //    alternate without and with the student so background load hits both.
        let fps = Double(Diagnostics.argument("--fps") ?? "30") ?? 30
        let seconds = Double(Diagnostics.argument("--seconds") ?? "6") ?? 6
        await smooth.setStudentWeights(weights)
        struct Timing { var frame = [Double](), latency = [Double](), displayed = 0.0 }
        func realtime(_ settings: RenderSettings) async throws -> Timing {
            await smooth.finish(); await smooth.invalidateHistory()
            var timing = Timing()
            let start = ProcessInfo.processInfo.systemUptime
            var presented = 0
            while ProcessInfo.processInfo.systemUptime - start < seconds + 2 {
                var tick = Int((ProcessInfo.processInfo.systemUptime - start) * fps)
                if tick < presented {
                    let due = start + Double(presented) / fps
                    try await Task.sleep(for: .microseconds(Int(max(0, due - ProcessInfo.processInfo.systemUptime) * 1_000_000) + 200))
                    tick = presented
                }
                let cycle = tick % (2 * frames.count - 2)
                let index = cycle < frames.count ? cycle : 2 * frames.count - 2 - cycle
                let capturedAt = start + Double(tick) / fps
                let result = try await smooth.process(CapturedFrame(pixels: frames[index], capturedAt: capturedAt), settings: settings)
                let shownAt = ProcessInfo.processInfo.systemUptime
                presented = tick + 1
                guard shownAt - start > 2 else { continue }
                timing.displayed += 1
                timing.frame.append(result.milliseconds); timing.latency.append((shownAt - capturedAt) * 1000)
            }
            timing.displayed /= ProcessInfo.processInfo.systemUptime - start - 2
            return timing
        }
        var studentSettings = smoothSettings; studentSettings.studentModel = true
        var off = [Timing](), on = [Timing]()
        for round in 0..<max(1, Int(Diagnostics.argument("--rounds") ?? "2") ?? 2) {
            off.append(try await realtime(smoothSettings))
            on.append(try await realtime(studentSettings))
            print(String(format: "  round %d: per capture %.1f ms without / %.1f ms with the student (median); displayed %.1f / %.1f FPS",
                round + 1, percentile(off.last!.frame, 0.5), percentile(on.last!.frame, 0.5), off.last!.displayed, on.last!.displayed))
        }
        let a = off.flatMap(\.frame), b = on.flatMap(\.frame)
        print(String(format: "TIMING Smooth Motion at %.0f FPS capture with the network running: per capture %.1f ms (p95 %.1f) without, %.1f ms (p95 %.1f) with the student; capture-to-display %.0f / %.0f ms",
            fps, percentile(a, 0.5), percentile(a, 0.95), percentile(b, 0.5), percentile(b, 0.95),
            percentile(off.flatMap(\.latency), 0.5), percentile(on.flatMap(\.latency), 0.5)))
        await smooth.finish()
        print("PASS student test")
    }
}
