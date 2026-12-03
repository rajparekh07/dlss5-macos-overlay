import AppKit
import SwiftUI
import Foundation
import CoreVideo
import AVFoundation
import ImageIO
import DLSSMedia
import DLSSMLX
import ScreenCore

enum Diagnostics {
    static func argument(_ name: String) -> String? {
        guard let index = CommandLine.arguments.firstIndex(of: name), index + 1 < CommandLine.arguments.count else { return nil }
        return CommandLine.arguments[index + 1]
    }
    static func modelURL() throws -> URL {
        if let path = argument("--model") { return URL(fileURLWithPath: path) }
        return try BundledModel.url()
    }
    @MainActor static func run() async throws {
        let directory = URL(fileURLWithPath: argument("--output") ?? "/private/tmp/dlss-mac-diagnostics", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        if CommandLine.arguments.contains("--video-test") {
            try await VideoDiagnostics.run(directory: directory, model: modelURL().path)
            return
        }
        if CommandLine.arguments.contains("--smooth-test") {
            try await SmoothDiagnostics.run(directory: directory, model: modelURL())
            return
        }
        if let input = argument("--process-video") {
            guard let output = argument("--video-output") else {
                throw PortError.message("--process-video requires --video-output FILE.")
            }
            let engine = try RenderEngine()
            try await engine.loadModel(modelURL())
            var settings = RenderSettings()
            settings.processingLongEdge = Int(argument("--width") ?? "512") ?? 512
            settings.sanitize()
            let result = try await VideoProcessor(engine: engine).export(input: URL(fileURLWithPath: input),
                output: URL(fileURLWithPath: output), settings: settings,
                includeAudio: !CommandLine.arguments.contains("--no-audio")) { update in
                    print("\(update.count) frames · \(Int(update.fraction * 100))%")
                }
            print("Exported \(result.frames) frames: \(result.url.path)")
            return
        }
        if CommandLine.arguments.contains("--ui-snapshot") {
            _ = NSApplication.shared
            let model = AppModel()
            if CommandLine.arguments.contains("--load-default-model") {
                await model.initialize(refreshCaptureSources: false)
                guard model.modelLoaded else { throw PortError.message(model.error ?? "Default model failed to load") }
                print("PASS NR.dlss loaded automatically from \(try BundledModel.url().path)")
            }
            if CommandLine.arguments.contains("--video-tab") { model.mode = .video }
            let host = NSHostingView(rootView: ControlsView(model: model))
            let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1140, height: 820),
                                  styleMask: [.titled], backing: .buffered, defer: false)
            window.contentView = host
            host.layoutSubtreeIfNeeded()
            guard let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds) else { throw PortError.message("Cannot render controls") }
            host.cacheDisplay(in: host.bounds, to: bitmap)
            guard let data = bitmap.representation(using: .png, properties: [:]) else { throw PortError.message("Cannot encode controls preview") }
            try data.write(to: directory.appendingPathComponent("controls.png"))
            print("PASS native control view rendered to controls.png")
            return
        }
        if CommandLine.arguments.contains("--capture-test") {
            print("Capture diagnostic bundle: \(Bundle.main.bundleIdentifier ?? "unbundled executable")")
            let preflight = CGPreflightScreenCaptureAccess()
            print("Screen Recording preflight: \(preflight)")
            if !preflight && CommandLine.arguments.contains("--request-screen-permission") {
                print("Screen Recording request: \(CGRequestScreenCaptureAccess())")
            }
            // ScreenCaptureKit is the authoritative check; a preflight result
            // can lag behind a grant made while the process was running.
            let capture = ScreenCapture()
            guard let source = try await ScreenCapture.sources().first else { throw PortError.message("No displays available.") }
            var captureSettings = RenderSettings(); captureSettings.captureFPS = 15
            let receiver = try await capture.start(source: source, settings: captureSettings, onError: { print("capture error: \($0)") }, onAudio: { _ in })
            let timeout = Task { try? await Task.sleep(for: .seconds(10)); receiver.frames.finish() }
            let engine = try RenderEngine()
            var settings = RenderSettings()
            settings.neuralEnabled = !CommandLine.arguments.contains("--capture-only")
            if settings.neuralEnabled { try await engine.loadModel(modelURL()) }
            var received = 0
            for await captured in receiver.frames.stream {
                received += 1
                let result = try await engine.process(captured, settings: settings)
                print("Captured \(CVPixelBufferGetWidth(captured.pixels))x\(CVPixelBufferGetHeight(captured.pixels))")
                print("Processed: neural=\(result.neural), \(String(format: "%.2f", result.milliseconds)) ms")
                if received == 3 { break }
            }
            timeout.cancel(); await capture.stop()
            guard received > 0 else { throw PortError.message("Capture did not return any frames within 10 seconds.") }
            return
        }
        let surfaces = try MetalFrames()
        // `--source-size 1920x1080` measures a full-HD capture; the default stays small and quick.
        let extent = (argument("--source-size") ?? "960x540").split(separator: "x").compactMap { Int($0) }
        guard extent.count == 2, extent[0] >= 320, extent[1] >= 180, extent[0] <= 7680, extent[1] <= 4320 else {
            throw PortError.message("--source-size expects WIDTHxHEIGHT, for example 1920x1080.")
        }
        let size = FrameSize(extent[0] / 2 * 2, extent[1] / 2 * 2)
        let input = try makePattern(surfaces, size: size, phase: 0)
        let small = try await surfaces.resize(input, to: FrameSize(512, 288))
        let identity = try await surfaces.composite(original: input, input: small.buffer, processed: small.buffer, split: 0)
        let identityError = difference(input, identity.buffer)
        guard identityError <= 1.0 / 255 else { throw PortError.message("Metal identity composite failed: \(identityError)") }
        try ImageExport.writePNG(input, to: directory.appendingPathComponent("original.png"))
        print("PASS Metal resize + identity residual composite; MAE=\(identityError)")

        let engine = try RenderEngine()
        var settings = RenderSettings(); settings.neuralEnabled = false
        let bypass = try await engine.process(CapturedFrame(pixels: input, capturedAt: ProcessInfo.processInfo.systemUptime), settings: settings)
        guard !bypass.neural, difference(input, bypass.pixels) == 0 else { throw PortError.message("Bypass altered the frame") }
        print("PASS bypass is pixel-identical")

        let record = Recording()
        let recordingURL = directory.appendingPathComponent("recording-\(UUID().uuidString).mp4")
        try await record.start(url: recordingURL, width: size.width, height: size.height, withAudio: true)
        let epoch = ProcessInfo.processInfo.systemUptime
        for i in 0..<12 {
            record.append(RenderedFrame(pixels: input, capturedAt: epoch + Double(i) / 30,
                milliseconds: 0, processingSize: size, neural: false))
            record.appendAudio(try makeAudio(at: epoch + Double(i) / 30))
            try await Task.sleep(for: .milliseconds(20))
        }
        try await record.stop()
        let asset = AVURLAsset(url: recordingURL)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        let audioTracks = try await asset.loadTracks(withMediaType: .audio)
        let duration = try await asset.load(.duration).seconds
        guard tracks.count == 1, audioTracks.count == 1, duration > 0.25 else { throw PortError.message("Recording validation failed") }
        print("PASS H.264 + AAC recording: \(String(format: "%.3f", duration)) seconds")

        try await checkRawFrames(surfaces: surfaces, size: size, directory: directory)
        try checkTelemetry(directory: directory)

        try await engine.loadModel(modelURL())
        settings.neuralEnabled = true
        settings.temporal = !CommandLine.arguments.contains("--no-temporal")
        settings.matrixUnits = !CommandLine.arguments.contains("--reference-kernels")
        settings.processingLongEdge = Int(argument("--width") ?? "512") ?? 512
        let warmup = max(1, Int(argument("--warmup") ?? "6") ?? 6)
        let frames = max(warmup + 3, Int(argument("--frames") ?? "24") ?? 24)
        var measurements = [Double]()
        var last: RenderedFrame?
        var firstError = 0.0
        let stepped = CommandLine.arguments.contains("--step")
        for i in 0..<frames {
            if stepped {
                // Paired benchmarks alternate two builds frame by frame: wait for a line on stdin.
                print("READY \(i)"); fflush(stdout)
                guard readLine() != nil else { throw PortError.message("Benchmark input closed.") }
            }
            let moving = try makePattern(surfaces, size: size, phase: i * 2)
            let result = try await engine.process(CapturedFrame(pixels: moving, capturedAt: ProcessInfo.processInfo.systemUptime), settings: settings)
            if i == 0 { firstError = difference(moving, result.pixels) }
            if i >= warmup { measurements.append(result.milliseconds) }
            last = result
            print("frame \(i): \(String(format: "%.2f", result.milliseconds)) ms; neural=\(result.neural)")
            fflush(stdout)
        }
        guard firstError.isFinite, firstError > 0.00001, let last, last.neural else { throw PortError.message("Model produced no measurable effect") }
        try ImageExport.writePNG(last.pixels, to: directory.appendingPathComponent("processed.png"))
        if settings.temporal && CommandLine.arguments.contains("--self-test") {
            try await checkCaptureGap(engine: engine, settings: settings, first: input,
                                      second: makePattern(surfaces, size: size, phase: 8))
        }
        settings.split = 1
        let allOriginal = try await engine.process(CapturedFrame(pixels: input, capturedAt: ProcessInfo.processInfo.systemUptime), settings: settings)
        guard difference(input, allOriginal.pixels) <= 1.0 / 255 else { throw PortError.message("Before/after split=1 altered original pixels") }
        let average = measurements.reduce(0, +) / Double(measurements.count)
        let report: [String: Any] = ["gpu": surfaces.device.name, "processingWidth": settings.processingLongEdge,
            "temporal": settings.temporal, "frames": frames, "warmupFrames": warmup,
            "source": "synthetic \(size.width)x\(size.height) translating pattern",
            "warmAverageMilliseconds": average, "warmProcessingFPS": 1000 / average,
            "firstFrameMAE": firstError, "identityMAE": identityError,
            "notes": "Includes downscale, optical flow, MLX NR and native composite; excludes capture and display. No NVIDIA parity assertion."]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
            .write(to: directory.appendingPathComponent("benchmark.json"))
        print("PASS real MLX/Metal inference: \(String(format: "%.2f", 1000 / average)) FPS, MAE from input \(firstError)")
    }

    /// The raw-frame recording format: unique frames only, 8-bit RGB PNG without
    /// alpha at the capture size, the CSV columns and the session keys.
    private static func checkRawFrames(surfaces: MetalFrames, size: FrameSize, directory: URL) async throws {
        let root = directory.appendingPathComponent("raw-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let raw = try RawFrameRecorder(root: root, sourceWindow: "self-test", captureFPS: 60, processingWidth: 512,
                                       processingLongEdge: { 512 })
        let first = try makePattern(surfaces, size: size, phase: 0)
        let repeated = try makePattern(surfaces, size: size, phase: 0)
        let second = try makePattern(surfaces, size: size, phase: 6)
        for (i, frame) in [first, repeated, second].enumerated() {
            raw.submit(frame, capturedAt: 100 + Double(i) / 60)
            try await Task.sleep(for: .milliseconds(150))
        }
        let result = await raw.finish()
        guard result.written == 2, result.dropped == 0, result.failure == nil else {
            throw PortError.message("Raw frames: expected 2 unique frames, wrote \(result.written), dropped \(result.dropped)")
        }
        let rows = try String(contentsOf: raw.directory.appendingPathComponent("frames.csv"), encoding: .utf8)
            .split(separator: "\n").map(String.init)
        let expectedWidth = size.processing(longEdge: 512).width
        guard rows.first == "index,capture_time_s,width,height,processing_width", rows.count == 3,
            rows[1] == "0,0.000000,\(size.width),\(size.height),\(expectedWidth)", rows[2].hasPrefix("1,0.0333") else {
            throw PortError.message("Raw frames: unexpected frames.csv \(rows)")
        }
        let session = try JSONSerialization.jsonObject(with: Data(contentsOf: raw.directory.appendingPathComponent("session.json"))) as? [String: Any]
        guard Set(session?.keys.map { $0 } ?? []) == ["app_version", "capture_fps", "source_window", "processing_width", "created"] else {
            throw PortError.message("Raw frames: unexpected session.json \(session ?? [:])")
        }
        for (index, expected) in [(0, first), (1, second)] {
            let url = raw.directory.appendingPathComponent("frames").appendingPathComponent(String(format: "%06d.png", index))
            guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
                let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
                properties[kCGImagePropertyHasAlpha] as? Bool != true, properties[kCGImagePropertyDepth] as? Int == 8,
                properties[kCGImagePropertyColorModel] as? String == (kCGImagePropertyColorModelRGB as String),
                let image = CGImageSourceCreateImageAtIndex(source, 0, nil), image.width == size.width, image.height == size.height,
                let data = image.dataProvider?.data as Data? else {
                throw PortError.message("Raw frames: \(url.lastPathComponent) is not an 8-bit RGB PNG at capture size")
            }
            // Lossless: every pixel equals the capture.
            CVPixelBufferLockBaseAddress(expected, .readOnly); defer { CVPixelBufferUnlockBaseAddress(expected, .readOnly) }
            let pixels = CVPixelBufferGetBaseAddress(expected)!.assumingMemoryBound(to: UInt8.self)
            let stride = CVPixelBufferGetBytesPerRow(expected), channels = image.bitsPerPixel / 8
            for y in Swift.stride(from: 0, to: size.height, by: 7) { for x in Swift.stride(from: 0, to: size.width, by: 5) {
                let png = y * image.bytesPerRow + x * channels, bgra = y * stride + x * 4
                guard data[png] == pixels[bgra + 2], data[png + 1] == pixels[bgra + 1], data[png + 2] == pixels[bgra] else {
                    throw PortError.message("Raw frames: \(url.lastPathComponent) differs from the capture at \(x),\(y)")
                }
            } }
        }
        print("PASS raw-frame recording: 2 unique of 3 captures, lossless 8-bit RGB PNG, frames.csv and session.json")
    }

    private static func checkTelemetry(directory: URL) throws {
        let folder = directory.appendingPathComponent("telemetry-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let log = try TelemetryLog(directory: folder, description: "self-test")
        var record = CaptureRecord(id: 7, capturedAt: 10, unique: true, flowMilliseconds: 1.5, presentMilliseconds: 4,
            processedAt: 10.01, networkStartedAt: 9.9, networkLandedAt: 9.99, networkMilliseconds: 90,
            residualAgeMilliseconds: 66.7, droppedCaptures: 0)
        record.presentedAt = 10.02; record.target = "overlay"
        log.write(record); log.close()
        let lines = try String(contentsOf: log.url, encoding: .utf8).split(separator: "\n").map(String.init)
        guard lines.count == 3, lines[1] + "\n" == TelemetryLog.header,
            lines[2] == "7,0.000000,1,1.500,4.000,0.010000,0.020000,20.000,overlay,-0.100000,-0.010000,90.000,66.700,0" else {
            throw PortError.message("Telemetry: unexpected log \(lines)")
        }
        print("PASS telemetry log row: capture to presented 20 ms")
    }

    private static func checkCaptureGap(engine: RenderEngine, settings: RenderSettings,
                                        first: CVPixelBuffer, second: CVPixelBuffer) async throws {
        func renderPair(at start: Double) async throws -> (CVPixelBuffer, CVPixelBuffer) {
            let a = try await engine.process(CapturedFrame(pixels: first, capturedAt: start), settings: settings)
            let b = try await engine.process(CapturedFrame(pixels: second, capturedAt: start + 1.0 / 30), settings: settings)
            return (a.pixels, b.pixels)
        }
        await engine.invalidateHistory()
        let start = ProcessInfo.processInfo.systemUptime - 2
        let fresh = try await renderPair(at: start)
        let resumed = try await renderPair(at: start + 1)
        guard difference(fresh.0, resumed.0) < 0.0001, difference(fresh.1, resumed.1) < 0.0001 else {
            throw PortError.message("Temporal output after a capture gap differs from a fresh sequence")
        }
        print("PASS first and second frames after a capture gap match a fresh temporal sequence")
    }

    static func makeAudio(at timestamp: Double) throws -> CMSampleBuffer {
        var description = AudioStreamBasicDescription(mSampleRate: 48000, mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked, mBytesPerPacket: 8,
            mFramesPerPacket: 1, mBytesPerFrame: 8, mChannelsPerFrame: 2, mBitsPerChannel: 32, mReserved: 0)
        var format: CMAudioFormatDescription?
        guard CMAudioFormatDescriptionCreate(allocator: nil, asbd: &description, layoutSize: 0, layout: nil,
            magicCookieSize: 0, magicCookie: nil, extensions: nil, formatDescriptionOut: &format) == noErr, let format else {
            throw PortError.message("Audio format creation failed")
        }
        let angularStep = 440.0 * 2.0 * Double.pi / 48000.0
        let samples: [Float] = (0..<3200).map { i in Float(sin(Double(i / 2) * angularStep) * 0.1) }
        var block: CMBlockBuffer?
        let bytes = samples.count * MemoryLayout<Float>.size
        guard CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil, blockLength: bytes,
            blockAllocator: nil, customBlockSource: nil, offsetToData: 0, dataLength: bytes,
            flags: 0, blockBufferOut: &block) == kCMBlockBufferNoErr, let block else { throw PortError.message("Audio allocation failed") }
        let status = samples.withUnsafeBytes { CMBlockBufferReplaceDataBytes(with: $0.baseAddress!, blockBuffer: block, offsetIntoDestination: 0, dataLength: bytes) }
        guard status == noErr else { throw PortError.message("Audio copy failed") }
        var timing = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: 48000),
            presentationTimeStamp: CMTime(seconds: timestamp, preferredTimescale: 600000), decodeTimeStamp: .invalid)
        var buffer: CMSampleBuffer?
        guard CMSampleBufferCreateReady(allocator: nil, dataBuffer: block, formatDescription: format,
            sampleCount: 1600, sampleTimingEntryCount: 1, sampleTimingArray: &timing,
            sampleSizeEntryCount: 0, sampleSizeArray: nil, sampleBufferOut: &buffer) == noErr, let buffer else {
            throw PortError.message("Audio sample creation failed")
        }
        return buffer
    }

    static func makePattern(_ surfaces: MetalFrames, size: FrameSize, phase: Int) throws -> CVPixelBuffer {
        let buffer = try surfaces.allocate(size)
        CVPixelBufferLockBaseAddress(buffer, []); defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let base = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        for y in 0..<size.height { for x in 0..<size.width {
            let offset = y * stride + x * 4
            let shifted = (x + phase) % size.width
            base[offset] = UInt8(30 + y * 130 / size.height)
            base[offset + 1] = UInt8(20 + shifted * 180 / size.width)
            base[offset + 2] = UInt8(40 + ((shifted / 40 + y / 40) % 2) * 140)
            base[offset + 3] = 255
        } }
        return buffer
    }
    static func difference(_ a: CVPixelBuffer, _ b: CVPixelBuffer) -> Double {
        CVPixelBufferLockBaseAddress(a, .readOnly); CVPixelBufferLockBaseAddress(b, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(a, .readOnly); CVPixelBufferUnlockBaseAddress(b, .readOnly) }
        let ap = CVPixelBufferGetBaseAddress(a)!.assumingMemoryBound(to: UInt8.self)
        let bp = CVPixelBufferGetBaseAddress(b)!.assumingMemoryBound(to: UInt8.self)
        let width = CVPixelBufferGetWidth(a), height = CVPixelBufferGetHeight(a)
        var total: Double = 0
        for y in 0..<height { for x in 0..<width { for c in 0..<3 {
            total += Double(abs(Int(ap[y * CVPixelBufferGetBytesPerRow(a) + x * 4 + c]) - Int(bp[y * CVPixelBufferGetBytesPerRow(b) + x * 4 + c])))
        } } }
        return total / Double(width * height * 3 * 255)
    }
}
