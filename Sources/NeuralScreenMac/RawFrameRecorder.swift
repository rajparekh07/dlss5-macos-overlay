import Accelerate
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import UniformTypeIdentifiers
import ScreenCore

/// "Record Raw Frames": every new captured picture, losslessly, for offline
/// training. Folder layout (the contract with the student-model tools):
///
///     <root>/<session-id>/frames/%06d.png  unique captures only, 8-bit sRGB RGB PNG at capture size
///     <root>/<session-id>/frames.csv       index,capture_time_s,width,height,processing_width
///     <root>/<session-id>/session.json     app_version, capture_fps, source_window, processing_width, created
///
/// `capture_time_s` is seconds since the session's first submitted capture.
/// Capture never waits for disk: the capture queue only retains the buffer;
/// a serial queue converts it to RGB (releasing the capture buffer within a few
/// milliseconds) and skips repeats, and PNG encoding runs on up to six
/// threads. Past the in-flight and memory limits, frames are dropped and counted.
final class RawFrameRecorder: @unchecked Sendable {
    static var defaultRoot: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("DLSS 5 - Apple Silicon", isDirectory: true)
            .appendingPathComponent("RawCaptures", isDirectory: true)
    }

    let directory: URL
    private let framesDirectory: URL
    private let csv: FileHandle
    private let convertQueue = DispatchQueue(label: "neuralscreen.raw.convert", qos: .utility)
    private let encodeQueue: OperationQueue
    private let lock = NSLock()
    private var converting = 0
    private var backlogBytes = 0
    private var droppedCount = 0
    private var writtenCount = 0
    private var failure: String?
    private var nextIndex = 0
    private var firstCapture: Double?
    private var lastPicture: [UInt8]?
    private var finished = false
    private let processingLongEdge: @Sendable () -> Int
    /// Bounds on work behind the capture: buffers awaiting conversion, and RGB bytes awaiting encoding.
    static let maximumConverting = 2
    static let maximumBacklogBytes = 384 << 20

    var dropped: Int { lock.lock(); defer { lock.unlock() }; return droppedCount }
    var written: Int { lock.lock(); defer { lock.unlock() }; return writtenCount }

    /// `processingLongEdge` is read per frame for the CSV's processing width.
    init(root: URL = RawFrameRecorder.defaultRoot, sourceWindow: String, captureFPS: Int, processingWidth: Int,
         processingLongEdge: @escaping @Sendable () -> Int) throws {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX"); formatter.dateFormat = "yyyyMMdd-HHmmss"
        var directory = root.appendingPathComponent(formatter.string(from: Date()), isDirectory: true)
        var suffix = 2
        while FileManager.default.fileExists(atPath: directory.path) {
            directory = root.appendingPathComponent("\(formatter.string(from: Date()))-\(suffix)", isDirectory: true); suffix += 1
        }
        self.directory = directory
        framesDirectory = directory.appendingPathComponent("frames", isDirectory: true)
        try FileManager.default.createDirectory(at: framesDirectory, withIntermediateDirectories: true)
        let session: [String: Any] = [
            "app_version": Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "development",
            "capture_fps": captureFPS, "source_window": sourceWindow, "processing_width": processingWidth,
            "created": ISO8601DateFormatter().string(from: Date())]
        try JSONSerialization.data(withJSONObject: session, options: [.prettyPrinted, .sortedKeys])
            .write(to: directory.appendingPathComponent("session.json"))
        let csvURL = directory.appendingPathComponent("frames.csv")
        try Data("index,capture_time_s,width,height,processing_width\n".utf8).write(to: csvURL)
        csv = try FileHandle(forWritingTo: csvURL)
        csv.seekToEndOfFile()
        encodeQueue = OperationQueue()
        // A 2880x1620 frame takes about 63 ms to encode (M5 Pro), so a 30 FPS game
        // at Native capture size needs at least two threads; six leave headroom.
        encodeQueue.maxConcurrentOperationCount = min(6, max(3, ProcessInfo.processInfo.activeProcessorCount / 3))
        encodeQueue.qualityOfService = .utility
        self.processingLongEdge = processingLongEdge
    }

    /// Capture queue: hand over a frame. Returns at once.
    func submit(_ pixels: CVPixelBuffer, capturedAt: Double) {
        lock.lock()
        guard !finished else { lock.unlock(); return }
        guard converting < Self.maximumConverting else { droppedCount += 1; lock.unlock(); return }
        converting += 1
        if firstCapture == nil { firstCapture = capturedAt }
        let start = firstCapture!
        lock.unlock()
        let buffer = UncheckedPixelBuffer(pixels: pixels)
        convertQueue.async { self.convert(buffer.pixels, time: capturedAt - start) }
    }

    private func convert(_ pixels: CVPixelBuffer, time: Double) {
        defer { lock.lock(); converting -= 1; lock.unlock() }
        let width = CVPixelBufferGetWidth(pixels), height = CVPixelBufferGetHeight(pixels)
        guard CVPixelBufferGetPixelFormatType(pixels) == kCVPixelFormatType_32BGRA,
            CVPixelBufferLockBaseAddress(pixels, .readOnly) == kCVReturnSuccess else { return }
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        let converted: vImage_Error = rgb.withUnsafeMutableBytes { target in
            var source = vImage_Buffer(data: CVPixelBufferGetBaseAddress(pixels), height: vImagePixelCount(height),
                                       width: vImagePixelCount(width), rowBytes: CVPixelBufferGetBytesPerRow(pixels))
            var destination = vImage_Buffer(data: target.baseAddress, height: vImagePixelCount(height),
                                            width: vImagePixelCount(width), rowBytes: width * 3)
            return vImageConvert_BGRA8888toRGB888(&source, &destination, vImage_Flags(kvImageNoFlags))
        }
        CVPixelBufferUnlockBaseAddress(pixels, .readOnly)
        guard converted == kvImageNoError else { return }
        // A 60 FPS capture of a 30 FPS game delivers every picture twice; keep one.
        if let lastPicture, lastPicture == rgb { return }
        lastPicture = rgb
        lock.lock()
        guard !finished, backlogBytes + rgb.count <= Self.maximumBacklogBytes else { droppedCount += 1; lock.unlock(); return }
        backlogBytes += rgb.count
        let index = nextIndex; nextIndex += 1
        lock.unlock()
        let processingWidth = FrameSize(width, height).processing(longEdge: processingLongEdge()).width
        do { try csv.write(contentsOf: Data(String(format: "%d,%.6f,%d,%d,%d\n", index, time, width, height, processingWidth).utf8)) }
        catch { lock.lock(); if failure == nil { failure = "Could not write frames.csv: \(error.localizedDescription)" }; lock.unlock() }
        let url = framesDirectory.appendingPathComponent(String(format: "%06d.png", index))
        let picture = UncheckedBytes(bytes: rgb)
        encodeQueue.addOperation {
            let ok = Self.writePNG(picture.bytes, width: width, height: height, to: url)
            self.lock.lock()
            self.backlogBytes -= picture.bytes.count
            if ok { self.writtenCount += 1 } else if self.failure == nil { self.failure = "Could not write \(url.lastPathComponent)." }
            self.lock.unlock()
        }
    }

    /// 8-bit RGB without alpha, tagged sRGB.
    static func writePNG(_ rgb: [UInt8], width: Int, height: Int, to url: URL) -> Bool {
        guard let provider = CGDataProvider(data: Data(rgb) as CFData),
            let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: width * 3,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
            let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else { return false }
        // A single "up" filter instead of adaptive filtering: about 1.7x faster to
        // encode for about 8% larger files, still lossless.
        let options = [kCGImagePropertyPNGDictionary: [kCGImagePropertyPNGCompressionFilter: IMAGEIO_PNG_FILTER_UP]] as CFDictionary
        CGImageDestinationAddImage(destination, image, options)
        return CGImageDestinationFinalize(destination)
    }

    /// Stops taking frames, writes out what is queued and returns (written, dropped, failure).
    func finish() async -> (written: Int, dropped: Int, failure: String?) {
        lock.withLock { finished = true }
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            convertQueue.async {
                self.encodeQueue.addBarrierBlock { continuation.resume() }
            }
        }
        try? csv.close()
        return lock.withLock { (writtenCount, droppedCount, failure) }
    }
}

private struct UncheckedPixelBuffer: @unchecked Sendable { let pixels: CVPixelBuffer }
private struct UncheckedBytes: @unchecked Sendable { let bytes: [UInt8] }
