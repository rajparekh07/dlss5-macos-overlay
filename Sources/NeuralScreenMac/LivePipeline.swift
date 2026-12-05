import Foundation
import CoreVideo
import ScreenCore

/// One capture's journey, as written to the telemetry log. Times are host
/// seconds (the capture clock); durations are milliseconds.
struct CaptureRecord: Sendable {
    let id: UInt64
    let capturedAt: Double
    /// False when the capture repeated the previous picture (Smooth Motion only).
    let unique: Bool
    let flowMilliseconds: Double
    /// The engine's time for this capture (scale, motion, reprojection or the whole network pass).
    let presentMilliseconds: Double
    /// When the engine handed the result over.
    let processedAt: Double
    let networkStartedAt: Double?
    let networkLandedAt: Double?
    let networkMilliseconds: Double?
    let residualAgeMilliseconds: Double?
    let droppedCaptures: Int
    var presentedAt: Double?
    var target = "none"
}

/// Rolling percentiles over the last few seconds of captures.
struct LiveStatistics: Sendable {
    var latencyP50 = 0.0, latencyP95 = 0.0
    var residualAgeP50 = 0.0, residualAgeP95 = 0.0
    /// True when the latency is measured to the moment the frame reached the screen.
    var presentedLatency = false

    static func percentile(_ sorted: [Double], _ fraction: Double) -> Double {
        sorted.isEmpty ? 0 : sorted[min(sorted.count - 1, Int(Double(sorted.count - 1) * fraction + 0.5))]
    }
}

/// CSV telemetry, one row per capture, written on a background queue.
final class TelemetryLog: @unchecked Sendable {
    static var defaultDirectory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("DLSS 5 - Apple Silicon", isDirectory: true)
            .appendingPathComponent("Telemetry", isDirectory: true)
    }
    static let header = "capture_id,capture_time_s,unique,flow_ms,present_ms,processed_s,presented_s,capture_to_presented_ms,target,network_start_s,network_land_s,network_ms,residual_age_ms,dropped_captures\n"

    let url: URL
    private let handle: FileHandle
    private let queue = DispatchQueue(label: "neuralscreen.telemetry", qos: .utility)
    private var origin: Double?
    private var buffer = ""
    private var failed = false

    init(directory: URL = TelemetryLog.defaultDirectory, description: String) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX"); formatter.dateFormat = "yyyyMMdd-HHmmss"
        url = directory.appendingPathComponent("telemetry-\(formatter.string(from: Date())).csv")
        try Data(("# " + description.replacingOccurrences(of: "\n", with: " ") + "\n" + Self.header).utf8).write(to: url)
        handle = try FileHandle(forWritingTo: url)
        handle.seekToEndOfFile()
    }

    func write(_ record: CaptureRecord) {
        queue.async {
            let origin = self.origin ?? record.capturedAt
            self.origin = origin
            func time(_ value: Double?) -> String { value.map { String(format: "%.6f", $0 - origin) } ?? "" }
            func number(_ value: Double?) -> String { value.map { String(format: "%.3f", $0) } ?? "" }
            let latency = record.presentedAt.map { ($0 - record.capturedAt) * 1000 }
            self.buffer += [String(record.id), time(record.capturedAt), record.unique ? "1" : "0",
                            number(record.flowMilliseconds), number(record.presentMilliseconds), time(record.processedAt),
                            time(record.presentedAt), number(latency), record.target,
                            time(record.networkStartedAt), time(record.networkLandedAt), number(record.networkMilliseconds),
                            number(record.residualAgeMilliseconds), String(record.droppedCaptures)].joined(separator: ",") + "\n"
            if self.buffer.utf8.count > 16_384 { self.flush() }
        }
    }

    private func flush() {
        guard !buffer.isEmpty else { return }
        // A write error (disk full) ends the log instead of raising an exception.
        if !failed { do { try handle.write(contentsOf: Data(buffer.utf8)) } catch { failed = true } }
        buffer = ""
    }

    func close() {
        queue.sync { flush(); try? handle.close() }
    }
}

/// Everything that happens to a processed frame outside the engine: overlay,
/// preview, video recording, telemetry and statistics. Called from the
/// processing task for every result; the main thread hears from it only a few
/// times per second (`onUpdate`) and when the first frame arrives.
final class FrameSink: @unchecked Sendable {
    struct Update: Sendable {
        var fps = 0.0
        var dropped = 0
        var latency = 0.0
        var statistics = LiveStatistics()
        var smooth: SmoothStatistics?
        var processingSize = FrameSize(0, 0)
        var neural = false
        var frameMilliseconds = 0.0
        var firstFrame = false
    }

    let overlay: FrameLayerRenderer
    let preview: FrameLayerRenderer
    let recorder: Recording
    private let lock = NSLock()
    private var token = 0
    private var overlayActive = false
    private var previewInterval = 0.0
    private var previewVisible = true
    private var lastPreview = 0.0
    private var recording = false
    private var telemetry: TelemetryLog?
    private var latest: RenderedFrame?
    private var pending = [UInt64: CaptureRecord]()
    private var window = [CaptureRecord]()
    private var count = 0
    private var lastUpdate = 0.0
    private var lastRate = 0.0
    private var fps = 0.0
    /// Main thread: statistics a few times per second.
    var onUpdate: (@Sendable (Update) -> Void)?

    init(overlay: FrameLayerRenderer, preview: FrameLayerRenderer, recorder: Recording) {
        self.overlay = overlay; self.preview = preview; self.recorder = recorder
        overlay.onPresented = { [weak self] id, time in self?.presented(id: id, at: time, target: "overlay") }
        preview.onPresented = { [weak self] id, time in self?.presented(id: id, at: time, target: "preview") }
    }

    // MARK: Main-thread controls

    func begin(token: Int) {
        lock.lock(); self.token = token; latest = nil; pending = [:]; window = []; count = 0
        lastUpdate = 0; lastRate = 0; fps = 0; lastPreview = 0; lock.unlock()
    }
    /// Capture stopped: nothing more is delivered, but the last frame stays for snapshots.
    func end() {
        lock.lock(); token = Int.min; pending = [:]; lock.unlock()
    }
    func isCurrent(_ token: Int) -> Bool { lock.lock(); defer { lock.unlock() }; return self.token == token }
    func setOverlayActive(_ active: Bool) {
        lock.lock(); overlayActive = active; let frame = latest; lock.unlock()
        if active, let frame { overlay.present(frame.pixels, id: frame.captureID) }
    }
    /// The preview draws every frame while it is the only output and at a few frames per second beside the overlay.
    func setPreview(interval: Double, visible: Bool) {
        lock.lock(); previewInterval = interval; let wasVisible = previewVisible; previewVisible = visible; let frame = latest; lock.unlock()
        if visible, !wasVisible, let frame { preview.present(frame.pixels, id: frame.captureID) }
    }
    func setRecording(_ active: Bool) { lock.lock(); recording = active; lock.unlock() }
    func setTelemetry(_ log: TelemetryLog?) {
        lock.lock(); let old = telemetry; telemetry = log; lock.unlock()
        if old !== log { old?.close() }
    }
    var latestFrame: RenderedFrame? { lock.lock(); defer { lock.unlock() }; return latest }

    // MARK: Processing task

    func deliver(_ result: RenderedFrame, dropped: Int, token: Int) {
        let now = ProcessInfo.processInfo.systemUptime
        let smooth = result.smooth
        let record = CaptureRecord(id: result.captureID, capturedAt: result.capturedAt, unique: !(smooth?.duplicate ?? false),
            flowMilliseconds: smooth?.flowMilliseconds ?? 0, presentMilliseconds: result.milliseconds, processedAt: now,
            networkStartedAt: smooth?.networkStartedAt ?? (result.neural ? result.capturedAt : nil),
            networkLandedAt: smooth?.networkLandedAt ?? (result.neural ? now : nil),
            networkMilliseconds: smooth?.neuralMilliseconds ?? (result.neural ? result.milliseconds : nil),
            residualAgeMilliseconds: smooth?.residualAgeMilliseconds, droppedCaptures: dropped)
        lock.lock()
        guard token == self.token else { lock.unlock(); return }
        // A repeated capture changes nothing on screen: nothing to draw or record.
        let repeated = smooth?.repeated == true
        let first = latest == nil
        if !repeated { latest = result }
        let toOverlay = overlayActive && !repeated
        let toPreview = !repeated && previewVisible && (previewInterval <= 0 || now - lastPreview >= previewInterval)
        if toPreview { lastPreview = now }
        let toRecorder = recording && !repeated
        let log = telemetry
        if toOverlay || toPreview {
            // The surface the frame goes to; the overlay wins when both draw it.
            var entry = record
            entry.target = toOverlay ? "overlay" : "preview"
            pending[result.captureID] = entry
        } else {
            log?.write(record)
            window.append(record)
        }
        // Rows whose frame was replaced before it reached the screen are written without a presentation time.
        if pending.count > 8 {
            for key in pending.keys.sorted().prefix(pending.count - 8) {
                if let stale = pending.removeValue(forKey: key) { log?.write(stale); window.append(stale) }
            }
        }
        if !repeated { count += 1 }
        if lastRate == 0 { lastRate = now }
        if now - lastRate >= 1 { fps = Double(count) / (now - lastRate); count = 0; lastRate = now }
        var update: Update?
        if first || now - lastUpdate >= 0.25 {
            lastUpdate = now
            update = makeUpdate(result: result, dropped: dropped, now: now, first: first)
        }
        lock.unlock()
        if toOverlay { overlay.present(result.pixels, id: result.captureID) }
        if toPreview { preview.present(result.pixels, id: result.captureID) }
        if toRecorder { recorder.append(result) }
        if let update, let onUpdate { onUpdate(update) }
    }

    private func presented(id: UInt64, at time: Double, target: String) {
        lock.lock()
        guard var record = pending[id], record.target == target else { lock.unlock(); return }
        pending.removeValue(forKey: id)
        record.presentedAt = time
        window.append(record)
        let log = telemetry
        lock.unlock()
        log?.write(record)
    }

    /// Called with the lock held.
    private func makeUpdate(result: RenderedFrame, dropped: Int, now: Double, first: Bool) -> Update {
        window.removeAll { now - $0.processedAt > 3 }
        let presented = window.compactMap { record in record.presentedAt.map { ($0 - record.capturedAt) * 1000 } }.sorted()
        let processed = window.map { ($0.processedAt - $0.capturedAt) * 1000 }.sorted()
        let ages = window.compactMap(\.residualAgeMilliseconds).sorted()
        var statistics = LiveStatistics()
        let latencies = presented.count >= max(3, processed.count / 4) ? presented : processed
        statistics.presentedLatency = latencies == presented && !presented.isEmpty
        statistics.latencyP50 = LiveStatistics.percentile(latencies, 0.5)
        statistics.latencyP95 = LiveStatistics.percentile(latencies, 0.95)
        statistics.residualAgeP50 = LiveStatistics.percentile(ages, 0.5)
        statistics.residualAgeP95 = LiveStatistics.percentile(ages, 0.95)
        return Update(fps: fps, dropped: dropped, latency: max(0, (now - result.capturedAt) * 1000), statistics: statistics,
                      smooth: result.smooth, processingSize: result.processingSize, neural: result.neural,
                      frameMilliseconds: result.milliseconds, firstFrame: first)
    }
}
