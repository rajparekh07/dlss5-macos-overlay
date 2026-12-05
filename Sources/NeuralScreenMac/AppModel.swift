import AppKit
import Combine
import SwiftUI
import ScreenCore
import ScreenCaptureKit
import UniformTypeIdentifiers
import ImageIO

/// The settings the processing task reads for every capture, off the main actor.
final class SettingsBox: @unchecked Sendable {
    private let lock = NSLock()
    private var stored = RenderSettings()
    var value: RenderSettings {
        get { lock.lock(); defer { lock.unlock() }; return stored }
        set { lock.lock(); stored = newValue; lock.unlock() }
    }
}

@MainActor
final class AppModel: ObservableObject {
    @Published var settings = RenderSettings() {
        didSet {
            if let data = try? JSONEncoder().encode(settings) { UserDefaults.standard.set(data, forKey: "renderSettings") }
            settingsBox.value = settings
            if running && oldValue != settings { capture.receiver?.repeatLatest() }
            if running && oldValue.telemetryLog != settings.telemetryLog { updateTelemetry() }
            if running && oldValue.recordRawFrames != settings.recordRawFrames { Task { await updateRawRecording() } }
            if oldValue.fullscreenOutput != settings.fullscreenOutput {
                // Full screen implies the overlay: turning it on while running also shows the overlay.
                if settings.fullscreenOutput && running && !overlayEnabled { overlayEnabled = true } else { syncOverlay() }
            }
        }
    }
    @Published var mode: WorkspaceMode = .live { didSet { updatePreviewPolicy() } }
    let video: VideoJob
    @Published var sources = [CaptureSource]()
    @Published var sourceID = ""
    /// A processed frame has been shown since the capture started.
    @Published private(set) var hasFrame = false
    @Published var running = false
    @Published var busy = false
    @Published var modelLoaded = false
    @Published private(set) var modelLoading = true
    @Published var status = "Loading NR.dlss…"
    @Published var error: String?
    @Published var overlayEnabled = false { didSet { syncOverlay() } }
    @Published var recording = false
    @Published var recordAudio = true
    // Published a few times per second by the frame sink, never per frame.
    @Published var fps = 0.0
    @Published var dropped = 0
    @Published var latency = 0.0
    @Published var statistics = LiveStatistics()
    @Published var frameMilliseconds = 0.0
    @Published var smooth: SmoothStatistics?
    @Published var rawStatus: String?
    /// The live preview's surface; frames reach it without going through SwiftUI.
    let previewRenderer: FrameLayerRenderer
    let previewView: FrameLayerView
    /// Whether the controls window is on screen; the preview does not draw otherwise.
    var controlsVisible = true { didSet { updatePreviewPolicy() } }
    private let capture = ScreenCapture()
    private let recorder = Recording()
    private let overlay: DesktopOverlay
    private let sink: FrameSink
    private let settingsBox = SettingsBox()
    private let engine: RenderEngine
    private var processingTask: Task<Void, Never>?
    private var geometryTask: Task<Void, Never>?
    private var activeSource: CaptureSource?
    private var activeBounds = CGRect.zero
    private var sourceVisible = true
    private var generation = 0
    private var recordingURL: URL?
    private var activity: NSObjectProtocol?
    private var rawRecorder: RawFrameRecorder?
    private var telemetry: TelemetryLog?

    init() {
        let engine = try! RenderEngine()
        self.engine = engine
        video = VideoJob(engine: engine)
        previewRenderer = try! FrameLayerRenderer()
        previewView = FrameLayerView(renderer: previewRenderer)
        overlay = DesktopOverlay(renderer: try! FrameLayerRenderer())
        sink = FrameSink(overlay: overlay.renderer, preview: previewRenderer, recorder: recorder)
        if let data = UserDefaults.standard.data(forKey: "renderSettings"), var saved = try? JSONDecoder().decode(RenderSettings.self, from: data) {
            saved.sanitize()
            // A raw-frame recording never resumes by itself after a relaunch.
            saved.recordRawFrames = false
            settings = saved
        }
        settingsBox.value = settings
        recorder.onFailure = { [weak self] message in Task { @MainActor in
            self?.error = message
            if self?.recording == true { await self?.stopRecording() }
        } }
        sink.onUpdate = { [weak self] update in Task { @MainActor in self?.apply(update) } }
    }

    var selectedSource: CaptureSource? { sources.first { $0.id == sourceID } }

    func initialize(refreshCaptureSources: Bool = true) async {
        await loadDefaultModel()
        // Permission is requested only by the user's Refresh/Start action.
        if refreshCaptureSources && CGPreflightScreenCaptureAccess() { await refreshSources() }
    }

    func refreshSources() async {
        guard !busy, !running, !video.processing else { return }
        busy = true; defer { busy = false }
        // Refresh is a user action: explicitly request access before asking
        // replayd for content. A preflight check alone never shows consent.
        if !CGPreflightScreenCaptureAccess() { _ = CGRequestScreenCaptureAccess() }
        do {
            sources = try await ScreenCapture.sources()
            if !sources.contains(where: { $0.id == sourceID }) { sourceID = sources.first?.id ?? "" }
            status = "Sources available: \(sources.count)."
        } catch {
            let failure = error as NSError
            if failure.domain == SCStreamErrorDomain && failure.code == SCStreamError.Code.userDeclined.rawValue {
                self.error = "macOS has not authorized screen capture for this build. Open macOS Permissions and enable DLSS 5, then fully quit and reopen the app. If the switch is already on, remove the old entry and add this app again."
            } else {
                self.error = "Could not retrieve sources: \(error.localizedDescription)"
            }
        }
    }

    private func loadDefaultModel() async {
        guard !running, !busy, !video.processing else { return }
        busy = true; modelLoading = true; status = "Loading NR.dlss…"
        defer { busy = false; modelLoading = false }
        do {
            try await engine.loadModel(BundledModel.url())
            modelLoaded = true
            status = "NR.dlss ready. Choose an image source."
        } catch {
            modelLoaded = false; self.error = error.localizedDescription
            status = "NR.dlss could not be loaded. Restart the complete application."
        }
    }

    func start() async {
        guard !running, !busy, !video.processing else { return }
        if settings.neuralEnabled && !modelLoaded { error = "NR.dlss is not ready. Wait for loading to finish or restart the application."; return }
        guard let source = selectedSource else { error = "Click Refresh Screens and Windows, then select a display or window."; return }
        busy = true; defer { busy = false }
        do {
            generation += 1; let token = generation
            await engine.invalidateHistory()
            sink.begin(token: token)
            let recorder = self.recorder
            let receiver = try await capture.start(source: source, settings: settings,
                onError: { [weak self] message in Task { @MainActor in
                    guard self?.generation == token else { return }
                    self?.error = message; await self?.stop()
                } }, onAudio: { sample in recorder.appendAudio(sample) })
            activeSource = source; activeBounds = source.frame; sourceVisible = true
            running = true; status = "Capture started. Compiling Metal kernels for the first neural frame…"
            hasFrame = false; fps = 0; smooth = nil; statistics = LiveStatistics(); rawStatus = nil
            // Keep the capture and processing threads out of App Nap and timer coalescing.
            activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical],
                                                             reason: "Real-time screen processing")
            updateTelemetry()
            await updateRawRecording()
            updatePreviewPolicy()
            let sink = self.sink, box = settingsBox, engine = self.engine
            // Off the main actor: the main thread only hears from the sink a few times per second.
            processingTask = Task.detached(priority: .userInitiated) { [weak self] in
                for await captured in receiver.frames.stream {
                    guard !Task.isCancelled, sink.isCurrent(token) else { break }
                    do {
                        let result = try await engine.process(captured, settings: box.value)
                        guard !Task.isCancelled, sink.isCurrent(token) else { break }
                        sink.deliver(result, dropped: receiver.frames.dropped, token: token)
                    } catch {
                        guard !Task.isCancelled, sink.isCurrent(token) else { break }
                        let message = error.localizedDescription
                        Task { @MainActor [weak self] in
                            guard let self, self.generation == token else { return }
                            self.error = message
                            await self.stop()
                        }
                        break
                    }
                }
            }
            if source.isWindow { followWindow(source, token: token) }
        } catch {
            self.error = error.localizedDescription; running = false
            endActivity()
        }
    }

    private func apply(_ update: FrameSink.Update) {
        guard running else { return }
        fps = update.fps; dropped = update.dropped; latency = update.latency
        statistics = update.statistics; frameMilliseconds = update.frameMilliseconds; smooth = update.smooth
        let size = "\(update.processingSize.width)×\(update.processingSize.height)"
        status = !update.neural ? "Neural processing off · original image"
            : update.smooth == nil ? "Metal · \(size) → original resolution"
            : "Metal · \(size) → original resolution · Smooth Motion carries each neural frame along the motion until the next one is ready"
        if let rawRecorder { rawStatus = "Raw frames: \(rawRecorder.written) saved, \(rawRecorder.dropped) dropped" }
        if !hasFrame { hasFrame = true; syncOverlay() }
    }

    /// Shows or hides the overlay panel. Runs on changes only, never per frame.
    private func syncOverlay() {
        let wanted = overlayEnabled && running && sourceVisible && hasFrame
        if wanted {
            // Present the current frame first so the panel never shows the one it hid with.
            sink.setOverlayActive(true)
            overlay.show(bounds: activeBounds, fullscreen: settings.fullscreenOutput)
        } else {
            sink.setOverlayActive(false)
            overlay.hide()
        }
        updatePreviewPolicy()
    }

    /// The preview draws every frame while it is the only output, a few per second
    /// beside the overlay, and nothing while the controls are hidden.
    private func updatePreviewPolicy() {
        let overlayShown = overlayEnabled && running && sourceVisible && hasFrame
        sink.setPreview(interval: overlayShown ? 0.25 : 0, visible: controlsVisible && mode == .live)
    }

    private func followWindow(_ source: CaptureSource, token: Int) {
        guard let windowID = source.window?.windowID else { return }
        geometryTask = Task { [weak self] in
            var stableSize = source.frame.size
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(250))
                guard !Task.isCancelled, let self, self.generation == token else { break }
                guard let info = (CGWindowListCopyWindowInfo(.optionIncludingWindow, windowID) as? [[String: Any]])?.first,
                    let dictionary = info[kCGWindowBounds as String] as? [String: Any],
                    let bounds = CGRect(dictionary: dictionary) else {
                    await self.stop(); self.status = "The source window was closed."; break
                }
                let visible = info[kCGWindowIsOnscreen as String] as? Bool != false
                if bounds != self.activeBounds || visible != self.sourceVisible {
                    self.activeBounds = bounds; self.sourceVisible = visible
                    self.syncOverlay()
                }
                if stableSize == bounds.size {
                    do { try await self.capture.resize(to: bounds) }
                    catch { self.error = error.localizedDescription; await self.stop(); break }
                }
                stableSize = bounds.size
            }
        }
    }

    func stopAll() async {
        await stop()
        await video.cancelAndWait()
        video.player?.pause()
    }

    func stop() async {
        guard running || processingTask != nil else { return }
        busy = true; defer { busy = false }
        generation += 1; running = false
        sink.end()
        let processing = processingTask
        processing?.cancel(); processingTask = nil
        geometryTask?.cancel(); geometryTask = nil
        overlayEnabled = false
        syncOverlay()
        await capture.stop()
        await processing?.value
        await engine.finish()
        if recording { await stopRecording() }
        await finishRawRecording()
        // A raw recording is started only by an explicit choice, never by the next Start.
        settings.recordRawFrames = false
        let log = closeTelemetry()
        endActivity()
        status = "Stopped." + (rawStatus.map { " " + $0 + "." } ?? "") + (log.map { " Telemetry: \($0)." } ?? "")
    }

    private func endActivity() {
        if let activity { ProcessInfo.processInfo.endActivity(activity) }
        activity = nil
    }

    // MARK: Telemetry and raw frames

    private func updateTelemetry() {
        if running && settings.telemetryLog {
            guard telemetry == nil else { return }
            do {
                let description = "source=\(activeSource?.title ?? "") capture=\(settings.captureFPS)fps size=\(settings.captureSize.rawValue)"
                    + " processing=\(settings.processingLongEdge)px smooth=\(settings.smoothMotion) glide=\(settings.toneGlide)"
                    + " motion=\(settings.motionEstimator.rawValue) overlay=\(overlayEnabled)"
                let log = try TelemetryLog(description: description)
                telemetry = log; sink.setTelemetry(log)
            } catch { self.error = "Could not start the telemetry log: \(error.localizedDescription)" }
        } else {
            closeTelemetry()
        }
    }

    @discardableResult private func closeTelemetry() -> String? {
        guard let log = telemetry else { return nil }
        telemetry = nil; sink.setTelemetry(nil)
        status = "Telemetry saved: \(log.url.lastPathComponent)"
        return log.url.lastPathComponent
    }

    private func updateRawRecording() async {
        if running && settings.recordRawFrames {
            guard rawRecorder == nil, let source = activeSource else { return }
            do {
                let box = settingsBox
                let recorder = try RawFrameRecorder(sourceWindow: source.title, captureFPS: settings.captureFPS,
                    processingWidth: settings.processingLongEdge, processingLongEdge: { box.value.processingLongEdge })
                rawRecorder = recorder
                capture.receiver?.setRawRecorder(recorder)
                rawStatus = "Raw frames: recording to \(recorder.directory.lastPathComponent)"
            } catch { self.error = "Could not start the raw-frame recording: \(error.localizedDescription)" }
        } else {
            await finishRawRecording()
        }
    }

    private func finishRawRecording() async {
        guard let recorder = rawRecorder else { return }
        rawRecorder = nil
        capture.receiver?.setRawRecorder(nil)
        let result = await recorder.finish()
        rawStatus = "Raw frames: \(result.written) saved, \(result.dropped) dropped in \(recorder.directory.lastPathComponent)"
        if let failure = result.failure { error = failure }
    }

    // MARK: Video recording and snapshots

    func toggleRecording() async {
        if recording { await stopRecording(); return }
        guard let frame = sink.latestFrame, running else { return }
        let panel = NSSavePanel(); panel.allowedContentTypes = [.mpeg4Movie]
        panel.nameFieldStringValue = "DLSS-\(Int(Date().timeIntervalSince1970)).mp4"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            // NSSavePanel authorizes replacing a selected existing destination.
            if FileManager.default.fileExists(atPath: url.path) { try FileManager.default.removeItem(at: url) }
            // System audio is captured only while a recording wants it.
            if recordAudio { try await capture.setAudio(true) }
            try await recorder.start(url: url, width: CVPixelBufferGetWidth(frame.pixels), height: CVPixelBufferGetHeight(frame.pixels), withAudio: recordAudio)
            recordingURL = url; recording = true; sink.setRecording(true)
        } catch { self.error = error.localizedDescription; try? await capture.setAudio(false) }
    }
    private func stopRecording() async {
        recording = false; sink.setRecording(false)
        do { try await recorder.stop(); status = "Saved: \(recordingURL?.lastPathComponent ?? "video")" }
        catch { self.error = error.localizedDescription }
        try? await capture.setAudio(false)
    }
    func screenshot() {
        guard let frame = sink.latestFrame else { return }
        let panel = NSSavePanel(); panel.allowedContentTypes = [.png]; panel.nameFieldStringValue = "DLSS.png"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do { try ImageExport.writePNG(frame.pixels, to: url) } catch { self.error = error.localizedDescription }
    }
    func applyProfile() {
        settings.tone = settings.profile == "neutral" ? 0 : 1
        settings.structure = settings.profile == "neutral" ? 0 : 1
    }
}

private extension CGRect {
    init?(dictionary: [String: Any]) { self.init(dictionaryRepresentation: dictionary as CFDictionary) }
}
