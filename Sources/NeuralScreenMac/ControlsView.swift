import SwiftUI
import DLSSMLX
import AppKit
import ScreenCore

enum WorkspaceMode: String { case live, video }

struct ControlsView: View {
    @ObservedObject var model: AppModel
    @ObservedObject var video: VideoJob
    init(model: AppModel) { self.model = model; self.video = model.video }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Picker("Workspace", selection: $model.mode) {
                    Label("Realtime", systemImage: "display").tag(WorkspaceMode.live)
                    Label("Upload Video", systemImage: "film").tag(WorkspaceMode.video)
                }.pickerStyle(.segmented).labelsHidden().frame(width: 300)
                    .disabled(model.running || model.busy || video.processing || video.inspecting)
                Spacer()
                Text(model.mode == .live ? "Real-time screen processing" : "Process and export an existing video")
                    .font(.caption).foregroundStyle(.secondary)
                Divider().frame(height: 16)
                Label(model.modelLoaded ? "NR.dlss · Ready" : model.modelLoading ? "NR.dlss · Loading…" : "NR.dlss · Unavailable",
                      systemImage: model.modelLoaded ? "checkmark.circle.fill" : model.modelLoading ? "hourglass" : "exclamationmark.circle")
                    .font(.caption).foregroundStyle(model.modelLoaded ? Color.mint : Color.secondary)
                    .help("NR.dlss is built in and used automatically in both workspaces.")
            }.padding(.horizontal, 22).padding(.vertical, 12)
            Divider()
            if model.mode == .live { LiveControlsView(model: model) }
            else { VideoView(model: model, video: video) }
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .preferredColorScheme(.dark)
        .environment(\.locale, Locale(identifier: "en"))
        .onChange(of: model.mode) { _, _ in video.player?.pause() }
        .alert("DLSS 5", isPresented: Binding(get: { model.error != nil }, set: { if !$0 { model.error = nil } })) {
            Button("OK") { model.error = nil }
            Button("macOS Permissions") {
                NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture")!)
            }
        } message: { Text(model.error ?? "") }
    }
}

struct LiveControlsView: View {
    @ObservedObject var model: AppModel
    var body: some View {
        HStack(spacing: 0) {
            VStack(spacing: 0) {
              ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    VStack(alignment: .leading, spacing: 5) {
                        Text("DLSS 5").font(.system(size: 30, weight: .bold, design: .rounded))
                        Text("APPLE SILICON").font(.system(size: 11, weight: .semibold, design: .monospaced)).foregroundStyle(.mint)
                    }
                    GroupBox("Source") {
                        VStack(alignment: .leading, spacing: 10) {
                            Picker("", selection: $model.sourceID) {
                                if model.sources.isEmpty { Text("Refresh to select a source").tag("") }
                                ForEach(model.sources) { source in Text(source.title).tag(source.id) }
                            }.labelsHidden().disabled(model.running || model.busy)
                            Button("Refresh Screens and Windows") { Task { await model.refreshSources() } }.disabled(model.running || model.busy)
                            Picker("Capture", selection: $model.settings.captureFPS) {
                                ForEach([15, 30, 60], id: \.self) { Text("\($0) FPS").tag($0) }
                            }.disabled(model.running)
                            Picker("Capture Size", selection: $model.settings.captureSize) {
                                Text("Native").tag(CaptureSizeMode.native)
                                Text("Match Content").tag(CaptureSizeMode.matchContent)
                            }.disabled(model.running)
                                .help("Native captures the window at full Retina resolution. Match Content captures at most the size below (a 1080p game stream needs no more), which saves capture and display work; the overlay scales the result back up.")
                            if model.settings.captureSize == .matchContent {
                                Picker("Largest Edge", selection: $model.settings.captureLimit) {
                                    ForEach([1280, 1920, 2560], id: \.self) { Text("\($0) px").tag($0) }
                                }.disabled(model.running)
                            }
                        }.padding(4)
                    }
                    ProcessingSettingsView(settings: $model.settings)
                    if model.settings.smoothMotion {
                        GroupBox("Smooth Motion") {
                            VStack(alignment: .leading, spacing: 10) {
                                Toggle("Tone Glide", isOn: $model.settings.toneGlide)
                                    .help("When a new neural frame arrives, ease its broad tone in over two captures instead of switching at once. Fine detail still appears immediately.")
                                Toggle("Ambiguity Guard", isOn: $model.settings.ambiguityRejection)
                                    .help("Where two clearly different motions fit equally well, usually at the edge of a moving object, show only the soft part of the enhancement there, to avoid doubled edges. Off by default: on the test clips it changed nothing measurable overall and partly flagged static HUD text.")
                                Picker("Motion Estimator", selection: $model.settings.motionEstimator) {
                                    Text("VideoToolbox").tag(MotionEstimator.videoToolbox)
                                    Text("DIS (CPU)").tag(MotionEstimator.dis)
                                }.help("VideoToolbox optical flow runs on the GPU. DIS runs on the CPU; it tracks real game footage more closely and leaves the GPU to the network.")
                                Text("Residual age is how old the neural frame on screen is. Smaller processing sizes refresh it more often.")
                                    .font(.caption).foregroundStyle(.secondary)
                            }.padding(4)
                        }
                    }
                }.padding(22)
              }
              Divider()
              VStack(alignment: .leading, spacing: 12) {
                    Toggle("Overlay On / Off", isOn: $model.overlayEnabled).disabled(!model.running)
                        .help("Show the processed image over the game. Turn off to keep only the panel preview.")
                    if MLXMatrixUnits.isSupported {
                        Toggle("Matrix Units", isOn: $model.settings.matrixUnits)
                            .help("Run part of the network on this Mac's GPU matrix units. Faster; the result differs from the reference kernels by rounding only. Video export always uses the reference kernels.")
                    }
                    Toggle("Smooth Motion", isOn: $model.settings.smoothMotion)
                        .help("Show every captured frame at once and carry the latest neural frame along the scene motion until the network finishes the next one. Fast or newly revealed areas keep only its tone until then.")
                    // Student Model: offered only once a weights file is installed (StudentModel.swift).
                    if model.settings.smoothMotion && StudentFiles.available {
                        Toggle("Student Model", isOn: $model.settings.studentModel)
                            .help("Enhance every captured frame at full resolution with the small model trained from NR on your own raw recordings. The network keeps running and corrects it.")
                    }
                    Text("Smooth Motion displays at the capture rate; the network refreshes behind it. Clicks pass through the overlay. ⌥⌘0 stops processing. ⌥⌘1 toggles the overlay.")
                        .font(.caption).foregroundStyle(.secondary)
                    HStack {
                        Button(model.running ? "Stop" : "Start", systemImage: model.running ? "stop.fill" : "play.fill") {
                            Task { if model.running { await model.stop() } else { await model.start() } }
                        }.buttonStyle(.borderedProminent).tint(.mint).disabled(model.busy || model.modelLoading)
                        if model.busy { ProgressView().controlSize(.small) }
                    }
              }.padding(18)
            }.frame(width: 320)
            Divider()
            VStack(spacing: 0) {
                HStack(spacing: 25) {
                    // Latency p50/p95 is to the moment a frame reached the screen when the
                    // display reports it, otherwise to when processing finished.
                    let latencyTitle = model.statistics.presentedLatency ? "TO SCREEN p50/p95" : "LATENCY p50/p95"
                    let latency = String(format: "%.0f / %.0f ms", model.statistics.latencyP50, model.statistics.latencyP95)
                    if let smooth = model.smooth {
                        metric("DISPLAY", value: String(format: "%.1f FPS", model.fps))
                        metric("NEURAL", value: String(format: "%.1f FPS · %.0f ms", smooth.neuralFPS, smooth.neuralMilliseconds))
                        metric("RESIDUAL AGE p50/p95", value: String(format: "%.0f / %.0f ms", model.statistics.residualAgeP50, model.statistics.residualAgeP95))
                        metric(latencyTitle, value: latency)
                    } else {
                        metric("PROCESSING", value: String(format: "%.1f FPS", model.fps))
                        metric("FRAME", value: String(format: "%.0f ms", model.frameMilliseconds))
                        metric(latencyTitle, value: latency)
                    }
                    Spacer()
                    Circle().fill(model.running ? Color.mint : Color.gray).frame(width: 8, height: 8)
                }.padding(22)
                ZStack {
                    LivePreview(view: model.previewView)
                    if !model.hasFrame {
                        VStack(spacing: 14) {
                            Image(systemName: "display").font(.system(size: 44, weight: .ultraLight)).foregroundStyle(.mint)
                            Text(model.running ? "Preparing the first frame…" : "Desktop Preview").font(.title3)
                            Text("Select a source and click Start.").foregroundStyle(.secondary)
                        }.padding()
                    }
                }.frame(minWidth: 560, minHeight: 380)
                HStack {
                    Button("Screenshot", systemImage: "camera") { model.screenshot() }.disabled(!model.hasFrame)
                    Button(model.recording ? "Stop Recording" : "Record Video", systemImage: model.recording ? "stop.circle.fill" : "record.circle") {
                        Task { await model.toggleRecording() }
                    }.tint(model.recording ? .red : .accentColor).disabled(!model.running || !model.hasFrame)
                    Toggle("System Audio", isOn: $model.recordAudio).disabled(model.recording)
                    Spacer()
                    Toggle("Record Raw Frames", isOn: $model.settings.recordRawFrames)
                        .help("Save every new captured picture as a lossless PNG (before processing) for training, in Application Support/DLSS 5 - Apple Silicon/RawCaptures. Needs a lot of disk space.")
                    Toggle("Telemetry Log", isOn: $model.settings.telemetryLog)
                        .help("Write one CSV row per capture (timings, latency to the screen, residual age) to Application Support/DLSS 5 - Apple Silicon/Telemetry.")
                }.padding(18)
                Divider()
                HStack {
                    Text(model.rawStatus.map { model.status + " · " + $0 } ?? model.status).lineLimit(2)
                    Spacer()
                    Text("Dropped: \(model.dropped)").monospacedDigit()
                }.font(.caption).foregroundStyle(.secondary).padding(14)
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .preferredColorScheme(.dark)
        .environment(\.locale, Locale(identifier: "en"))

    }
    private func metric(_ title: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(title).font(.system(size: 9, weight: .semibold)).foregroundStyle(.secondary)
            Text(value).font(.system(size: 18, weight: .medium, design: .monospaced))
        }
    }
}
