import Foundation
import CoreVideo
import DLSSCore
import DLSSMLX
import DLSSMedia
import ScreenCore

struct CapturedFrame: @unchecked Sendable {
    let pixels: CVPixelBuffer
    let capturedAt: Double
    /// Increases by one per capture of a stream; carried to the screen for telemetry.
    var id: UInt64 = 0
}

struct RenderedFrame: @unchecked Sendable {
    let pixels: CVPixelBuffer
    let capturedAt: Double
    let milliseconds: Double
    let processingSize: FrameSize
    let neural: Bool
    /// Smooth Motion only: how long the network took for the residual on screen,
    /// how old that residual's source frame is, and how often it refreshes.
    var smooth: SmoothStatistics?
    var captureID: UInt64 = 0
}

struct SmoothStatistics: Sendable {
    let neuralMilliseconds: Double
    let residualAgeMilliseconds: Double
    let neuralFPS: Double
    /// The capture showed nothing new and no new residual arrived, so `pixels`
    /// is the buffer already on screen.
    var repeated = false
    /// The capture showed the same picture as the previous one.
    var duplicate = false
    /// Motion estimation for this capture (0 when none ran).
    var flowMilliseconds = 0.0
    /// When the network started on, and finished, the residual on screen (host seconds).
    var networkStartedAt = 0.0
    var networkLandedAt = 0.0
}

actor RenderEngine {
    private let surfaces: MetalFrames
    private var renderer: MLXNeuralRenderingDeviceTemporalBackend?
    private var flow: NativeOpticalFlow?
    private var writer: MLXPixelBufferWriter?
    private var modelURL: URL?
    private var boundary: HistoryBoundary?
    private var index = 0
    private var streamID: UInt64 = 1
    private var lastTimestamp: Double = 0
    private var retainedResult: (timestamp: Double, boundary: HistoryBoundary, small: MLXPixelBuffer, processed: MLXPixelBuffer)?

    // Smooth Motion: the network runs as a background job on one frame while
    // newer frames are presented with the previous job's residual.
    private struct NetworkOutput: @unchecked Sendable {
        let small: MLXPixelBuffer
        let processed: MLXPixelBuffer
        let capturedAt: Double
        let milliseconds: Double
    }
    private struct NetworkJob {
        let id: Int
        let sequence: Int
        let startedAtFrame: Int
        let startedAt: Double
        let task: Task<Void, Never>
    }
    private var presenter: SmoothPresenter?
    private var job: NetworkJob?
    private var finishedJob: (id: Int, result: Result<NetworkOutput, Error>)?
    private var jobFailure: Error?
    /// False while a job must end without starting its successor.
    private var chaining = true
    private var latestPresented: (small: MLXPixelBuffer, capturedAt: Double, frame: Int, settings: RenderSettings)?
    /// The last capture with new content and what was shown for it. A 60 FPS
    /// capture of a 30 FPS game delivers every picture twice; the repeat needs
    /// no motion estimate and, unless a residual arrived meanwhile, no new output.
    private var lastCapture: CVPixelBuffer?
    private var lastOutput: CVPixelBuffer?
    private var lastSplit: Float = 0
    /// Presentation-only settings the last output was drawn with; a change redraws a repeated capture.
    private var lastLook: [Bool] = []
    private var residualArrived = false
    /// Smooth Motion already tracks the scene between network frames, so the
    /// network takes its motion from there instead of estimating it again.
    private var previousNetworkFrame: MLXVideoFrame?
    // Presenting a frame and taking a network result into use both span several
    // GPU waits; this keeps the two from interleaving on the actor.
    private var presenterBusy = false
    private var presenterWaiters = [CheckedContinuation<Void, Never>]()
    private var nextJobID = 0
    private var sequence = 0
    private var presentedFrames = 0
    private var residual: (capturedAt: Double, milliseconds: Double, startedAt: Double, landedAt: Double)?
    private var lastLanding = 0.0
    private var landingInterval = 0.0
    /// Diagnostics: land every network result exactly this many presented frames
    /// after it started, so quality measurements do not depend on machine load.
    var fixedNetworkLatencyFrames: Int?

    init() throws { surfaces = try MetalFrames() }

    // Student Model (StudentModel.swift): enhances each presented capture itself
    // in Smooth Motion; passes frames through unless a weights file is installed.
    private lazy var student = StudentRuntime(surfaces: surfaces)
    /// Diagnostics: use this weights file instead of the installed one.
    func setStudentWeights(_ url: URL) { student.weightsURL = url }

    func setFixedNetworkLatency(frames: Int?) { fixedNetworkLatencyFrames = frames }
    /// Diagnostics: displayed frames over which a new residual's tone glides in,
    /// instead of the Tone Glide setting's two (0 turns it off).
    var residualFadeFrames: Int?
    func setResidualFade(frames: Int?) { residualFadeFrames = frames }
    /// Diagnostics: keep the presenter's per-pixel gate masks for dumping.
    private var dumpMasks = false
    func setDumpMasks(_ enabled: Bool) { dumpMasks = enabled; presenter?.dumpMasks = enabled }
    func lastMask() -> CVPixelBuffer? { presenter?.lastMask }

    func loadModel(_ url: URL) throws {
        let next = try MLXNeuralRenderingDeviceTemporalBackend(packageURL: url,
            executionMode: .metalFused, computePrecision: .float16)
        renderer = next; modelURL = url; invalidateHistory()
    }

    func invalidateHistory() {
        boundary = nil; flow = nil; writer = nil; presenter = nil
        beginSequence()
    }

    private func beginSequence() {
        retainedResult = nil
        index = 0; streamID &+= 1; lastTimestamp = 0
        // A job that is still running belongs to the old sequence; its result is dropped.
        sequence += 1; residual = nil; lastLanding = 0; landingInterval = 0
        latestPresented = nil; lastCapture = nil; lastOutput = nil; residualArrived = false
        previousNetworkFrame = nil
        presenter?.reset()
    }

    private func lockPresenter() async {
        if presenterBusy { await withCheckedContinuation { presenterWaiters.append($0) } } else { presenterBusy = true }
    }

    private func unlockPresenter() {
        if presenterWaiters.isEmpty { presenterBusy = false } else { presenterWaiters.removeFirst().resume() }
    }

    /// The renderer accepts one frame at a time, so a job from an earlier
    /// sequence must finish before anything else is submitted.
    private func drainJob() async {
        chaining = false
        // A job that is just handing over holds the presenter; let it finish that first.
        await lockPresenter(); unlockPresenter()
        while let current = job {
            await current.task.value
            if job?.id == current.id { job = nil }
        }
        finishedJob = nil; jobFailure = nil; chaining = true
    }

    /// Wait for background network work to end, before capture stops or the process exits.
    func finish() async { await drainJob() }

    func process(_ frame: CapturedFrame, settings: RenderSettings) async throws -> RenderedFrame {
        let begin = ProcessInfo.processInfo.systemUptime
        let size = FrameSize(CVPixelBufferGetWidth(frame.pixels), CVPixelBufferGetHeight(frame.pixels))
        let work = size.processing(longEdge: settings.processingLongEdge)
        guard settings.neuralEnabled, settings.intensity > 0 else {
            invalidateHistory()
            return RenderedFrame(pixels: frame.pixels, capturedAt: frame.capturedAt,
                                 milliseconds: 0, processingSize: work, neural: false, captureID: frame.id)
        }
        guard renderer != nil else { throw PortError.message("NR.dlss has not finished loading.") }
        let next = HistoryBoundary(size: work, settings: settings)
        if !settings.smoothMotion, let retained = retainedResult, retained.timestamp == frame.capturedAt, retained.boundary == next {
            let output = try await surfaces.composite(original: frame.pixels, input: retained.small.buffer,
                                                       processed: retained.processed.buffer, split: settings.split)
            return RenderedFrame(pixels: output.buffer, capturedAt: frame.capturedAt,
                milliseconds: (ProcessInfo.processInfo.systemUptime - begin) * 1000, processingSize: work, neural: true,
                captureID: frame.id)
        }
        if next != boundary {
            await drainJob()
            invalidateHistory()
            writer = try MLXPixelBufferWriter(width: work.width, height: work.height, halfOutput: true)
            if settings.smoothMotion {
                presenter = try SmoothPresenter(surfaces: surfaces, work: work, estimator: settings.motionEstimator)
                presenter?.dumpMasks = dumpMasks
            }
            else if settings.temporal { flow = try NativeOpticalFlow(width: work.width, height: work.height) }
            boundary = next
        } else if frame.capturedAt - lastTimestamp > 0.5 {
            // A capture gap invalidates frame history, but the flow session and writer still fit.
            await drainJob()
            beginSequence()
        }
        lastTimestamp = frame.capturedAt
        if settings.smoothMotion {
            return try await present(frame, work: work, settings: settings, begin: begin)
        }
        let small = try await surfaces.resize(frame.pixels, to: work)
        let processed = try await runNetwork(small, settings: settings)
        retainedResult = (frame.capturedAt, next, small, processed)
        let output = try await surfaces.composite(original: frame.pixels, input: small.buffer,
                                                 processed: processed.buffer, split: settings.split)
        return RenderedFrame(pixels: output.buffer, capturedAt: frame.capturedAt,
            milliseconds: (ProcessInfo.processInfo.systemUptime - begin) * 1000,
            processingSize: work, neural: true, captureID: frame.id)
    }

    /// Motion estimate against the previous network frame, the network itself and
    /// the export of its output. Never runs twice at once.
    private func runNetwork(_ small: MLXPixelBuffer, settings: RenderSettings,
                            tracked: MLXPixelBuffer? = nil) async throws -> MLXPixelBuffer {
        guard let renderer, let writer else { throw PortError.message("NR.dlss has not finished loading.") }
        let flow = self.flow, frameIndex = index, stream = streamID
        index += 1
        MLXMatrixUnits.isEnabled = settings.matrixUnits
        let began = ProcessInfo.processInfo.systemUptime
        let rgb = try MLXVideoFrame(pixelBuffer: small)
        var temporal = settings.temporal
        let motion: MLXVideoMotion?
        if settings.smoothMotion {
            let previous = previousNetworkFrame
            previousNetworkFrame = rgb
            if temporal, frameIndex > 0, let tracked, let previous {
                motion = try await Self.trackedMotion(current: rgb, previous: previous, field: tracked)
            } else {
                // Without tracked motion the history cannot be aligned: start it afresh.
                motion = nil
                if frameIndex > 0 { temporal = false }
            }
        } else {
            motion = try await flow?.prepare(rgb, index: frameIndex, sceneCutThreshold: 0.3,
                                             startsNewSequence: frameIndex == 0)
        }
        let motionDone = ProcessInfo.processInfo.systemUptime
        let profile = NeuralRenderingControlProfile(rawValue: settings.profile) ?? .natural
        let controls = NeuralRenderingFeatureControls(normalizedStyle: Float(profile.styleIndex) / 128,
            localToneStrength: settings.tone, localStructureStrength: settings.structure)
        let result = try await renderer.renderVideoFrame(rgb, motion: motion,
            context: NeuralRenderFrameContext(streamID: stream, frameIndex: UInt64(frameIndex)),
            processingScale: 1, temporal: temporal,
            outputOptions: MLXVideoOutputOptions(width: small.width, height: small.height,
                                                 detailStrength: 1, colourStrength: 1),
            featureControls: controls, intensity: settings.intensity)
        let rendered = ProcessInfo.processInfo.systemUptime
        let written = try await writer.write(result)
        let end = ProcessInfo.processInfo.systemUptime
        networkProfile.count += 1; networkProfile.motion += motionDone - began
        networkProfile.render += rendered - motionDone; networkProfile.write += end - rendered
        return written
    }

    /// Diagnostics: seconds spent per network pass on motion, the network itself and the export of its output.
    private(set) var networkProfile = (count: 0, motion: 0.0, render: 0.0, write: 0.0)
    func resetNetworkProfile() { networkProfile = (0, 0, 0, 0) }

    /// Gates the tracked motion photometrically, off the engine's executor.
    private nonisolated static func trackedMotion(current: MLXVideoFrame, previous: MLXVideoFrame,
                                                  field: MLXPixelBuffer) async throws -> MLXVideoMotion {
        try MLXVideoMotion(current: current, previous: previous, field: field, sceneCutThreshold: 0.3)
    }

    private func startJob(_ small: MLXPixelBuffer, capturedAt: Double, settings: RenderSettings, tracked: MLXPixelBuffer?) {
        nextJobID += 1
        let id = nextJobID
        let task = Task {
            let started = ProcessInfo.processInfo.systemUptime
            let result: Result<NetworkOutput, Error>
            do {
                let processed = try await self.runNetwork(small, settings: settings, tracked: tracked)
                result = .success(NetworkOutput(small: small, processed: processed, capturedAt: capturedAt,
                    milliseconds: (ProcessInfo.processInfo.systemUptime - started) * 1000))
            } catch { result = .failure(error) }
            await self.jobEnded(id: id, result: result)
        }
        job = NetworkJob(id: id, sequence: sequence, startedAtFrame: presentedFrames,
                         startedAt: ProcessInfo.processInfo.systemUptime, task: task)
    }

    /// Live sessions take a finished result into use and start on the newest
    /// presented frame at once, instead of idling until the next capture arrives.
    private func jobEnded(id: Int, result: Result<NetworkOutput, Error>) async {
        finishedJob = (id, result)
        guard fixedNetworkLatencyFrames == nil, chaining else { return }
        await lockPresenter(); defer { unlockPresenter() }
        guard chaining, let ended = job, ended.id == id else { return }
        do {
            guard try await land(), chaining, let presenter, let latest = latestPresented,
                latest.frame > ended.startedAtFrame else { return }
            let tracked = latest.settings.temporal ? try await presenter.snapshotMotion() : nil
            guard chaining, job == nil else { return }
            startJob(latest.small, capturedAt: latest.capturedAt, settings: latest.settings, tracked: tracked.map(MLXPixelBuffer.init))
            try presenter.beginPending()
        } catch { jobFailure = error }
    }

    /// Take a finished network result into use. Returns false when none was ready.
    private func land() async throws -> Bool {
        guard let job, let finished = finishedJob, finished.id == job.id else { return false }
        self.job = nil; finishedJob = nil
        let output = try finished.result.get()
        guard job.sequence == sequence, let presenter else { return false }
        try presenter.land(input: output.small.buffer, processed: output.processed.buffer)
        let now = ProcessInfo.processInfo.systemUptime
        residual = (output.capturedAt, output.milliseconds, job.startedAt, now); residualArrived = true
        if lastLanding > 0 { landingInterval = landingInterval > 0 ? landingInterval * 0.7 + (now - lastLanding) * 0.3 : now - lastLanding }
        lastLanding = now
        return true
    }

    /// True when both captures hold the same picture. Different pictures differ
    /// within the first rows, so only true repeats are read to the end.
    private static func samePicture(_ a: CVPixelBuffer, _ b: CVPixelBuffer) -> Bool {
        if a === b { return true }
        let width = CVPixelBufferGetWidth(a), height = CVPixelBufferGetHeight(a)
        guard width == CVPixelBufferGetWidth(b), height == CVPixelBufferGetHeight(b),
            CVPixelBufferGetPixelFormatType(a) == kCVPixelFormatType_32BGRA,
            CVPixelBufferGetPixelFormatType(b) == kCVPixelFormatType_32BGRA,
            CVPixelBufferLockBaseAddress(a, .readOnly) == kCVReturnSuccess else { return false }
        defer { CVPixelBufferUnlockBaseAddress(a, .readOnly) }
        guard CVPixelBufferLockBaseAddress(b, .readOnly) == kCVReturnSuccess else { return false }
        defer { CVPixelBufferUnlockBaseAddress(b, .readOnly) }
        guard let first = CVPixelBufferGetBaseAddress(a), let second = CVPixelBufferGetBaseAddress(b) else { return false }
        let firstStride = CVPixelBufferGetBytesPerRow(a), secondStride = CVPixelBufferGetBytesPerRow(b)
        for row in 0..<height where memcmp(first + row * firstStride, second + row * secondStride, width * 4) != 0 { return false }
        return true
    }

    private func statistics(for frame: CapturedFrame, repeated: Bool = false, duplicate: Bool = false,
                            flow: Double = 0) -> SmoothStatistics? {
        residual.map {
            SmoothStatistics(neuralMilliseconds: $0.milliseconds,
                residualAgeMilliseconds: max(0, (frame.capturedAt - $0.capturedAt) * 1000),
                neuralFPS: landingInterval > 0 ? 1 / landingInterval : 0, repeated: repeated, duplicate: duplicate,
                flowMilliseconds: flow, networkStartedAt: $0.startedAt, networkLandedAt: $0.landedAt)
        }
    }

    /// Smooth Motion: show this capture now, with the newest finished residual
    /// carried along the motion since its frame, and keep the network busy.
    private func present(_ frame: CapturedFrame, work: FrameSize,
                         settings: RenderSettings, begin: Double) async throws -> RenderedFrame {
        guard let presenter else { throw PortError.message("Smooth Motion is not ready.") }
        await lockPresenter(); defer { unlockPresenter() }
        presenter.glideFrames = residualFadeFrames ?? (settings.toneGlide ? 2 : 0)
        presenter.ambiguityRejection = settings.ambiguityRejection
        if let jobFailure { self.jobFailure = nil; throw jobFailure }
        if let latency = fixedNetworkLatencyFrames {
            if let job, presentedFrames - job.startedAtFrame >= latency { await job.task.value; _ = try await land() }
        } else {
            _ = try await land()
        }
        var duplicate = false, flow = 0.0
        if let lastCapture, let shown = lastOutput, let latest = latestPresented, presenter.hasResidual,
            Self.samePicture(lastCapture, frame.pixels) {
            duplicate = true
            // Nothing moved, so there is no motion to estimate. The network still
            // gets its turn: on a still picture each pass refines the last one.
            latestPresented = (latest.small, frame.capturedAt, presentedFrames, settings)
            if job == nil {
                let tracked = settings.temporal ? try await presenter.snapshotMotion() : nil
                startJob(latest.small, capturedAt: frame.capturedAt, settings: settings, tracked: tracked.map(MLXPixelBuffer.init))
                try presenter.beginPending()
                if fixedNetworkLatencyFrames != nil, let job { await job.task.value }
            }
            presentedFrames += 1
            // Only a residual that arrived since, a tone glide still in progress, a moved
            // split or a changed presentation setting changes the output.
            guard residualArrived || presenter.isGliding || settings.split != lastSplit || look(settings) != lastLook else {
                return RenderedFrame(pixels: shown, capturedAt: frame.capturedAt,
                    milliseconds: (ProcessInfo.processInfo.systemUptime - begin) * 1000,
                    processingSize: work, neural: true, smooth: statistics(for: frame, repeated: true, duplicate: true),
                    captureID: frame.id)
            }
        } else {
            let small = MLXPixelBuffer(try await presenter.advance(frame.pixels))
            flow = presenter.lastFlowMilliseconds
            latestPresented = (small, frame.capturedAt, presentedFrames, settings)
            if job == nil {
                let tracked = settings.temporal ? try await presenter.snapshotMotion() : nil
                startJob(small, capturedAt: frame.capturedAt, settings: settings, tracked: tracked.map(MLXPixelBuffer.init))
                try presenter.beginPending()
                // Diagnostics run the network to completion here and only hold its result back.
                if fixedNetworkLatencyFrames != nil, let job { await job.task.value }
            }
            if !presenter.hasResidual, let job {
                // First frame of a sequence: wait for its own result, as the direct path does.
                chaining = false
                await job.task.value
                chaining = true
                _ = try await land()
                lastTimestamp = max(lastTimestamp, ProcessInfo.processInfo.systemUptime)
            }
            presentedFrames += 1
            lastCapture = frame.pixels
        }
        var output = try await presenter.reproject(original: frame.pixels, split: settings.split)
        if settings.studentModel { output = try await student.enhance(original: frame.pixels, smooth: output, split: settings.split) }
        lastOutput = output; lastSplit = settings.split; lastLook = look(settings); residualArrived = false
        return RenderedFrame(pixels: output, capturedAt: frame.capturedAt,
            milliseconds: (ProcessInfo.processInfo.systemUptime - begin) * 1000,
            processingSize: work, neural: true, smooth: statistics(for: frame, duplicate: duplicate, flow: flow),
            captureID: frame.id)
    }

    private func look(_ settings: RenderSettings) -> [Bool] {
        [settings.toneGlide, settings.ambiguityRejection, settings.studentModel]
    }

    /// Diagnostics: GPU and wall milliseconds per Smooth Motion stage since the presenter was created.
    func smoothProfile() -> [String: (count: Int, gpu: Double, wall: Double)] { presenter?.profile ?? [:] }
}
