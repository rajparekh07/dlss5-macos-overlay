import Foundation
import CoreGraphics

public struct FrameSize: Equatable, Sendable, Codable {
    public var width: Int
    public var height: Int
    public init(_ width: Int, _ height: Int) { self.width = width; self.height = height }
    /// Keep the original aspect ratio, even dimensions and never supersample.
    public func processing(longEdge: Int) -> FrameSize {
        let factor = min(1, Double(max(64, longEdge)) / Double(max(1, max(width, height))))
        // The epsilon keeps exact ratios exact: 1080 × 1472/1920 is 828, not 827.99….
        return FrameSize(max(2, Int(Double(width) * factor + 1e-6) / 2 * 2),
                         max(2, Int(Double(height) * factor + 1e-6) / 2 * 2))
    }
}

/// How large a frame ScreenCaptureKit delivers.
public enum CaptureSizeMode: String, Codable, Sendable, CaseIterable {
    /// The window's points × the display's backing scale (2880×1620 for a
    /// 1440×810-point window on a Retina display).
    case native
    /// At most `captureLimit` pixels on the long edge, keeping the aspect ratio.
    /// A 1080p game stream shown in a larger window is then captured at about
    /// its own resolution; the overlay scales the result back up.
    case matchContent
}

/// What estimates the motion Smooth Motion carries the neural residual along.
public enum MotionEstimator: String, Codable, Sendable, CaseIterable {
    /// VideoToolbox optical flow (GPU / media engine).
    case videoToolbox
    /// A dense inverse search estimator on the CPU.
    case dis
}

public struct RenderSettings: Codable, Equatable, Sendable {
    public var neuralEnabled = true
    public var temporal = true
    public var processingLongEdge = 512
    public var captureFPS = 30
    public var intensity: Float = 1
    public var tone: Float = 1
    public var structure: Float = 1
    public var split: Float = 0
    public var profile = "natural"
    /// Present every captured frame and reproject the latest neural result onto
    /// it with optical flow, instead of showing only frames the network finished.
    public var smoothMotion = false
    /// Run the network's 32-channel blocks on the GPU's matrix units where the
    /// Mac has them (M5 and later). Faster; results differ by rounding only.
    public var matrixUnits = true
    /// Write one CSV row per capture (timings, latency to the screen, residual age).
    public var telemetryLog = false
    /// Save each new captured picture losslessly, for offline training data.
    /// Never restored at launch: a recording starts only by an explicit choice.
    public var recordRawFrames = false
    public var captureSize = CaptureSizeMode.native
    /// Long-edge limit in pixels for `CaptureSizeMode.matchContent`.
    public var captureLimit = 1920
    /// Smooth Motion: fade only the broad tone of a newly arrived residual in
    /// over two captures; its fine detail appears at once.
    public var toneGlide = true
    /// Smooth Motion: where well-matching motion candidates disagree, show only
    /// the soft residual instead of a possibly doubled sharp one.
    public var ambiguityRejection = false
    public var motionEstimator = MotionEstimator.videoToolbox
    /// Smooth Motion: enhance every capture with the small distilled Student
    /// Model when its weights file is installed (see scripts/student). Off by
    /// default: it needs weights trained on raw frames of the game being played.
    public var studentModel = false
    /// Realtime: the overlay fills the screen the source window is on (aspect kept,
    /// black bars) instead of covering only the window. Presentation only.
    public var fullscreenOutput = false
    public init() {}
    /// Settings saved by an earlier build lack newer keys; keep the saved values
    /// and take defaults for the rest instead of discarding the whole record.
    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let defaults = RenderSettings()
        neuralEnabled = try values.decodeIfPresent(Bool.self, forKey: .neuralEnabled) ?? defaults.neuralEnabled
        temporal = try values.decodeIfPresent(Bool.self, forKey: .temporal) ?? defaults.temporal
        processingLongEdge = try values.decodeIfPresent(Int.self, forKey: .processingLongEdge) ?? defaults.processingLongEdge
        captureFPS = try values.decodeIfPresent(Int.self, forKey: .captureFPS) ?? defaults.captureFPS
        intensity = try values.decodeIfPresent(Float.self, forKey: .intensity) ?? defaults.intensity
        tone = try values.decodeIfPresent(Float.self, forKey: .tone) ?? defaults.tone
        structure = try values.decodeIfPresent(Float.self, forKey: .structure) ?? defaults.structure
        split = try values.decodeIfPresent(Float.self, forKey: .split) ?? defaults.split
        profile = try values.decodeIfPresent(String.self, forKey: .profile) ?? defaults.profile
        smoothMotion = try values.decodeIfPresent(Bool.self, forKey: .smoothMotion) ?? defaults.smoothMotion
        matrixUnits = try values.decodeIfPresent(Bool.self, forKey: .matrixUnits) ?? defaults.matrixUnits
        telemetryLog = (try? values.decodeIfPresent(Bool.self, forKey: .telemetryLog)) ?? defaults.telemetryLog
        recordRawFrames = (try? values.decodeIfPresent(Bool.self, forKey: .recordRawFrames)) ?? defaults.recordRawFrames
        // An enum case this build does not know (saved by a newer one) falls back to the default.
        captureSize = (try? values.decodeIfPresent(CaptureSizeMode.self, forKey: .captureSize)) ?? defaults.captureSize
        captureLimit = (try? values.decodeIfPresent(Int.self, forKey: .captureLimit)) ?? defaults.captureLimit
        toneGlide = (try? values.decodeIfPresent(Bool.self, forKey: .toneGlide)) ?? defaults.toneGlide
        ambiguityRejection = (try? values.decodeIfPresent(Bool.self, forKey: .ambiguityRejection)) ?? defaults.ambiguityRejection
        motionEstimator = (try? values.decodeIfPresent(MotionEstimator.self, forKey: .motionEstimator)) ?? defaults.motionEstimator
        studentModel = (try? values.decodeIfPresent(Bool.self, forKey: .studentModel)) ?? defaults.studentModel
        fullscreenOutput = (try? values.decodeIfPresent(Bool.self, forKey: .fullscreenOutput)) ?? defaults.fullscreenOutput
    }
    public mutating func sanitize() {
        processingLongEdge = min(1920, max(320, processingLongEdge))
        captureFPS = min(60, max(5, captureFPS))
        intensity = intensity.isFinite ? min(2, max(0, intensity)) : 1
        tone = tone.isFinite ? min(2, max(0, tone)) : 1
        structure = structure.isFinite ? min(2, max(0, structure)) : 1
        split = split.isFinite ? min(1, max(0, split)) : 0
        if !["natural", "standard", "cinematic", "neutral"].contains(profile) { profile = "natural" }
        captureLimit = min(3840, max(640, captureLimit))
    }

    /// The capture size for a source of `points` at `scale` pixels per point:
    /// even dimensions, aspect kept, never larger than the native pixel size.
    public func captureSize(points: CGSize, scale: Double) -> FrameSize {
        let width = Double(points.width) * scale, height = Double(points.height) * scale
        var factor = 1.0
        if captureSize == .matchContent { factor = min(1, Double(captureLimit) / max(1, max(width, height))) }
        return FrameSize(max(2, Int((width * factor).rounded()) / 2 * 2), max(2, Int((height * factor).rounded()) / 2 * 2))
    }
}

/// A reset is needed after source switches, geometry changes, control changes,
/// bypass, or a long interruption. Dropped captures alone are fine: flow is
/// estimated between the two frames that actually reach the model.
public struct HistoryBoundary: Equatable, Sendable {
    public let size: FrameSize
    public let profile: String
    public let tone: Float
    public let structure: Float
    public let intensity: Float
    public let temporal: Bool
    public let smoothMotion: Bool
    public let matrixUnits: Bool
    public let motionEstimator: MotionEstimator
    public init(size: FrameSize, settings: RenderSettings) {
        self.size = size; profile = settings.profile; tone = settings.tone
        structure = settings.structure; intensity = settings.intensity; temporal = settings.temporal
        smoothMotion = settings.smoothMotion; matrixUnits = settings.matrixUnits
        motionEstimator = settings.smoothMotion ? settings.motionEstimator : .videoToolbox
    }
}

/// Thread-safe bounded handoff. A slow renderer retains only the latest pending
/// frame; it never builds seconds of desktop latency behind an unbounded queue.
public final class LatestFrames<Element: Sendable>: @unchecked Sendable {
    public let stream: AsyncStream<Element>
    private let continuation: AsyncStream<Element>.Continuation
    private let lock = NSLock()
    private var droppedCount = 0
    public init() {
        let pair = AsyncStream<Element>.makeStream(bufferingPolicy: .bufferingNewest(1))
        stream = pair.stream; continuation = pair.continuation
    }
    public var dropped: Int { lock.lock(); defer { lock.unlock() }; return droppedCount }
    public func yield(_ element: Element) {
        if case .dropped = continuation.yield(element) {
            lock.lock(); droppedCount += 1; lock.unlock()
        }
    }
    public func finish() { continuation.finish() }
}
