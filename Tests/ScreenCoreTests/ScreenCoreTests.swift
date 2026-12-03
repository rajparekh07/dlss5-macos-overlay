import XCTest
@testable import ScreenCore

final class ScreenCoreTests: XCTestCase {
    func testPortraitAndUltrawideSizing() {
        XCTAssertEqual(FrameSize(3840, 2160).processing(longEdge: 512), FrameSize(512, 288))
        XCTAssertEqual(FrameSize(2160, 3840).processing(longEdge: 512), FrameSize(288, 512))
        XCTAssertEqual(FrameSize(3440, 1440).processing(longEdge: 640), FrameSize(640, 266))
        XCTAssertEqual(FrameSize(200, 100).processing(longEdge: 512), FrameSize(200, 100))
    }
    func testCorruptPreferencesDoNotReachGPU() {
        var settings = RenderSettings()
        settings.intensity = .nan; settings.split = .infinity
        settings.captureFPS = -10; settings.processingLongEdge = 100_000
        settings.profile = "unknown"; settings.sanitize()
        XCTAssertEqual(settings.intensity, 1); XCTAssertEqual(settings.split, 0)
        XCTAssertEqual(settings.captureFPS, 5); XCTAssertEqual(settings.processingLongEdge, 1920)
        XCTAssertEqual(settings.profile, "natural")
    }
    func testLatestFrameWinsWithoutQueueGrowth() async {
        let frames = LatestFrames<Int>()
        for i in 0..<1000 { frames.yield(i) }
        frames.finish()
        var received = [Int]()
        for await frame in frames.stream { received.append(frame) }
        XCTAssertEqual(received, [999]); XCTAssertEqual(frames.dropped, 999)
    }
    func testSettingsSavedByEarlierBuildsKeepTheirValues() throws {
        let legacy = #"{"profile":"natural","neuralEnabled":true,"processingLongEdge":1920,"structure":0.7,"temporal":true,"captureFPS":30,"tone":0.7,"split":0,"intensity":1}"#
        let settings = try JSONDecoder().decode(RenderSettings.self, from: Data(legacy.utf8))
        XCTAssertEqual(settings.processingLongEdge, 1920); XCTAssertEqual(settings.captureFPS, 30)
        XCTAssertTrue(settings.temporal); XCTAssertEqual(settings.tone, 0.7)
        XCTAssertFalse(settings.smoothMotion)
        XCTAssertTrue(settings.matrixUnits)
        var smooth = settings; smooth.smoothMotion = true
        let restored = try JSONDecoder().decode(RenderSettings.self, from: JSONEncoder().encode(smooth))
        XCTAssertEqual(restored, smooth)
    }
    func testSmoothMotionStartsANewHistory() {
        var settings = RenderSettings()
        let first = HistoryBoundary(size: FrameSize(512, 288), settings: settings)
        settings.smoothMotion = true
        XCTAssertNotEqual(first, HistoryBoundary(size: FrameSize(512, 288), settings: settings))
    }
    func testDisplayComparisonDoesNotResetTemporalHistory() {
        var settings = RenderSettings()
        let first = HistoryBoundary(size: FrameSize(512, 288), settings: settings)
        settings.split = 0.5
        XCTAssertEqual(first, HistoryBoundary(size: FrameSize(512, 288), settings: settings))
        settings.tone = 0.4
        XCTAssertNotEqual(first, HistoryBoundary(size: FrameSize(512, 288), settings: settings))
    }
    func testRound3SettingsDecodeFromOlderRecords() throws {
        // Saved by the previous release: none of the round-3 keys exist.
        let previous = #"{"profile":"natural","neuralEnabled":true,"processingLongEdge":1280,"structure":1,"temporal":true,"captureFPS":60,"tone":1,"split":0,"intensity":1,"smoothMotion":true,"matrixUnits":true}"#
        let settings = try JSONDecoder().decode(RenderSettings.self, from: Data(previous.utf8))
        let defaults = RenderSettings()
        XCTAssertEqual(settings.processingLongEdge, 1280); XCTAssertTrue(settings.smoothMotion)
        XCTAssertEqual(settings.telemetryLog, defaults.telemetryLog); XCTAssertFalse(settings.recordRawFrames)
        XCTAssertEqual(settings.captureSize, defaults.captureSize); XCTAssertEqual(settings.captureLimit, 1920)
        XCTAssertEqual(settings.toneGlide, defaults.toneGlide)
        XCTAssertEqual(settings.ambiguityRejection, defaults.ambiguityRejection)
        XCTAssertEqual(settings.motionEstimator, .videoToolbox)
        // A value written by a newer build that this one does not know keeps the rest of the record.
        let newer = #"{"processingLongEdge":1472,"captureSize":"hyper","motionEstimator":"raft","toneGlide":false}"#
        let unknown = try JSONDecoder().decode(RenderSettings.self, from: Data(newer.utf8))
        XCTAssertEqual(unknown.processingLongEdge, 1472); XCTAssertFalse(unknown.toneGlide)
        XCTAssertEqual(unknown.captureSize, defaults.captureSize); XCTAssertEqual(unknown.motionEstimator, .videoToolbox)
        var changed = RenderSettings()
        changed.telemetryLog = true; changed.captureSize = .matchContent; changed.captureLimit = 1280
        changed.motionEstimator = .dis; changed.ambiguityRejection = true; changed.toneGlide = false
        XCTAssertEqual(try JSONDecoder().decode(RenderSettings.self, from: JSONEncoder().encode(changed)), changed)
    }
    func testCaptureSizeMatchesContent() {
        var settings = RenderSettings()
        let window = CGSize(width: 1440, height: 810)
        XCTAssertEqual(settings.captureSize(points: window, scale: 2), FrameSize(2880, 1620))
        settings.captureSize = .matchContent
        XCTAssertEqual(settings.captureSize(points: window, scale: 2), FrameSize(1920, 1080))
        // Never larger than native, and the aspect ratio holds for odd windows.
        XCTAssertEqual(settings.captureSize(points: CGSize(width: 800, height: 450), scale: 2), FrameSize(1600, 900))
        XCTAssertEqual(settings.captureSize(points: CGSize(width: 1512, height: 982), scale: 2), FrameSize(1920, 1246))
        settings.captureLimit = 10; settings.sanitize()
        XCTAssertEqual(settings.captureLimit, 640)
    }
    func testCadencePresetSizes() {
        XCTAssertEqual(FrameSize(1920, 1080).processing(longEdge: 1472), FrameSize(1472, 828))
        XCTAssertEqual(FrameSize(2880, 1620).processing(longEdge: 1472), FrameSize(1472, 828))
        XCTAssertEqual(FrameSize(1920, 1080).processing(longEdge: 1024), FrameSize(1024, 576))
    }
    func testMotionEstimatorOnlyMattersForSmoothMotion() {
        var settings = RenderSettings()
        let first = HistoryBoundary(size: FrameSize(512, 288), settings: settings)
        settings.motionEstimator = .dis
        XCTAssertEqual(first, HistoryBoundary(size: FrameSize(512, 288), settings: settings))
        settings.smoothMotion = true
        let smooth = HistoryBoundary(size: FrameSize(512, 288), settings: settings)
        settings.motionEstimator = .videoToolbox
        XCTAssertNotEqual(smooth, HistoryBoundary(size: FrameSize(512, 288), settings: settings))
        // Per-frame presentation choices never reset the history.
        settings.toneGlide.toggle(); settings.ambiguityRejection.toggle(); settings.telemetryLog.toggle()
        XCTAssertEqual(HistoryBoundary(size: FrameSize(512, 288), settings: settings),
                       HistoryBoundary(size: FrameSize(512, 288), settings: { var s = settings; s.toneGlide.toggle(); return s }()))
    }
    func testStudentModelIsOffForSettingsSavedBeforeIt() throws {
        let legacy = #"{"profile":"natural","smoothMotion":true,"matrixUnits":true,"processingLongEdge":1920}"#
        let settings = try JSONDecoder().decode(RenderSettings.self, from: Data(legacy.utf8))
        XCTAssertFalse(settings.studentModel); XCTAssertTrue(settings.smoothMotion)
        XCTAssertFalse(settings.fullscreenOutput)
        XCTAssertFalse(RenderSettings().studentModel)
        var enabled = settings; enabled.studentModel = true
        XCTAssertEqual(try JSONDecoder().decode(RenderSettings.self, from: JSONEncoder().encode(enabled)), enabled)
        // Switching the student on or off keeps the network's temporal history.
        XCTAssertEqual(HistoryBoundary(size: FrameSize(512, 288), settings: settings),
                       HistoryBoundary(size: FrameSize(512, 288), settings: enabled))
    }
}
