import Foundation
import CoreMedia
import CoreVideo
import Metal
import VideoToolbox
import ScreenCore

/// Sequential VideoToolbox optical flow between consecutive presented frames.
/// It shares nothing with the network's own motion estimator, so both can run
/// at the same time.
private final class PresentationFlow {
    static let workingSize = FrameSize(960, 540)
    private let processor = VTFrameProcessor()
    private let gridWidth: Int
    private let gridHeight: Int

    init() throws {
        let size = Self.workingSize
        guard VTOpticalFlowConfiguration.isSupported,
            let configuration = VTOpticalFlowConfiguration(frameWidth: size.width, frameHeight: size.height,
                qualityPrioritization: .normal, revision: .revision1),
            let width = configuration.destinationPixelBufferAttributes[kCVPixelBufferWidthKey as String] as? Int,
            let height = configuration.destinationPixelBufferAttributes[kCVPixelBufferHeightKey as String] as? Int else {
            throw PortError.message("Smooth Motion needs VideoToolbox optical flow, which is unavailable on this Mac.")
        }
        gridWidth = width; gridHeight = height
        try processor.startSession(configuration: configuration)
    }

    deinit { processor.endSession() }

    private func makeFlowBuffer() throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, gridWidth, gridHeight, kCVPixelFormatType_TwoComponent16Half, [
            kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true,
        ] as CFDictionary, &buffer)
        guard status == kCVReturnSuccess, let buffer else { throw PortError.message("Could not allocate the optical flow buffer.") }
        return buffer
    }

    /// `backward` lives on the current frame and points to the previous one;
    /// `forward` lives on the previous frame. Both are in flow-grid pixels.
    func process(previous: CVPixelBuffer, current: CVPixelBuffer, index: Int, sequential: Bool,
                 isolation: isolated (any Actor)? = #isolation) async throws -> (forward: CVPixelBuffer, backward: CVPixelBuffer) {
        let forward = try makeFlowBuffer(), backward = try makeFlowBuffer()
        guard let source = VTFrameProcessorFrame(buffer: previous, presentationTimeStamp: CMTime(value: Int64(index - 1), timescale: 60)),
            let next = VTFrameProcessorFrame(buffer: current, presentationTimeStamp: CMTime(value: Int64(index), timescale: 60)),
            let flow = VTFrameProcessorOpticalFlow(forwardFlow: forward, backwardFlow: backward),
            let parameters = VTOpticalFlowParameters(sourceFrame: source, nextFrame: next,
                submissionMode: sequential ? .sequential : .random, destinationOpticalFlow: flow) else {
            throw PortError.message("Could not create the optical flow request.")
        }
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
            processor.process(parameters: parameters, completionHandler: { _, error in
                if let error { continuation.resume(throwing: error) } else { continuation.resume() }
            })
        }
        return (forward, backward)
    }
}

/// Shows every captured frame with the most recent neural residual carried along
/// the scene motion. Accessed serially by RenderEngine; it never touches MLX, so
/// it can run while the network works on an older frame.
final class SmoothPresenter {
    private let surfaces: MetalFrames
    private let flow: PresentationFlow
    private let residualState: MTLComputePipelineState
    private let resetState: MTLComputePipelineState
    private let advanceState: MTLComputePipelineState
    private let costsState: MTLComputePipelineState
    private let carryState: MTLComputePipelineState
    private let presentState: MTLComputePipelineState
    private let work: FrameSize
    private let residual: MTLTexture
    /// Matching costs of the candidate vectors, at the flow working size.
    private let costs: [MTLTexture]
    /// The residual carried to the current frame, at the processing size.
    private var carried: MTLTexture
    private var shown: MTLTexture
    /// The last flow step (current capture → the one before), for fading a new residual in.
    private var lastStep: CVPixelBuffer?
    private let stillStep: MTLTexture
    /// Displayed frames over which a newly arrived residual fades in; 0 shows it at once.
    var fadeFrames = 0
    private var fadeRemaining = 0
    private var hasShown = false
    private var maps: [MTLTexture]
    /// Current frame → frame of the residual in use.
    private var activeMap: MTLTexture?
    private var activeReference: CVPixelBuffer?
    /// Current frame → frame the network is working on.
    private var pendingMap: MTLTexture?
    private var pendingReference: CVPixelBuffer?
    private var previousFrame: CVPixelBuffer?
    private var frameIndex = 0
    private var lastFlowIndex = -1
    /// Failure of a command buffer nobody waited for; reported by the next call.
    private let deferred = DeferredFailure()
    /// Mip level of the residual used where motion is not trusted (about 1/16 scale).
    var softLevel: Float = 4
    /// Diagnostics: GPU and wall seconds per stage.
    private(set) var profile = [String: (count: Int, gpu: Double, wall: Double)]()

    var hasResidual: Bool { activeMap != nil }

    init(surfaces: MetalFrames, work: FrameSize) throws {
        self.surfaces = surfaces; self.work = work
        flow = try PresentationFlow()
        func state(_ name: String) throws -> MTLComputePipelineState {
            guard let function = surfaces.library.makeFunction(name: name) else {
                throw PortError.message("Shader \(name) is missing from the application resources.")
            }
            return try surfaces.device.makeComputePipelineState(function: function)
        }
        residualState = try state("neuralResidual"); resetState = try state("motionMapReset")
        advanceState = try state("motionMapAdvance"); costsState = try state("reprojectCosts")
        carryState = try state("reprojectResidual"); presentState = try state("presentFrame")
        func texture(_ width: Int, _ height: Int, mipmapped: Bool = true) throws -> MTLTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width, height: height, mipmapped: mipmapped)
            descriptor.usage = [.shaderRead, .shaderWrite, .renderTarget]
            descriptor.storageMode = .private
            guard let texture = surfaces.device.makeTexture(descriptor: descriptor) else {
                throw PortError.message("Could not allocate Smooth Motion textures.")
            }
            return texture
        }
        residual = try texture(work.width, work.height)
        carried = try texture(work.width, work.height, mipmapped: false)
        shown = try texture(work.width, work.height, mipmapped: false)
        // A 1×1 zero vector stands in for the flow step when the picture has not moved.
        let still = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg16Float, width: 1, height: 1, mipmapped: false)
        still.usage = [.shaderRead]
        guard let stillStep = surfaces.device.makeTexture(descriptor: still) else {
            throw PortError.message("Could not allocate Smooth Motion textures.")
        }
        var zero: [UInt16] = [0, 0]
        stillStep.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &zero, bytesPerRow: 4)
        self.stillStep = stillStep
        let grid = PresentationFlow.workingSize
        costs = try (0..<3).map { _ in try texture(grid.width, grid.height, mipmapped: false) }
        maps = try (0..<4).map { _ in try texture(grid.width / 4, grid.height / 4) }
    }

    /// Forget all motion and residual state; the next frame starts a new sequence.
    func reset() {
        activeMap = nil; activeReference = nil; pendingMap = nil; pendingReference = nil
        previousFrame = nil; frameIndex = 0; lastFlowIndex = -1
        lastStep = nil; fadeRemaining = 0; hasShown = false
    }

    private func freeMap() -> MTLTexture {
        maps.first { $0 !== activeMap && $0 !== pendingMap }!
    }

    private func record(_ label: String, gpu: Double, wall: Double) {
        let entry = profile[label] ?? (0, 0, 0)
        profile[label] = (entry.count + 1, entry.gpu + gpu, entry.wall + wall)
    }

    /// Encode, commit and wait for the GPU.
    private func run(_ label: String, _ encode: (MTLCommandBuffer) throws -> [Any]) async throws {
        try deferred.rethrow()
        guard let command = surfaces.queue.makeCommandBuffer() else {
            throw PortError.message("Could not create the Metal command buffer.")
        }
        let retained = RetainedObjects(values: try encode(command))
        let began = ProcessInfo.processInfo.systemUptime
        let gpu: Double = try await withCheckedThrowingContinuation { continuation in
            command.addCompletedHandler { completed in
                withExtendedLifetime(retained) {
                    if let error = completed.error { continuation.resume(throwing: error) }
                    else { continuation.resume(returning: completed.gpuEndTime - completed.gpuStartTime) }
                }
            }
            command.commit()
        }
        record(label, gpu: gpu, wall: ProcessInfo.processInfo.systemUptime - began)
    }

    /// Encode and commit without waiting. The queue runs command buffers in
    /// order, so anything committed later sees this one's results.
    private func submit(_ encode: (MTLCommandBuffer) throws -> [Any]) throws {
        try deferred.rethrow()
        guard let command = surfaces.queue.makeCommandBuffer() else {
            throw PortError.message("Could not create the Metal command buffer.")
        }
        let retained = RetainedObjects(values: try encode(command))
        let deferred = self.deferred
        command.addCompletedHandler { completed in
            withExtendedLifetime(retained) { if let error = completed.error { deferred.set(error) } }
        }
        command.commit()
    }

    private func compute(_ command: MTLCommandBuffer, _ state: MTLComputePipelineState, textures: [MTLTexture],
                         width: Int, height: Int, bytes: [Float]? = nil) throws {
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw PortError.message("Could not create the Metal compute encoder.")
        }
        encoder.setComputePipelineState(state)
        for (index, texture) in textures.enumerated() { encoder.setTexture(texture, index: index) }
        if var bytes { encoder.setBytes(&bytes, length: MemoryLayout<Float>.stride * bytes.count, index: 0) }
        encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        encoder.endEncoding()
    }

    private func mipmaps(_ command: MTLCommandBuffer, _ texture: MTLTexture) throws {
        guard let blit = command.makeBlitCommandEncoder() else {
            throw PortError.message("Could not create the Metal blit encoder.")
        }
        blit.generateMipmaps(for: texture); blit.endEncoding()
    }

    /// Take in a capture with new content: scale it to the processing size (the
    /// network's input), estimate motion from the previous capture and carry both
    /// motion maps forward. Call once per new capture, before `reproject`.
    func advance(_ original: CVPixelBuffer) async throws -> CVPixelBuffer {
        let grid = PresentationFlow.workingSize
        let small = try surfaces.allocate(work)
        let current = try surfaces.allocate(grid, half: true)
        let (originalWrapper, originalTexture) = try surfaces.texture(original)
        let (smallWrapper, smallTexture) = try surfaces.texture(small)
        let (currentWrapper, currentTexture) = try surfaces.texture(current)
        try await run("scale") { command in
            try compute(command, surfaces.resizeState, textures: [originalTexture, smallTexture], width: work.width, height: work.height)
            try compute(command, surfaces.resizeState, textures: [smallTexture, currentTexture], width: grid.width, height: grid.height)
            return [original, small, current, originalWrapper, smallWrapper, currentWrapper]
        }
        defer { previousFrame = current; frameIndex += 1 }
        lastStep = nil
        guard let previousFrame, activeMap != nil || pendingMap != nil else { return small }
        // The estimator may only assume continuity when it also saw the previous pair.
        let began = ProcessInfo.processInfo.systemUptime
        let vectors = try await flow.process(previous: previousFrame, current: current, index: frameIndex,
                                             sequential: lastFlowIndex == frameIndex - 1)
        record("flow", gpu: 0, wall: ProcessInfo.processInfo.systemUptime - began)
        lastFlowIndex = frameIndex
        lastStep = vectors.backward
        let (forwardWrapper, forward) = try surfaces.texture(vectors.forward)
        let (backwardWrapper, backward) = try surfaces.texture(vectors.backward)
        var retained: [Any] = [vectors.forward, vectors.backward, forwardWrapper, backwardWrapper, current, currentWrapper]
        var nextActive: MTLTexture?, nextPending: MTLTexture?
        // Not waited for: `reproject` follows on the same queue.
        try submit { command in
            if let map = activeMap, let reference = activeReference {
                let (wrapper, referenceTexture) = try surfaces.texture(reference)
                let next = freeMap()
                try compute(command, advanceState, textures: [backward, forward, map, currentTexture, referenceTexture, next],
                            width: next.width, height: next.height)
                try mipmaps(command, next)
                retained += [reference, wrapper]; nextActive = next
            }
            if let map = pendingMap, let reference = pendingReference {
                let (wrapper, referenceTexture) = try surfaces.texture(reference)
                let next = maps.first { $0 !== activeMap && $0 !== pendingMap && $0 !== nextActive }!
                try compute(command, advanceState, textures: [backward, forward, map, currentTexture, referenceTexture, next],
                            width: next.width, height: next.height)
                retained += [reference, wrapper]; nextPending = next
            }
            return retained
        }
        if let nextActive { activeMap = nextActive }
        if let nextPending { pendingMap = nextPending }
        return small
    }

    /// The network starts on the frame most recently passed to `advance`.
    func beginPending() throws {
        guard let previousFrame else { return }
        let map = freeMap()
        try submit { command in
            try compute(command, resetState, textures: [map], width: map.width, height: map.height)
            try mipmaps(command, map)
            return []
        }
        pendingMap = map; pendingReference = previousFrame
    }

    /// The motion from the most recent capture back to the frame of the residual in
    /// use, as an RGBA16F buffer (xy: UV offset, z: agreement of the flow steps).
    /// When the network starts on that capture, this is the motion since its
    /// previous frame, so it needs no estimate of its own.
    func snapshotMotion() async throws -> CVPixelBuffer? {
        guard let activeMap else { return nil }
        let buffer = try surfaces.allocate(FrameSize(activeMap.width, activeMap.height), half: true)
        let (wrapper, texture) = try surfaces.texture(buffer)
        try await run("snapshot") { command in
            guard let blit = command.makeBlitCommandEncoder() else {
                throw PortError.message("Could not create the Metal blit encoder.")
            }
            blit.copy(from: activeMap, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                      sourceSize: MTLSize(width: activeMap.width, height: activeMap.height, depth: 1),
                      to: texture, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
            blit.endEncoding()
            return [buffer, wrapper]
        }
        return buffer
    }

    /// The network finished the pending frame: its residual becomes the one in use.
    func land(input: CVPixelBuffer, processed: CVPixelBuffer) throws {
        guard let pendingMap, let pendingReference else { return }
        let (inputWrapper, inputTexture) = try surfaces.texture(input)
        let (processedWrapper, processedTexture) = try surfaces.texture(processed)
        try submit { command in
            try compute(command, residualState, textures: [inputTexture, processedTexture, residual],
                        width: work.width, height: work.height)
            try mipmaps(command, residual)
            try mipmaps(command, pendingMap)
            return [input, processed, inputWrapper, processedWrapper]
        }
        activeMap = pendingMap; activeReference = pendingReference
        self.pendingMap = nil; self.pendingReference = nil
        fadeRemaining = hasShown ? fadeFrames : 0
    }

    /// Carry the residual in use to the most recent capture and add it to `original`,
    /// which must show the same content as the frame last passed to `advance`.
    func reproject(original: CVPixelBuffer, split: Float) async throws -> CVPixelBuffer {
        guard let activeMap, let activeReference, let previousFrame else {
            throw PortError.message("Smooth Motion has no neural frame to present yet.")
        }
        let size = FrameSize(CVPixelBufferGetWidth(original), CVPixelBufferGetHeight(original))
        let output = try surfaces.allocate(size)
        let (originalWrapper, originalTexture) = try surfaces.texture(original)
        let (outputWrapper, outputTexture) = try surfaces.texture(output)
        // Both at the flow working size: the residual's source frame and this frame.
        let (referenceWrapper, referenceTexture) = try surfaces.texture(activeReference)
        let (currentWrapper, currentTexture) = try surfaces.texture(previousFrame)
        let fresh: Float = fadeRemaining > 0 ? 1 - Float(fadeRemaining) / Float(fadeFrames + 1) : 1
        var stepTexture = stillStep, stepWrapper: Any = stillStep
        if fresh < 1, let lastStep { (stepWrapper, stepTexture) = try surfaces.texture(lastStep) }
        // After this call the picture on screen has not moved until the next `advance`.
        let stepBuffer: Any = lastStep as Any
        lastStep = nil; fadeRemaining = max(0, fadeRemaining - 1)
        swap(&carried, &shown)
        hasShown = true
        try await run("reproject") { command in
            try compute(command, costsState, textures: [activeMap, referenceTexture, currentTexture] + costs,
                        width: costs[0].width, height: costs[0].height)
            // `shown` now holds this frame's result and `carried` the one before it.
            try compute(command, carryState, textures: [residual, activeMap] + costs + [shown, carried, stepTexture],
                        width: work.width, height: work.height, bytes: [split, softLevel, fresh])
            try compute(command, presentState, textures: [originalTexture, shown, outputTexture],
                        width: size.width, height: size.height, bytes: [split, softLevel, fresh])
            return [original, output, originalWrapper, outputWrapper,
                    activeReference, previousFrame, referenceWrapper, currentWrapper, stepWrapper, stepBuffer]
        }
        return output
    }
}

private final class DeferredFailure: @unchecked Sendable {
    private let lock = NSLock()
    private var error: Error?
    func set(_ error: Error) { lock.lock(); if self.error == nil { self.error = error }; lock.unlock() }
    func rethrow() throws {
        lock.lock(); let failure = error; error = nil; lock.unlock()
        if let failure { throw failure }
    }
}

/// Immutable ownership only; the completion handler never reads the values.
private struct RetainedObjects: @unchecked Sendable { let values: [Any] }
