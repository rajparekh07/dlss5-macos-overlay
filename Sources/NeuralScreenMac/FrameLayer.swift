import AppKit
import CoreVideo
import Metal
import QuartzCore

/// Draws captured frames into a CAMetalLayer from its own serial queue, so the
/// live path never waits for the main thread. Only the newest pending frame is
/// drawn; a frame that arrives while one is being drawn replaces any older one.
/// `onPresented` reports when a frame actually reached the display.
final class FrameLayerRenderer: @unchecked Sendable {
    let layer = CAMetalLayer()
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private let cache: CVMetalTextureCache
    private let queue = DispatchQueue(label: "neuralscreen.present", qos: .userInteractive)
    private let lock = NSLock()
    private var pending: (pixels: CVPixelBuffer, id: UInt64)?
    private var latest: (pixels: CVPixelBuffer, id: UInt64)?
    private var scheduled = false
    private var drawableSize = CGSize.zero
    private var background = MTLClearColorMake(0.025, 0.03, 0.04, 1)
    /// Called on a Metal thread with the frame's capture ID and the host time it appeared.
    var onPresented: (@Sendable (UInt64, Double) -> Void)?

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let commandQueue = device.makeCommandQueue() else {
            throw PortError.message("An Apple Metal GPU is not available.")
        }
        self.device = device; self.commandQueue = commandQueue
        let library = try ShaderLibrary.make(device: device)
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "screenVertex")
        descriptor.fragmentFunction = library.makeFunction(name: "screenFragmentCubic")
        descriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
        pipeline = try device.makeRenderPipelineState(descriptor: descriptor)
        var created: CVMetalTextureCache?
        guard CVMetalTextureCacheCreate(nil, nil, device, nil, &created) == kCVReturnSuccess, let created else {
            throw PortError.message("Could not create the Metal texture cache.")
        }
        cache = created
        layer.device = device
        layer.pixelFormat = .bgra8Unorm
        layer.framebufferOnly = true
        layer.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
        layer.isOpaque = true
        layer.backgroundColor = CGColor(red: 0.025, green: 0.03, blue: 0.04, alpha: 1)
        layer.allowsNextDrawableTimeout = true
    }

    /// Colour around the picture when its aspect differs from the layer's (black for full screen).
    func setBackground(red: Double, green: Double, blue: Double) {
        lock.lock(); background = MTLClearColorMake(red, green, blue, 1); lock.unlock()
        layer.backgroundColor = CGColor(red: red, green: green, blue: blue, alpha: 1)
    }

    /// Main thread: the layer's size in pixels changed.
    func resize(to size: CGSize, scale: CGFloat) {
        layer.contentsScale = scale
        let pixels = CGSize(width: max(1, (size.width * scale).rounded()), height: max(1, (size.height * scale).rounded()))
        lock.lock()
        let changed = pixels != drawableSize
        drawableSize = pixels
        if changed, pending == nil, let latest { pending = latest }
        let start = changed && !scheduled && pending != nil
        if start { scheduled = true }
        lock.unlock()
        if changed { layer.drawableSize = pixels }
        if start { queue.async { self.drain() } }
    }

    /// Any thread: show `pixels` as soon as possible; nil clears the reference to the last frame.
    func present(_ pixels: CVPixelBuffer?, id: UInt64) {
        lock.lock()
        guard let pixels else { pending = nil; latest = nil; lock.unlock(); return }
        pending = (pixels, id); latest = (pixels, id)
        let start = !scheduled
        scheduled = true
        lock.unlock()
        if start { queue.async { self.drain() } }
    }

    /// Re-presents the last frame, for example after the window was shown again.
    func redraw() {
        lock.lock()
        if let latest { pending = latest }
        let start = !scheduled && pending != nil
        if start { scheduled = true }
        lock.unlock()
        if start { queue.async { self.drain() } }
    }

    private func drain() {
        while true {
            lock.lock()
            guard let frame = pending, drawableSize.width > 1 else { pending = nil; scheduled = false; lock.unlock(); return }
            pending = nil
            lock.unlock()
            autoreleasepool { draw(frame.pixels, id: frame.id) }
        }
    }

    private func draw(_ pixels: CVPixelBuffer, id: UInt64) {
        var wrapper: CVMetalTexture?
        guard CVMetalTextureCacheCreateTextureFromImage(nil, cache, pixels, nil, .bgra8Unorm,
            CVPixelBufferGetWidth(pixels), CVPixelBufferGetHeight(pixels), 0, &wrapper) == kCVReturnSuccess,
            let wrapper, let texture = CVMetalTextureGetTexture(wrapper),
            let drawable = layer.nextDrawable(), let command = commandQueue.makeCommandBuffer() else { return }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = drawable.texture
        pass.colorAttachments[0].loadAction = .clear
        lock.lock(); pass.colorAttachments[0].clearColor = background; lock.unlock()
        pass.colorAttachments[0].storeAction = .store
        guard let encoder = command.makeRenderCommandEncoder(descriptor: pass) else { return }
        let target = CGSize(width: drawable.texture.width, height: drawable.texture.height)
        let scale = min(target.width / Double(texture.width), target.height / Double(texture.height))
        let width = Double(texture.width) * scale, height = Double(texture.height) * scale
        encoder.setViewport(MTLViewport(originX: (target.width - width) / 2, originY: (target.height - height) / 2,
                                        width: width, height: height, znear: 0, zfar: 1))
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(texture, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        if let onPresented {
            drawable.addPresentedHandler { presented in
                // Zero means the frame was never shown (replaced or the window hidden).
                if presented.presentedTime > 0 { onPresented(id, presented.presentedTime) }
            }
        }
        command.present(drawable)
        let retained = RetainedMetalResources(buffers: [pixels], textures: [wrapper])
        command.addCompletedHandler { _ in withExtendedLifetime(retained) {} }
        command.commit()
    }
}

/// A layer-hosting view for `FrameLayerRenderer` that keeps the drawable at its pixel size.
final class FrameLayerView: NSView {
    let renderer: FrameLayerRenderer
    init(renderer: FrameLayerRenderer) {
        self.renderer = renderer
        super.init(frame: .zero)
        layer = renderer.layer
        wantsLayer = true
        layerContentsRedrawPolicy = .never
    }
    required init?(coder: NSCoder) { fatalError("unused") }
    override func layout() { super.layout(); updateDrawable() }
    override func viewDidChangeBackingProperties() { super.viewDidChangeBackingProperties(); updateDrawable() }
    override func setFrameSize(_ newSize: NSSize) { super.setFrameSize(newSize); updateDrawable() }
    private func updateDrawable() {
        renderer.resize(to: bounds.size, scale: window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2)
    }
}
