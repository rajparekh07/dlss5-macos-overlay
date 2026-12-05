import AppKit
import SwiftUI
import MetalKit
import CoreVideo

@MainActor
final class MetalPreviewRenderer: NSObject, MTKViewDelegate {
    let view: MTKView
    private let queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private var cache: CVMetalTextureCache
    private var pixels: CVPixelBuffer?

    override init() {
        let device = MTLCreateSystemDefaultDevice()!
        view = MTKView(frame: .zero, device: device)
        queue = device.makeCommandQueue()!
        let library = try! ShaderLibrary.make(device: device)
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "screenVertex")
        descriptor.fragmentFunction = library.makeFunction(name: "screenFragment")
        descriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
        pipeline = try! device.makeRenderPipelineState(descriptor: descriptor)
        var created: CVMetalTextureCache?
        CVMetalTextureCacheCreate(nil, nil, device, nil, &created); cache = created!
        super.init()
        view.colorPixelFormat = .bgra8Unorm
        view.clearColor = MTLClearColorMake(0.025, 0.03, 0.04, 1)
        view.isPaused = true; view.enableSetNeedsDisplay = true
        view.framebufferOnly = true; view.delegate = self
        (view.layer as? CAMetalLayer)?.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
    }

    func display(_ pixels: CVPixelBuffer?) { self.pixels = pixels; view.needsDisplay = true }
    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) { view.needsDisplay = true }
    func draw(in view: MTKView) {
        guard let pixels, let drawable = view.currentDrawable,
            let pass = view.currentRenderPassDescriptor, let command = queue.makeCommandBuffer() else { return }
        var wrapper: CVMetalTexture?
        guard CVMetalTextureCacheCreateTextureFromImage(nil, cache, pixels, nil, .bgra8Unorm,
            CVPixelBufferGetWidth(pixels), CVPixelBufferGetHeight(pixels), 0, &wrapper) == kCVReturnSuccess,
            let wrapper, let texture = CVMetalTextureGetTexture(wrapper),
            let encoder = command.makeRenderCommandEncoder(descriptor: pass) else { return }
        let scale = min(view.drawableSize.width / Double(texture.width), view.drawableSize.height / Double(texture.height))
        let width = Double(texture.width) * scale, height = Double(texture.height) * scale
        encoder.setViewport(MTLViewport(originX: (view.drawableSize.width - width) / 2,
            originY: (view.drawableSize.height - height) / 2, width: width, height: height, znear: 0, zfar: 1))
        encoder.setRenderPipelineState(pipeline); encoder.setFragmentTexture(texture, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding(); command.present(drawable)
        let retained = RetainedMetalResources(buffers: [pixels], textures: [wrapper])
        command.addCompletedHandler { _ in withExtendedLifetime(retained) {} }
        command.commit()
    }
}

struct MetalPreview: NSViewRepresentable {
    let frame: RenderedFrame?
    func makeCoordinator() -> MetalPreviewRenderer { MetalPreviewRenderer() }
    func makeNSView(context: Context) -> MTKView { context.coordinator.view }
    func updateNSView(_ view: MTKView, context: Context) { context.coordinator.display(frame?.pixels) }
}

/// The live tab's preview: a layer the frame sink draws into directly. The
/// layer's view is one long-lived instance; SwiftUI only provides a container,
/// so a recreated container cannot take the layer away from the visible one.
struct LivePreview: NSViewRepresentable {
    let view: FrameLayerView
    func makeNSView(context: Context) -> NSView {
        let container = NSView()
        view.removeFromSuperview()
        view.frame = container.bounds; view.autoresizingMask = [.width, .height]
        container.addSubview(view)
        return container
    }
    func updateNSView(_ container: NSView, context: Context) {
        if view.superview !== container {
            view.removeFromSuperview(); view.frame = container.bounds; container.addSubview(view)
        }
    }
}

/// The click-through panel over the source window. Its position and order change
/// only when the window moves or the overlay is shown; frames go straight to its
/// layer from the processing thread.
@MainActor
final class DesktopOverlay {
    let renderer: FrameLayerRenderer
    private let panel: NSPanel
    init(renderer: FrameLayerRenderer) {
        self.renderer = renderer
        panel = NSPanel(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        panel.contentView = FrameLayerView(renderer: renderer)
        panel.level = .floating
        panel.isOpaque = true; panel.hasShadow = false; panel.ignoresMouseEvents = true
        panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.isReleasedWhenClosed = false
    }
    private var fullscreen = false
    /// Covers the source window, or with `fullscreen` the whole screen it is on,
    /// above the menu bar and Dock. The panel never takes focus or clicks, so the
    /// source app keeps its keyboard and controller input either way.
    func show(bounds: CGRect, fullscreen: Bool) {
        let desktopTop = CGDisplayBounds(CGMainDisplayID()).height
        let window = NSRect(x: bounds.minX, y: desktopTop - bounds.maxY, width: bounds.width, height: bounds.height)
        var frame = window
        if fullscreen {
            let middle = NSPoint(x: window.midX, y: window.midY)
            frame = (NSScreen.screens.first { $0.frame.contains(middle) } ?? NSScreen.main)?.frame ?? window
        }
        if fullscreen != self.fullscreen {
            self.fullscreen = fullscreen
            panel.level = fullscreen ? NSWindow.Level(rawValue: NSWindow.Level.statusBar.rawValue + 1) : .floating
            if fullscreen { renderer.setBackground(red: 0, green: 0, blue: 0) }
            else { renderer.setBackground(red: 0.025, green: 0.03, blue: 0.04) }
        }
        if panel.frame != frame { panel.setFrame(frame, display: false) }
        if !panel.isVisible { panel.orderFrontRegardless() }
    }
    func hide() {
        if panel.isVisible { panel.orderOut(nil) }
        renderer.present(nil, id: 0)
    }
}
