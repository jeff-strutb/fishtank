import AppKit
import Metal
import QuartzCore
import ScreenSaver

final class MetalHostView: NSView {
    override func makeBackingLayer() -> CALayer { CAMetalLayer() }
    override var isOpaque: Bool { true }
    var metalLayer: CAMetalLayer { layer as! CAMetalLayer }
}

@objc(FishTankView)
public final class FishTankView: ScreenSaverView {
    private let host: MetalHostView
    private var renderer: Renderer?
    private var last: CFTimeInterval = 0
    private var stopObserver: NSObjectProtocol?

    public override init?(frame: NSRect, isPreview: Bool) {
        host = MetalHostView(frame: NSRect(origin: .zero, size: frame.size))
        super.init(frame: frame, isPreview: isPreview)
        animationTimeInterval = 1.0 / 60.0
        wantsLayer = true
        host.wantsLayer = true
        host.autoresizingMask = [.width, .height]
        addSubview(host)
        setup()
        // On recent macOS the legacy host keeps old instances alive after the saver stops.
        if !isPreview {
            stopObserver = DistributedNotificationCenter.default().addObserver(
                forName: NSNotification.Name("com.apple.screensaver.willstop"), object: nil, queue: .main) { _ in
                exit(0)
            }
        }
    }

    required init?(coder: NSCoder) { fatalError("not supported") }

    static func loadLibrary(device: MTLDevice) -> MTLLibrary? {
        let bundle = Bundle(for: FishTankView.self)
        if let url = bundle.url(forResource: "default", withExtension: "metallib"),
           let lib = try? device.makeLibrary(URL: url) { return lib }
        if let env = ProcessInfo.processInfo.environment["FISHTANK_METALLIB"],
           let lib = try? device.makeLibrary(URL: URL(fileURLWithPath: env)) { return lib }
        return nil
    }

    private func setup() {
        guard let device = MTLCreateSystemDefaultDevice(), let lib = FishTankView.loadLibrary(device: device) else {
            NSLog("FishTank: Metal unavailable")
            return
        }
        let ml = host.metalLayer
        ml.device = device
        ml.pixelFormat = .bgra8Unorm_srgb
        ml.framebufferOnly = true
        ml.isOpaque = true
        ml.maximumDrawableCount = 3
        do {
            renderer = try Renderer(device: device, library: lib, outFormat: .bgra8Unorm_srgb)
            renderer?.update(dt: 20)   // let schools form before the first frame
            for _ in 0..<600 { renderer?.update(dt: 1.0 / 30.0) }
        } catch {
            NSLog("FishTank: renderer setup failed: \(error)")
        }
    }

    private func syncDrawableSize() {
        let scale = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2
        let ml = host.metalLayer
        ml.contentsScale = scale
        let px = CGSize(width: max(1, bounds.width * scale), height: max(1, bounds.height * scale))
        if ml.drawableSize != px { ml.drawableSize = px }
    }

    public override func startAnimation() {
        super.startAnimation()
        last = CACurrentMediaTime()
    }

    public override func draw(_ rect: NSRect) {
        NSColor.black.setFill()
        rect.fill()
    }

    public override func animateOneFrame() {
        guard let r = renderer else { return }
        syncDrawableSize()
        let now = CACurrentMediaTime()
        let dt = Float(min(max(now - last, 0.0), 0.1))
        last = now
        r.update(dt: dt)
        guard let drawable = host.metalLayer.nextDrawable() else { return }
        r.render(target: drawable.texture, drawable: drawable)
    }

    public override var hasConfigureSheet: Bool { false }
    public override var configureSheet: NSWindow? { nil }
}
