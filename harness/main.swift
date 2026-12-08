import AppKit
import Metal
import ImageIO
import UniformTypeIdentifiers

// Usage:
//   tankpreview snap <width> <height> <seconds> <out.png>   render one frame offscreen
//   tankpreview bench <width> <height> <frames>             time GPU frames offscreen
//   tankpreview                                             open a preview window

let args = CommandLine.arguments

func makeRenderer() -> Renderer {
    let device = MTLCreateSystemDefaultDevice()!
    let lib = FishTankView.loadLibrary(device: device)!
    return try! Renderer(device: device, library: lib, outFormat: .bgra8Unorm_srgb)
}

func offscreen(_ device: MTLDevice, _ w: Int, _ h: Int) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm_srgb, width: w, height: h, mipmapped: false)
    d.usage = [.renderTarget, .shaderRead]
    d.storageMode = .shared
    return device.makeTexture(descriptor: d)!
}

if args.count >= 6 && args[1] == "snap" {
    let w = Int(args[2])!, h = Int(args[3])!, secs = Float(args[4])!
    let r = makeRenderer()
    let tex = offscreen(r.device, w, h)
    var t: Float = 0
    while t < secs { r.update(dt: 1.0 / 30.0); t += 1.0 / 30.0 }
    r.render(target: tex, wait: true)
    var bytes = [UInt8](repeating: 0, count: w * h * 4)
    tex.getBytes(&bytes, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let ctx = CGContext(data: &bytes, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: cs,
                        bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
    let img = ctx.makeImage()!
    let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: args[5]) as CFURL, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, img, nil)
    CGImageDestinationFinalize(dest)
    print("wrote \(args[5])")
} else if args.count >= 5 && args[1] == "bench" {
    let w = Int(args[2])!, h = Int(args[3])!, n = Int(args[4])!
    let r = makeRenderer()
    let tex = offscreen(r.device, w, h)
    for _ in 0..<5 { r.update(dt: 1.0 / 60.0); r.render(target: tex, wait: true) }
    let t0 = CACurrentMediaTime()
    var gpu = 0.0
    for _ in 0..<n { r.update(dt: 1.0 / 60.0); r.render(target: tex, wait: true); gpu += r.lastGPUms }
    print(String(format: "gpu %.2f ms", gpu / Double(n)))
    let ms = (CACurrentMediaTime() - t0) / Double(n) * 1000
    print(String(format: "%dx%d: %.2f ms/frame (%.0f fps, serialized)", w, h, ms, 1000 / ms))
} else {
    let app = NSApplication.shared
    app.setActivationPolicy(.regular)
    let frame = NSRect(x: 0, y: 0, width: 1440, height: 810)
    let win = NSWindow(contentRect: frame, styleMask: [.titled, .closable, .resizable], backing: .buffered, defer: false)
    win.title = "Fish Tank preview"
    let view = FishTankView(frame: frame, isPreview: false)!
    win.contentView = view
    win.center()
    win.makeKeyAndOrderFront(nil)
    view.startAnimation()
    Timer.scheduledTimer(withTimeInterval: 1.0 / 60.0, repeats: true) { _ in view.animateOneFrame() }
    app.activate(ignoringOtherApps: true)
    app.run()
}
