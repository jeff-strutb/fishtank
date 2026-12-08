import Foundation
import Metal
import MetalPerformanceShaders
import QuartzCore
import simd

struct FrameUniforms {
    var viewProj = matrix_identity_float4x4
    var lightVP = matrix_identity_float4x4
    var invViewProj = matrix_identity_float4x4
    var camPos = F4.zero
    var lightDir = F4.zero
    var lightColor = F4.zero
    var camRight = F4.zero
    var camUp = F4.zero
    var tank = F4.zero
    var params = F4.zero
    var screen = F4.zero
}

enum RendererError: Error { case setup(String) }

final class Renderer {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let scene: TankScene
    let sim: TankSim
    let outFormat: MTLPixelFormat

    private let pStatic, pFish, pFin, pPlant, pBubble, pMote: MTLRenderPipelineState
    private let sStatic, sFish, sPlant: MTLRenderPipelineState
    private let pVol, pDown, pComp: MTLRenderPipelineState
    private let dsWrite, dsRead: MTLDepthStencilState

    private struct GPUMesh { let vb: MTLBuffer; let ib: MTLBuffer; let n: Int }
    private let statics, casters, blade, leaf: GPUMesh
    private let fishMeshes: [GPUMesh]
    private let bladeInst, leafInst: MTLBuffer

    private let ringSize = 3
    private var ring = 0
    private var frameBufs: [MTLBuffer] = []
    private var fishBufs: [MTLBuffer] = []
    private var bubbleBufs: [MTLBuffer] = []
    private var moteBufs: [MTLBuffer] = []
    private let inflight: DispatchSemaphore

    private let shadowSize = 2048
    private let shadowTex: MTLTexture
    private let noise2D: MTLTexture
    private let noise3D: MTLTexture
    private var msaaColor, msaaDepth, hdrTex, depthTex, volTex, halfTex, brightTex, dofTex, bloomTex: MTLTexture?
    private var size = (0, 0)
    private let blurDof: MPSImageGaussianBlur
    private let blurBloom: MPSImageGaussianBlur
    private let memoryless: Bool

    var exposure: Float = 0.55
    var lastGPUms: Double = 0
    let skip = Int(ProcessInfo.processInfo.environment["FISHTANK_SKIP"] ?? "0") ?? 0

    init(device: MTLDevice, library: MTLLibrary, outFormat: MTLPixelFormat) throws {
        self.device = device
        self.outFormat = outFormat
        guard let q = device.makeCommandQueue() else { throw RendererError.setup("queue") }
        queue = q
        scene = TankScene()
        sim = TankSim(scene: scene)
        memoryless = device.supportsFamily(.apple1)

        func fn(_ name: String) throws -> MTLFunction {
            guard let f = library.makeFunction(name: name) else { throw RendererError.setup("missing function \(name)") }
            return f
        }
        enum Blend { case none, premul, add }
        func pipe(_ v: String, _ f: String?, colors: [MTLPixelFormat], depth: MTLPixelFormat = .depth32Float,
                  samples: Int = 4, blend: Blend = .none, a2c: Bool = false) throws -> MTLRenderPipelineState {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = try fn(v)
            if let f = f { d.fragmentFunction = try fn(f) }
            for (k, c) in colors.enumerated() {
                d.colorAttachments[k].pixelFormat = c
                if blend != .none {
                    let a = d.colorAttachments[k]!
                    a.isBlendingEnabled = true
                    a.sourceRGBBlendFactor = .one
                    a.sourceAlphaBlendFactor = .one
                    a.destinationRGBBlendFactor = blend == .premul ? .oneMinusSourceAlpha : .one
                    a.destinationAlphaBlendFactor = blend == .premul ? .oneMinusSourceAlpha : .one
                }
            }
            d.depthAttachmentPixelFormat = depth
            d.rasterSampleCount = samples
            d.isAlphaToCoverageEnabled = a2c
            return try device.makeRenderPipelineState(descriptor: d)
        }
        let hdr: [MTLPixelFormat] = [.rgba16Float]
        pStatic = try pipe("vStatic", "fStatic", colors: hdr)
        pFish = try pipe("vFish", "fFish", colors: hdr)
        pFin = try pipe("vFish", "fFish", colors: hdr, blend: .premul)
        pPlant = try pipe("vPlant", "fPlant", colors: hdr)
        pBubble = try pipe("vBubble", "fBubble", colors: hdr, blend: .premul)
        pMote = try pipe("vMote", "fMote", colors: hdr, blend: .add)
        sStatic = try pipe("vStatic", nil, colors: [], samples: 1)
        sFish = try pipe("vFish", nil, colors: [], samples: 1)
        sPlant = try pipe("vPlant", nil, colors: [], samples: 1)
        pVol = try pipe("vQuad", "fVol", colors: hdr, depth: .invalid, samples: 1)
        pDown = try pipe("vQuad", "fDown", colors: [.rgba16Float, .rgba16Float], depth: .invalid, samples: 1)
        pComp = try pipe("vQuad", "fComp", colors: [outFormat], depth: .invalid, samples: 1)

        let dw = MTLDepthStencilDescriptor()
        dw.depthCompareFunction = .lessEqual
        dw.isDepthWriteEnabled = true
        dsWrite = device.makeDepthStencilState(descriptor: dw)!
        let dr = MTLDepthStencilDescriptor()
        dr.depthCompareFunction = .lessEqual
        dr.isDepthWriteEnabled = false
        dsRead = device.makeDepthStencilState(descriptor: dr)!

        func upload(_ m: Mesh) -> GPUMesh {
            let vb = device.makeBuffer(bytes: m.v, length: m.v.count * 4, options: .storageModeShared)!
            let ib = device.makeBuffer(bytes: m.i, length: m.i.count * 4, options: .storageModeShared)!
            return GPUMesh(vb: vb, ib: ib, n: m.i.count)
        }
        statics = upload(scene.statics)
        casters = upload(scene.casters)
        blade = upload(scene.blade)
        leaf = upload(scene.leaf)
        fishMeshes = scene.fishMeshes.map(upload)
        bladeInst = device.makeBuffer(bytes: scene.blades, length: max(1, scene.blades.count) * MemoryLayout<PlantInst>.stride)!
        leafInst = device.makeBuffer(bytes: scene.leaves, length: max(1, scene.leaves.count) * MemoryLayout<PlantInst>.stride)!

        for _ in 0..<ringSize {
            frameBufs.append(device.makeBuffer(length: MemoryLayout<FrameUniforms>.stride, options: .storageModeShared)!)
            fishBufs.append(device.makeBuffer(length: 256 * MemoryLayout<FishGPU>.stride, options: .storageModeShared)!)
            bubbleBufs.append(device.makeBuffer(length: 1024 * 16, options: .storageModeShared)!)
            moteBufs.append(device.makeBuffer(length: 2048 * 16, options: .storageModeShared)!)
        }
        inflight = DispatchSemaphore(value: ringSize)

        let sd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: shadowSize, height: shadowSize, mipmapped: false)
        sd.usage = [.renderTarget, .shaderRead]
        sd.storageMode = .private
        shadowTex = device.makeTexture(descriptor: sd)!

        // lattice noise for shader value-noise (one hardware fetch per octave)
        var nrng = RNG(1234)
        let n2 = (0..<(256 * 256)).map { _ in Float16(nrng.next()) }
        let d2 = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: 256, height: 256, mipmapped: false)
        d2.usage = .shaderRead
        let t2 = device.makeTexture(descriptor: d2)!
        n2.withUnsafeBytes { t2.replace(region: MTLRegionMake2D(0, 0, 256, 256), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: 512) }
        let n3 = (0..<(64 * 64 * 64)).map { _ in Float16(nrng.next()) }
        let d3 = MTLTextureDescriptor()
        d3.textureType = .type3D
        d3.pixelFormat = .r16Float
        d3.width = 64; d3.height = 64; d3.depth = 64
        d3.usage = .shaderRead
        let t3 = device.makeTexture(descriptor: d3)!
        n3.withUnsafeBytes {
            t3.replace(region: MTLRegionMake3D(0, 0, 0, 64, 64, 64), mipmapLevel: 0, slice: 0,
                            withBytes: $0.baseAddress!, bytesPerRow: 128, bytesPerImage: 128 * 64)
        }
        noise2D = t2
        noise3D = t3

        blurDof = MPSImageGaussianBlur(device: device, sigma: 3.0)
        blurDof.edgeMode = .clamp
        blurBloom = MPSImageGaussianBlur(device: device, sigma: 18.0)
        blurBloom.edgeMode = .clamp
    }

    private func ensureTargets(_ w: Int, _ h: Int) {
        if size == (w, h) { return }
        size = (w, h)
        func tex(_ f: MTLPixelFormat, _ w: Int, _ h: Int, samples: Int = 1, usage: MTLTextureUsage, transient: Bool = false) -> MTLTexture {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: f, width: w, height: h, mipmapped: false)
            if samples > 1 { d.textureType = .type2DMultisample; d.sampleCount = samples }
            d.usage = usage
            d.storageMode = (transient && memoryless) ? .memoryless : .private
            return device.makeTexture(descriptor: d)!
        }
        let hw = max(1, w / 2), hh = max(1, h / 2), qw = max(1, w / 4), qh = max(1, h / 4)
        msaaColor = tex(.rgba16Float, w, h, samples: 4, usage: .renderTarget, transient: true)
        msaaDepth = tex(.depth32Float, w, h, samples: 4, usage: .renderTarget, transient: true)
        hdrTex = tex(.rgba16Float, w, h, usage: [.renderTarget, .shaderRead])
        depthTex = tex(.depth32Float, w, h, usage: [.renderTarget, .shaderRead])
        volTex = tex(.rgba16Float, qw, qh, usage: [.renderTarget, .shaderRead])
        halfTex = tex(.rgba16Float, hw, hh, usage: [.renderTarget, .shaderRead])
        brightTex = tex(.rgba16Float, hw, hh, usage: [.renderTarget, .shaderRead])
        dofTex = tex(.rgba16Float, hw, hh, usage: [.shaderRead, .shaderWrite])
        bloomTex = tex(.rgba16Float, hw, hh, usage: [.shaderRead, .shaderWrite])
    }

    func update(dt: Float) { sim.step(dt) }

    /// Encodes and commits one frame into `target`. Presents `drawable` if given.
    func render(target: MTLTexture, drawable: CAMetalDrawable? = nil, wait: Bool = false) {
        inflight.wait()
        let w = target.width, h = target.height
        ensureTargets(w, h)
        ring = (ring + 1) % ringSize
        let t = sim.time

        // ---- camera
        let aspect = Float(w) / Float(h)
        let hfov: Float = 64 * .pi / 180
        let vfov = 2 * atanf(tanf(hfov / 2) / max(aspect, 1.0))
        let yaw = 0.075 * sinf(t * 0.021) + 0.02 * sinf(t * 0.053)
        let dist: Float = 3.35 + 0.18 * sinf(t * 0.017)
        let target3 = F3(0.08 * sinf(t * 0.013), 1.20 + 0.05 * sinf(t * 0.029), 0)
        let eye = target3 + F3(dist * sinf(yaw), 0.16 + 0.07 * sinf(t * 0.037), dist * cosf(yaw))
        var eyeU = eye, tgtU = target3
        if let c = ProcessInfo.processInfo.environment["FISHTANK_CAM"] {
            let v = c.split(separator: ",").compactMap { Float($0) }
            if v.count == 6 { eyeU = F3(v[0], v[1], v[2]); tgtU = F3(v[3], v[4], v[5]) }
            if v.count == 3, let f = sim.fish.first(where: { $0.sp == Int(v[0]) }) {   // species, distance, side
                tgtU = f.pos
                eyeU = f.pos + normalize(F3(-f.dir.z * v[2], 0.15, f.dir.x * v[2] + 0.3)) * v[1]
            }
        }
        let view = lookAtRH(eye: eyeU, center: tgtU, up: F3(0, 1, 0))
        let proj = perspectiveRH(fovy: vfov, aspect: aspect, near: 0.3, far: 30)
        let vp = proj * view
        let right = F3(view.columns.0.x, view.columns.1.x, view.columns.2.x)
        let up = F3(view.columns.0.y, view.columns.1.y, view.columns.2.y)

        let L = normalize(F3(0.12, 1.0, 0.22))
        let lc = F3(0.0, 1.2, 0.0)
        let lview = lookAtRH(eye: lc + L * 8, center: lc, up: F3(0, 0, -1))
        let lproj = orthoRH(l: -3.7, r: 3.7, b: -2.1, t: 2.1, n: 0.1, f: 16)
        let lvp = lproj * lview

        var fu = FrameUniforms()
        fu.viewProj = vp
        fu.lightVP = lvp
        fu.invViewProj = vp.inverse
        fu.camPos = F4(eyeU, t)
        fu.lightDir = F4(L, 0)
        fu.lightColor = F4(1.0, 0.97, 0.90, 8.0)
        fu.camRight = F4(right, 0)
        fu.camUp = F4(up, 0)
        fu.tank = F4(scene.halfW, scene.waterY, scene.halfD, scene.frontZ)
        fu.params = F4(length(eyeU - tgtU) + 0.2, exposure, 1 / Float(shadowSize), 1 / tanf(vfov / 2))
        fu.screen = F4(Float(w), Float(h), 1 / Float(w), 1 / Float(h))
        let fb = frameBufs[ring]
        fb.contents().copyMemory(from: &fu, byteCount: MemoryLayout<FrameUniforms>.stride)

        // ---- instances
        let fishPtr = fishBufs[ring].contents().bindMemory(to: FishGPU.self, capacity: 256)
        for (k, f) in sim.fish.prefix(256).enumerated() {
            fishPtr[k] = FishGPU(posScale: F4(f.pos, f.scale), dirPhase: F4(f.dir, f.phase), prm: F4(f.turn, f.amp, f.roll, f.seed))
        }
        let nb = min(sim.bubbles.count, 1024)
        let bp = bubbleBufs[ring].contents().bindMemory(to: F4.self, capacity: 1024)
        for k in 0..<nb { let b = sim.bubbles[k]; bp[k] = F4(b.pos, b.r) }
        let nm = min(sim.motes.count, 2048)
        let mp = moteBufs[ring].contents().bindMemory(to: F4.self, capacity: 2048)
        for k in 0..<nm { let m = sim.motes[k]; mp[k] = F4(m.pos, m.size) }

        guard let cb = queue.makeCommandBuffer() else { inflight.signal(); return }
        let sem = inflight
        cb.addCompletedHandler { [weak self] c in self?.lastGPUms = (c.gpuEndTime - c.gpuStartTime) * 1000; sem.signal() }

        func drawScene(_ enc: MTLRenderCommandEncoder, shadow: Bool, matrix: float4x4) {
            var m = matrix
            enc.setVertexBuffer(fb, offset: 0, index: 1)
            enc.setFragmentBuffer(fb, offset: 0, index: 1)
            enc.setVertexBytes(&m, length: 64, index: 2)
            enc.setCullMode(.none)
            if !shadow {
                enc.setRenderPipelineState(pStatic)
                enc.setVertexBuffer(statics.vb, offset: 0, index: 0)
                enc.drawIndexedPrimitives(type: .triangle, indexCount: statics.n, indexType: .uint32, indexBuffer: statics.ib, indexBufferOffset: 0)
            }
            enc.setRenderPipelineState(shadow ? sStatic : pStatic)
            enc.setVertexBuffer(casters.vb, offset: 0, index: 0)
            enc.drawIndexedPrimitives(type: .triangle, indexCount: casters.n, indexType: .uint32, indexBuffer: casters.ib, indexBufferOffset: 0)

            enc.setRenderPipelineState(shadow ? sPlant : pPlant)
            if !scene.blades.isEmpty && skip & 1 == 0 {
                enc.setVertexBuffer(blade.vb, offset: 0, index: 0)
                enc.setVertexBuffer(bladeInst, offset: 0, index: 3)
                enc.drawIndexedPrimitives(type: .triangle, indexCount: blade.n, indexType: .uint32, indexBuffer: blade.ib,
                                          indexBufferOffset: 0, instanceCount: scene.blades.count)
            }
            if !scene.leaves.isEmpty {
                enc.setVertexBuffer(leaf.vb, offset: 0, index: 0)
                enc.setVertexBuffer(leafInst, offset: 0, index: 3)
                enc.drawIndexedPrimitives(type: .triangle, indexCount: leaf.n, indexType: .uint32, indexBuffer: leaf.ib,
                                          indexBufferOffset: 0, instanceCount: scene.leaves.count)
            }

            enc.setRenderPipelineState(shadow ? sFish : pFish)
            for k in 0..<fishMeshes.count {
                var spc = scene.species[k]
                enc.setVertexBuffer(fishMeshes[k].vb, offset: 0, index: 0)
                enc.setVertexBuffer(fishBufs[ring], offset: sim.speciesStart[k] * MemoryLayout<FishGPU>.stride, index: 3)
                enc.setVertexBytes(&spc, length: MemoryLayout<SpeciesGPU>.stride, index: 4)
                enc.setFragmentBytes(&spc, length: MemoryLayout<SpeciesGPU>.stride, index: 4)
                enc.drawIndexedPrimitives(type: .triangle, indexCount: shadow ? fishMeshes[k].n : scene.fishBodyIndices[k],
                                          indexType: .uint32, indexBuffer: fishMeshes[k].ib,
                                          indexBufferOffset: 0, instanceCount: sim.speciesCount[k])
            }
        }
        func drawFins(_ enc: MTLRenderCommandEncoder) {
            enc.setRenderPipelineState(pFin)
            for k in 0..<fishMeshes.count {
                var spc = scene.species[k]
                let body = scene.fishBodyIndices[k]
                enc.setVertexBuffer(fishMeshes[k].vb, offset: 0, index: 0)
                enc.setVertexBuffer(fishBufs[ring], offset: sim.speciesStart[k] * MemoryLayout<FishGPU>.stride, index: 3)
                enc.setVertexBytes(&spc, length: MemoryLayout<SpeciesGPU>.stride, index: 4)
                enc.setFragmentBytes(&spc, length: MemoryLayout<SpeciesGPU>.stride, index: 4)
                enc.drawIndexedPrimitives(type: .triangle, indexCount: fishMeshes[k].n - body, indexType: .uint32,
                                          indexBuffer: fishMeshes[k].ib, indexBufferOffset: body * 4, instanceCount: sim.speciesCount[k])
            }
        }

        // ---- shadow pass
        let sp = MTLRenderPassDescriptor()
        sp.depthAttachment.texture = shadowTex
        sp.depthAttachment.loadAction = .clear
        sp.depthAttachment.storeAction = .store
        sp.depthAttachment.clearDepth = 1
        if let enc = cb.makeRenderCommandEncoder(descriptor: sp) {
            enc.setDepthStencilState(dsWrite)
            enc.setDepthBias(0.0005, slopeScale: 1.5, clamp: 0.01)
            drawScene(enc, shadow: true, matrix: lvp)
            enc.endEncoding()
        }

        // ---- main HDR pass (4x MSAA, resolved)
        let mp4 = MTLRenderPassDescriptor()
        mp4.colorAttachments[0].texture = msaaColor
        mp4.colorAttachments[0].resolveTexture = hdrTex
        mp4.colorAttachments[0].loadAction = .clear
        mp4.colorAttachments[0].storeAction = .multisampleResolve
        mp4.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0.02, blue: 0.03, alpha: 1)
        mp4.depthAttachment.texture = msaaDepth
        mp4.depthAttachment.resolveTexture = depthTex
        mp4.depthAttachment.loadAction = .clear
        mp4.depthAttachment.storeAction = .multisampleResolve
        mp4.depthAttachment.depthResolveFilter = .sample0
        mp4.depthAttachment.clearDepth = 1
        if let enc = cb.makeRenderCommandEncoder(descriptor: mp4) {
            enc.setDepthStencilState(dsWrite)
            enc.setFragmentTexture(shadowTex, index: 0)
            enc.setVertexTexture(shadowTex, index: 0)
            enc.setFragmentTexture(noise2D, index: 6)
            enc.setFragmentTexture(noise3D, index: 7)
            enc.setVertexTexture(noise2D, index: 6)
            drawScene(enc, shadow: false, matrix: vp)
            var m = vp
            enc.setVertexBytes(&m, length: 64, index: 2)
            drawFins(enc)
            enc.setDepthStencilState(dsRead)
            if nb > 0 {
                enc.setRenderPipelineState(pBubble)
                enc.setVertexBuffer(bubbleBufs[ring], offset: 0, index: 3)
                enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6, instanceCount: nb)
            }
            enc.setRenderPipelineState(pMote)
            enc.setVertexBuffer(moteBufs[ring], offset: 0, index: 3)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6, instanceCount: nm)
            enc.endEncoding()
        }

        func quadPass(_ pipe: MTLRenderPipelineState, _ targets: [MTLTexture], _ textures: [MTLTexture]) {
            let d = MTLRenderPassDescriptor()
            for (k, t) in targets.enumerated() {
                d.colorAttachments[k].texture = t
                d.colorAttachments[k].loadAction = .dontCare
                d.colorAttachments[k].storeAction = .store
            }
            guard let enc = cb.makeRenderCommandEncoder(descriptor: d) else { return }
            enc.setRenderPipelineState(pipe)
            enc.setFragmentBuffer(fb, offset: 0, index: 1)
            for (k, t) in textures.enumerated() { enc.setFragmentTexture(t, index: k) }
            enc.setFragmentTexture(noise2D, index: 6)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
        }
        guard let hdrTex, let depthTex, let volTex, let halfTex, let brightTex, let dofTex, let bloomTex else { cb.commit(); return }
        if skip & 2 == 0 { quadPass(pVol, [volTex], [depthTex, shadowTex]) }
        quadPass(pDown, [halfTex, brightTex], [hdrTex, volTex, depthTex])
        blurDof.encode(commandBuffer: cb, sourceTexture: halfTex, destinationTexture: dofTex)
        if skip & 4 == 0 { blurBloom.encode(commandBuffer: cb, sourceTexture: brightTex, destinationTexture: bloomTex) }
        quadPass(pComp, [target], [hdrTex, volTex, dofTex, bloomTex, depthTex])

        if let d = drawable { cb.present(d) }
        cb.commit()
        if wait { cb.waitUntilCompleted() }
    }
}
