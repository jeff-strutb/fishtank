import Foundation
import simd

struct PlantInst { var base: F4; var p2: F4; var p3: F4 }
struct FishGPU { var posScale: F4; var dirPhase: F4; var prm: F4 }
struct SpeciesGPU { var a: F4; var b: F4 }
struct Obstacle { var c: F3; var r: Float }

struct SpeciesDef {
    var shape: FishShape
    var count: Int
    var scale: (Float, Float)
    var finAlpha: Float
    var scaleDens: Float
    var waveLen: Float
    var speed: (Float, Float)
    var school: Bool
    var beat: Float
}

let speciesDefs: [SpeciesDef] = [
    // neon tetra
    SpeciesDef(shape: FishShape(H: 0.13, W: 0.065, tm: 0.30, ped: 0.30, tailL: 0.26, tailSpan: 0.13, fork: 0.5, lyre: 0,
                                dorsal: F4(0.42, 0.56, 0.12, 0.45), anal: F4(0.55, 0.80, 0.07, 0.5), adipose: true,
                                pelvic: 0, pect: 0.10, eyeT: 0.09, eyeR: 0.045, snout: 0.3),
               count: 42, scale: (0.15, 0.19), finAlpha: 0.30, scaleDens: 38, waveLen: 1.05, speed: (0.16, 0.50), school: true, beat: 1.0),
    // harlequin rasbora
    SpeciesDef(shape: FishShape(H: 0.155, W: 0.06, tm: 0.36, ped: 0.30, tailL: 0.28, tailSpan: 0.14, fork: 0.55, lyre: 0,
                                dorsal: F4(0.40, 0.54, 0.13, 0.45), anal: F4(0.55, 0.70, 0.08, 0.45), adipose: false,
                                pelvic: 0, pect: 0.10, eyeT: 0.09, eyeR: 0.040, snout: 0.5),
               count: 22, scale: (0.19, 0.23), finAlpha: 0.42, scaleDens: 34, waveLen: 1.05, speed: (0.18, 0.55), school: true, beat: 1.0),
    // angelfish
    SpeciesDef(shape: FishShape(H: 0.37, W: 0.055, tm: 0.42, ped: 0.18, tailL: 0.32, tailSpan: 0.30, fork: 0, lyre: 1.1,
                                dorsal: F4(0.14, 0.70, 0.66, 0.95), anal: F4(0.26, 0.74, 0.62, 0.90), adipose: false,
                                pelvic: 0.85, pect: 0.12, eyeT: 0.13, eyeR: 0.045, snout: 1.0),
               count: 3, scale: (0.36, 0.42), finAlpha: 0.9, scaleDens: 30, waveLen: 1.3, speed: (0.05, 0.20), school: false, beat: 0.6),
    // dwarf gourami
    SpeciesDef(shape: FishShape(H: 0.25, W: 0.08, tm: 0.42, ped: 0.42, tailL: 0.24, tailSpan: 0.17, fork: -0.2, lyre: 0,
                                dorsal: F4(0.38, 0.86, 0.12, 0.6), anal: F4(0.24, 0.90, 0.13, 0.55), adipose: false,
                                pelvic: 0.55, pect: 0.09, eyeT: 0.10, eyeR: 0.042, snout: 0.3),
               count: 3, scale: (0.26, 0.30), finAlpha: 0.8, scaleDens: 32, waveLen: 1.15, speed: (0.07, 0.26), school: false, beat: 0.75),
]

final class TankScene {
    let halfW: Float = 3.2
    let waterY: Float = 2.5
    let halfD: Float = 1.25
    var frontZ: Float { halfD }

    var statics = Mesh()      // sand, backdrop, surface (receive only)
    var casters = Mesh()      // rocks + wood
    var blade = bladeMesh()
    var leaf = leafMesh()
    var blades: [PlantInst] = []
    var leaves: [PlantInst] = []
    var fishMeshes: [Mesh] = []
    var fishBodyIndices: [Int] = []
    var species: [SpeciesGPU] = []
    var obstacles: [Obstacle] = []
    var tips: [F3] = []
    var mounds: [(F2, Float, Float)] = []

    func sandHeight(_ x: Float, _ z: Float) -> Float {
        let back = max(0, (halfD - z) / (2 * halfD))
        var h: Float = 0.10 + 0.34 * powf(back, 1.5)
        h += 0.035 * sinf(x * 1.1 + z * 0.6) + 0.02 * sinf(x * 2.3 - z * 1.7)
        h += 0.06 * (fbm3(F3(x * 0.9, 0.5, z * 0.9), 3) - 0.5)
        for (c, r, a) in mounds {
            let dx = x - c.x, dz = z - c.y
            h += a * expf(-(dx * dx + dz * dz) / (r * r))
        }
        return h
    }

    init() {
        var rng = RNG(7)
        let rocks: [(F2, F3, Float)] = [
            (F2(1.15, -0.45), F3(0.75, 0.80, 0.55), 0.4),
            (F2(1.85, -0.02), F3(0.42, 0.50, 0.36), 1.3),
            (F2(0.55, 0.18), F3(0.28, 0.24, 0.24), 2.1),
            (F2(-2.25, -0.62), F3(0.60, 0.68, 0.45), 0.9),
            (F2(-0.30, 0.62), F3(0.16, 0.11, 0.14), 0.2),
            (F2(2.55, -0.75), F3(0.36, 0.58, 0.30), 2.6),
        ]
        for (c, s, _) in rocks { mounds.append((c, max(s.x, s.z) * 1.5, 0.07)) }
        mounds.append((F2(-1.0, -0.55), 0.5, 0.05))

        // sand
        let NX = 300, NZ = 140
        for zi in 0...NZ {
            for xi in 0...NX {
                let x = -halfW + Float(xi) / Float(NX) * 2 * halfW
                let z = -halfD + Float(zi) / Float(NZ) * 2 * halfD
                let h = sandHeight(x, z), e: Float = 0.01
                let dx = (sandHeight(x + e, z) - sandHeight(x - e, z)) / (2 * e)
                let dz = (sandHeight(x, z + e) - sandHeight(x, z - e)) / (2 * e)
                statics.add(F3(x, h, z), n: normalize(F3(-dx, 1, -dz)), aux: F2(0, 0))
            }
        }
        for zi in 0..<NZ {
            for xi in 0..<NX {
                let a = UInt32(zi * (NX + 1) + xi), b = a + UInt32(NX + 1)
                statics.quad(a, b, b + 1, a + 1)
            }
        }
        // backdrop and side panels
        func panel(_ p0: F3, _ p1: F3, _ p2: F3, _ p3: F3, _ n: F3, _ mat: Float) {
            let a = statics.add(p0, n: n, aux: F2(mat, 0)), b = statics.add(p1, n: n, aux: F2(mat, 0))
            let c = statics.add(p2, n: n, aux: F2(mat, 0)), d = statics.add(p3, n: n, aux: F2(mat, 0))
            statics.quad(a, b, c, d)
        }
        panel(F3(-halfW, -0.3, -halfD), F3(halfW, -0.3, -halfD), F3(halfW, waterY, -halfD), F3(-halfW, waterY, -halfD), F3(0, 0, 1), 3)
        panel(F3(-halfW, -0.3, halfD), F3(-halfW, -0.3, -halfD), F3(-halfW, waterY, -halfD), F3(-halfW, waterY, halfD), F3(1, 0, 0), 3)
        panel(F3(halfW, -0.3, -halfD), F3(halfW, -0.3, halfD), F3(halfW, waterY, halfD), F3(halfW, waterY, -halfD), F3(-1, 0, 0), 3)
        panel(F3(-halfW, waterY, -halfD), F3(halfW, waterY, -halfD), F3(halfW, waterY, halfD), F3(-halfW, waterY, halfD), F3(0, -1, 0), 4)

        // rocks
        for (k, (c, s, rot)) in rocks.enumerated() {
            let y = sandHeight(c.x, c.y) + s.y * 0.30
            casters.append(rockMesh(center: F3(c.x, y, c.y), scale: s, rotY: rot, seed: Float(k) * 1.7 + 0.3))
            obstacles.append(Obstacle(c: F3(c.x, y, c.y), r: max(s.x, max(s.y, s.z)) * 0.95))
        }
        for k in 0..<10 {
            let x = rng.r(-2.6, 2.6), z = rng.r(0.3, 1.05)
            let sc = rng.r(0.035, 0.075)
            let s = F3(sc * rng.r(0.9, 1.3), sc * rng.r(0.5, 0.8), sc)
            casters.append(rockMesh(center: F3(x, sandHeight(x, z) + s.y * 0.2, z), scale: s, rotY: rng.r(0, 6),
                                    seed: 20 + Float(k), subdiv: 3))
        }

        // driftwood
        func lift(_ p: F3) -> F3 { p }
        let branches: [([F3], Float, Float)] = [
            ([F3(-2.05, 0.12, 0.45), F3(-1.45, 0.30, 0.22), F3(-0.95, 0.55, -0.05), F3(-0.55, 0.95, -0.35),
              F3(-0.25, 1.45, -0.60), F3(0.05, 1.95, -0.85)], 0.11, 0.03),
            ([F3(-0.95, 0.55, -0.05), F3(-0.60, 0.72, 0.15), F3(-0.10, 0.95, 0.05), F3(0.30, 1.25, -0.15)], 0.06, 0.016),
            ([F3(-0.55, 0.95, -0.35), F3(-0.95, 1.35, -0.55), F3(-1.15, 1.75, -0.80)], 0.05, 0.013),
            ([F3(-1.45, 0.30, 0.22), F3(-1.75, 0.62, -0.25), F3(-1.95, 0.88, -0.60)], 0.045, 0.012),
            ([F3(-0.25, 1.45, -0.60), F3(0.20, 1.62, -0.45), F3(0.55, 1.70, -0.60)], 0.03, 0.010),
        ]
        var woodPts: [(F3, Float)] = []
        for (k, (pts, r0, r1)) in branches.enumerated() {
            let ring = tube(pts, r0: r0, r1: r1, seed: Float(k) * 2.3, into: &casters)
            woodPts += ring
            for (idx, (p, r)) in ring.enumerated() where idx % 5 == 0 {
                obstacles.append(Obstacle(c: p, r: r + 0.06))
            }
        }

        func blocked(_ x: Float, _ z: Float, pad: Float) -> Bool {
            for (k, (c, s, _)) in rocks.enumerated() where k < 6 {
                let dx = (x - c.x) / (s.x + pad), dz = (z - c.y) / (s.z + pad)
                if dx * dx + dz * dz < 0.8 { return true }
            }
            return false
        }

        // vallisneria along the back
        var x: Float = -3.1
        while x < 3.1 {
            let cz = rng.r(-1.15, -0.82)
            let n = Int(rng.r(7, 14))
            for _ in 0..<n {
                let bx = x + rng.r(-0.1, 0.1), bz = cz + rng.r(-0.07, 0.07)
                if blocked(bx, bz, pad: 0.02) { continue }
                let by = sandHeight(bx, bz) - 0.06
                var L = rng.r(1.3, 2.2) * (0.85 + 0.15 * cosf(bx * 0.6))
                L = min(L, waterY - 0.08 - by)
                blades.append(PlantInst(base: F4(bx, by, bz, L),
                                        p2: F4(rng.r(0, 6.28), rng.r(1.38, 1.55), rng.r(0.05, 0.32), rng.r(0.020, 0.033)),
                                        p3: F4(rng.r(0, 6.28), rng.next(), 0, 0.15)))
            }
            x += rng.r(0.18, 0.4)
        }
        // dwarf hairgrass carpet in the foreground
        var tries = 0
        while blades.count < 5200 && tries < 40000 {
            tries += 1
            let bx = rng.r(-3.0, 3.0), bz = rng.r(0.05, 1.15)
            let patch = fbm3(F3(bx * 1.1, 2.0, bz * 1.6), 3)
            if patch < 0.5 || rng.next() > (patch - 0.45) * 3 { continue }
            if blocked(bx, bz, pad: 0.05) { continue }
            if bx < -1.3 && bx > -2.3 && bz > 0.15 && bz < 0.7 { continue }   // wood root
            let by = sandHeight(bx, bz) - 0.01
            blades.append(PlantInst(base: F4(bx, by, bz, rng.r(0.05, 0.16)),
                                    p2: F4(rng.r(0, 6.28), rng.r(1.15, 1.5), rng.r(0.6, 2.2), rng.r(0.004, 0.007)),
                                    p3: F4(rng.r(0, 6.28), rng.next(), 4, 0)))
        }

        func leafTip(_ p: PlantInst) -> F3 {
            let L = p.base.w, e0 = p.p2.y, c = max(p.p2.z, 0.002), az = p.p2.x
            let e = e0 - c * L
            let xh = (sinf(e0) - sinf(e)) / c, yv = (cosf(e) - cosf(e0)) / c
            return F3(p.base.x, p.base.y, p.base.z) + F3(cosf(az), 0, sinf(az)) * xh + F3(0, yv, 0)
        }
        // amazon swords
        for (c, n, Ls) in [(F2(-1.05, -0.62), 24, (Float(0.75), Float(1.2))), (F2(0.10, -0.80), 15, (Float(0.5), Float(0.85)))] {
            for _ in 0..<n {
                let bx = c.x + rng.r(-0.04, 0.04), bz = c.y + rng.r(-0.04, 0.04)
                let p = PlantInst(base: F4(bx, sandHeight(bx, bz) - 0.01, bz, rng.r(Ls.0, Ls.1)),
                                  p2: F4(rng.r(0, 6.28), rng.r(0.85, 1.35), rng.r(0.5, 1.1), rng.r(0.10, 0.14)),
                                  p3: F4(rng.r(0, 6.28), rng.next(), 1, 0.25))
                leaves.append(p)
                tips.append(leafTip(p))
            }
        }
        // red alternanthera stems
        for c in [F2(2.05, -0.95), F2(2.30, -0.85), F2(-2.75, -0.25), F2(-2.6, -0.4)] {
            let by0 = sandHeight(c.x, c.y)
            let stems = 4
            for sIdx in 0..<stems {
                let sx = c.x + rng.r(-0.08, 0.08), sz = c.y + rng.r(-0.06, 0.06)
                let height = rng.r(0.35, 0.75)
                let nodes = Int(height / 0.07)
                for k in 0..<nodes {
                    let y = by0 + Float(k) * 0.07 + rng.r(0, 0.02)
                    let az = Float(k) * 1.57 + Float(sIdx)
                    for side: Float in [0, 3.14159] {
                        let p = PlantInst(base: F4(sx, y, sz, rng.r(0.13, 0.20) * (1 - Float(k) / Float(nodes) * 0.4)),
                                          p2: F4(az + side, rng.r(0.35, 0.75), rng.r(0.8, 1.6), rng.r(0.05, 0.07)),
                                          p3: F4(rng.r(0, 6.28), rng.next(), 2, 0.2))
                        leaves.append(p)
                        if k == nodes - 1 { tips.append(leafTip(p)) }
                    }
                }
            }
        }
        // java fern on the driftwood and the left rock
        var attach: [F3] = []
        for (idx, (p, r)) in woodPts.enumerated() where idx % 9 == 3 && p.y > 0.4 { attach.append(p + F3(0, r * 0.8, 0)) }
        attach.append(F3(-2.2, sandHeight(-2.25, -0.62) + 0.62, -0.62))
        attach.append(F3(-2.0, sandHeight(-2.0, -0.5) + 0.5, -0.45))
        for a in attach {
            for _ in 0..<Int(rng.r(3, 7)) {
                leaves.append(PlantInst(base: F4(a.x + rng.r(-0.03, 0.03), a.y, a.z + rng.r(-0.03, 0.03), rng.r(0.25, 0.5)),
                                        p2: F4(rng.r(0, 6.28), rng.r(0.5, 1.2), rng.r(0.8, 1.6), rng.r(0.045, 0.065)),
                                        p3: F4(rng.r(0, 6.28), rng.next(), 3, 0.15)))
            }
        }

        // fish meshes
        for (k, d) in speciesDefs.enumerated() {
            let r = buildFish(d.shape)
            fishMeshes.append(r.mesh)
            fishBodyIndices.append(r.bodyIndices)
            species.append(SpeciesGPU(a: F4(Float(k), r.eye.x, r.eye.y, d.shape.eyeR),
                                      b: F4(d.finAlpha, d.scaleDens, 2 * .pi / d.waveLen, 0)))
        }
    }
}
