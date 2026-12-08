import Foundation
import simd

/// Interleaved vertex data matching `Vtx` in Shaders.metal: pos(3) normal(3) uv(2) aux(2).
struct Mesh {
    var v: [Float] = []
    var i: [UInt32] = []

    var count: Int { v.count / 10 }

    @discardableResult
    mutating func add(_ p: F3, n: F3 = .zero, uv: F2 = .zero, aux: F2 = .zero) -> UInt32 {
        let idx = UInt32(count)
        v.append(contentsOf: [p.x, p.y, p.z, n.x, n.y, n.z, uv.x, uv.y, aux.x, aux.y])
        return idx
    }
    mutating func tri(_ a: UInt32, _ b: UInt32, _ c: UInt32) { i.append(contentsOf: [a, b, c]) }
    mutating func quad(_ a: UInt32, _ b: UInt32, _ c: UInt32, _ d: UInt32) { tri(a, b, c); tri(a, c, d) }

    func pos(_ k: Int) -> F3 { F3(v[k * 10], v[k * 10 + 1], v[k * 10 + 2]) }
    mutating func setNormal(_ k: Int, _ n: F3) { v[k * 10 + 3] = n.x; v[k * 10 + 4] = n.y; v[k * 10 + 5] = n.z }

    /// Area-weighted vertex normals for vertices [vFrom, count) using indices [iFrom, i.count).
    /// `orient` may flip a face normal given its centroid.
    mutating func computeNormals(vFrom: Int, iFrom: Int, orient: ((F3, F3) -> F3)? = nil) {
        var acc = [F3](repeating: .zero, count: count - vFrom)
        var k = iFrom
        while k + 2 < i.count {
            let a = Int(i[k]), b = Int(i[k + 1]), c = Int(i[k + 2])
            let pa = pos(a), pb = pos(b), pc = pos(c)
            var n = cross(pb - pa, pc - pa)
            if let o = orient { n = o(n, (pa + pb + pc) / 3) }
            for x in [a, b, c] where x >= vFrom { acc[x - vFrom] += n }
            k += 3
        }
        for (j, n) in acc.enumerated() {
            let l = length(n)
            setNormal(vFrom + j, l > 1e-12 ? n / l : F3(0, 1, 0))
        }
    }

    mutating func append(_ m: Mesh) {
        let off = UInt32(count)
        v.append(contentsOf: m.v)
        i.append(contentsOf: m.i.map { $0 + off })
    }

    /// Regular grid of (nu+1)*(nv+1) vertices; f(r, d) gives position. Writes aux = (r, d), uv = (0.5 - x, part).
    mutating func finGrid(nu: Int, nv: Int, part: Float, _ f: (Float, Float) -> F3) {
        let base = count, i0 = i.count
        for a in 0...nu {
            for b in 0...nv {
                let r = Float(a) / Float(nu), d = Float(b) / Float(nv)
                let p = f(r, d)
                add(p, uv: F2(0.5 - p.x, part), aux: F2(r, d))
            }
        }
        for a in 0..<nu {
            for b in 0..<nv {
                let v00 = UInt32(base + a * (nv + 1) + b)
                let v10 = v00 + UInt32(nv + 1)
                quad(v00, v10, v10 + 1, v00 + 1)
            }
        }
        computeNormals(vFrom: base, iFrom: i0)
    }
}

// MARK: - Icosphere

func icosphere(subdiv: Int) -> (pts: [F3], idx: [UInt32]) {
    let t: Float = (1 + sqrtf(5)) / 2
    var pts: [F3] = [F3(-1, t, 0), F3(1, t, 0), F3(-1, -t, 0), F3(1, -t, 0),
                     F3(0, -1, t), F3(0, 1, t), F3(0, -1, -t), F3(0, 1, -t),
                     F3(t, 0, -1), F3(t, 0, 1), F3(-t, 0, -1), F3(-t, 0, 1)].map { normalize($0) }
    var faces: [UInt32] = [0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
                           3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1]
    for _ in 0..<subdiv {
        var cache: [UInt64: UInt32] = [:]
        func mid(_ a: UInt32, _ b: UInt32) -> UInt32 {
            let key = UInt64(min(a, b)) << 32 | UInt64(max(a, b))
            if let m = cache[key] { return m }
            pts.append(normalize((pts[Int(a)] + pts[Int(b)]) * 0.5))
            let m = UInt32(pts.count - 1)
            cache[key] = m
            return m
        }
        var nf: [UInt32] = []
        nf.reserveCapacity(faces.count * 4)
        var k = 0
        while k < faces.count {
            let a = faces[k], b = faces[k + 1], c = faces[k + 2]
            let ab = mid(a, b), bc = mid(b, c), ca = mid(c, a)
            nf += [a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca]
            k += 3
        }
        faces = nf
    }
    return (pts, faces)
}

func rockMesh(center: F3, scale: F3, rotY: Float, seed: Float, subdiv: Int = 5) -> Mesh {
    let (pts, idx) = icosphere(subdiv: subdiv)
    var m = Mesh()
    let cr = cosf(rotY), sr = sinf(rotY)
    let sd = F3(seed * 13.1, seed * 7.7, seed * 3.3)
    for p in pts {
        var r: Float = 1
        r += 0.42 * (fbm3(p * 1.3 + sd, 4) - 0.5)
        r += 0.10 * (1 - abs(vnoise3(p * 2.6 + sd * 1.7) * 2 - 1))
        r += 0.05 * (fbm3(p * 6.0 + sd, 3) - 0.5)
        // chunky facets: blend toward a quantised radius
        let q = (r * 7).rounded() / 7
        r = lerp(r, q, 0.35)
        var lp = p * r * scale
        lp = F3(lp.x * cr - lp.z * sr, lp.y, lp.x * sr + lp.z * cr)
        m.add(center + lp, aux: F2(1, 0))
    }
    m.i = idx
    m.computeNormals(vFrom: 0, iFrom: 0)
    return m
}

// MARK: - Tubes (driftwood)

func catmull(_ p0: F3, _ p1: F3, _ p2: F3, _ p3: F3, _ t: Float) -> F3 {
    let t2 = t * t, t3 = t2 * t
    let a = 2 * p1
    let b = (p2 - p0) * t
    let c = (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
    let d = (3 * p1 - p0 - 3 * p2 + p3) * t3
    return 0.5 * (a + b + c + d)
}

func tubeSamples(_ pts: [F3], per: Int = 14) -> [F3] {
    var s: [F3] = []
    for seg in 0..<(pts.count - 1) {
        let p0 = pts[max(seg - 1, 0)], p1 = pts[seg], p2 = pts[seg + 1], p3 = pts[min(seg + 2, pts.count - 1)]
        for k in 0..<per { s.append(catmull(p0, p1, p2, p3, Float(k) / Float(per))) }
    }
    s.append(pts[pts.count - 1])
    return s
}

func tube(_ pts: [F3], r0: Float, r1: Float, seed: Float, into m: inout Mesh) -> [(F3, Float)] {
    let s = tubeSamples(pts)
    let M = 22
    let base = m.count
    var arc: Float = seed * 3
    var nPrev = F3(0, 0, 0)
    var out: [(F3, Float)] = []
    for k in 0..<s.count {
        let T = normalize(s[min(k + 1, s.count - 1)] - s[max(k - 1, 0)])
        var N: F3
        if k == 0 {
            let ref: F3 = abs(T.y) < 0.9 ? F3(0, 1, 0) : F3(1, 0, 0)
            N = normalize(cross(T, ref))
        } else {
            N = normalize(nPrev - T * dot(nPrev, T))
        }
        nPrev = N
        let B = cross(T, N)
        let f = Float(k) / Float(s.count - 1)
        var r = lerp(r0, r1, powf(f, 0.8))
        r *= 1 - 0.75 * smoothstepf(0.94, 1.0, f)
        r *= 1 + 0.25 * smoothstepf(0.0, 0.05, 0.05 - f)  // flared root
        out.append((s[k], r))
        for j in 0...M {
            let ang = Float(j) / Float(M) * 2 * .pi
            let dir = N * cosf(ang) + B * sinf(ang)
            let wob = 1 + 0.22 * (fbm3(s[k] * 5 + dir * 0.6 + F3(seed, seed, seed), 3) - 0.5) * 2
            m.add(s[k] + dir * r * wob, n: dir, uv: F2(arc, Float(j) / Float(M)), aux: F2(2, 0))
        }
        if k + 1 < s.count { arc += length(s[k + 1] - s[k]) }
    }
    for k in 0..<(s.count - 1) {
        for j in 0..<M {
            let a = UInt32(base + k * (M + 1) + j)
            let b = a + UInt32(M + 1)
            m.quad(a, a + 1, b + 1, b)
        }
    }
    return out
}

// MARK: - Fish

struct FishShape {
    var H: Float          // half height (body length = 1)
    var W: Float          // half width
    var tm: Float         // where the body is tallest
    var ped: Float        // peduncle thickness ratio
    var tailL: Float
    var tailSpan: Float
    var fork: Float       // >0 forked, <0 rounded
    var lyre: Float       // long upper/lower lobes
    var dorsal: F4        // tStart, tEnd, height, sweep
    var anal: F4
    var adipose: Bool
    var pelvic: Float     // streamer length (0 = none)
    var pect: Float
    var eyeT: Float
    var eyeR: Float
    var snout: Float      // 0 blunt .. 1 pointy
}

struct FishMeshResult { var mesh: Mesh; var eye: F2; var bodyIndices: Int }

func buildFish(_ sh: FishShape) -> FishMeshResult {
    func prof(_ t: Float) -> Float {
        var f: Float
        if t < sh.tm {
            let a = (sh.tm - t) / sh.tm
            f = sqrtf(max(0, 1 - powf(a, 2 - sh.snout * 0.6)))
        } else {
            let a = (t - sh.tm) / (1 - sh.tm)
            f = 1 + (sh.ped - 1) * (a * a * (3 - 2 * a))
        }
        if t > 0.95 { f *= sqrtf(max(0, (1 - t) / 0.05)) }
        return f
    }
    func yc(_ t: Float) -> Float { sh.H * 0.08 * sinf(.pi * t) * (1 - t) }

    var m = Mesh()
    let NR = 72, NT = 44
    let eyeX = 0.5 - sh.eyeT
    let eyeY = yc(sh.eyeT) + sh.H * prof(sh.eyeT) * 0.28
    for r in 0...NR {
        let t = Float(r) / Float(NR)
        let x = 0.5 - t
        let p = prof(t)
        let h = sh.H * p, w = sh.W * p * (1 - 0.35 * t)
        for j in 0..<NT {
            let th = Float(j) / Float(NT) * 2 * .pi
            let st = sinf(th), ct = cosf(th)
            let y = yc(t) + h * st * (st < 0 ? 0.92 : 1)
            var z = w * ct
            let de = hypotf(x - eyeX, y - eyeY)
            if de < sh.eyeR * 1.3 && abs(ct) > 0.3 {
                let q = de / (sh.eyeR * 1.3)
                z += (ct > 0 ? 1 : -1) * sh.eyeR * 0.35 * (1 - q * q)
            }
            m.add(F3(x, y, z), uv: F2(t, 0), aux: F2(st, ct))
        }
    }
    for r in 0..<NR {
        for j in 0..<NT {
            let a = UInt32(r * NT + j), b = UInt32(r * NT + (j + 1) % NT)
            let c = UInt32((r + 1) * NT + (j + 1) % NT), d = UInt32((r + 1) * NT + j)
            m.quad(a, b, c, d)
        }
    }
    m.computeNormals(vFrom: 0, iFrom: 0) { n, c in
        let t = 0.5 - c.x
        let axis = F3(c.x, yc(min(max(t, 0), 1)), 0)
        return dot(n, c - axis) < 0 ? -n : n
    }

    let bodyIndices = m.i.count
    // tail fin
    let b0 = sh.H * sh.ped * 0.75
    m.finGrid(nu: 24, nv: 10, part: 1) { r, d in
        let yv = 2 * r - 1, ay = abs(yv)
        let L = sh.tailL * (1 - sh.fork * (1 - ay)) * (1 + sh.lyre * powf(ay, 4))
        let span = b0 + (sh.tailSpan - b0) * powf(d, 0.8)
        return F3(-0.46 - d * L, yc(1) + yv * span, 0)
    }
    // dorsal
    let dz = sh.dorsal
    m.finGrid(nu: 18, nv: 8, part: 2) { r, d in
        let t = dz.x + r * (dz.y - dz.x)
        let x = 0.5 - t
        let yb = yc(t) + sh.H * prof(t) * 0.95
        let hf = dz.z * powf(1 - r, 0.7) * (0.25 + 0.75 * smoothstepf(0, 0.3, r)) + 0.004
        return F3(x - dz.w * d * hf, yb + d * hf, 0)
    }
    // anal
    let an = sh.anal
    m.finGrid(nu: 16, nv: 8, part: 3) { r, d in
        let t = an.x + r * (an.y - an.x)
        let x = 0.5 - t
        let yb = yc(t) - sh.H * prof(t) * 0.92 * 0.95
        let hf = an.z * powf(1 - r, 0.6) * (0.3 + 0.7 * smoothstepf(0, 0.25, r)) + 0.004
        return F3(x - an.w * d * hf, yb - d * hf, 0)
    }
    if sh.adipose {
        m.finGrid(nu: 4, nv: 3, part: 2) { r, d in
            let t: Float = 0.80 + r * 0.06
            let yb = yc(t) + sh.H * prof(t) * 0.95
            return F3(0.5 - t - 0.3 * d * 0.03, yb + d * 0.03 * (1 - r * 0.5), 0)
        }
    }
    // pectorals
    for side: Float in [-1, 1] {
        let t: Float = 0.24
        let ax = 0.5 - t, ay = yc(t) - sh.H * prof(t) * 0.25
        let az = side * sh.W * prof(t) * 0.8
        m.finGrid(nu: 8, nv: 6, part: 4) { r, d in
            let base = F3(ax, ay + (r - 0.5) * sh.pect * 0.35, az)
            let dir = normalize(F3(-1, -0.25 + (r - 0.5) * 0.6, side * 0.5))
            return base + dir * d * sh.pect * (0.55 + 0.45 * sinf(.pi * r))
        }
    }
    // pelvic streamers
    if sh.pelvic > 0 {
        for side: Float in [-1, 1] {
            let t: Float = 0.30
            let yb = yc(t) - sh.H * prof(t) * 0.85
            m.finGrid(nu: 2, nv: 12, part: 5) { r, d in
                F3(0.5 - t - d * sh.pelvic * 0.5 - r * 0.025, yb - d * sh.pelvic * 0.85, side * 0.015 * (1 - d))
            }
        }
    }
    return FishMeshResult(mesh: m, eye: F2(eyeX, eyeY), bodyIndices: bodyIndices)
}

// MARK: - Plants

/// A ribbon blade: x = across (width baked), y = s along length.
func bladeMesh() -> Mesh {
    var m = Mesh()
    let NS = 28
    for k in 0...NS {
        let s = Float(k) / Float(NS)
        let w = (1 - 0.95 * smoothstepf(0.8, 1.0, s)) * (0.45 + 0.55 * smoothstepf(0, 0.12, s))
        for u: Float in [-1, 0, 1] { m.add(F3(u * w, s, 0), n: F3(0, 0, 1), uv: F2(0, 0), aux: F2(u, s)) }
    }
    for k in 0..<NS {
        for j in 0..<2 {
            let a = UInt32(k * 3 + j)
            m.quad(a, a + 1, a + 4, a + 3)
        }
    }
    return m
}

/// A stalked lanceolate leaf (sword / fern / alternanthera).
func leafMesh() -> Mesh {
    var m = Mesh()
    let NS = 30, NU = 6
    for k in 0...NS {
        let s = Float(k) / Float(NS)
        var w: Float = 0.07
        if s > 0.28 {
            let q = (s - 0.28) / 0.72
            w = max(0.07 * (1 - q), powf(sinf(.pi * min(q, 1)), 0.75) * (1 - 0.15 * q))
        }
        for j in 0...NU {
            let u = Float(j) / Float(NU) * 2 - 1
            m.add(F3(u * w, s, 0), n: F3(0, 0, 1), aux: F2(u, s))
        }
    }
    for k in 0..<NS {
        for j in 0..<NU {
            let a = UInt32(k * (NU + 1) + j)
            m.quad(a, a + 1, a + UInt32(NU + 2), a + UInt32(NU + 1))
        }
    }
    return m
}
