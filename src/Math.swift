import Foundation
import simd

typealias F2 = SIMD2<Float>
typealias F3 = SIMD3<Float>
typealias F4 = SIMD4<Float>

func perspectiveRH(fovy: Float, aspect: Float, near: Float, far: Float) -> float4x4 {
    let ys = 1 / tanf(fovy * 0.5), xs = ys / aspect, zs = far / (near - far)
    return float4x4(columns: (F4(xs, 0, 0, 0), F4(0, ys, 0, 0), F4(0, 0, zs, -1), F4(0, 0, zs * near, 0)))
}

func orthoRH(l: Float, r: Float, b: Float, t: Float, n: Float, f: Float) -> float4x4 {
    return float4x4(columns: (F4(2 / (r - l), 0, 0, 0), F4(0, 2 / (t - b), 0, 0), F4(0, 0, 1 / (n - f), 0),
                              F4((l + r) / (l - r), (t + b) / (b - t), n / (n - f), 1)))
}

func lookAtRH(eye: F3, center: F3, up: F3) -> float4x4 {
    let f = normalize(center - eye), s = normalize(cross(f, up)), u = cross(s, f)
    return float4x4(columns: (F4(s.x, u.x, -f.x, 0), F4(s.y, u.y, -f.y, 0), F4(s.z, u.z, -f.z, 0),
                              F4(-dot(s, eye), -dot(u, eye), dot(f, eye), 1)))
}

struct RNG {
    var s: UInt64
    init(_ seed: UInt64) { s = (seed &* 0x9E37_79B9_7F4A_7C15) | 1 }
    mutating func next() -> Float {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17
        return Float(s >> 40) / Float(1 << 24)
    }
    mutating func r(_ a: Float, _ b: Float) -> Float { a + (b - a) * next() }
}

@inline(__always) func ihash(_ x: Int32, _ y: Int32, _ z: Int32) -> Float {
    var h = UInt32(bitPattern: x) &* 0x8da6_b343
    h ^= UInt32(bitPattern: y) &* 0xd816_3841
    h ^= UInt32(bitPattern: z) &* 0xcb1a_b31f
    h = (h ^ (h >> 13)) &* 0x5bd1_e995
    h ^= h >> 15
    return Float(h & 0xffffff) / Float(0xffffff)
}

@inline(__always) func lerp(_ a: Float, _ b: Float, _ t: Float) -> Float { a + (b - a) * t }

func vnoise3(_ p: F3) -> Float {
    let i = p.rounded(.down)
    let f = p - i
    let u = f * f * (3 - 2 * f)
    let x = Int32(i.x), y = Int32(i.y), z = Int32(i.z)
    let a = ihash(x, y, z), b = ihash(x + 1, y, z), c = ihash(x, y + 1, z), d = ihash(x + 1, y + 1, z)
    let e = ihash(x, y, z + 1), g = ihash(x + 1, y, z + 1), h = ihash(x, y + 1, z + 1), k = ihash(x + 1, y + 1, z + 1)
    return lerp(lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y), lerp(lerp(e, g, u.x), lerp(h, k, u.x), u.y), u.z)
}

func fbm3(_ p: F3, _ oct: Int) -> Float {
    var s: Float = 0, a: Float = 0.5, q = p
    for _ in 0..<oct { s += a * vnoise3(q); q = q * 2.03 + F3(3.1, 1.7, 5.3); a *= 0.5 }
    return s
}

func smoothstepf(_ a: Float, _ b: Float, _ x: Float) -> Float {
    let t = min(max((x - a) / (b - a), 0), 1)
    return t * t * (3 - 2 * t)
}
