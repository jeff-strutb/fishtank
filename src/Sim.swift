import Foundation
import simd

struct Fish {
    var pos: F3
    var vel: F3
    var dir: F3
    var phase: Float = 0
    var turn: Float = 0
    var roll: Float = 0
    var amp: Float = 0.06
    var sp: Int
    var scale: Float
    var seed: Float
    var target: F3
    var retarget: Float = 0
    var burst: Float = 0
    var offset: F3
}

struct Bubble { var pos: F3; var r: Float; var v: Float; var ph: Float }
struct Mote { var pos: F3; var size: Float; var seed: Float }

final class TankSim {
    let scene: TankScene
    var fish: [Fish] = []
    var bubbles: [Bubble] = []
    var motes: [Mote] = []
    var time: Float = 0
    var rng = RNG(99)
    var stoneAcc: Float = 0
    var pearlAcc: Float = 0
    let speciesStart: [Int]
    let speciesCount: [Int]

    init(scene: TankScene) {
        self.scene = scene
        var starts: [Int] = [], counts: [Int] = []
        for (k, d) in speciesDefs.enumerated() {
            starts.append(fish.count)
            counts.append(d.count)
            let home = F3(rng.r(-1.5, 1.5), rng.r(1.0, 1.8), rng.r(-0.3, 0.5))
            for _ in 0..<d.count {
                let p = home + F3(rng.r(-0.4, 0.4), rng.r(-0.2, 0.2), rng.r(-0.3, 0.3))
                let dir = normalize(F3(rng.r(-1, 1), rng.r(-0.1, 0.1), rng.r(-0.3, 0.3)))
                fish.append(Fish(pos: p, vel: dir * d.speed.0, dir: dir, phase: rng.r(0, 6.28), sp: k,
                                 scale: rng.r(d.scale.0, d.scale.1), seed: rng.next(), target: p,
                                 offset: F3(rng.r(-0.35, 0.35), rng.r(-0.18, 0.18), rng.r(-0.25, 0.25))))
            }
        }
        speciesStart = starts
        speciesCount = counts
        for _ in 0..<1100 {
            motes.append(Mote(pos: F3(rng.r(-scene.halfW, scene.halfW), rng.r(0.1, scene.waterY), rng.r(-scene.halfD, scene.halfD)),
                              size: powf(rng.next(), 3) * 0.006 + 0.0015, seed: rng.next() * 100))
        }
    }

    func randomTarget() -> F3 {
        let x = rng.r(-2.4, 2.4), z = rng.r(-0.8, 0.8)
        let floor = scene.sandHeight(x, z) + 0.35
        return F3(x, rng.r(floor, 2.15), z)
    }

    func schoolGoal(_ k: Int) -> F3 {
        let t = time + Float(k) * 40
        return F3(2.1 * sinf(t * 0.045 + Float(k)) + 0.3 * sinf(t * 0.13),
                  1.35 + 0.45 * sinf(t * 0.071 + Float(k) * 2),
                  0.15 + 0.55 * sinf(t * 0.053 + Float(k) * 3))
    }

    func step(_ dtIn: Float) {
        let dt = min(max(dtIn, 0.0005), 0.05)
        time += dt
        updateFish(dt)
        updateBubbles(dt)
        updateMotes(dt)
    }

    private func updateFish(_ dt: Float) {
        let goals = (0..<speciesDefs.count).map { schoolGoal($0) }
        let n = fish.count
        for i in 0..<n {
            var f = fish[i]
            let def = speciesDefs[f.sp]
            var acc = F3.zero
            var ali = F3.zero, coh = F3.zero, cnt: Float = 0, sep = F3.zero
            for j in 0..<n where j != i {
                let o = fish[j]
                let d = o.pos - f.pos
                let dist = length(d)
                if dist < 1e-4 { continue }
                if def.school && o.sp == f.sp && dist < 0.7 { ali += o.vel; coh += o.pos; cnt += 1 }
                let sr = (f.scale + o.scale) * (o.sp == f.sp ? 0.5 : 0.85)
                if dist < sr { sep -= d / dist * (sr - dist) / sr }
            }
            if cnt > 0 {
                acc += (ali / cnt - f.vel) * 1.1
                acc += (coh / cnt - f.pos) * 0.7
            }
            acc += sep * 3.5

            var goal: F3
            if def.school {
                goal = goals[f.sp] + f.offset
            } else {
                f.retarget -= dt
                if f.retarget <= 0 || length(f.target - f.pos) < 0.2 {
                    f.target = randomTarget()
                    f.retarget = rng.r(6, 16)
                }
                goal = f.target
            }
            let toG = goal - f.pos
            let gl = length(toG)
            if gl > 1e-3 { acc += toG / gl * min(gl, 1.0) * (def.school ? 0.45 : 0.22) }

            let s = f.seed * 50
            acc += F3(sinf(time * 0.7 + s), 0.4 * sinf(time * 0.9 + s * 1.3), cosf(time * 0.6 + s * 0.7)) * 0.12

            // walls, floor, surface
            let m: Float = 0.45
            let bx: Float = 2.75, bzBack: Float = -1.0, bzFront: Float = 1.0
            let floorY = scene.sandHeight(f.pos.x, f.pos.z) + 0.10 + f.scale * 0.4
            let topY = scene.waterY - 0.18
            func push(_ d: Float) -> Float { d < m ? powf((m - d) / m, 2) * 3.5 : 0 }
            acc.x += push(f.pos.x + bx) - push(bx - f.pos.x)
            acc.z += push(f.pos.z - bzBack) - push(bzFront - f.pos.z)
            acc.y += push((f.pos.y - floorY) * 2) - push((topY - f.pos.y) * 2)

            for ob in scene.obstacles {
                let d = f.pos - ob.c
                let dist = length(d)
                let rr = ob.r + f.scale * 0.5 + 0.12
                if dist < rr && dist > 1e-4 { acc += d / dist * powf((rr - dist) / rr, 1.5) * 6 }
            }

            // occasional darts
            if def.school && rng.next() < dt * 0.04 { f.burst = 1 }
            f.burst = max(0, f.burst - dt * 0.8)

            f.vel += acc * dt
            var sp = length(f.vel)
            let maxS = def.speed.1 * (1 + f.burst * 1.2)
            let clamped = min(max(sp, def.speed.0), maxS)
            if sp > 1e-5 { f.vel *= clamped / sp }
            sp = clamped
            let hz = sqrtf(f.vel.x * f.vel.x + f.vel.z * f.vel.z)
            if abs(f.vel.y) > hz * 0.55 { f.vel.y = (f.vel.y > 0 ? 1 : -1) * hz * 0.55 }
            f.pos += f.vel * dt
            f.pos.x = min(max(f.pos.x, -2.95), 2.95)
            f.pos.z = min(max(f.pos.z, -1.12), 1.12)
            f.pos.y = min(max(f.pos.y, scene.sandHeight(f.pos.x, f.pos.z) + 0.05), scene.waterY - 0.08)

            let nd = normalize(f.vel)
            let newDir = normalize(f.dir + (nd - f.dir) * min(1, dt * (def.school ? 5 : 2.5)))
            let yawRate = -cross(f.dir, newDir).y / dt
            f.turn += (min(max(yawRate * 0.12, -0.8), 0.8) - f.turn) * min(1, dt * 4)
            f.roll += (min(max(-yawRate * 0.10, -0.35), 0.35) - f.roll) * min(1, dt * 3)
            f.dir = newDir

            let bl = sp / f.scale
            let freq = def.beat * (1.4 + 2.0 * bl)
            f.phase += 2 * .pi * freq * dt
            if f.phase > 1000 { f.phase -= 2 * .pi * 150 }
            let targetAmp = (0.05 + 0.018 * min(bl, 4)) * (1 + f.burst * 0.4)
            f.amp += (targetAmp - f.amp) * min(1, dt * 3)
            fish[i] = f
        }
    }

    private func updateBubbles(_ dt: Float) {
        stoneAcc += dt * 46
        let stone = F3(-2.78, scene.sandHeight(-2.78, -0.98) + 0.02, -0.98)
        while stoneAcc >= 1 {
            stoneAcc -= 1
            let r = 0.004 + powf(rng.next(), 2) * 0.014
            bubbles.append(Bubble(pos: stone + F3(rng.r(-0.04, 0.04), 0, rng.r(-0.03, 0.03)), r: r, v: 0.1, ph: rng.r(0, 6.28)))
        }
        pearlAcc += dt * 2.5
        while pearlAcc >= 1 && !scene.tips.isEmpty {
            pearlAcc -= 1
            let t = scene.tips[Int(rng.next() * Float(scene.tips.count)) % scene.tips.count]
            bubbles.append(Bubble(pos: t, r: rng.r(0.0025, 0.005), v: 0.02, ph: rng.r(0, 6.28)))
        }
        var k = 0
        while k < bubbles.count {
            var b = bubbles[k]
            let term = 0.35 + b.r * 55
            b.v += (term - b.v) * min(1, dt * 3)
            b.pos.y += b.v * dt
            b.ph += dt * (6 + b.r * 200)
            b.pos.x += sinf(b.ph) * b.r * 6 * dt
            b.pos.z += cosf(b.ph * 0.8) * b.r * 5 * dt
            if b.pos.y > scene.waterY - b.r || bubbles.count > 700 {
                bubbles.swapAt(k, bubbles.count - 1)
                bubbles.removeLast()
                continue
            }
            bubbles[k] = b
            k += 1
        }
    }

    private func updateMotes(_ dt: Float) {
        let w = scene.halfW, d = scene.halfD
        for k in 0..<motes.count {
            var m = motes[k]
            let s = m.seed
            let v = F3(sinf(time * 0.21 + s + m.pos.y * 1.3), 0.5 * sinf(time * 0.17 + s * 1.7 + m.pos.x),
                       cosf(time * 0.19 + s * 0.6 + m.pos.z * 1.1)) * 0.025 + F3(0.012, -0.004, 0)
            m.pos += v * dt
            if m.pos.x > w { m.pos.x -= 2 * w }
            if m.pos.x < -w { m.pos.x += 2 * w }
            if m.pos.z > d { m.pos.z -= 2 * d }
            if m.pos.z < -d { m.pos.z += 2 * d }
            if m.pos.y < 0.1 { m.pos.y = scene.waterY - 0.05 }
            motes[k] = m
        }
    }
}
