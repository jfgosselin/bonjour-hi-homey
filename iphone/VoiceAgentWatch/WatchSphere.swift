import SwiftUI
import simd

/// The voice sphere for the watch: the same folding bead surface as the iPhone's Metal version, with fewer beads,
/// computed on the CPU and drawn with Canvas.
struct WatchSphere: View {
    let meter: VoiceMeter
    var tint: Float = 0.9  // as on the iPhone; 0 removes the color
    @State private var motion = Motion()
    private static let beads = fibonacciSphere(2400)

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30)) { timeline in
            Canvas { context, size in
                motion.step(to: timeline.date.timeIntervalSinceReferenceDate, meter: meter)
                draw(in: &context, size: size, energy: meter.energy)
            }
        }
        .accessibilityLabel("Voice visualization")
    }

    private func draw(in context: inout GraphicsContext, size: CGSize, energy: Float) {
        let radius = Float(min(size.width, size.height)) * 0.38
        let center = SIMD2(Float(size.width) / 2, Float(size.height) / 2)
        let bead = radius / 22
        let spin = simd_quatf(angle: Float(motion.angle), axis: normalize(SIMD3<Float>(0.25, 1, 0.12)))
            * simd_quatf(angle: 0.35, axis: SIMD3<Float>(1, 0, 0))
        let light = normalize(SIMD3<Float>(-0.55, 0.7, 0.55))
        let amp = amplitude(energy)
        let t = Float(motion.time)
        // Beads are grouped by brightness and color band, one path per group.
        let levels = 8, bands = 5
        var paths = [Path](repeating: Path(), count: levels * bands)
        for b in Self.beads {
            let d = SIMD3(b.x, b.y, b.z)
            let h = height(d, t, energy)
            let p = spin.act(d * (1 + h))
            guard p.z > -0.1 else { continue }
            let n = spin.act(d)
            let crease = smoothstep(-0.9, 0.5, h / amp)
            let rim = pow(1 - max(0, n.z), 2.2) * (0.4 + 0.9 * max(0, min(1, n.x + 0.3)))  // brightest on the right edge
            var lit = (0.3 + 0.95 * pow(max(0, min(1, dot(n, light) * 0.6 + 0.4)), 1.2)) * (0.5 + 0.5 * crease) + 0.08 * rim
            lit *= 0.4 + 0.7 * smoothstep(0, 0.7, energy)
            let perspective = 1 / (1 - p.z * 0.18)
            let s = bead * (0.75 + 0.45 * b.w) * perspective
            let x = center.x + p.x * radius * perspective, y = center.y - p.y * radius * perspective
            let band = max(0, min(1, 0.5 + 0.3 * n.x - 0.3 * n.y + 0.3 * h / amp))  // the folds move the colors
            let group = min(levels - 1, Int(lit * Float(levels))) + levels * min(bands - 1, Int(band * Float(bands)))
            paths[group].addEllipse(in: CGRect(x: CGFloat(x - s / 2), y: CGFloat(y - s / 2),
                                               width: CGFloat(s), height: CGFloat(s)))
        }
        for (group, path) in paths.enumerated() where !path.isEmpty {
            let lit = (Float(group % levels) + 0.5) / Float(levels)
            let hue = palette((Float(group / levels) + 0.5) / Float(bands))
            let colorful = tint * (0.95 - 0.4 * min(1, lit))  // brighter beads lean silver, as on the iPhone
            let c = lit * ((1 - colorful) * SIMD3<Float>(0.9, 0.92, 0.95) + colorful * hue)
            context.fill(path, with: .color(Color(red: Double(c.x), green: Double(c.y), blue: Double(c.z))))
        }
    }
}

/// Time and rotation advance faster while the voice is loud, as on the iPhone.
private final class Motion {
    var time: Double = 0
    var angle: Double = 0
    private var last: Double?

    func step(to now: Double, meter: VoiceMeter) {
        // Never backwards: in Always On the timeline draws frames ahead, so one can be dated before the last.
        let dt = max(0, min(now - (last ?? now), 1.0 / 10))
        last = now
        meter.advance(by: dt)
        let energy = Double(meter.energy)
        time += dt * (0.55 + 1.6 * energy)
        angle += dt * (0.10 + 0.22 * energy)
    }
}

// The surface, as in Sphere.metal but with a one-dimensional warp and no sideways slide.
private func amplitude(_ energy: Float) -> Float { 0.04 + 0.60 * energy }

private func height(_ d: SIMD3<Float>, _ t: Float, _ energy: Float) -> Float {
    let q = d * 0.6 + SIMD3(0, 0, t * 0.18)
    let w = snoise(q + 11.3)
    let mask = smoothstep(-0.3, 0.35, snoise(d * 0.55 + SIMD3(t * 0.06, -t * 0.04, 5)))
    let n = snoise(d * 0.7 + SIMD3(repeating: w * (0.5 + 0.4 * energy)) + SIMD3(t * 0.23, -t * 0.17, t * 0.11))
        + 0.05 * snoise(d * 1.6 - t * 0.31)
    return (n > 0 ? 0.6 * n : n) * amplitude(energy) * (0.2 + 0.8 * mask)
}

/// Cyan, blue, violet, magenta, for s from 0 to 1, as in Sphere.metal.
private func palette(_ s: Float) -> SIMD3<Float> {
    let cyan = SIMD3<Float>(0.15, 0.78, 1.0), blue = SIMD3<Float>(0.22, 0.4, 1.0)
    let violet = SIMD3<Float>(0.58, 0.3, 1.0), magenta = SIMD3<Float>(1.0, 0.3, 0.78)
    if s < 0.35 { return simd_mix(cyan, blue, SIMD3(repeating: s / 0.35)) }
    if s < 0.65 { return simd_mix(blue, violet, SIMD3(repeating: (s - 0.35) / 0.3)) }
    return simd_mix(violet, magenta, SIMD3(repeating: (s - 0.65) / 0.35))
}

private func smoothstep(_ a: Float, _ b: Float, _ x: Float) -> Float {
    let t = max(0, min(1, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)
}

// 3D simplex noise (Stefan Gustavson's public-domain reference), with a fixed shuffled permutation.
private let perm: [Int] = {
    var p = Array(0..<256)
    var s: UInt64 = 0x9E37_79B9_7F4A_7C15
    for i in stride(from: 255, to: 0, by: -1) {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        p.swapAt(i, Int(s >> 33) % (i + 1))
    }
    return p + p
}()

private let gradients: [SIMD3<Float>] = [
    [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1],
    [1, 0, -1], [-1, 0, -1], [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1],
]

func snoise(_ v: SIMD3<Float>) -> Float {
    let skew = (v.x + v.y + v.z) / 3
    let cell = (v + skew).rounded(.down)
    let unskew = (cell.x + cell.y + cell.z) / 6
    let x0 = v - (cell - unskew)
    let o1: SIMD3<Float>, o2: SIMD3<Float>
    if x0.x >= x0.y {
        if x0.y >= x0.z { o1 = [1, 0, 0]; o2 = [1, 1, 0] }
        else if x0.x >= x0.z { o1 = [1, 0, 0]; o2 = [1, 0, 1] }
        else { o1 = [0, 0, 1]; o2 = [1, 0, 1] }
    } else {
        if x0.y < x0.z { o1 = [0, 0, 1]; o2 = [0, 1, 1] }
        else if x0.x < x0.z { o1 = [0, 1, 0]; o2 = [0, 1, 1] }
        else { o1 = [0, 1, 0]; o2 = [1, 1, 0] }
    }
    let i = Int(cell.x) & 255, j = Int(cell.y) & 255, k = Int(cell.z) & 255
    // No arrays here: this runs about 10,000 times a frame on the watch.
    func corner(_ x: SIMD3<Float>, _ o: SIMD3<Float>) -> Float {
        let falloff = 0.6 - simd_length_squared(x)
        guard falloff > 0 else { return 0 }
        let g = gradients[perm[i + Int(o.x) + perm[j + Int(o.y) + perm[k + Int(o.z)]]] % 12]
        return falloff * falloff * falloff * falloff * simd_dot(g, x)
    }
    return 32 * (corner(x0, .zero) + corner(x0 - o1 + 1.0 / 6, o1) + corner(x0 - o2 + 2.0 / 6, o2)
                 + corner(x0 - 1 + 3.0 / 6, [1, 1, 1]))
}
