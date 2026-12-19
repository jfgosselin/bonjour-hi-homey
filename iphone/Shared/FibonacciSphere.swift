import Foundation

/// Points spread evenly over the unit sphere, with a little jitter so no grid shows. w is a random seed per point.
func fibonacciSphere(_ n: Int) -> [SIMD4<Float>] {
    var rng = SystemRandomNumberGenerator()
    let golden = Float.pi * (3 - sqrt(5))
    return (0..<n).map { i in
        let y = 1 - 2 * (Float(i) + 0.5) / Float(n)
        let r = sqrt(max(0, 1 - y * y))
        let a = golden * Float(i) + Float.random(in: -0.3...0.3, using: &rng) / sqrt(Float(n)) * 8
        return SIMD4(cos(a) * r, y, sin(a) * r, Float.random(in: 0..<1, using: &rng))
    }
}
