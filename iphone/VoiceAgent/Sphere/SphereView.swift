import MetalKit
import SwiftUI
import simd

/// The voice sphere, drawn with Metal. It moves with `meter.energy`.
struct SphereView: UIViewRepresentable {
    let meter: VoiceMeter
    var beads = 90_000
    var tint: Float = 0.9  // silver highlights with a cool gradient in the mid-tones; 0 removes the color

    func makeCoordinator() -> SphereRenderer { SphereRenderer(meter: meter, beads: beads) }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: context.coordinator.device)
        view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.preferredFramesPerSecond = 60
        view.isOpaque = true
        view.delegate = context.coordinator
        view.isAccessibilityElement = true
        view.accessibilityLabel = "Voice visualization"
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {
        context.coordinator.tint = tint
    }
}

/// Matches `Uniforms` in Sphere.metal.
private struct Uniforms {
    var viewProjection: simd_float4x4
    var model: simd_float4x4
    var time: Float
    var energy: Float
    var pointSize: Float
    var tint: Float
}

final class SphereRenderer: NSObject, MTKViewDelegate {
    let device: MTLDevice
    var tint: Float = 0.9
    private let meter: VoiceMeter
    private let queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private let depth: MTLDepthStencilState
    private let beads: MTLBuffer
    private let count: Int
    private var time: Double = 0
    private var angle: Double = 0
    private var last = CACurrentMediaTime()

    init(meter: VoiceMeter, beads count: Int) {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
              let library = device.makeDefaultLibrary() else { fatalError("Metal is not available") }
        self.device = device
        self.queue = queue
        self.meter = meter
        self.count = count

        let describe = MTLRenderPipelineDescriptor()
        describe.vertexFunction = library.makeFunction(name: "sphere_vertex")
        describe.fragmentFunction = library.makeFunction(name: "sphere_fragment")
        describe.colorAttachments[0].pixelFormat = .bgra8Unorm
        describe.depthAttachmentPixelFormat = .depth32Float
        pipeline = try! device.makeRenderPipelineState(descriptor: describe)

        let depthDescribe = MTLDepthStencilDescriptor()
        depthDescribe.depthCompareFunction = .less
        depthDescribe.isDepthWriteEnabled = true
        depth = device.makeDepthStencilState(descriptor: depthDescribe)!

        let points = fibonacciSphere(count)
        beads = device.makeBuffer(bytes: points, length: points.count * MemoryLayout<SIMD4<Float>>.stride)!
        super.init()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        let now = CACurrentMediaTime()
        let dt = min(now - last, 1.0 / 20)
        last = now
        meter.advance(by: dt)
        let energy = meter.energy
        time += dt * (0.55 + 1.6 * Double(energy))   // the surface flows faster while the voice is loud
        angle += dt * (0.10 + 0.22 * Double(energy))

        guard let pass = view.currentRenderPassDescriptor, let drawable = view.currentDrawable,
              let buffer = queue.makeCommandBuffer(),
              let encoder = buffer.makeRenderCommandEncoder(descriptor: pass) else { return }
        let size = view.drawableSize
        let aspect = Float(size.width / max(size.height, 1))
        let distance: Float = 3.7
        var uniforms = Uniforms(
            viewProjection: perspective(fit: 1.45 / distance, aspect: aspect, near: 0.1, far: 10)
                * translation(0, 0, -distance),
            model: rotation(Float(angle), axis: normalize(SIMD3<Float>(0.25, 1, 0.12)))
                * rotation(0.35, axis: SIMD3<Float>(1, 0, 0)),
            time: Float(time),
            energy: energy,
            pointSize: Float(min(size.width, size.height)) / 330 * distance,
            tint: tint)
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depth)
        encoder.setVertexBuffer(beads, offset: 0, index: 0)
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
        encoder.drawPrimitives(type: .point, vertexStart: 0, vertexCount: count)
        encoder.endEncoding()
        buffer.present(drawable)
        buffer.commit()
    }
}

/// Evenly spread points on the unit sphere, slightly jittered so no rows show; w is a random seed per bead.
/// A perspective whose shorter side sees `fit` (the tangent of half its angle): the sphere fits portrait and landscape.
private func perspective(fit: Float, aspect: Float, near: Float, far: Float) -> simd_float4x4 {
    let x = aspect >= 1 ? 1 / (fit * aspect) : 1 / fit
    let y = x * aspect, z = far / (near - far)
    return simd_float4x4(columns: (SIMD4(x, 0, 0, 0), SIMD4(0, y, 0, 0), SIMD4(0, 0, z, -1), SIMD4(0, 0, z * near, 0)))
}

private func translation(_ x: Float, _ y: Float, _ z: Float) -> simd_float4x4 {
    var m = matrix_identity_float4x4
    m.columns.3 = SIMD4(x, y, z, 1)
    return m
}

private func rotation(_ angle: Float, axis: SIMD3<Float>) -> simd_float4x4 {
    simd_float4x4(simd_quatf(angle: angle, axis: axis))
}
