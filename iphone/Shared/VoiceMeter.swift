import Foundation

/// The agent's voice level for the sphere. Writers set `target` as levels arrive (about 20 a second);
/// the renderer calls `advance` every frame and reads the smoothed `energy`.
final class VoiceMeter {
    var target: Float = 0 { didSet { setAt = clock } }
    /// After this many seconds without a new level, the voice counts as silent (the watch's link can drop levels).
    var timeout = Double.infinity
    /// Plays a made-up voice instead of `target`, to see the sphere without the Mac.
    var demo = false
    private(set) var energy: Float = 0
    private var clock: Double = 0
    private var setAt: Double = 0

    /// Fast to rise, slower to fall, like the eye expects from a voice.
    func advance(by dt: Double) {
        clock += dt
        let goal = demo ? VoiceMeter.demoLevel(at: clock) : (clock - setAt > timeout ? 0 : target)
        let rate: Float = goal > energy ? 14 : 3.5
        energy += (goal - energy) * (1 - exp(-rate * Float(dt)))
    }

    /// Phrases of 2 to 3 seconds with short pauses, syllables at about 5 a second.
    static func demoLevel(at t: Double) -> Float {
        let phrase = sin(t * 0.9) + 0.6 * sin(t * 2.3 + 1.1)
        guard phrase > -0.2 else { return 0 }
        let syllables = abs(sin(t * 15.7)) * (0.6 + 0.4 * sin(t * 3.1))
        return Float(min(1, 0.35 + 0.6 * syllables * min(1, phrase + 0.4)))
    }
}
