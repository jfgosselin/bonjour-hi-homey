import XCTest
import PipecatClientIOS
@testable import VoiceAgent

final class VoiceMeterTests: XCTestCase {
    func testRisesFastAndFallsSlower() {
        let meter = VoiceMeter()
        meter.target = 1
        for _ in 0..<6 { meter.advance(by: 1.0 / 60) }  // 0.1 s
        let risen = meter.energy
        XCTAssertGreaterThan(risen, 0.7)
        meter.target = 0
        for _ in 0..<6 { meter.advance(by: 1.0 / 60) }
        XCTAssertGreaterThan(meter.energy, risen * 0.6, "a voice fades out, it does not cut off")
    }

    func testAStaleLevelCountsAsSilence() {
        let meter = VoiceMeter()
        meter.timeout = 0.4
        meter.target = 1
        for _ in 0..<60 { meter.advance(by: 1.0 / 60) }  // 1 s with no new level
        XCTAssertLessThan(meter.energy, 0.2)
    }

    func testDemoStaysInRange() {
        for step in 0..<2000 {
            let level = VoiceMeter.demoLevel(at: Double(step) * 0.01)
            XCTAssert((0...1).contains(level))
        }
    }
}

@MainActor
final class SessionVoiceTests: XCTestCase {
    /// The agent's voice levels arrive as RTVI server messages, which the Pipecat client decodes into a `Value`.
    func testServerVoiceLevelDrivesTheMeter() throws {
        let session = Session()
        for (json, level) in [(#"{"voice": 0.42}"#, Float(0.42)), (#"{"voice": 1.0}"#, 1), (#"{"voice": 0.0}"#, 0)] {
            session.onServerMessage(data: try JSONDecoder().decode(Value.self, from: Data(json.utf8)))
            XCTAssertEqual(session.meter.target, level, accuracy: 0.0001, json)
        }
        session.onServerMessage(data: try JSONDecoder().decode(Value.self, from: Data(#"{"other": 0.9}"#.utf8)))
        XCTAssertEqual(session.meter.target, 0, "other server messages leave the level alone")
    }
}
