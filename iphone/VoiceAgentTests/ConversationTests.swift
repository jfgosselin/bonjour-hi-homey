import XCTest
@testable import VoiceAgent

final class OfferURLTests: XCTestCase {
    func testBuildsTheRunnerOfferEndpoint() {
        XCTAssertEqual(offerURL(host: " my-mac.tailnet-name.ts.net ", port: 7860)?.absoluteString,
                       "http://my-mac.tailnet-name.ts.net:7860/api/offer")
        XCTAssertEqual(offerURL(host: "192.168.1.20", port: 8000)?.absoluteString, "http://192.168.1.20:8000/api/offer")
    }

    func testRejectsUnusableSettings() {
        XCTAssertNil(offerURL(host: "", port: 7860))
        XCTAssertNil(offerURL(host: "http://my-mac", port: 7860))
        XCTAssertNil(offerURL(host: "my mac", port: 7860))
        XCTAssertNil(offerURL(host: "my-mac", port: 0))
        XCTAssertNil(offerURL(host: "my-mac", port: 70000))
    }
}

final class ConversationTests: XCTestCase {
    func testInterimUserTextIsReplacedThenMadeFinal() {
        var c = Conversation()
        c.user("allume", final: false)
        c.user("allume la", final: false)
        XCTAssertEqual(c.lines.map(\.shown), ["allume la"])
        c.user("Allume la lumière.", final: true)
        c.user("Et", final: false)
        XCTAssertEqual(c.lines.map(\.shown), ["Allume la lumière. Et"])
        XCTAssertEqual(c.lines.count, 1)
    }

    func testBotSegmentsJoinOnceEachAndSpeakersAlternate() {
        var c = Conversation()
        c.user("Hello", final: true)
        c.bot("Hi.", segment: 1)
        c.bot("Hi.", segment: 1)  // the same segment again while it is spoken
        c.bot(" How are you?", segment: 2)
        c.user("Fine", final: true)
        c.bot("Good.", segment: 3)
        XCTAssertEqual(c.lines.map(\.shown), ["Hello", "Hi. How are you?", "Fine", "Good."])
        XCTAssertEqual(c.lines.map(\.fromUser), [true, false, true, false])
        XCTAssertEqual(Set(c.lines.map(\.id)).count, 4)
    }
}
