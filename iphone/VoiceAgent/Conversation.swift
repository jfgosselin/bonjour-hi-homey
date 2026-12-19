import Foundation

/// The offer endpoint of the Pipecat runner on the Mac, or nil when the settings are not a usable address.
func offerURL(host: String, port: Int) -> URL? {
    let host = host.trimmingCharacters(in: .whitespacesAndNewlines)
    let allowed = host.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "." || $0 == "-") }
    guard !host.isEmpty, allowed, (1...65535).contains(port) else { return nil }
    var parts = URLComponents()
    parts.scheme = "http"
    parts.host = host
    parts.port = port
    parts.path = "/api/offer"
    return parts.url
}

/// One turn of the live transcript.
struct Line: Identifiable, Equatable {
    let id: Int
    let fromUser: Bool
    var text = ""
    /// The user's words not final yet, replaced at each update.
    var interim = ""

    var shown: String { [text, interim].filter { !$0.isEmpty }.joined(separator: " ") }
}

/// The live transcript: consecutive messages of one speaker make one line.
struct Conversation {
    private(set) var lines: [Line] = []
    private var segments: Set<Int> = []

    mutating func user(_ text: String, final: Bool) {
        let i = lastLine(fromUser: true)
        if final {
            lines[i].text = joined(lines[i].text, text)
            lines[i].interim = ""
        } else {
            lines[i].interim = text
        }
    }

    /// The bot sends several messages per spoken segment (before and while speaking); show each segment once.
    mutating func bot(_ text: String, segment: Int?) {
        if let segment, !segments.insert(segment).inserted { return }
        let i = lastLine(fromUser: false)
        lines[i].text = joined(lines[i].text, text)
    }

    private func joined(_ a: String, _ b: String) -> String {
        [a, b.trimmingCharacters(in: .whitespacesAndNewlines)].filter { !$0.isEmpty }.joined(separator: " ")
    }

    private mutating func lastLine(fromUser: Bool) -> Int {
        if lines.last?.fromUser != fromUser { lines.append(Line(id: lines.count, fromUser: fromUser)) }
        return lines.count - 1
    }
}
