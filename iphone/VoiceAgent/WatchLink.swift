import Foundation
import WatchConnectivity

/// Passes the Mac's home-network address on to the watch app, which talks to the agent by itself.
final class WatchLink: NSObject, WCSessionDelegate {
    private var base: String?

    override init() {
        super.init()
        guard WCSession.isSupported() else { return }
        WCSession.default.delegate = self
        WCSession.default.activate()
    }

    func share(host: String, port: Int) {
        let host = host.trimmingCharacters(in: .whitespaces)
        base = host.isEmpty ? nil : "http://\(host):\(port)"
        send()
    }

    // The context waits for the watch: it arrives when the watch app next runs.
    private func send() {
        guard let base, WCSession.isSupported(), WCSession.default.activationState == .activated else { return }
        try? WCSession.default.updateApplicationContext([Link.base: base])
    }

    func session(_ session: WCSession, activationDidCompleteWith state: WCSessionActivationState, error: Error?) {
        DispatchQueue.main.async { self.send() }
    }

    func sessionDidBecomeInactive(_ session: WCSession) {}
    func sessionDidDeactivate(_ session: WCSession) { session.activate() }
}
