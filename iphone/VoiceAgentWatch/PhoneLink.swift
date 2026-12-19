import Foundation
import Observation
import WatchConnectivity

/// The agent's address, set in the iPhone app's settings and passed on by WatchConnectivity; kept for next time.
@Observable
final class PhoneLink: NSObject, WCSessionDelegate {
    private(set) var base = UserDefaults.standard.url(forKey: Link.base)

    override init() {
        super.init()
        guard WCSession.isSupported() else { return }
        WCSession.default.delegate = self
        WCSession.default.activate()
    }

    func session(_ session: WCSession, activationDidCompleteWith state: WCSessionActivationState, error: Error?) {
        apply(session.receivedApplicationContext)
    }

    func session(_ session: WCSession, didReceiveApplicationContext context: [String: Any]) { apply(context) }

    private func apply(_ context: [String: Any]) {
        guard let text = context[Link.base] as? String, let url = URL(string: text) else { return }
        UserDefaults.standard.set(url, forKey: Link.base)
        DispatchQueue.main.async { self.base = url }
    }
}
