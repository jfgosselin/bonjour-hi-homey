/// What the iPhone app passes on to the watch app over WatchConnectivity.
enum Link {
    /// String: the agent's address on the home network for the watch, such as "http://10.0.0.5:7860". The iPhone
    /// may reach the Mac through Tailscale, which the watch can't use.
    static let base = "base"
}
