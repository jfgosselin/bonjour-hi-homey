import Foundation
import Observation
import PipecatClientIOS
import PipecatClientIOSSmallWebrtc

/// One voice session with the bot on the Mac. The client calls the delegate on the main thread.
@MainActor @Observable
final class Session {
    private(set) var state = TransportState.disconnected
    private(set) var micOn = true
    private(set) var conversation = Conversation()
    private(set) var error: String?
    /// The agent's voice level, for the sphere.
    let meter = VoiceMeter()
    private var client: PipecatClient?

    var active: Bool { client != nil }

    func connect(to url: URL) {
        conversation = Conversation()
        error = nil
        micOn = true
        let client = PipecatClient(options: PipecatClientOptions(transport: SmallWebRTCTransport(), enableMic: true))
        client.delegate = self
        self.client = client
        // No STUN or TURN: the Mac is on the same network or the same tailnet.
        let params = SmallWebRTCTransportConnectionParams(webrtcRequestParams: APIRequest(endpoint: url))
        Task {
            do {
                try await client.connect(transportParams: params)
            } catch {
                self.error = error.localizedDescription
                self.disconnect()
            }
        }
    }

    func disconnect() {
        guard let client else { return }
        self.client = nil
        meter.target = 0
        Task {
            try? await client.disconnect()
            client.release()
        }
    }

    func toggleMic() {
        guard let client else { return }
        let on = !micOn
        Task {
            try? await client.enableMic(enable: on)
            micOn = client.isMicEnabled
        }
    }
}

extension Session: @preconcurrency PipecatClientDelegate {
    func onTransportStateChanged(state: TransportState) {
        self.state = state
    }

    /// The Mac sends {"voice": level} about 20 times a second while the agent speaks (mac/agent/voice_level.py).
    func onServerMessage(data: Any) {
        guard case .object(let fields)? = data as? Value, case .number(let level)?? = fields["voice"] else { return }
        meter.target = Float(level)
    }

    func onDisconnected() {
        disconnect()
    }

    func onError(message: RTVIMessageInbound) {
        error = message.data
    }

    func onUserInput(data: UserInputData) {
        conversation.user(data.text, final: data.final)
    }

    func onBotOutput(data: BotOutputData) {
        conversation.bot(data.text, segment: data.segmentId)
    }
}
