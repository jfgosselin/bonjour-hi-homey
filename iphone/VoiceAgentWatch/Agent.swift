import AVFoundation
import Observation
import WatchKit

/// A live conversation with the agent on the Mac, over plain HTTP: watchOS allows a live connection (WebSocket,
/// WebRTC) only during a call, and a call covers the sphere with the system's call screen. The microphone goes out
/// ten times a second and the agent's voice streams back (mac/agent/watch.py has the other side); the agent takes
/// turns and stops when you talk over it, as on the iPhone. Voice processing keeps its voice out of the microphone.
@Observable
final class Agent {
    enum State { case idle, connecting, live }

    private(set) var state = State.idle
    private(set) var error: String?
    private(set) var volume: Float = 0  // the watch's output volume, 0 to 1, which the Digital Crown sets
    @ObservationIgnored let meter: VoiceMeter = {
        let meter = VoiceMeter()
        meter.timeout = 0.4
        meter.demo = UserDefaults.standard.bool(forKey: "demo")  // launch argument `-demo YES`, to preview the sphere
        return meter
    }()
    @ObservationIgnored private let engine = AVAudioEngine()
    @ObservationIgnored private let player = AVAudioPlayerNode()
    @ObservationIgnored private let wire = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1,
                                                         interleaved: true)!
    @ObservationIgnored private let output = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!
    @ObservationIgnored private var conversation = 0  // callbacks from an earlier conversation are ignored
    @ObservationIgnored private var pending = Data()  // microphone audio not yet sent
    @ObservationIgnored private var odd: UInt8?  // half a sample, when a network chunk splits one
    @ObservationIgnored private var stream: VoiceStream?
    @ObservationIgnored private var base: URL?
    @ObservationIgnored private var sessionID = ""  // from watch/start; the Mac takes the other requests only with it
    @ObservationIgnored private var awake: WKExtendedRuntimeSession?
    @ObservationIgnored private var volumeWatch: NSKeyValueObservation?

    init() {
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: output)
    }

    /// Starts a conversation, or ends the current one.
    func tap(base: URL?) {
        guard state == .idle else { return end(tellMac: true) }
        guard let base else { error = "Set the Mac's home address in the iPhone app"; return }
        error = nil
        AVAudioApplication.requestRecordPermission { granted in
            DispatchQueue.main.async {
                guard granted else { self.error = "Allow the microphone in Settings"; return }
                Task { @MainActor in await self.talk(base) }
            }
        }
    }

    @MainActor private func talk(_ base: URL) async {
        conversation += 1
        let id = conversation
        self.base = base
        state = .connecting
        awake = WKExtendedRuntimeSession()  // mindfulness, up to 1 h: the app stays in front, and the conversation alive, when the wrist drops
        awake?.start()
        do {
            try AVAudioSession.sharedInstance().setCategory(.playAndRecord, mode: .voiceChat)
            try AVAudioSession.sharedInstance().setActive(true)
            volumeWatch = AVAudioSession.sharedInstance().observe(\.outputVolume, options: [.initial, .new]) { [weak self] session, _ in
                DispatchQueue.main.async { self?.volume = session.outputVolume }
            }
            try engine.inputNode.setVoiceProcessingEnabled(true)  // echo cancellation, gain and noise reduction
            try installTaps()
            try engine.start()
            player.play()
            var request = URLRequest(url: base.appending(path: "watch/start"))
            request.httpMethod = "POST"
            let (session, _) = try await URLSession.shared.data(for: request)
            guard id == conversation else { return }
            sessionID = String(decoding: session, as: UTF8.self)
            stream = VoiceStream(request: macRequest(base, "watch/stream"),
                                 onData: { data in DispatchQueue.main.async { if id == self.conversation { self.play(data) } } },
                                 onEnd: { error in DispatchQueue.main.async { if id == self.conversation { self.ended(error) } } })
            pending.removeAll()
            state = .live
            while id == conversation {  // the microphone goes out ten times a second
                try await Task.sleep(for: .milliseconds(100))
                guard !pending.isEmpty, id == conversation else { continue }
                var request = macRequest(base, "watch/audio")
                request.httpMethod = "POST"
                let chunk = pending
                pending.removeAll()
                let (_, response) = try await URLSession.shared.upload(for: request, from: chunk)
                if (response as? HTTPURLResponse)?.statusCode == 410, id == conversation { return end(tellMac: false) }
            }
        } catch {
            guard id == conversation else { return }
            self.error = error.localizedDescription
            end(tellMac: true)
        }
    }

    private func installTaps() throws {
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard let converter = AVAudioConverter(from: format, to: wire) else { throw AgentError.microphone }
        input.installTap(onBus: 0, bufferSize: 1600, format: format) { [weak self] buffer, _ in
            guard let self else { return }
            let capacity = AVAudioFrameCount(Double(buffer.frameLength) * 16000 / format.sampleRate) + 16
            guard let out = AVAudioPCMBuffer(pcmFormat: self.wire, frameCapacity: capacity) else { return }
            var fed = false
            converter.convert(to: out, error: nil) { _, state in
                if fed { state.pointee = .noDataNow; return nil }
                fed = true
                state.pointee = .haveData
                return buffer
            }
            let data = Data(bytes: out.int16ChannelData![0], count: Int(out.frameLength) * 2)
            DispatchQueue.main.async { if self.state == .live { self.pending.append(data) } }
        }
        // The sphere follows the agent's voice as it is played, not as it arrives.
        player.installTap(onBus: 0, bufferSize: 1024, format: output) { [weak self] buffer, _ in
            let level = Agent.level(buffer)
            DispatchQueue.main.async { self?.meter.target = level }
        }
    }

    private func play(_ data: Data) {
        var bytes = Data()
        if let odd { bytes.append(odd) }
        bytes.append(data)
        odd = bytes.count % 2 == 1 ? bytes.removeLast() : nil
        let frames = AVAudioFrameCount(bytes.count / 2)
        guard frames > 0, let buffer = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: frames) else { return }
        buffer.frameLength = frames
        bytes.withUnsafeBytes { raw in
            let samples = raw.bindMemory(to: Int16.self)
            for i in 0..<Int(frames) { buffer.floatChannelData![0][i] = Float(samples[i]) / 32768 }
        }
        player.scheduleBuffer(buffer)
    }

    private func macRequest(_ base: URL, _ path: String) -> URLRequest {
        var request = URLRequest(url: base.appending(path: path))
        request.setValue(sessionID, forHTTPHeaderField: "X-Watch-Session")
        return request
    }

    private func ended(_ error: Error?) {
        if let error, (error as? URLError)?.code != .cancelled { self.error = error.localizedDescription }
        end(tellMac: true)
    }

    private func end(tellMac: Bool) {
        conversation += 1
        if tellMac, let base {
            var request = macRequest(base, "watch/stop")
            request.httpMethod = "POST"
            URLSession.shared.dataTask(with: request).resume()
        }
        stream?.cancel()
        stream = nil
        odd = nil
        pending.removeAll()
        engine.inputNode.removeTap(onBus: 0)
        player.removeTap(onBus: 0)
        player.stop()
        engine.stop()
        try? AVAudioSession.sharedInstance().setActive(false)
        awake?.invalidate()
        awake = nil
        volumeWatch = nil
        meter.target = 0
        state = .idle
    }

    /// 0 (silent) to 1 (loud): -50 dBFS and below is 0, -10 dBFS and above is 1, as mac/agent/voice_level.py measures.
    static func level(_ buffer: AVAudioPCMBuffer) -> Float {
        guard let samples = buffer.floatChannelData?[0], buffer.frameLength > 0 else { return 0 }
        var sum: Float = 0
        for i in 0..<Int(buffer.frameLength) { sum += samples[i] * samples[i] }
        let rms = (sum / Float(buffer.frameLength)).squareRoot()
        return min(1, max(0, (20 * log10(rms + 1e-9) + 50) / 40))
    }
}

private enum AgentError: LocalizedError {
    case microphone
    var errorDescription: String? { "The microphone can't be read" }
}

/// The agent's voice as it streams in, for as long as the conversation lasts.
private final class VoiceStream: NSObject, URLSessionDataDelegate {
    private let onData: (Data) -> Void
    private let onEnd: (Error?) -> Void
    private var session: URLSession?

    init(request: URLRequest, onData: @escaping (Data) -> Void, onEnd: @escaping (Error?) -> Void) {
        self.onData = onData
        self.onEnd = onEnd
        super.init()
        let configuration = URLSessionConfiguration.default
        configuration.timeoutIntervalForRequest = 30  // the Mac sends a little silence every 2 s while the agent is quiet
        configuration.timeoutIntervalForResource = 24 * 3600
        let session = URLSession(configuration: configuration, delegate: self, delegateQueue: nil)
        self.session = session
        session.dataTask(with: request).resume()
    }

    func cancel() { session?.invalidateAndCancel() }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) { onData(data) }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        onEnd(error)
        session.finishTasksAndInvalidate()  // a URLSession holds its delegate until it is invalidated
    }
}
