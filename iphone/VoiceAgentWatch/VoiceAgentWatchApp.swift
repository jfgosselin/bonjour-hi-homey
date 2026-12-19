import SwiftUI
import WatchKit

@main
struct VoiceAgentWatchApp: App {
    var body: some Scene {
        WindowGroup { WatchContentView() }
    }
}

/// The sphere, which starts and ends a live conversation with the agent when tapped and moves with its voice.
struct WatchContentView: View {
    @State private var phone = PhoneLink()
    @State private var agent = Agent()
    @Environment(\.isLuminanceReduced) private var dimmed

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            WatchSphere(meter: agent.meter)
                .ignoresSafeArea()
                .contentShape(Circle())
                .onTapGesture { agent.tap(base: phone.base) }
                .allowsHitTesting(!dimmed)  // a tap on the dimmed screen wakes it; it must not end the conversation
                .accessibilityAddTraits(.isButton)
                .accessibilityLabel(agent.state == .idle ? "Talk" : "End")
            VStack {
                Text(status)
                    .font(.caption2)
                    .foregroundStyle(agent.error == nil ? .secondary : Color.red)
                    .lineLimit(2)
                    .multilineTextAlignment(.center)
                    .minimumScaleFactor(0.7)
                    .shadow(color: .black, radius: 3)
                Spacer()
            }
            if agent.state == .live {
                VolumeControl()
                    .frame(width: 34, height: 34)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomTrailing)
            }
        }
    }

    private var status: String {
        switch agent.state {
        case .idle: agent.error ?? (phone.base == nil ? "Set the Mac's home address in the iPhone app" : "Tap the sphere to talk")
        case .connecting: "Connecting…"
        case .live: "Live · volume \(Int((agent.volume * 100).rounded())) %"
        }
    }
}

/// The watch's volume, set with the Digital Crown while the conversation is live.
struct VolumeControl: WKInterfaceObjectRepresentable {
    func makeWKInterfaceObject(context: Context) -> WKInterfaceVolumeControl {
        let control = WKInterfaceVolumeControl(origin: .local)
        control.setTintColor(.white)
        return control
    }

    func updateWKInterfaceObject(_ control: WKInterfaceVolumeControl, context: Context) {
        DispatchQueue.main.async { control.focus() }  // once it is on screen, so the crown goes to it
    }
}
