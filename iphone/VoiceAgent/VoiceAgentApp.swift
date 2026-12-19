import SwiftUI

@main
struct VoiceAgentApp: App {
    var body: some Scene {
        WindowGroup { ContentView().preferredColorScheme(.dark) }
    }
}

struct ContentView: View {
    @AppStorage("host") private var host = "my-mac.tailnet-name.ts.net"
    @AppStorage("port") private var port = 7860
    /// The Mac's address on the home network, for the watch, which can't use Tailscale.
    @AppStorage("watchHost") private var watchHost = ""
    /// Also set by the launch argument `-demo YES`.
    @AppStorage("demo") private var demo = false
    @State private var session = Session()
    @State private var showSettings = false
    @State private var showTranscript = false
    @State private var watch = WatchLink()

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            SphereView(meter: session.meter)
                .aspectRatio(1, contentMode: .fit)
                .ignoresSafeArea()
                .contentShape(Circle())
                .onTapGesture { toggleCall() }  // the sphere is the call button
                .accessibilityAddTraits(.isButton)
                .accessibilityLabel(session.active ? "Hang up" : "Connect")
            VStack {
                header
                Spacer()
                controls
            }
            .padding()
        }
        .onAppear {
            session.meter.demo = demo
            watch.share(host: watchHost, port: port)
        }
        .onChange(of: watchHost) { _, host in watch.share(host: host, port: port) }
        .onChange(of: port) { _, port in watch.share(host: watchHost, port: port) }
        .onChange(of: demo) { _, on in session.meter.demo = on && !session.active }
        .onChange(of: session.active) { _, active in session.meter.demo = demo && !active }
        .sheet(isPresented: $showSettings) { settings }
        .sheet(isPresented: $showTranscript) { transcript }
    }

    private var header: some View {
        HStack(alignment: .top) {
            Button("Transcript", systemImage: "captions.bubble") { showTranscript = true }
            Spacer()
            VStack(spacing: 4) {
                Text(status).font(.footnote.weight(.medium)).foregroundStyle(.secondary)
                if let error = session.error {
                    Text(error).font(.caption).foregroundStyle(.red).multilineTextAlignment(.center)
                }
            }
            Spacer()
            Button("Settings", systemImage: "gearshape") { showSettings = true }
                .disabled(session.active)
        }
        .labelStyle(.iconOnly)
        .font(.title3)
        .tint(.white.opacity(0.7))
    }

    private var status: String {
        if session.active { return session.state.description.capitalized }
        return demo ? "Preview" : "Tap the sphere to talk"
    }

    private var controls: some View {
        HStack {
            RoundButton(label: session.micOn ? "Mute" : "Unmute",
                        icon: session.micOn ? "mic.fill" : "mic.slash.fill",
                        fill: .white.opacity(session.micOn ? 0.14 : 0.85),
                        foreground: session.micOn ? .white : .black) { session.toggleMic() }
                .disabled(!session.active)
                .opacity(session.active ? 1 : 0.35)
            Spacer()
        }
        .padding(.bottom, 8)
    }

    private func toggleCall() {
        if session.active {
            session.disconnect()
        } else if let url = offerURL(host: host, port: port) {
            session.connect(to: url)
        }
    }

    private var settings: some View {
        Form {
            Section("Server on the Mac") {
                TextField("Host", text: $host)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .keyboardType(.URL)
                TextField("Port", value: $port, format: .number.grouping(.never))
                    .keyboardType(.numberPad)
            }
            Section {
                TextField("Mac on the home network", text: $watchHost, prompt: Text("10.0.0.5 or my-mac.local"))
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .keyboardType(.URL)
            } header: {
                Text("Watch")
            } footer: {
                Text("The watch app talks to the Mac directly, on the same Wi-Fi, at the port above.")
            }
            Section {
                Toggle("Preview the sphere", isOn: $demo)
            } footer: {
                Text("Moves the sphere with a made-up voice while no call is open.")
            }
        }
        .presentationDetents([.medium])
    }

    private var transcript: some View {
        ScrollViewReader { scroll in
            List(session.conversation.lines) { line in
                VStack(alignment: .leading) {
                    Text(line.fromUser ? "You" : "Agent").font(.caption).foregroundStyle(.secondary)
                    Text(line.shown)
                }
                .id(line.id)
            }
            .listStyle(.plain)
            .overlay {
                if session.conversation.lines.isEmpty {
                    ContentUnavailableView("Nothing said yet", systemImage: "captions.bubble")
                }
            }
            .onChange(of: session.conversation.lines.last) { _, last in
                if let last { scroll.scrollTo(last.id, anchor: .bottom) }
            }
        }
        .presentationDetents([.medium, .large])
    }
}

/// A large round control under the sphere.
struct RoundButton: View {
    let label: String
    let icon: String
    let fill: Color
    let foreground: Color
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: icon)
                .font(.title2)
                .foregroundStyle(foreground)
                .frame(width: 72, height: 72)
                .background(fill, in: Circle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }
}
