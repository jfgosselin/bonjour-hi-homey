import SwiftUI

@main
struct VoiceAgentApp: App {
    var body: some Scene {
        WindowGroup { ContentView() }
    }
}

struct ContentView: View {
    @AppStorage("host") private var host = "my-mac.tailnet-name.ts.net"
    @AppStorage("port") private var port = 7860
    @State private var session = Session()
    @State private var showSettings = false

    var body: some View {
        NavigationStack {
            VStack(spacing: 16) {
                Text(session.state.description)
                    .font(.headline)
                if let error = session.error {
                    Text(error).font(.footnote).foregroundStyle(.red)
                }
                ScrollViewReader { scroll in
                    List(session.conversation.lines) { line in
                        VStack(alignment: .leading) {
                            Text(line.fromUser ? "You" : "Agent").font(.caption).foregroundStyle(.secondary)
                            Text(line.shown)
                        }
                        .id(line.id)
                    }
                    .listStyle(.plain)
                    .onChange(of: session.conversation.lines.last) { _, last in
                        if let last { scroll.scrollTo(last.id, anchor: .bottom) }
                    }
                }
                HStack(spacing: 24) {
                    Button(session.micOn ? "Mute" : "Unmute", systemImage: session.micOn ? "mic" : "mic.slash") {
                        session.toggleMic()
                    }
                    .disabled(!session.active)
                    if session.active {
                        Button("Disconnect", systemImage: "phone.down", role: .destructive) { session.disconnect() }
                    } else {
                        Button("Connect", systemImage: "phone") {
                            if let url = offerURL(host: host, port: port) { session.connect(to: url) }
                        }
                        .disabled(offerURL(host: host, port: port) == nil)
                    }
                }
                .buttonStyle(.borderedProminent)
                .padding(.bottom)
            }
            .navigationTitle("Voice Agent")
            .toolbar {
                Button("Settings", systemImage: "gear") { showSettings = true }
                    .disabled(session.active)
            }
            .sheet(isPresented: $showSettings) {
                Form {
                    Section("Server on the Mac") {
                        TextField("Host", text: $host)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                            .keyboardType(.URL)
                        TextField("Port", value: $port, format: .number.grouping(.never))
                            .keyboardType(.numberPad)
                    }
                }
                .presentationDetents([.medium])
            }
        }
    }
}
