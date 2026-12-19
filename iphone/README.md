# Voice Agent iPhone app

A SwiftUI app that talks to the bot on the Mac (`mac/agent/bot.py`) through the Pipecat SmallWebRTC client (`pipecat-client-ios-small-webrtc` 1.4.0). One screen: a sphere that moves with the agent's voice (tap it to connect or hang up), mute, an optional transcript, connection state. The gear button opens the settings: host and port of the Mac (default `my-mac.tailnet-name.ts.net`, port 7860). The app sends its WebRTC offer to `http://<host>:<port>/api/offer`, the endpoint of the Pipecat runner. There is no STUN or TURN server, so the iPhone and the Mac must be on the same network or on the same tailnet.

## Generate the Xcode project

The project file is generated from `project.yml` and is not in git.

```sh
brew install xcodegen   # once
cd iphone
xcodegen generate
open VoiceAgent.xcodeproj
```

## Set your team

1. Xcode > Settings > Accounts: add your Apple account.
2. In `project.yml`, set `DEVELOPMENT_TEAM` to your team id (10 characters, shown in Accounts > your team), then run `xcodegen generate` again. Or, without editing the file: in Xcode select the VoiceAgent target > Signing & Capabilities > Team. That choice is lost the next time you run `xcodegen generate`.
3. If Xcode says the bundle id `local.voiceagent.app` is not available, change `PRODUCT_BUNDLE_IDENTIFIER` in `project.yml` to a name of your own, such as `com.yourname.voiceagent`.

## Install on the iPhone

1. On the iPhone: Settings > Privacy & Security > Developer Mode: on (the iPhone restarts).
2. Connect the iPhone with a cable (or pair it once and then use Wi-Fi), select it as the run destination in Xcode, and press Run (Cmd-R).
3. The first time, with a free account: on the iPhone, Settings > General > VPN & Device Management > your Apple account > Trust.
4. At the first start, allow the microphone and the local network.
5. Open the settings in the app and enter the Mac's Tailscale name (the Mac's name on the tailnet, `<name>.<tailnet>.ts.net`, shown by `tailscale status`) or its address on the home network. Plain http is allowed for local names, IP addresses and `*.ts.net`.

Without opening Xcode (also to reinstall after the 7 days of a free account), with your Apple account signed in to Xcode once:

```sh
xcrun devicectl list devices          # the iPhone's identifier
xcodebuild -project VoiceAgent.xcodeproj -scheme VoiceAgent -destination 'id=<iPhone identifier>' \
  -derivedDataPath build DEVELOPMENT_TEAM=<team id> -allowProvisioningUpdates build
xcrun devicectl device install app --device <iPhone identifier> build/Build/Products/Debug-iphoneos/VoiceAgent.app
```

The team id is the `OU` of your "Apple Development" certificate (Keychain Access), or Xcode > Settings > Accounts. Passing it on the command line keeps it out of `project.yml`.

## Free or paid Apple account (open item Q3)

With a free Apple account, the app installed from Xcode expires after 7 days: it no longer opens until you install it again from Xcode. A paid Apple Developer Program account (99 USD a year) makes it last one year.

## Build and test without a device

```sh
cd iphone
xcodegen generate
xcodebuild -project VoiceAgent.xcodeproj -scheme VoiceAgent -destination 'generic/platform=iOS Simulator' build
xcodebuild -project VoiceAgent.xcodeproj -scheme VoiceAgent -destination 'platform=iOS Simulator,name=<an installed iPhone simulator>' test
```

If `xcodebuild` says "CoreSimulator is out of date", open Xcode once and let it install its components (it asks for the Mac's admin password); until then simulators cannot run. If the first build waits at "Checking out WebRTC", look for a keychain dialog from `xcodebuild` and answer it; the WebRTC download needs no password.

The screen-locked use relies on the background audio mode: keep a session connected, lock the iPhone, and the conversation continues.

## The Apple Watch app

`VoiceAgentWatch/` is a standalone watch app: tap the sphere to talk, tap again to end, and turn the Digital Crown for the volume. It talks to the Mac directly over HTTP on the home Wi-Fi (see the main README for why not WebRTC), so it needs the Mac's address on the home network: enter it in the iPhone app's settings, under **Watch**. The iPhone app passes it to the watch; the iPhone is not needed after that.

It comes with the iPhone app. To install it alone from the command line, with the watch awake and in Developer Mode:

```sh
xcodebuild -project VoiceAgent.xcodeproj -scheme VoiceAgentWatch -destination 'generic/platform=watchOS' \
  -derivedDataPath build DEVELOPMENT_TEAM=<team id> -allowProvisioningUpdates build
xcrun devicectl device install app --device <watch identifier> build/Build/Products/Debug-watchos/VoiceAgentWatch.app
```

watchOS dims the screen when you lower your wrist; the conversation goes on while it is dim (for up to an hour), and a tap or a raised wrist brings the sphere back.
