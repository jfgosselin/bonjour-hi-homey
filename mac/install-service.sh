#!/bin/sh
# Keeps the agent running on this Mac: starts it at login and again if it stops. Run once: sh mac/install-service.sh
# It starts through a small app because macOS gives access to the home network (Homey, Sonos) app by app, and never
# asks for a bare Python started by launchd (Apple TN3179; measured 2026-12-23: "No route to host").
# Then allow "Bonjour-Hi" in System Settings > Privacy & Security > Local Network, and run this again.
# Logs: mac/data/agent.log. Stop: launchctl bootout gui/$(id -u)/local.bonjour-hi
set -eu
MAC=$(cd "$(dirname "$0")" && pwd)
APP="$HOME/Applications/Bonjour-Hi.app"
PLIST="$HOME/Library/LaunchAgents/local.bonjour-hi.plist"
mkdir -p "$APP/Contents/MacOS" "$MAC/data" "$(dirname "$PLIST")"
cat > "$APP/Contents/Info.plist" <<P
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>local.bonjour-hi</string>
  <key>CFBundleName</key><string>Bonjour-Hi</string>
  <key>CFBundleExecutable</key><string>bonjour-hi</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSUIElement</key><true/>
  <key>NSLocalNetworkUsageDescription</key><string>The voice assistant controls Homey and the Sonos speakers.</string>
</dict></plist>
P
# The app stays the parent of the agent (no exec): macOS then counts the agent's network access as the app's.
clang -x c -o "$APP/Contents/MacOS/bonjour-hi" - <<'C'
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
extern char **environ;
static pid_t child;
static void stop(int s) { kill(child, SIGTERM); }
int main(int argc, char **argv) {
    char *run[] = {"/bin/sh", "agent/start.sh", 0};
    int status = 1;
    if (posix_spawn(&child, run[0], 0, 0, run, environ)) return 1;
    signal(SIGTERM, stop);
    while (waitpid(child, &status, 0) < 0) ;
    return 1;
}
C
codesign -s - -f "$APP"
# registered now, or macOS cannot match the app to its permission and never asks
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP"
cat > "$PLIST" <<P
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>local.bonjour-hi</string>
  <key>AssociatedBundleIdentifiers</key><string>local.bonjour-hi</string>
  <key>WorkingDirectory</key><string>$MAC</string>
  <key>EnvironmentVariables</key><dict><key>PATH</key><string>/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string></dict>
  <key>ProgramArguments</key><array>
    <string>/usr/bin/caffeinate</string><string>-is</string><string>$APP/Contents/MacOS/bonjour-hi</string></array>
  <key>StandardOutPath</key><string>$MAC/data/agent.log</string>
  <key>StandardErrorPath</key><string>$MAC/data/agent.log</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
</dict></plist>
P
open -g -a Ollama  # the memory's embeddings
launchctl bootout "gui/$(id -u)/local.bonjour-hi" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
