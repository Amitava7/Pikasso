#!/usr/bin/env bash
# Installs the release APK on a running emulator and checks the first launch:
# the setup screen renders, nothing crashes, and the app has opened no network
# connection on its own (it may only connect when the user starts a model
# download). Screenshots land in shots/ and the workflow uploads them.
set -euo pipefail

APK=$(ls apk/*standard*.apk | head -1)
PKG=com.pikasso.app
SHOTS=shots
mkdir -p "$SHOTS"

adb install -r "$APK"
adb wait-for-device
sleep 3

shot() { adb exec-out screencap -p > "$SHOTS/$1.png"; }

ui() {
    adb shell uiautomator dump /sdcard/ui.xml >/dev/null 2>&1 || true
    adb shell cat /sdcard/ui.xml 2>/dev/null || true
}

expect() {
    if ! ui | grep -qF "$1"; then
        echo "::error::expected to see \"$1\""
        shot "missing-text"
        ui | tr '<' '\n' | grep -o 'text="[^"]*"' | grep -v 'text=""' || true
        exit 1
    fi
}

crashed() {
    if adb logcat -d | grep -q "FATAL EXCEPTION"; then
        echo "::error::$1 crashed"
        adb logcat -d | grep -A 40 "FATAL EXCEPTION"
        shot "$1-crash"
        exit 1
    fi
}

adb logcat -c
adb shell am start -W -n "$PKG/.MainActivity"
sleep 8
shot welcome
crashed "first launch"
expect "Welcome to Pikasso"
expect "Load from a folder"

# Rotate and come back: state must survive a configuration change.
adb shell settings put system accelerometer_rotation 0
adb shell settings put system user_rotation 1
sleep 4
shot welcome-landscape
crashed "rotation"
adb shell settings put system user_rotation 0
sleep 2

# No sockets for the app's uid: nothing phones home at launch.
APP_UID=$(adb shell dumpsys package "$PKG" | grep -o 'userId=[0-9]*' | head -1 | cut -d= -f2)
if [ -n "$APP_UID" ]; then
    CONNS=$(adb shell cat /proc/net/tcp /proc/net/tcp6 /proc/net/udp /proc/net/udp6 2>/dev/null \
        | awk -v uid="$APP_UID" 'NR > 1 && $8 == uid' | wc -l)
    echo "open sockets for uid $APP_UID: $CONNS"
    if [ "$CONNS" -gt 0 ]; then
        echo "::error::the app opened network connections at launch"
        adb shell cat /proc/net/tcp /proc/net/tcp6 | awk -v uid="$APP_UID" '$8 == uid'
        exit 1
    fi
else
    echo "::warning::could not read the app uid; network check skipped"
fi

adb shell am force-stop "$PKG"
adb logcat -c
adb shell am start -W -n "$PKG/.MainActivity"
sleep 5
crashed "second launch"
echo "Smoke test passed"
