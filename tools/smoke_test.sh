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

adb wait-for-device
# The CI emulator reports "booted" long before its launcher settles, and the
# launcher then shows "isn't responding" over whatever is on screen. Wait for a
# full boot, give it time, and hide system error dialogs (an app crash is still
# caught from logcat below).
adb shell 'while [ "$(getprop sys.boot_completed)" != "1" ]; do sleep 2; done'
adb shell settings put global hide_error_dialogs 1 || true
adb shell input keyevent KEYCODE_WAKEUP || true
adb shell input keyevent KEYCODE_HOME || true
sleep 30
adb install -r "$APK"
sleep 3

shot() { adb exec-out screencap -p > "$SHOTS/$1.png"; }

ui() {
    adb shell uiautomator dump /sdcard/ui.xml >/dev/null 2>&1 || true
    adb shell cat /sdcard/ui.xml 2>/dev/null || true
}

# The CI emulator's own launcher sometimes shows "isn't responding" over the
# app while it is still booting. Tap "Wait" on such a dialog and bring the app back.
dismiss_anr() {
    ui > /tmp/pikasso-ui.xml || true
    grep -qF "isn't responding" /tmp/pikasso-ui.xml || return 0
    local b
    b=$(tr '<' '\n' < /tmp/pikasso-ui.xml | grep 'text="Wait"' | grep -o 'bounds="[^"]*"' | grep -o '[0-9]\+' | tr '\n' ' ' || true)
    set -- $b
    if [ $# -eq 4 ]; then adb shell input tap $(( ($1 + $3) / 2 )) $(( ($2 + $4) / 2 )); else adb shell input keyevent KEYCODE_BACK; fi
    sleep 3
    adb shell am start -n "$PKG/.MainActivity" >/dev/null
    sleep 5
}

expect() {
    local tries=0
    while [ $tries -lt 4 ]; do
        ui > /tmp/pikasso-ui.xml || true
        grep -qF "$1" /tmp/pikasso-ui.xml && return 0
        dismiss_anr
        tries=$((tries + 1))
    done
    if ! ui > /tmp/pikasso-ui.xml || ! grep -qF "$1" /tmp/pikasso-ui.xml; then
        echo "::error::expected to see \"$1\""
        shot "missing-text"
        ui | tr '<' '\n' | grep -o 'text="[^"]*"' | grep -v 'text=""' || true
        exit 1
    fi
}

crashed() {
    if adb logcat -d > /tmp/pikasso-logcat.txt && grep -q "FATAL EXCEPTION" /tmp/pikasso-logcat.txt; then
        echo "::error::$1 crashed"
        grep -A 40 "FATAL EXCEPTION" /tmp/pikasso-logcat.txt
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
# awk, not grep | head: head closing the pipe early fails the pipeline under pipefail.
APP_UID=$(adb shell dumpsys package "$PKG" | awk -F'userId=' 'NF > 1 { split($2, a, /[^0-9]/); print a[1]; exit }' || true)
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
