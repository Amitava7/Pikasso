#!/usr/bin/env bash
# Fails if an APK contains known telemetry entry points.
#
# Pikasso promises that nothing leaves the phone. Two dependencies ship
# telemetry that the build removes, and this check makes sure a dependency
# update can never quietly bring it back:
#   - ONNX Runtime Android registers ai.onnxruntime.TelemetryInitializer, a
#     ContentProvider that starts an HTTP telemetry client at launch.
#     app/src/main/AndroidManifest.xml removes it (tools:node="remove").
#   - MediaPipe Tasks uploads usage statistics through Google DataTransport.
#     app/build.gradle excludes that library; no-op classes stand in for it.
#
# Usage: tools/check_apk_privacy.sh path/to/app.apk [more.apk ...]
set -euo pipefail

SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-/opt/android-sdk}}"
BT="$(ls -d "$SDK"/build-tools/* | sort -V | tail -1)"
status=0
for apk in "$@"; do
  echo "== $apk"
  manifest="$("$BT/aapt2" dump xmltree --file AndroidManifest.xml "$apk")"
  for bad in TelemetryInitializer datatransport firebase crashlytics; do
    if grep -qi "$bad" <<<"$manifest"; then
      echo "FAIL: manifest mentions '$bad'"; status=1
    fi
  done
  tmp="$(mktemp -d)"
  unzip -q -o "$apk" 'classes*.dex' -d "$tmp"
  classes="$(for d in "$tmp"/classes*.dex; do "$BT/dexdump" "$d" 2>/dev/null | grep "Class descriptor" ; done)"
  rm -rf "$tmp"
  # The real DataTransport scheduler/uploader must not be linked in (our stubs are fine).
  for bad in 'Lcom/google/android/datatransport/runtime/scheduling' 'Lcom/google/android/datatransport/cct/CctTransportBackend' \
             'Lcom/google/firebase/' 'Lcom/google/android/gms/analytics'; do
    if grep -q "$bad" <<<"$classes"; then
      echo "FAIL: dex contains $bad"; status=1
    fi
  done
  [ "$status" -eq 0 ] && echo "OK: no telemetry entry points"
done
exit $status
