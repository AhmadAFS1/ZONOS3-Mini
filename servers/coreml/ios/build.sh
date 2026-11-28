#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" != 2 || -z "${ZONOS_SIGNING_IDENTITY:-}" ]]; then
    echo "Usage: ZONOS_SIGNING_IDENTITY=... $0 <output directory> <development provisioning profile>" >&2
    exit 2
fi

source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
dest=$1
profile=$2
bundle_id="${ZONOS_BENCH_BUNDLE_ID:-com.zonos3.codecbench}"
binary=Zonos3CodecBench
app="$dest/$binary.app"
mkdir -p "$app"

sdk=$(xcrun --sdk iphoneos --show-sdk-path)
xcrun --sdk iphoneos swiftc -target arm64-apple-ios18.0 -sdk "$sdk" \
    -parse-as-library -swift-version 5 -O -module-cache-path "$dest/swift-cache" \
    "$source_dir/CodecBench.swift" -o "$app/$binary"

security cms -D -i "$profile" | python3 -c '
import plistlib
import sys
from pathlib import Path
app, bundle_id, binary = sys.argv[1:]
decoded = plistlib.loads(sys.stdin.buffer.read())
settings = decoded["Entitlements"]
team = settings["com.apple.developer.team-identifier"]
requested = team + "." + bundle_id
permitted = settings["application-identifier"]
if permitted != requested and not (permitted.endswith(".*") and requested.startswith(permitted[:-1])):
    raise SystemExit(f"Profile is for {permitted}, cannot sign {requested}")
if not settings.get("get-task-allow"):
    raise SystemExit("Expected a development provisioning profile")
entitlements = {"application-identifier": requested, "com.apple.developer.team-identifier": team,
                "get-task-allow": True}
info = {"CFBundleDevelopmentRegion": "en", "CFBundleExecutable": binary, "CFBundleIdentifier": bundle_id,
        "CFBundlePackageType": "APPL", "CFBundleName": "Zonos Codec Bench", "CFBundleDisplayName": "Zonos Codec Bench",
        "CFBundleShortVersionString": "1.0", "CFBundleVersion": "1", "MinimumOSVersion": "18.0", "UIDeviceFamily": [1],
        "CFBundleSupportedPlatforms": ["iPhoneOS"], "UILaunchScreen": {}}
Path(app, "Info.plist").write_bytes(plistlib.dumps(info))
Path(app).parent.joinpath("Entitlements.plist").write_bytes(plistlib.dumps(entitlements))
' "$app" "$bundle_id" "$binary"
cp "$profile" "$app/embedded.mobileprovision"
codesign --force --sign "$ZONOS_SIGNING_IDENTITY" --entitlements "$dest/Entitlements.plist" "$app"
codesign --verify --strict "$app"
echo "$app"
