#!/usr/bin/env bash
set -euo pipefail

# Inputs are local. Reference audio, signing credentials and models never go into Git.
if [[ $# -ne 5 ]]; then
  echo "Usage: $0 CORVELIS_CHECKOUT FIXTURES_JSON PROFILE BUNDLE_ID BUILD_DIRECTORY" >&2
  exit 64
fi
: "${SIGNING_IDENTITY:?Set SIGNING_IDENTITY to your Apple Development signing identity}"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
checkout="$(cd "$1" && pwd)"
fixtures="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
profile="$(cd "$(dirname "$3")" && pwd)/$(basename "$3")"
identifier="$4"
mkdir -p "$5"
output="$(cd "$5" && pwd)"
profile_plist="$output/profile.plist"
expected=d030c0d7d19e871bf867912c845b1d7a1fd46d2f

if [[ "$(git -C "$checkout" rev-parse HEAD)" != "$expected" ]]; then
  echo "Expected Corvelis/zonos3-mini-ios revision $expected" >&2
  exit 1
fi
if ! git -C "$checkout" diff --quiet "$expected" -- App Native Sources Artifacts; then
  echo 'Restore the pinned Corvelis source and artifact before building.' >&2
  exit 1
fi

app="$output/ZonosBench.app"
framework="$output/Zonos3Local.xcframework/ios-arm64/Zonos3Local.framework"
mkdir -p "$app/Frameworks"
unzip -oq "$checkout/Artifacts/Zonos3Local.xcframework.zip" 'Zonos3Local.xcframework/ios-arm64/*' -d "$output"
ditto "$framework" "$app/Frameworks/Zonos3Local.framework"
cp "$checkout/Sources/Zonos3Kit/Resources/Models.json" "$checkout/Sources/Zonos3Kit/Resources/Languages.json" "$app/"
cp "$checkout/App/Info.plist" "$app/Info.plist"
plutil -replace CFBundleDisplayName -string 'ZONOS3 Bench' "$app/Info.plist"
plutil -replace CFBundleIdentifier -string "$identifier" "$app/Info.plist"
plutil -replace CFBundleExecutable -string ZonosBench "$app/Info.plist"
plutil -insert CFBundleSupportedPlatforms -json '["iPhoneOS"]' "$app/Info.plist"
plutil -insert UIDeviceFamily -json '[1]' "$app/Info.plist"
security cms -D -i "$profile" > "$profile_plist"
python3 - "$fixtures" "$app" "$checkout" "$output" "$profile_plist" "$identifier" <<'PY'
import fnmatch
import hashlib
import json
from pathlib import Path
import plistlib
import shutil
import sys

fixture, app, checkout, output, profile, identifier = sys.argv[1:]
app = Path(app)
output = Path(output)
profile = plistlib.loads(Path(profile).read_bytes())
entitlements = profile["Entitlements"]
team = entitlements["com.apple.developer.team-identifier"]
appid = f"{team}.{identifier}"
if not entitlements.get("get-task-allow") or not fnmatch.fnmatchcase(appid, entitlements["application-identifier"]):
    raise SystemExit(f"Use a development profile permitting {identifier}")
with (output / "entitlements.plist").open("wb") as f:
    plistlib.dump({
        "application-identifier": appid,
        "com.apple.developer.team-identifier": team,
        "get-task-allow": True,
    }, f)

inputs = json.loads(Path(fixture).read_text())
refs = {}
for lang, ref in inputs["references"].items():
    source = Path(ref["wav"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != ref["sha256"]:
        raise SystemExit(f"Reference hash mismatch for {lang}")
    shutil.copyfile(source, app / f"luna-{lang}.wav")
    refs[lang] = ref["sha256"]
cases = [{k: case[k] for k in ("id", "language", "text", "text_sha256")} for case in inputs["cases"]]
for case in cases:
    if hashlib.sha256(case["text"].encode()).hexdigest() != case["text_sha256"]:
        raise SystemExit(f"Text hash mismatch for {case['id']}")
(app / "Cases.json").write_text(json.dumps({"cases": cases, "references": refs}, ensure_ascii=False))

# The upstream 160-character Swift UI limit excludes the long tutor fixtures.
# Keep the C++ runtime's checks. Raise only the Swift convenience limit in our build.
source = Path(checkout) / "Sources/Zonos3Kit/ZonosEngine.swift"
source = source.read_text()
if source.count("textLimit = 160") != 1:
    raise SystemExit("Pinned Swift benchmark limit changed")
(output / "ZonosEngine.swift").write_text(source.replace("textLimit = 160", "textLimit = 2048"))
PY

sdk=$(xcrun --sdk iphoneos --show-sdk-path)
sources=()
for source in "$checkout"/Sources/Zonos3Kit/*.swift; do
  if [[ "$(basename "$source")" != ZonosEngine.swift ]]; then sources+=("$source"); fi
done
xcrun --sdk iphoneos swiftc -D ZONOS3_ENABLED -target arm64-apple-ios18.0 -sdk "$sdk" \
  -parse-as-library -whole-module-optimization -O -swift-version 5 -module-name ZonosBench \
  -module-cache-path "$output/module-cache" -import-objc-header "$checkout/Native/ZonosNative.h" \
  "${sources[@]}" "$output/ZonosEngine.swift" "$here/MetalBench.swift" \
  -F "$(dirname "$framework")" -framework Zonos3Local \
  -framework SwiftUI -framework UIKit -framework AVFoundation -framework Accelerate \
  -Xlinker -rpath -Xlinker @executable_path/Frameworks -o "$app/ZonosBench"

cp "$profile" "$app/embedded.mobileprovision"
codesign --force --sign "$SIGNING_IDENTITY" --timestamp=none "$app/Frameworks/Zonos3Local.framework"
codesign --force --sign "$SIGNING_IDENTITY" --timestamp=none --generate-entitlement-der \
  --entitlements "$output/entitlements.plist" "$app"
codesign --verify --deep --strict "$app"
echo "$app"
