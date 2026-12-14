#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage="$(mktemp -d)"
app="$stage/Carpaccio Transcriber.app"
res="$app/Contents/Resources"
mkdir -p "$res/assets" "$app/Contents/MacOS" dist
cp setup_mac.sh requirements-mac.txt constraints-mac.txt gui.py api_transcribe.py transcribe_gigaam.py transcribe_whisper.py transcriber_runtime.py check_install.py "$res/"
cp assets/icon.png "$res/assets/"
swiftc -swift-version 5 -target arm64-apple-macos14.0 -O mac/Launcher.swift -o "$app/Contents/MacOS/Carpaccio"
icons="$(mktemp -d)/Carpaccio.iconset"
mkdir "$icons"
for size in 16 32 128 256 512; do
    sips -z "$size" "$size" assets/icon.png --out "$icons/icon_${size}x$size.png" >/dev/null
    double=$((size*2))
    sips -z "$double" "$double" assets/icon.png --out "$icons/icon_${size}x$size@2x.png" >/dev/null
done
iconutil -c icns "$icons" -o "$res/Carpaccio.icns"
cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>Carpaccio</string>
<key>CFBundleIdentifier</key><string>com.github.karpovsergeiai-hash.carpaccio-transcriber</string>
<key>CFBundleName</key><string>Carpaccio Transcriber</string>
<key>CFBundleIconFile</key><string>Carpaccio.icns</string>
<key>CFBundleVersion</key><string>${GITHUB_RUN_NUMBER:-$(date +%s)}.${GITHUB_RUN_ATTEMPT:-1}</string>
<key>CFBundleShortVersionString</key><string>1.6.1</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
EOF
codesign --force --sign - "$app"
codesign --verify --strict "$app"
ln -s /Applications "$stage/Applications"
hdiutil create -quiet -ov -volname "Carpaccio Transcriber" -srcfolder "$stage" -format UDZO "dist/Carpaccio-Transcriber-1.6.1-macOS-arm64.dmg"
