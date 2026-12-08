#!/bin/zsh
# Builds FishTank.saver (and the tankpreview test harness) into ./build
set -euo pipefail
cd "${0:A:h}"
B=build
SAVER=$B/FishTank.saver
mkdir -p $B

xcrun metal -std=metal3.1 -O2 -c src/Shaders.metal -o $B/Shaders.air
xcrun metallib $B/Shaders.air -o $B/default.metallib

SRC=(src/Math.swift src/Geometry.swift src/Scene.swift src/Sim.swift src/Renderer.swift src/FishTankView.swift)
FLAGS=(-O -swift-version 5 -target arm64-apple-macos14.0 -framework Metal -framework MetalPerformanceShaders
       -framework QuartzCore -framework ScreenSaver -framework AppKit)

rm -rf $SAVER
mkdir -p $SAVER/Contents/MacOS $SAVER/Contents/Resources
swiftc $FLAGS -emit-library -module-name FishTank $SRC -o $SAVER/Contents/MacOS/FishTank
cp $B/default.metallib $SAVER/Contents/Resources/
[[ -f $B/thumbnail.png ]] && cp $B/thumbnail.png $B/thumbnail@2x.png $SAVER/Contents/Resources/ 2>/dev/null || true
cat > $SAVER/Contents/Info.plist <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>CFBundleExecutable</key><string>FishTank</string>
  <key>CFBundleIdentifier</key><string>local.fishtank.saver</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundleName</key><string>Fish Tank</string>
  <key>CFBundleDisplayName</key><string>Fish Tank</string>
  <key>CFBundlePackageType</key><string>BNDL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSPrincipalClass</key><string>FishTankView</string>
</dict>
</plist>
EOF
codesign --force --deep -s - $SAVER

swiftc $FLAGS -module-name TankPreview $SRC harness/main.swift -o $B/tankpreview
echo "built $SAVER and $B/tankpreview"
