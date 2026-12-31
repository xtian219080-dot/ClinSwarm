#!/usr/bin/env bash
set -euo pipefail

APP_NAME="Helix Luma"
BUNDLE_ID="com.clinswarm.helixluma"
VERSION="0.1.0"
DMG_NAME="Helix-Luma-v0.1-macOS.dmg"

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
APP_DIR="$DIST_DIR/${APP_NAME}.app"
CONTENTS_DIR="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
RES_DIR="$CONTENTS_DIR/Resources"
APP_SRC_DIR="$RES_DIR/app"

echo "==> Cleaning previous build..."
rm -rf "$DIST_DIR"
mkdir -p "$MACOS_DIR" "$APP_SRC_DIR"

echo "==> Generating macOS AppIcon.icns..."
ICON_PNG="$DIST_DIR/AppIcon.png"
ICONSET_DIR="$DIST_DIR/AppIcon.iconset"
python3 "$ROOT_DIR/scripts/generate_icon.py" "$ICON_PNG"
mkdir -p "$ICONSET_DIR"
for sz in 16 32 64 128 256 512; do
  sips -z $sz $sz "$ICON_PNG" --out "$ICONSET_DIR/icon_${sz}x${sz}.png" >/dev/null
  dbl=$((sz * 2))
  if [ "$dbl" -le 512 ]; then
    sips -z $dbl $dbl "$ICON_PNG" --out "$ICONSET_DIR/icon_${sz}x${sz}@2x.png" >/dev/null
  fi
done
cp "$ICON_PNG" "$ICONSET_DIR/icon_512x512@2x.png"
iconutil -c icns "$ICONSET_DIR" -o "$RES_DIR/AppIcon.icns"

echo "==> Bundling ClinSwarm microkernel & frontend..."
cp "$ROOT_DIR/run_studio.py" "$APP_SRC_DIR/"
cp "$ROOT_DIR/studio_app.py" "$APP_SRC_DIR/"
cp "$ROOT_DIR/requirements.txt" "$APP_SRC_DIR/"
cp -R "$ROOT_DIR/kernel" "$APP_SRC_DIR/"
cp -R "$ROOT_DIR/plugins" "$APP_SRC_DIR/"
cp -R "$ROOT_DIR/static" "$APP_SRC_DIR/"
find "$APP_SRC_DIR" -name "__pycache__" -type d -exec rm -rf {} +

echo "==> Writing Info.plist..."
cat > "$CONTENTS_DIR/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>zh_CN</string>
  <key>CFBundleExecutable</key>
  <string>helix-luma-launcher</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundleIdentifier</key>
  <string>${BUNDLE_ID}</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>${APP_NAME}</string>
  <key>CFBundleDisplayName</key>
  <string>Helix • Luma</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>12.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

echo "==> Writing macOS launcher executable..."
cat > "$MACOS_DIR/helix-luma-launcher" <<'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail

export PATH="/Library/Frameworks/Python.framework/Versions/3.14/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_SRC="$SCRIPT_DIR/../Resources/app"
USER_HOME_DIR="$HOME/ClinSwarm"
DATA_DIR="$USER_HOME_DIR/data"
VENV_DIR="$HOME/.helix-luma-venv"
LOG_FILE="$HOME/Library/Logs/HelixLuma.log"
URL="http://127.0.0.1:8765"

mkdir -p "$DATA_DIR" "$(dirname "$LOG_FILE")"

open_ui() {
  if [ -d "/Applications/Google Chrome.app" ]; then
    open -na "Google Chrome" --args --app="$URL"
  elif [ -d "/Applications/Microsoft Edge.app" ]; then
    open -na "Microsoft Edge" --args --app="$URL"
  else
    open "$URL"
  fi
}

# If already running on 127.0.0.1:8765, just open the UI immediately
if curl -sf "$URL/api/settings" >/dev/null 2>&1; then
  open_ui
  exit 0
fi

# Pick best available Python (prefers Python 3.14 per ClinSwarm environment)
PY_BIN=""
for cand in \
  "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3.14" \
  "$(command -v python3.14 2>/dev/null || true)" \
  "$(command -v python3 2>/dev/null || true)"; do
  if [ -n "$cand" ] && [ -x "$cand" ]; then
    PY_BIN="$cand"
    break
  fi
done

if [ -z "$PY_BIN" ]; then
  osascript -e 'display dialog "未检测到 Python 3，请先安装 Python 3.12+ 后再启动 Helix • Luma。" buttons {"好的"} default button 1 with icon caution'
  exit 1
fi

# Bootstrap isolated venv on first launch
if [ ! -x "$VENV_DIR/bin/python" ]; then
  osascript -e 'display notification "首次启动正在初始化微内核环境（约 15 秒）…" with title "Helix • Luma"' >/dev/null 2>&1 || true
  "$PY_BIN" -m venv "$VENV_DIR" >>"$LOG_FILE" 2>&1
fi

if ! "$VENV_DIR/bin/python" -c "import fastapi, uvicorn, httpx, dotenv" >/dev/null 2>&1; then
  osascript -e 'display notification "正在安装运行依赖…" with title "Helix • Luma"' >/dev/null 2>&1 || true
  "$VENV_DIR/bin/pip" install -q -r "$APP_SRC/requirements.txt" >>"$LOG_FILE" 2>&1
fi

export HELIX_LUMA_USER_DIR="$USER_HOME_DIR"
export HELIX_LUMA_DATA_DIR="$DATA_DIR"
export HELIX_LUMA_NO_BROWSER="1"

cd "$APP_SRC"

# Wait for FastAPI to come online in a subshell, then open the UI window
(
  for _ in $(seq 1 60); do
    if curl -sf "$URL/api/settings" >/dev/null 2>&1; then
      open_ui
      exit 0
    fi
    sleep 0.25
  done
  osascript -e 'display dialog "Helix • Luma 后端启动超时，请查看日志：~/Library/Logs/HelixLuma.log" buttons {"好的"} default button 1 with icon caution'
) &

# Keep Uvicorn as the foreground .app process so macOS LaunchServices never SIGTERMs it;
# quitting Helix Luma.app from the Dock cleanly stops the server.
exec "$VENV_DIR/bin/python" "$APP_SRC/run_studio.py" >>"$LOG_FILE" 2>&1
LAUNCHER

chmod +x "$MACOS_DIR/helix-luma-launcher"

echo "==> Ad-hoc signing .app bundle..."
codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || true

echo "==> Packaging ${DMG_NAME}..."
STAGING_DIR="$DIST_DIR/dmg-staging"
mkdir -p "$STAGING_DIR"
cp -R "$APP_DIR" "$STAGING_DIR/"
ln -s /Applications "$STAGING_DIR/Applications"

hdiutil create \
  -volname "Helix Luma v0.1" \
  -srcfolder "$STAGING_DIR" \
  -ov -format UDZO \
  "$DIST_DIR/$DMG_NAME"

ls -lh "$DIST_DIR/$DMG_NAME"
echo "==> Done: $DIST_DIR/$DMG_NAME"
