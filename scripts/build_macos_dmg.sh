#!/usr/bin/env bash
set -euo pipefail

APP_NAME="Kanade"
BUNDLE_ID="com.clinswarm.kanade"
VERSION="0.3.0"
DMG_NAME="Kanade-v0.3.0-macOS.dmg"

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
cp "$ROOT_DIR/run_native.py" "$APP_SRC_DIR/"
cp "$ROOT_DIR/studio_app.py" "$APP_SRC_DIR/"
cp "$ROOT_DIR/requirements.txt" "$APP_SRC_DIR/"
cp -R "$ROOT_DIR/kernel" "$APP_SRC_DIR/"
cp -R "$ROOT_DIR/plugins" "$APP_SRC_DIR/"
cp -R "$ROOT_DIR/static" "$APP_SRC_DIR/"
mkdir -p "$APP_SRC_DIR/scripts"
cp "$ROOT_DIR/scripts/export_pacemaker_dpo.py" "$APP_SRC_DIR/scripts/"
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
  <string>Kanade</string>
  <key>CFBundleDisplayName</key>
  <string>Kanade</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundleVersion</key>
  <string>30</string>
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
LOG_FILE="$USER_HOME_DIR/logs/studio.log"

mkdir -p "$DATA_DIR" "$(dirname "$LOG_FILE")"
echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Kanade v0.3.0 launching ===" >>"$LOG_FILE"

# Pick best available Python (prefers Python 3.14 per local environment)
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
  osascript -e 'display dialog "未检测到 Python 3，请先安装 Python 3.12+ 后再启动 Kanade。" buttons {"好的"} default button 1 with icon caution'
  exit 1
fi

echo "Selected Python: $PY_BIN" >>"$LOG_FILE"

# Bootstrap isolated venv on first launch
if [ ! -x "$VENV_DIR/bin/python" ]; then
  osascript -e 'display notification "首次启动正在初始化 Kanade 微内核环境（约 20 秒）…" with title "Kanade · 奏"' >/dev/null 2>&1 || true
  "$PY_BIN" -m venv "$VENV_DIR" >>"$LOG_FILE" 2>&1
fi

if ! "$VENV_DIR/bin/python" -c "
import fastapi, uvicorn, httpx, dotenv, pypdf
try:
    import python_multipart
except ImportError:
    import multipart
" >/dev/null 2>&1; then
  osascript -e 'display notification "正在安装 Kanade 运行依赖…" with title "Kanade · 奏"' >/dev/null 2>&1 || true
  "$VENV_DIR/bin/pip" install -q -r "$APP_SRC/requirements.txt" >>"$LOG_FILE" 2>&1
fi

# Install native macOS WKWebView wrapper (pywebview) + Vision OCR once for offline CJK OCR
if ! "$VENV_DIR/bin/python" -c "import webview" >/dev/null 2>&1; then
  osascript -e 'display notification "正在启用 macOS 原生窗口引擎…" with title "Kanade · 奏"' >/dev/null 2>&1 || true
  "$VENV_DIR/bin/pip" install -q pywebview >>"$LOG_FILE" 2>&1 || true
fi
if ! "$VENV_DIR/bin/python" -c "import Vision, Quartz" >/dev/null 2>&1; then
  "$VENV_DIR/bin/pip" install -q pyobjc-framework-Vision pyobjc-framework-Quartz >>"$LOG_FILE" 2>&1 || true
fi

export HELIX_LUMA_USER_DIR="$USER_HOME_DIR"
export HELIX_LUMA_DATA_DIR="$DATA_DIR"
export HELIX_LUMA_LOG_FILE="$LOG_FILE"
export HELIX_LUMA_NO_BROWSER="1"

cd "$APP_SRC"
exec "$VENV_DIR/bin/python" "$APP_SRC/run_native.py" >>"$LOG_FILE" 2>&1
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
  -volname "Kanade v0.3.0" \
  -srcfolder "$STAGING_DIR" \
  -ov -format UDZO \
  "$DIST_DIR/$DMG_NAME"

ls -lh "$DIST_DIR/$DMG_NAME"
echo "==> Done: $DIST_DIR/$DMG_NAME"
