#!/usr/bin/env bash
# Create ~/Applications/DASMind.app: a background launcher that starts the local
# server once (127.0.0.1:${DASMIND_PORT:-8765}) and opens the chat page.
# Stop the server from the page (状态/模型 -> 关闭本地服务) or with `dasmind stop`.
set -euo pipefail
export DASMIND_HOME="${DASMIND_HOME:-$HOME/.dasmind}"
VENV="${DASMIND_VENV:-$DASMIND_HOME/venv}"
MODEL="${DASMIND_MODEL:-bonsai-1.7b}"
PORT="${DASMIND_PORT:-8765}"
APP="${DASMIND_APP_DIR:-$HOME/Applications}/DASMind.app"
[[ -x "$VENV/bin/dasmind" ]] || { echo "run install.sh first ($VENV/bin/dasmind missing)" >&2; exit 1; }

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>DASMind</string>
  <key>CFBundleDisplayName</key><string>DASMind</string>
  <key>CFBundleIdentifier</key><string>io.github.das-agi.dasmind</string>
  <key>CFBundleVersion</key><string>0.1.0</string>
  <key>CFBundleShortVersionString</key><string>0.1.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>DASMind</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>LSUIElement</key><true/>
</dict></plist>
EOF
cat > "$APP/Contents/MacOS/DASMind" <<EOF
#!/bin/bash
export DASMIND_HOME="$DASMIND_HOME"
URL="http://127.0.0.1:$PORT/"
if /usr/bin/curl -fs -o /dev/null "\${URL}api/status"; then /usr/bin/open "\$URL"; exit 0; fi
mkdir -p "\$DASMIND_HOME/logs"
nohup "$VENV/bin/dasmind" serve --model "$MODEL" --port $PORT >> "\$DASMIND_HOME/logs/server.log" 2>&1 &
for i in \$(seq 1 120); do
  if /usr/bin/curl -fs -o /dev/null "\${URL}api/status"; then /usr/bin/open "\$URL"; exit 0; fi
  sleep 0.5
done
/usr/bin/osascript -e "display alert \"DASMind failed to start\" message \"See \$DASMIND_HOME/logs/server.log\""
EOF
chmod +x "$APP/Contents/MacOS/DASMind"
echo "created $APP"
