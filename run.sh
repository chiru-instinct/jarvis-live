#!/usr/bin/env bash
# One command: ./run.sh   (asks for your Gemini API key the first time)
set -e
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Install Python 3 first: brew install python"; exit 1; }
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
# Peekaboo (https://peekaboo.sh) powers reliable UI control. Optional; Jarvis falls back without it.
if ! command -v peekaboo >/dev/null && [ ! -x "$HOME/.jarvis/peekaboo/peekaboo" ]; then
  MACV=$(sw_vers -productVersion 2>/dev/null | cut -d. -f1)
  if [ -n "$MACV" ] && [ "$MACV" -lt 15 ]; then
    echo "[peekaboo] Needs macOS 15 or newer (you have $(sw_vers -productVersion)). Skipping; Jarvis uses the older tools."
  else
    echo "[peekaboo] Installing Peekaboo (no brew needed)..."
    DEST="$HOME/.jarvis/peekaboo"; TMP=$(mktemp -d)
    URL=$(curl -fsSL https://api.github.com/repos/openclaw/Peekaboo/releases/latest \
      | python3 -c "import json,sys; print(next(a['browser_download_url'] for a in json.load(sys.stdin)['assets'] if a['name']=='peekaboo-macos-universal.tar.gz'))" 2>/dev/null)
    [ -n "$URL" ] || URL="https://github.com/openclaw/Peekaboo/releases/download/v4.9.10/peekaboo-macos-universal.tar.gz"
    if curl -fsSL "$URL" -o "$TMP/pk.tgz" && tar xzf "$TMP/pk.tgz" -C "$TMP" \
       && mkdir -p "$DEST" && cp -R "$TMP"/peekaboo-macos-universal/. "$DEST"/ && chmod +x "$DEST/peekaboo"; then
      xattr -dr com.apple.quarantine "$DEST" 2>/dev/null || true
      echo "[peekaboo] Installed $("$DEST/peekaboo" --version 2>&1 | head -1) at $DEST"
    else
      echo "[peekaboo] Direct install failed. Trying brew, then npm..."
      if command -v brew >/dev/null; then brew install openclaw/tap/peekaboo || true; fi
      if ! command -v peekaboo >/dev/null && command -v npm >/dev/null; then npm i -g @steipete/peekaboo || true; fi
      command -v peekaboo >/dev/null || echo "[peekaboo] Not installed; Jarvis uses the older tools."
    fi
    rm -rf "$TMP"
  fi
fi
if [ -z "$GEMINI_API_KEY" ] && [ -f .env ]; then set -a; . ./.env; set +a; fi
if [ -z "$GEMINI_API_KEY" ]; then
  read -r -p "Paste your Gemini API key (https://aistudio.google.com/apikey): " GEMINI_API_KEY
  echo "GEMINI_API_KEY=$GEMINI_API_KEY" > .env
fi
export GEMINI_API_KEY
exec python jarvis.py "$@"
