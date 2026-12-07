#!/usr/bin/env bash
# One command: ./run.sh   (asks for your Gemini API key the first time)
set -e
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Install Python 3 first: brew install python"; exit 1; }
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
# mac-cua (https://github.com/hyprcat/mac-cua) is the only Mac UI-control path (MCP server,
# cloned to ~/.jarvis/mac-cua). It needs uv, which installs its own Python 3.13+ and deps.
# Without it Jarvis still runs, just without the UI tools.
MACCUA="${JARVIS_MACCUA:-$HOME/.jarvis/mac-cua}"
if ! command -v uv >/dev/null; then
  echo "[mac-cua] Installing uv..."
  if command -v brew >/dev/null; then brew install uv || true; fi
  if ! command -v uv >/dev/null; then curl -fsSL https://astral.sh/uv/install.sh | sh || true; fi
  export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v uv >/dev/null; then
  echo "[mac-cua] uv is missing; UI control tools will be off. Fix with: brew install uv"
else
  if [ ! -d "$MACCUA" ]; then
    echo "[mac-cua] Cloning mac-cua (release branch) into $MACCUA ..."
    git clone --depth 1 --branch release https://github.com/hyprcat/mac-cua.git "$MACCUA" || true
  fi
  if [ -d "$MACCUA" ] && [ ! -d "$MACCUA/.venv" ]; then
    echo "[mac-cua] First-run setup (uv sync, a minute or two) ..."
    (cd "$MACCUA" && uv sync) || echo "[mac-cua] uv sync failed; UI control tools will be off."
  fi
fi
if [ -z "$GEMINI_API_KEY" ] && [ -f .env ]; then set -a; . ./.env; set +a; fi
if [ -z "$GEMINI_API_KEY" ]; then
  read -r -p "Paste your Gemini API key (https://aistudio.google.com/apikey): " GEMINI_API_KEY
  echo "GEMINI_API_KEY=$GEMINI_API_KEY" > .env
fi
export GEMINI_API_KEY
exec python jarvis.py "$@"
