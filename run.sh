#!/usr/bin/env bash
# One command: ./run.sh   (asks for your Gemini API key the first time)
set -e
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Install Python 3 first: brew install python"; exit 1; }
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
# mac-use (https://github.com/entpnomad/mac-use) is the Mac UI-control layer: a local MCP server
# driven through the Accessibility API. Pinned to a reviewed commit. It needs mcp 1.x.
pip install -q "mcp[cli]>=1.12,<2" "mac-use @ git+https://github.com/entpnomad/mac-use@b634ca80cfc262f0d4b591d44c96b123c2b34d6d"
# Optional: cliclick lets mac-use click by coordinates (click_at) and do the last-resort text input.
command -v cliclick >/dev/null || { command -v brew >/dev/null && brew install cliclick || true; }
if [ -z "$GEMINI_API_KEY" ] && [ -f .env ]; then set -a; . ./.env; set +a; fi
if [ -z "$GEMINI_API_KEY" ]; then
  read -r -p "Paste your Gemini API key (https://aistudio.google.com/apikey): " GEMINI_API_KEY
  echo "GEMINI_API_KEY=$GEMINI_API_KEY" > .env
fi
export GEMINI_API_KEY
exec python jarvis.py "$@"
