#!/usr/bin/env bash
# One command: ./run.sh   (asks for your Gemini API key the first time)
set -e
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Install Python 3 first: brew install python"; exit 1; }
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
if [ -z "$GEMINI_API_KEY" ] && [ -f .env ]; then set -a; . ./.env; set +a; fi
if [ -z "$GEMINI_API_KEY" ]; then
  read -r -p "Paste your Gemini API key (https://aistudio.google.com/apikey): " GEMINI_API_KEY
  echo "GEMINI_API_KEY=$GEMINI_API_KEY" > .env
fi
export GEMINI_API_KEY
exec python jarvis.py "$@"
