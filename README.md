# jarvis-live

Step 1 of a Jarvis built on the Gemini Live API: realtime, interruptible voice chat on your MacBook.

## Run

```bash
git clone https://github.com/chiru-instinct/jarvis-live.git
cd jarvis-live
bash run.sh
```

First run creates a venv, installs deps, and asks for your Gemini API key
(free at https://aistudio.google.com/apikey). The key is saved to a git-ignored `.env`.
Allow microphone access for Terminal when macOS asks. With speakers the mic is muted while Jarvis talks (so it can't hear itself). With
headphones (auto-detected, or `JARVIS_HEADPHONES=1`) you can interrupt it mid-sentence.

## Options (env vars)

- `JARVIS_MODEL` default `gemini-4-live`. Live model names change, check
  https://ai.google.dev/gemini-api/docs/live-api/capabilities and override if needed.
- `JARVIS_VOICE` default `Kore`.
- `JARVIS_HEADPHONES` `1` full duplex (interruptible), `0` mute mic while speaking. Default: auto-detect.

## Roadmap

1. Voice (this repo)
2. Vision: screen share and webcam frames at about 1 fps
3. Actions: tool calls to open apps, run commands, type and click, with confirmation for risky ones
4. iPhone: Shortcuts and phone camera streamed to the Mac
