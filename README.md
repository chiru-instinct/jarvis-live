# jarvis-live

A Jarvis built on the Gemini Live API: realtime, interruptible voice chat on your MacBook (step 1), plus live vision of your screen or a camera (step 2).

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

## Vision (step 2)

```bash
git pull
bash run.sh
```

Vision starts OFF. Turn it on or switch by voice: "can you see my screen?", "look at my screen",
"see my cam feed", "use the camera", and "stop looking" to turn it off. `[vision: screen]` prints
when it switches. About 1 frame per second is sent (`JARVIS_FPS`).

Prefer a flag? `bash run.sh --vision screen` (or `camera`, or `off`) sets where it starts, and
`JARVIS_VISION` works too. Voice switching always works either way.

macOS permissions (System Settings > Privacy & Security):
- Screen & System Audio Recording: turn on for Terminal (or iTerm/VS Code, whichever runs this). Quit and reopen Terminal after enabling. Without it the capture shows only your wallpaper.
- Camera: turn on for Terminal (macOS also asks the first time).
- Microphone: turn on for Terminal.

Cameras: `python jarvis.py --list-cameras` (run inside `.venv`) lists indexes. Pick one with
`JARVIS_CAMERA=1 bash run.sh --vision camera`. An iPhone on Continuity Camera appears as an extra camera.
Only the main display is captured. Frames go to Google's Gemini API, so close private windows first.

Jarvis only knows what it can do: talk, answer from general knowledge, and see. It says so when asked for
calendar, reminders, live web or controlling the Mac. Optional: `JARVIS_SEARCH=1` turns on Google Search
grounding for live facts (untested with the Live model, turn it off if the connection fails).

## Options (env vars)

- `JARVIS_MODEL` default `gemini-4-live`. Live model names change, check
  https://ai.google.dev/gemini-api/docs/live-api/capabilities and override if needed.
- `JARVIS_VOICE` default `Kore`.
- `JARVIS_HEADPHONES` `1` full duplex (interruptible), `0` mute mic while speaking. Default: auto-detect.

## Roadmap

1. Voice (this repo)
2. Vision: screen share and webcam frames at about 1 fps (done)
3. Actions: tool calls to open apps, run commands, type and click, with confirmation for risky ones
4. iPhone: Shortcuts and phone camera streamed to the Mac
