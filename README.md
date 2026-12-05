# jarvis-live

A Jarvis built on the Gemini Live API: realtime, interruptible voice chat on your MacBook (step 1), live vision of your screen or a camera (step 2), and action mode (step 3): Jarvis does things on your Mac by voice.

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

Optional: `JARVIS_SEARCH=1` turns on Google Search
grounding for live facts (untested with the Live model, turn it off if the connection fails).

## Action mode (step 3)

```bash
git pull
bash run.sh
```

Actions are on by default (`JARVIS_ACTIONS=0` turns them off). Just ask: "open Spotify", "open youtube.com",
"make a folder called Random in Developer", "what's in my Downloads", "add a reminder to call mom at 6",
"type hello", "press command T", "click the search box" (turn on screen vision first so it can see where to click).

Tools: open apps/URLs/files, run shell commands (zsh), run AppleScript (Calendar, Reminders, Notes, Messages,
Music, Finder, Safari), type text, press keys, click on the screen, read/list/write files.

Safety:
- Risky things are held and Jarvis asks "I'm about to ... Say yes to confirm." That covers rm/mv/sudo/kill,
  git push, installs, curl uploads, ssh/scp, mail, AppleScript that sends/deletes/quits, quitting apps,
  overwriting a file or writing outside your home folder, and clicking Send/Buy/Pay/Post/Delete.
- The program checks your spoken answer itself. The model cannot confirm on its own. A "no", "wait" or
  silence cancels it. Confirmations expire after 90 seconds.
- Stop: say "stop", or press Enter in the terminal (works even while Jarvis is talking). It kills the
  running command and drops anything pending.
- The risk check is a pattern filter, not a sandbox. Do not run Jarvis on a Mac you would not trust it with.

macOS permissions (System Settings > Privacy & Security), for whichever app runs it (Terminal):
- Accessibility: ON. Needed to type, press keys and click.
- Automation: allow Terminal to control System Events, Finder and any app Jarvis drives. macOS asks the first
  time; if you said no, turn it on here.
- Screen & System Audio Recording (for vision) and Microphone, as above.

## Options (env vars)

- `JARVIS_MODEL` default `gemini-4-live`. Live model names change, check
  https://ai.google.dev/gemini-api/docs/live-api/capabilities and override if needed.
- `JARVIS_VOICE` default `Kore`.
- `JARVIS_ACTIONS` `0` turns action mode off.
- `JARVIS_HEADPHONES` `1` full duplex (interruptible), `0` mute mic while speaking. Default: auto-detect.

## Roadmap

1. Voice (this repo)
2. Vision: screen share and webcam frames at about 1 fps (done)
3. Actions: open apps, run commands, type and click, spoken confirmation for risky ones (done)
4. iPhone: Shortcuts and phone camera streamed to the Mac
