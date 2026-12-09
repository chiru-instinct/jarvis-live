# jarvis-live

A Jarvis built on the Gemini Live API: realtime, interruptible voice chat on your MacBook (step 1), live vision of your screen or a camera (step 2), and action mode (steps 3 to 5): Jarvis does things on your Mac by voice.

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

## Action mode (steps 3 and 4)

```bash
git pull
bash run.sh
```

Actions are on by default (`JARVIS_ACTIONS=0` turns them off). Jarvis just does what you ask, with no
confirmation prompts. Try: "open Spotify", "make a note called Ideas with buy milk", "add eggs to my
Groceries note", "read my Ideas note", "find notes about interview", "open youtube.com in Brave",
"read this page", "click Sign in", "take a screenshot", "volume 30", "notify me done", "switch to Safari",
"scroll down" (page down).

Tools: open apps/URLs/files, shell (zsh), AppleScript, full UI control of any app through mac-use
(read an app's UI, click, type, scroll and more in the background, without touching your cursor or
focus; see the mac-use section below), Apple Notes (create, append, read, find, list), Brave (open, tabs,
switch, close tab, read page, click by text, type into fields, run JavaScript), screenshots (saved to
Desktop), volume, notifications, read/list/write files.

Safety:
- Stop: say "stop", or press Enter in the terminal (works even while Jarvis is talking). It kills the
  running command.
- Want the old safety net back? `JARVIS_CONFIRM=1 bash run.sh` holds risky things (rm/mv/sudo, git push,
  installs, sends, deletes, quitting apps, overwriting files) until you say yes. The program checks your
  spoken answer itself.
- Do not run Jarvis on a Mac you would not trust it with.

Brave: one-time setting, in Brave open View > Developer > Allow JavaScript from Apple Events. Without it,
reading, clicking and typing in pages fail (opening and tabs still work). Use another Chromium browser with
`JARVIS_BROWSER="Google Chrome"`.

macOS permissions (System Settings > Privacy & Security), for whichever app runs it (Terminal):
- Accessibility: ON, for typing, keys, clicks and mouse.
- Automation: allow Terminal to control System Events, Notes, Brave and Finder. macOS asks the first time;
  if you said no, turn it on here.
- Screen & System Audio Recording (vision and screenshots) and Microphone.

## mac-use UI control (step 5)

```bash
git pull
bash run.sh
```

`run.sh` installs [mac-use](https://github.com/entpnomad/mac-use) (pinned to commit b634ca8, MIT) into the
venv. mac-use is a local MCP server that controls any Mac app through the Accessibility API (System Events).
It has no network calls and no telemetry. Jarvis starts it as a child process and uses `get_ui_elements`,
`click_element`, `type_text`, `press_key`, `menu_action`, `fill_form`, `read_element`, `list_windows`,
`activate_app` and `click_at`.

How the loop works: every action is followed by an automatic re-read of the app (`state_after_action`),
failed calls are retried once, a missing app is launched and re-read until its window appears, and the
loop guard pushes Jarvis back to act if a turn ends after only reading. Jarvis may only say a task worked
if it saw proof in the app state. Every call prints a `[mac-use] ...` line.

Permissions (System Settings > Privacy & Security), for the app that runs Jarvis (Terminal):
Accessibility (required for mac-use), Automation (allow Terminal to control System Events when asked),
plus Screen & System Audio Recording and Microphone. Optional: `brew install cliclick` for coordinate clicks.

## Ideas borrowed from atticus-mac

Credit: these ideas come from [atticus-mac](https://github.com/SaarthurR/atticus-mac) (MIT, by SaarthurR). No code
was copied; they are small reimplementations. No telemetry was added.

- Hard block list: sudo, disk erase tools, shutdown/reboot, `rm` on home or system folders, and piping a
  download into a shell are never run, even with confirms off. `JARVIS_UNSAFE=1` turns the block list off.
- Action log: every shell, AppleScript and mac-use action is appended to `~/.jarvis/actions.log` (blocked ones are marked).
- `arrange_windows`: "put Safari on the left and Notes on the right", "maximize Chrome", "center Notes".
- Routines: "save a routine called morning that opens Mail and Calendar", then "run my morning routine".
  Saved in `~/.jarvis/routines.json`; every step goes through the same safety checks.

## Options (env vars)

- `JARVIS_MODEL` default `gemini-4-live`. Live model names change, check
  https://ai.google.dev/gemini-api/docs/live-api/capabilities and override if needed.
- `JARVIS_VOICE` default `Kore`.
- `JARVIS_ACTIONS` `0` turns action mode off.
- `JARVIS_CONFIRM` `1` asks for a spoken yes before risky actions (default off).
- `JARVIS_UNSAFE` `1` disables the hard block list (default off).
- `JARVIS_BROWSER` default `Brave Browser`.
- `JARVIS_HEADPHONES` `1` full duplex (interruptible), `0` mute mic while speaking. Default: auto-detect.

## Roadmap

1. Voice (this repo)
2. Vision: screen share and webcam frames at about 1 fps (done)
3. Actions: open apps, run commands, type and click (done)
4. More control: Notes, Brave, screenshots, volume, notifications, mouse (done)
5. mac-use UI automation (done)
6. iPhone: Shortcuts and phone camera streamed to the Mac
