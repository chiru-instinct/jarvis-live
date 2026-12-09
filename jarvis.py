"""Jarvis steps 1-3: realtime voice + vision + action mode with Gemini Live on your Mac.

Mic -> Gemini Live (16 kHz PCM) -> voice reply (24 kHz PCM) -> speakers.
With speakers, the mic is muted while Jarvis talks (no echo loop). With headphones,
it stays open so you can interrupt. Force with JARVIS_HEADPHONES=1 or 0.

Vision (step 2): starts OFF. Say "can you see my screen?", "see my cam feed" or
"stop looking" to switch it.

Action mode (steps 3-5): Jarvis can open apps and links, run shell commands, run AppleScript,
control any app's UI through mac-use (read its accessibility tree, click, type, press keys, all in
the background without touching the user's cursor or focus), control Apple Notes, drive the
Brave browser (tabs, read, click, type), take screenshots, set volume, show notifications,
and read/write files. No confirmation prompts by default; set JARVIS_CONFIRM=1 to hold risky
actions until you say "yes". Say "stop" (or press Enter in the terminal) to cancel whatever is
running. Turn actions off with JARVIS_ACTIONS=0.
"""
import argparse
import asyncio
import contextlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import sounddevice as sd
from google import genai
from google.genai import types

MODEL = os.environ.get("JARVIS_MODEL", "gemini-4-live")
VOICE = os.environ.get("JARVIS_VOICE", "Kore")
IN_RATE, OUT_RATE, CHUNK = 16000, 24000, 1024
FPS = float(os.environ.get("JARVIS_FPS", "1"))
MAX_SIDE = int(os.environ.get("JARVIS_FRAME_SIDE", "1280"))
SEARCH = os.environ.get("JARVIS_SEARCH") == "1"
ACTIONS_ON = os.environ.get("JARVIS_ACTIONS", "1") != "0"
CONFIRM = os.environ.get("JARVIS_CONFIRM") == "1"  # off by default: Jarvis just does it
BROWSER = os.environ.get("JARVIS_BROWSER", "Brave Browser")
HOME = os.path.expanduser("~")

HEADPHONE_RE = re.compile(r"airpods|headphone|headset|buds|earphone|earbud|beats", re.I)
TAIL = 0.6  # seconds to keep the mic muted after the last speaker sample


def headphones_on() -> bool:
    forced = os.environ.get("JARVIS_HEADPHONES")
    if forced in ("0", "1"):
        return forced == "1"
    try:
        name = sd.query_devices(kind="output")["name"]
    except Exception:
        return False
    return bool(HEADPHONE_RE.search(name))


def build_system(mac_ok: bool = True) -> str:
    can = (
        "You can: talk in real time; answer questions from your general knowledge, which may be "
        "out of date; see the user's Mac screen or a camera when vision is on; and, in action mode, "
        "do things on the user's MacBook with your tools. "
        "VISION: it starts OFF. When the user asks you to see or look at their screen or camera "
        "feed (e.g. 'can you see my screen?', 'see my cam feed'), call set_vision first, then "
        "confirm in a few words. 'stop looking' means set_vision off. "
    )
    if ACTIONS_ON:
        can += (
            "ACTIONS: you control the user's MacBook with tools and just do tasks right away, no "
            "asking permission, then report the result in one short sentence. "
            "For window layout (left/right/split/maximize/center) use arrange_windows. When the user asks "
            "for a saved routine, call run_routine; save one with save_routine only when asked. Some "
            "commands (sudo, disk erase, shutdown, deleting home or system folders) are blocked by the "
            "program; if a tool says blocked, say so plainly and do not try to work around it. "
        )
        if mac_ok:
            can += (
                "For ANY work inside an app's window (buttons, fields, menus, dialogs, lists, Settings, "
                "Finder, Safari, Mail, Notes editing beyond create/append) use the mac-use tools: "
                "get_ui_elements reads the app's controls (role, name, value); click_element presses a "
                "control by name ('button:Start'); type_text, press_key, menu_action and fill_form do the "
                "rest; click_at x,y is the last resort. app_name is the process name (list_windows shows "
                "it, e.g. 'Clock', 'Safari', 'System Settings'). get_ui_elements launches the app if it "
                "is not running. Every action automatically returns state_after_action, the re-read UI. "
                "mac-use brings the app to the front while it works, so just do it. "
            )
        can += (
            "Prefer the specific tools for everything that is not UI control: notes_create, notes_append, "
            "notes_read, notes_find and notes_list for Apple Notes (never script Notes yourself and never "
            "click around in it); browser_open, browser_tabs, browser_switch, browser_close_tab, "
            "browser_read, browser_click, browser_type and browser_js for the Brave browser (read a page "
            "with browser_read, do not guess what is on it); screenshot, set_volume, notify; open_target "
            "to open apps, links and files; run_shell for terminal commands; run_applescript for other Mac "
            "apps (Calendar, Reminders, Messages, Music) and for the few things mac-use cannot do, like "
            "quitting an app or moving a window; read_file, list_dir and write_file for files. "
            "If a tool returns an error, read it, fix the problem and try once more before telling "
            "the user. Never claim you did something unless the tool result says it worked. "
            "VERIFY UI WORK: a click or keypress is not success. After each UI action read the "
            "state_after_action in the result (or call get_ui_elements) and confirm the expected change "
            "is really there, for example a stopwatch shows running time or a Stop button. If you "
            "cannot see the change, try another way (look for the right tab, button or element index "
            "in the list) and say plainly what you could not confirm. Never use run_applescript to "
            "click, press or toggle things inside an app window, and never say a UI task is done "
            "unless you saw proof in the app state. If a control you need is not in the tree, switch to "
            "the right tab or section first (for example Clock opens on World Clock, so click its "
            "Stopwatch tab, then Start), and call get_ui_elements again. "
            "TASK LOOP: a UI task is a loop, never one step. Reading the state is NOT doing the task. "
            "Repeat: get_ui_elements, pick the next control, act on it, read state_after_action, until the "
            "goal itself is visible in the app (for 'start the stopwatch' that means a Stop or Lap "
            "button and a running time, not just the Clock window being open). Do not speak to the "
            "user between steps; speak once at the end. Make as many tool calls as it takes, at least "
            "one action call for any task that asks to start, change, set, press, toggle or type "
            "something. If after about 6 tries you cannot reach the goal, say honestly what you did "
            "and what you could not confirm, never that it worked. "
        )
        if CONFIRM:
            can += (
                "If a tool result says needs_confirmation, say its 'say' text out loud as a short "
                "yes/no question and wait. Only after the user clearly says yes, call confirm_yes. If "
                "they say no, call cancel_pending. Before you click or press a Send, Buy, Pay, Order, "
                "Post or Delete button, call ask_confirmation, ask the user, and proceed only after "
                "confirm_yes returns approved. Never call confirm_yes on your own. "
            )
        can += "If the user says stop, cancel or abort, call stop_all at once. "
    if SEARCH:
        can += " You can also look things up on the web with Google Search."
    cannot = "You cannot remember anything after this session ends. "
    if not ACTIONS_ON:
        cannot += "Action mode is off, so you cannot control the Mac, open apps, click or type. "
    cannot += (
        "If asked for something you cannot do, say so in one short sentence and offer what you can do "
        "instead. Never pretend to have done something. You run on Google's Gemini Live API; you do not "
        "know your exact model version, so say that instead of guessing."
    )
    return (
        "You are Jarvis, a fast, witty, concise personal voice assistant. "
        "Keep answers short and spoken-style. Never use markdown or lists out loud. "
        + can + " " + cannot
    )


class Vision:
    """Grabs one JPEG frame from the screen or a camera. Blocking; run in a thread."""

    def __init__(self, camera_index: int):
        self.mode = "off"
        self.camera_index = camera_index
        self.cam = None

    def _encode(self, img) -> bytes:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=70)
        return buf.getvalue()

    def _screen(self) -> bytes:
        import mss
        from PIL import Image

        with (getattr(mss, "MSS", None) or mss.mss)() as sct:
            shot = sct.grab(sct.monitors[1])  # main display
            img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        return self._encode(img)

    def _open_cam(self):
        import cv2

        cam = cv2.VideoCapture(self.camera_index, cv2.CAP_AVFOUNDATION)
        if not cam.isOpened():
            raise RuntimeError(
                f"Could not open camera {self.camera_index}. Allow Camera for Terminal in "
                "System Settings > Privacy & Security > Camera, or try JARVIS_CAMERA=1."
            )
        for _ in range(5):  # let auto-exposure settle
            cam.read()
        self.cam = cam

    def _camera(self) -> bytes:
        import cv2
        from PIL import Image

        if self.cam is None:
            self._open_cam()
        ok, frame = self.cam.read()
        if not ok:
            raise RuntimeError("Camera returned no frame.")
        return self._encode(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

    def frame(self) -> bytes:
        return self._screen() if self.mode == "screen" else self._camera()

    def set_mode(self, mode: str):
        if mode != "camera":
            self.close()
        self.mode = mode

    def close(self):
        if self.cam is not None:
            self.cam.release()
            self.cam = None


def list_cameras():
    import cv2

    found = []
    for i in range(5):
        cam = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
        if cam.isOpened():
            found.append(i)
        cam.release()
    print("Cameras found at index:", found or "none (check Camera permission for Terminal)")
    print("Pick one with JARVIS_CAMERA=. An iPhone on Continuity Camera shows up as an extra index.")


# ---------------------------------------------------------------- action mode

MAX_OUT = 4000
RISKY_SHELL = re.compile(
    r"\brm\b|\brmdir\b|\bunlink\b|\bsudo\b|\bsu\b|\bmv\b|\bkill(all)?\b|\bpkill\b|\bshutdown\b|\breboot\b"
    r"|\bdiskutil\b|\bdd\b|\bmkfs|\bchmod\b|\bchown\b|\blaunchctl\b|\bdefaults\s+(delete|write)\b"
    r"|\bgit\s+(push|reset|clean|checkout\s+--|rebase)\b|\bbrew\s+(uninstall|remove|install)\b"
    r"|\bpip3?\s+(uninstall|install)\b|\bnpm\s+(uninstall|publish|install\s+-g)\b"
    r"|\bcurl\b.*(-X\s*(POST|PUT|DELETE|PATCH)|\s-d\b|--data|\s-F\b|--form|\s-T\b|--upload)"
    r"|\b(wget|curl)\b.*\|\s*(ba|z)?sh\b|\bscp\b|\bsftp\b|\bssh\b|\brsync\b|\bsendmail\b|\bmail\b|\bmsmtp\b"
    r"|\bnetworksetup\b|\bpmset\b|\bpassword\b|\bsecurity\s+(delete|add)|\btrash\b|\bnewfs\b|\bformat\b"
    r"|\bgh\s+(repo\s+delete|pr\s+merge|release)|\bosascript\b|\bopen\s+-a\s+.*--args|>\s*/(etc|usr|System|Library)\b"
    r"|\beval\b|\bbase64\b.*\|\s*(ba|z)?sh",
    re.I,
)
RISKY_APPLESCRIPT = re.compile(
    r"\bsend\b|\bdelete\b|\bquit\b|\bshut\s*down\b|\brestart\b|\blog\s*out\b|\bempty\b|\bmove\b.*\btrash\b"
    r"|\bdo\s+shell\s+script\b|\bpurchase\b|\bbuy\b|\bsubmit\b|\bpost\b|\bcall\b|\bremove\b|\bmake new outgoing\b",
    re.I,
)
# Ideas from atticus-mac (MIT, https://github.com/SaarthurR/atticus-mac): some commands are never run,
# and every action is written to an ask log you can read afterwards.
UNSAFE = os.environ.get("JARVIS_UNSAFE") == "1"
BLOCKED_SHELL = re.compile(
    r"\bsudo\b|\bsu\s+-|\bdiskutil\s+(erase|zero|secure|partition|apfs\s+delete)|\bdd\b.*\bof=/dev/"
    r"|\bmkfs|\bnewfs\b|\bshutdown\b|\breboot\b|\bhalt\b|:\(\)\s*\{"
    r"|\brm\s+(-\w+\s+)*(/|~|\$HOME|/\*|~/\*|\*)(\s|$)|\brm\s+-\w*[rf]\w*\s+(/Users|/System|/Library|/Applications)\b"
    r"|\b(wget|curl)\b.*\|\s*(ba|z)?sh\b|\bsecurity\s+delete-(generic|internet)-password",
    re.I,
)
LOG_DIR = os.path.join(os.path.expanduser("~"), ".jarvis")
ACTION_LOG = os.path.join(LOG_DIR, "actions.log")
ROUTINES_FILE = os.path.join(LOG_DIR, "routines.json")


def log_action(kind: str, detail: str, outcome: str = ""):
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(ACTION_LOG, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{kind}\t{outcome}\t{detail[:500]}\n")
    except Exception:
        pass


YES_RE = re.compile(r"\b(yes|yeah|yep|yup|confirm|confirmed|go ahead|do it|proceed|sure|okay|ok|correct|affirmative)\b", re.I)
NO_RE = re.compile(r"\b(no|nope|don'?t|do not|cancel|stop|wait|never mind|abort|negative)\b", re.I)

# Notes: html body comes in as argv. Folder/account agnostic (default account).
NOTES_CREATE = """on run argv
  tell application "Notes"
    set n to make new note with properties {body:(item 1 of argv)}
    return name of n
  end tell
end run"""
_FIND_NOTE = """    set q to item 1 of argv
    set hits to (every note whose name is q)
    if (count of hits) = 0 then set hits to (every note whose name contains q)
    if (count of hits) = 0 then error "no note with a title like: " & q
    set n to item 1 of hits
"""
NOTES_APPEND = """on run argv
  tell application "Notes"
""" + _FIND_NOTE + """    set body of n to (body of n) & (item 2 of argv)
    return name of n
  end tell
end run"""
NOTES_READ = """on run argv
  tell application "Notes"
""" + _FIND_NOTE + """    return (name of n) & linefeed & linefeed & (plaintext of n)
  end tell
end run"""
NOTES_FIND = """on run argv
  set q to item 1 of argv
  set out to ""
  tell application "Notes"
    set hits to (every note whose name contains q or plaintext contains q)
    set c to count of hits
    if c > 10 then set c to 10
    repeat with i from 1 to c
      set out to out & (name of item i of hits) & linefeed
    end repeat
    if c = 0 then return "no notes match"
  end tell
  return out
end run"""
NOTES_LIST = """on run argv
  set lim to (item 1 of argv) as integer
  set out to ""
  tell application "Notes"
    set c to count of notes
    if c > lim then set c to lim
    repeat with i from 1 to c
      set out to out & (name of note i) & linefeed
    end repeat
  end tell
  return out
end run"""

# Browser (Chromium-style scripting dictionary; Brave supports it)
BROWSER_JS_AS = """on run argv
  tell application (item 1 of argv)
    if (count of windows) = 0 then error "no browser window is open"
    return (execute (active tab of front window) javascript (item 2 of argv))
  end tell
end run"""
BROWSER_OPEN_AS = """on run argv
  tell application (item 1 of argv)
    activate
    if (count of windows) = 0 then make new window
    if (item 3 of argv) is "1" then
      tell front window to make new tab with properties {URL:(item 2 of argv)}
    else
      set URL of active tab of front window to (item 2 of argv)
    end if
    return "opened " & (item 2 of argv)
  end tell
end run"""
BROWSER_TABS_AS = """on run argv
  set out to ""
  tell application (item 1 of argv)
    if (count of windows) = 0 then return "no browser window is open"
    set i to 0
    repeat with t in tabs of front window
      set i to i + 1
      set out to out & i & ". " & (title of t) & " | " & (URL of t) & linefeed
    end repeat
    set out to out & "active tab: " & (active tab index of front window)
  end tell
  return out
end run"""
BROWSER_SWITCH_AS = """on run argv
  tell application (item 1 of argv)
    activate
    if (count of windows) = 0 then error "no browser window is open"
    set want to (item 2 of argv) as integer
    set sub to item 3 of argv
    if sub is not "" then
      set i to 0
      repeat with t in tabs of front window
        set i to i + 1
        if (title of t) contains sub or (URL of t) contains sub then
          set want to i
          exit repeat
        end if
      end repeat
    end if
    if want < 1 or want > (count of tabs of front window) then error "no such tab"
    set active tab index of front window to want
    return "switched to tab " & want & ": " & (title of active tab of front window)
  end tell
end run"""
BROWSER_CLOSE_AS = """on run argv
  tell application (item 1 of argv)
    if (count of windows) = 0 then error "no browser window is open"
    close active tab of front window
    return "closed the active tab"
  end tell
end run"""
BROWSER_CLICK_JS = """(function(){
  var text = %s, sel = %s, el = null;
  if (sel) { el = document.querySelector(sel); }
  if (!el && text) {
    var want = text.trim().toLowerCase(), best = null, bestLen = 1e9;
    var all = document.querySelectorAll('a,button,input[type=submit],input[type=button],[role=button],[role=link],[role=tab],[role=menuitem],label,summary,li,span,div,h1,h2,h3');
    for (var i = 0; i < all.length; i++) {
      var e = all[i], t = ((e.innerText || e.value || e.getAttribute('aria-label') || '') + '').trim().toLowerCase();
      if (!t || t.indexOf(want) < 0) continue;
      var r = e.getBoundingClientRect(); if (r.width < 2 || r.height < 2) continue;
      if (t === want) { best = e; break; }
      if (t.length < bestLen) { best = e; bestLen = t.length; }
    }
    el = best;
  }
  if (!el) return 'error: nothing matched';
  el.scrollIntoView({block: 'center'}); el.focus && el.focus(); el.click();
  return 'clicked ' + el.tagName.toLowerCase() + ': ' + ((el.innerText || el.value || '') + '').trim().slice(0, 60);
})()"""
BROWSER_TYPE_JS = """(function(){
  var text = %s, sel = %s, submit = %s, el = sel ? document.querySelector(sel) : document.activeElement;
  if (!el || el === document.body) el = document.querySelector('input:not([type=hidden]):not([type=checkbox]):not([type=radio]):not([type=submit]),textarea,[contenteditable=true]');
  if (!el) return 'error: no field found';
  el.scrollIntoView({block: 'center'}); el.focus();
  if (el.isContentEditable) { el.textContent = text; }
  else {
    var proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, text);
  }
  el.dispatchEvent(new Event('input', {bubbles: true})); el.dispatchEvent(new Event('change', {bubbles: true}));
  if (submit) {
    var o = {key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true};
    el.dispatchEvent(new KeyboardEvent('keydown', o)); el.dispatchEvent(new KeyboardEvent('keyup', o));
    if (el.form) { if (el.form.requestSubmit) el.form.requestSubmit(); else el.form.submit(); }
  }
  return 'typed into ' + el.tagName.toLowerCase() + (el.name ? ' ' + el.name : '');
})()"""


def _esc(t: str) -> str:
    return (t or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _html(t: str) -> str:
    """Plain text to Notes HTML: one div per line."""
    lines = (t or "").replace("\r\n", "\n").split("\n")
    return "".join(f"<div>{_esc(l) if l.strip() else '<br>'}</div>" for l in lines)


def _clip(s: str) -> str:
    s = s or ""
    return s if len(s) <= MAX_OUT else s[:MAX_OUT] + f"\n...[cut, {len(s) - MAX_OUT} more chars]"


def _path(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p or ""))


class Actions:
    """Mac actions Gemini can call. Risky ones are parked until the user says yes out loud."""

    def __init__(self):
        self.proc = None
        self.stopped = False
        self.pending = None  # {"say", "fn", "t"}
        self.heard = ""  # what the user said since the pending question was created
        self.lock = threading.Lock()

    # -- user speech feed, used to verify confirmations ourselves
    def hear(self, text: str):
        self.heard += " " + text

    def _park(self, say: str, fn):
        if not CONFIRM:
            return fn()
        self.pending = {"say": say, "fn": fn, "t": time.monotonic()}
        self.heard = ""
        print(f"[needs confirmation: {say}]")
        return {"status": "needs_confirmation", "say": say + " Say yes to confirm."}

    def _run(self, argv, timeout=30, shell_cmd=None):
        """Run a process, track it so stop_all can kill it, return a result dict."""
        self.stopped = False
        try:
            self.proc = subprocess.Popen(
                argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                cwd=HOME, start_new_session=True, stdin=subprocess.DEVNULL,
            )
            try:
                out, _ = self.proc.communicate(timeout=timeout)
                code = self.proc.returncode
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                out, _ = self.proc.communicate()
                return {"error": f"timed out after {timeout}s and was killed", "output": _clip(out)}
        except Exception as e:
            return {"error": str(e)}
        finally:
            self.proc = None
        if self.stopped:
            return {"error": "stopped by the user", "output": _clip(out)}
        if code != 0:
            return {"error": f"exit code {code}", "output": _clip(out)}
        return {"status": "ok", "output": _clip(out)}

    # -- tools
    def open_target(self, target: str):
        t = (target or "").strip()
        if not t:
            return {"error": "empty target"}
        if re.match(r"^[a-z][a-z0-9+.-]*://", t, re.I) or re.match(r"^(www\.)?[\w-]+(\.[\w-]+)+(/\S*)?$", t):
            if not re.match(r"^[a-z][a-z0-9+.-]*://", t, re.I):
                t = "https://" + t
            return self._run(["open", t], 15)
        if t.startswith(("/", "~")):
            return self._run(["open", _path(t)], 15)
        return self._run(["open", "-a", t], 15)

    def run_shell(self, command: str, timeout: int = 30):
        cmd = (command or "").strip()
        if not cmd:
            return {"error": "empty command"}
        timeout = max(1, min(int(timeout or 30), 120))
        argv = ["/bin/zsh", "-c", cmd]
        if not UNSAFE and BLOCKED_SHELL.search(cmd):
            log_action("shell", cmd, "BLOCKED")
            print(f"[blocked: {cmd[:120]}]")
            return {"error": "blocked: this command is never run (sudo, disk tools, shutdown, deleting home or "
                             "system folders, piping downloads into a shell). Tell the user plainly and offer a safer way."}
        log_action("shell", cmd)
        if RISKY_SHELL.search(cmd):
            return self._park(f"I'm about to run this command: {cmd[:200]}.", lambda: self._run(argv, timeout))
        print(f"[shell: {cmd[:120]}]")
        return self._run(argv, timeout)

    def run_applescript(self, script: str):
        s = (script or "").strip()
        if not s:
            return {"error": "empty script"}
        argv = ["osascript", "-e", s]
        if not UNSAFE:
            m = re.search(r'do shell script\s+"([^"]*)"', s, re.I)
            if m and BLOCKED_SHELL.search(m.group(1)):
                log_action("applescript", s, "BLOCKED")
                return {"error": "blocked: that shell command inside AppleScript is never run."}
        log_action("applescript", s)
        if RISKY_APPLESCRIPT.search(s):
            return self._park(f"I'm about to run an AppleScript that may send, delete or quit something: {s[:200]}.",
                              lambda: self._run(argv, 30))
        print("[applescript]")
        return self._run(argv, 30)

    # ---- window arrangement (idea from atticus-mac)
    def arrange_windows(self, layout: str, app_name: str = "", other_app: str = ""):
        """layout: left, right, top, bottom, maximize, center, or split (app_name left, other_app right)."""
        layout = (layout or "").lower().strip()
        if layout not in ("left", "right", "top", "bottom", "maximize", "center", "split"):
            return {"error": "layout must be left, right, top, bottom, maximize, center or split"}
        r = self._run(["osascript", "-e", 'tell application "Finder" to get bounds of window of desktop'], 10)
        try:
            x0, y0, x1, y1 = [int(v) for v in r["output"].strip().split(",")]
        except Exception:
            return {"error": "could not read the screen size", "detail": r}
        top = y0 + 25  # keep clear of the menu bar
        W, H = x1 - x0, y1 - top
        boxes = {
            "left": (x0, top, x0 + W // 2, y1), "right": (x0 + W // 2, top, x1, y1),
            "top": (x0, top, x1, top + H // 2), "bottom": (x0, top + H // 2, x1, y1),
            "maximize": (x0, top, x1, y1),
            "center": (x0 + W // 6, top + H // 8, x1 - W // 6, y1 - H // 8),
        }

        def place(app, box):
            if not app:
                return {"error": "app_name is required"}
            a = app.replace('"', "")
            scr = ('tell application "System Events" to tell process "%s" to set position of window 1 to {%d, %d}\n'
                   'tell application "System Events" to tell process "%s" to set size of window 1 to {%d, %d}'
                   % (a, box[0], box[1], a, box[2] - box[0], box[3] - box[1]))
            return self._run(["osascript", "-e", scr], 15)

        log_action("arrange", f"{layout} {app_name} {other_app}")
        if layout == "split":
            r1 = place(app_name, boxes["left"])
            r2 = place(other_app, boxes["right"])
            return {"left": r1, "right": r2}
        return place(app_name, boxes[layout])

    # ---- routines: saved shell steps that replay without the model re-planning (idea from atticus-mac)
    def _routines(self):
        try:
            with open(ROUTINES_FILE) as f:
                return json.load(f)
        except Exception:
            return {}

    def save_routine(self, name: str, steps: str):
        """steps: shell commands, one per line."""
        name = (name or "").strip().lower()
        lines = [l.strip() for l in (steps or "").splitlines() if l.strip()]
        if not name or not lines:
            return {"error": "need a name and at least one step"}
        if not UNSAFE and any(BLOCKED_SHELL.search(l) for l in lines):
            return {"error": "blocked: a step contains a command that is never run"}
        data = self._routines()
        data[name] = lines
        os.makedirs(LOG_DIR, exist_ok=True)
        with open(ROUTINES_FILE, "w") as f:
            json.dump(data, f, indent=2)
        log_action("routine-save", name)
        return {"status": "saved", "name": name, "steps": len(lines)}

    def list_routines(self):
        return {"routines": {k: len(v) for k, v in self._routines().items()}}

    def run_routine(self, name: str):
        steps = self._routines().get((name or "").strip().lower())
        if not steps:
            return {"error": f"no routine called {name}", "known": list(self._routines())}
        log_action("routine-run", name)
        results = []
        for st in steps:
            r = self.run_shell(st)  # same safety checks as any shell call
            results.append({"step": st[:80], "result": r.get("status") or r.get("error")})
            if "error" in r or r.get("status") == "needs_confirmation":
                break
        return {"routine": name, "results": results}

    # ---- screenshot, volume, notifications
    def screenshot(self, path: str = ""):
        p = _path(path) if path else os.path.join(HOME, "Desktop", time.strftime("Screenshot %Y-%m-%d at %H.%M.%S.png"))
        if not p.lower().endswith((".png", ".jpg", ".jpeg")):
            p += ".png"
        os.makedirs(os.path.dirname(p), exist_ok=True)
        r = self._run(["/usr/sbin/screencapture", "-x", p], 20)
        if r.get("status") == "ok":
            if not os.path.exists(p):
                return {"error": "no file was written. Allow Screen Recording for Terminal in System Settings."}
            r["path"] = p
        return r

    def set_volume(self, level: float = -1, mute: str = ""):
        steps = []
        if mute in ("mute", "unmute"):
            steps.append(f"set volume output muted {'true' if mute == 'mute' else 'false'}")
        try:
            lv = float(level)
        except Exception:
            lv = -1
        if lv >= 0:
            steps.append(f"set volume output volume {int(max(0, min(100, lv)))}")
            if mute != "mute":
                steps.append("set volume output muted false")
        argv = ["osascript"]
        for st in steps:
            argv += ["-e", st]
        argv += ["-e", "return (output volume of (get volume settings) as text) & (if output muted of "
                 "(get volume settings) then \" muted\" else \"\")"]
        r = self._run(argv, 15)
        if r.get("status") == "ok":
            r["volume"] = (r.get("output") or "").strip()
        return r

    def notify(self, message: str, title: str = "Jarvis"):
        return self._run(["osascript", "-e", "on run argv", "-e",
                          "display notification (item 1 of argv) with title (item 2 of argv)", "-e", "end run",
                          message or "", title or "Jarvis"], 15)

    # ---- Apple Notes (text goes in as argv, so quotes and newlines are safe)
    def _notes(self, script: str, *args, timeout=60):
        r = self._run(["osascript", "-e", script, *args], timeout)
        if r.get("error") and "not allowed" in (r.get("output") or "").lower():
            r["hint"] = "Allow Terminal to control Notes: System Settings > Privacy & Security > Automation."
        return r

    def notes_create(self, title: str, body: str = ""):
        t = (title or "").strip()
        if not t and not body:
            return {"error": "give a title or body"}
        html = f"<h1>{_esc(t)}</h1>" + _html(body) if t else _html(body)
        r = self._notes(NOTES_CREATE, html)
        if r.get("status") == "ok":
            r["note"] = "created: " + (r.get("output") or "").strip()
        return r

    def notes_append(self, title: str, text: str):
        if not (title or "").strip():
            return {"error": "which note? give its title (use notes_find if unsure)"}
        r = self._notes(NOTES_APPEND, title.strip(), _html(text))
        if r.get("status") == "ok":
            r["note"] = "appended to: " + (r.get("output") or "").strip()
        return r

    def notes_read(self, title: str):
        if not (title or "").strip():
            return {"error": "which note? give its title (use notes_find if unsure)"}
        return self._notes(NOTES_READ, title.strip())

    def notes_find(self, query: str):
        if not (query or "").strip():
            return {"error": "empty query"}
        return self._notes(NOTES_FIND, query.strip())

    def notes_list(self, limit: float = 15):
        return self._notes(NOTES_LIST, str(int(max(1, min(50, float(limit or 15))))))

    # ---- Brave (or JARVIS_BROWSER) via AppleScript. Needs Brave > View > Developer >
    # "Allow JavaScript from Apple Events" for read/click/type/js.
    def _browser_js(self, code: str):
        r = self._run(["osascript", "-e", BROWSER_JS_AS, BROWSER, code], 40)
        out = r.get("output") or ""
        if r.get("error") and "javascript" in out.lower() and "apple events" in out.lower():
            r["hint"] = ("In Brave open the View menu > Developer > Allow JavaScript from Apple Events, "
                         "then try again.")
        return r

    def browser_open(self, url: str, new_tab: bool = True):
        u = (url or "").strip()
        if not u:
            return {"error": "empty url"}
        if not re.match(r"^[a-z][a-z0-9+.-]*:", u, re.I):
            u = "https://" + u
        return self._run(["osascript", "-e", BROWSER_OPEN_AS, BROWSER, u, "1" if new_tab else "0"], 30)

    def browser_tabs(self):
        return self._run(["osascript", "-e", BROWSER_TABS_AS, BROWSER], 20)

    def browser_switch(self, index: float = 0, title_contains: str = ""):
        return self._run(["osascript", "-e", BROWSER_SWITCH_AS, BROWSER, str(int(index or 0)),
                          title_contains or ""], 20)

    def browser_close_tab(self):
        return self._run(["osascript", "-e", BROWSER_CLOSE_AS, BROWSER], 15)

    def browser_read(self, max_chars: float = 3500):
        n = int(max(200, min(8000, float(max_chars or 3500))))
        return self._browser_js("JSON.stringify({title: document.title, url: location.href, text: "
                                f"(document.body ? document.body.innerText : '').replace(/\\n{{3,}}/g, '\\n\\n').slice(0, {n})}})")

    def browser_click(self, text: str = "", selector: str = ""):
        if not (text or selector):
            return {"error": "give the visible text of the thing to click, or a CSS selector"}
        return self._browser_js(BROWSER_CLICK_JS % (json.dumps(text or ""), json.dumps(selector or "")))

    def browser_type(self, text: str, selector: str = "", submit: bool = False):
        return self._browser_js(BROWSER_TYPE_JS % (json.dumps(text or ""), json.dumps(selector or ""),
                                                   "true" if submit else "false"))

    def browser_js(self, code: str):
        if not (code or "").strip():
            return {"error": "empty code"}
        return self._browser_js("(function(){var r=(function(){" + code + "})(); "
                                "return typeof r==='string'?r:JSON.stringify(r)})()")

    def read_file(self, path: str):
        p = _path(path)
        try:
            with open(p, "r", errors="replace") as f:
                return {"status": "ok", "content": _clip(f.read(MAX_OUT + 1))}
        except Exception as e:
            return {"error": str(e)}

    def list_dir(self, path: str = "~"):
        p = _path(path)
        try:
            names = sorted(os.listdir(p))
            names = [n + ("/" if os.path.isdir(os.path.join(p, n)) else "") for n in names if not n.startswith(".")]
            return {"status": "ok", "path": p, "items": names[:200], "total": len(names)}
        except Exception as e:
            return {"error": str(e)}

    def write_file(self, path: str, content: str, append: bool = False):
        p = _path(path)

        def do():
            try:
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "a" if append else "w") as f:
                    f.write(content or "")
                return {"status": "ok", "path": p, "bytes": len((content or "").encode())}
            except Exception as e:
                return {"error": str(e)}

        outside = not (p == HOME or p.startswith(HOME + os.sep))
        if outside or (os.path.exists(p) and not append):
            why = "outside your home folder" if outside else "it will replace an existing file"
            return self._park(f"I'm about to write {p}, {why}.", do)
        print(f"[write {p}]")
        return do()

    def ask_confirmation(self, summary: str):
        return self._park(f"I'm about to {summary}.", lambda: {"status": "approved"})

    def confirm_yes(self):
        pend = self.pending
        if not pend:
            return {"error": "nothing is waiting for confirmation"}
        if time.monotonic() - pend["t"] > 90:
            self.pending = None
            return {"error": "that confirmation expired; ask again"}
        said = " ".join(self.heard.split())
        if not said:
            return {"error": "I have not heard the user's answer yet. Ask them to say yes or no."}
        if NO_RE.search(said) or not YES_RE.search(said):
            return {"error": f"the user did not clearly say yes. Do not proceed. Ask again or cancel."}
        self.pending = None
        print("[confirmed by voice]")
        res = pend["fn"]()
        if res.get("status") == "approved":
            res["note"] = "approved by the user; go ahead with the action now"
        return res

    def cancel_pending(self):
        self.pending = None
        return {"status": "cancelled"}

    def stop_all(self):
        self.stopped = True
        self.pending = None
        p = self.proc
        if p is not None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
        print("[stopped]")
        return {"status": "stopped", "note": "everything cancelled; tell the user briefly"}


# ---------------------------------------------------------------- mac-use UI control
# mac-use (https://github.com/entpnomad/mac-use, pinned in requirements.txt) is an MCP stdio server
# that reads and drives any Mac app through the Accessibility API (System Events). It runs as a
# local child process of Jarvis (python -m mac_use). Jarvis wraps it in an observe/act/verify
# loop: every action is followed by an automatic re-read of the app, failures are retried, and
# the model is told the result in plain words.
MACUSE_OBSERVE = {"list_windows", "get_ui_elements", "read_element"}
MACUSE_ACTIONS = {"click_element", "type_text", "press_key", "menu_action", "fill_form",
                  "click_at", "activate_app"}
MACUSE_TOOLS = MACUSE_OBSERVE | MACUSE_ACTIONS
MACUSE_MAX = 24000  # UI trees are big; the generic 4000 cut off buttons below the fold
VERIFY_ROLES = ("AXButton,AXStaticText,AXTextField,AXTextArea,AXCheckBox,AXRadioButton,AXPopUpButton,"
                "AXSlider,AXTab,AXMenuItem,AXSwitch,AXComboBox")


def _clip_ui(s: str) -> str:
    s = s or ""
    return s if len(s) <= MACUSE_MAX else s[:MACUSE_MAX] + f"\n...[cut, {len(s) - MACUSE_MAX} more chars]"


class MacUse:
    """Async bridge to the mac-use MCP stdio server. One call at a time, retries, restart on crash."""

    def __init__(self):
        self._stack = None
        self._session = None
        self._lock = asyncio.Lock()
        self.closing = False  # set on Ctrl+C / shutdown so a dead server is not restarted
        self.last_app = ""

    async def start(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        self._stack = contextlib.AsyncExitStack()
        params = StdioServerParameters(command=sys.executable, args=["-m", "mac_use"])
        read, write = await self._stack.enter_async_context(stdio_client(params))
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        await asyncio.wait_for(self._session.initialize(), timeout=60)
        print("[mac-use] MCP server running")

    async def _raw(self, name: str, args: dict):
        """One MCP call; restarts the server once if the connection died. Returns (text, is_error)."""
        try:
            if self._session is None:
                await self.start()
            res = await asyncio.wait_for(self._session.call_tool(name, args), timeout=75)
        except Exception as e:
            if self.closing:
                return f"mac-use {name} stopped (shutting down)", True
            print(f"[mac-use] {name} failed ({e!r}); restarting server once")
            await self.close()
            try:
                await asyncio.wait_for(self.start(), timeout=60)
                res = await asyncio.wait_for(self._session.call_tool(name, args), timeout=75)
            except Exception as e2:
                return f"mac-use {name} failed: {e2!r}", True
        text = "\n".join(b.text for b in res.content if getattr(b, "type", None) == "text" and b.text)
        bad = bool(res.isError) or text.strip().upper().startswith("ERROR")
        return text, bad

    async def _retry(self, name: str, args: dict, tries: int = 2):
        text, bad = await self._raw(name, args)
        for i in range(tries - 1):
            if not bad or self.closing:
                break
            print(f"[mac-use] {name} error, retrying: {text[:120]!r}")
            await asyncio.sleep(1.0)
            text, bad = await self._raw(name, args)
        return text, bad

    @staticmethod
    def _weak(text: str) -> bool:
        t = (text or "").strip().lower()
        return len(t) < 20 or t.startswith("no ") or "no matching elements" in t or "no ui elements" in t

    async def read_app(self, app: str, window_index: int = 1, filtered: bool = True):
        """Read an app's UI. Launches the app if needed and waits for its window."""
        args = {"app_name": app, "window_index": window_index}
        if filtered:
            args["filter_roles"] = VERIFY_ROLES
            args["max_depth"] = 8
        text, bad = await self._retry("get_ui_elements", args)
        for i in range(5):
            if not (bad or self._weak(text)) or self.closing:
                break
            if i == 0:
                # not running or no window yet: launch it, then keep re-reading
                await asyncio.to_thread(subprocess.run, ["open", "-a", app], capture_output=True)
            print(f"[mac-use] {app}: window not ready, re-reading ({i + 1}/5)")
            await asyncio.sleep(1.5)
            text, bad = await self._raw("get_ui_elements", args)
        if (bad or self._weak(text)) and filtered:
            text2, bad2 = await self._raw("get_ui_elements", {"app_name": app, "window_index": window_index})
            if not bad2 and not self._weak(text2):
                return text2, False
        return text, bad or self._weak(text)

    async def call(self, name: str, args: dict) -> dict:
        if name in MACUSE_ACTIONS:
            log_action("mac-use", f"{name} {json.dumps(args)[:300]}")
        async with self._lock:
            app = args.get("app_name") or self.last_app
            if args.get("app_name"):
                self.last_app = args["app_name"]
            if name == "get_ui_elements":
                text, bad = await self.read_app(app, int(args.get("window_index") or 1),
                                                filtered=True)
                print(f"[mac-use] get_ui_elements {app} done")
                if bad:
                    return {"error": _clip_ui(text) or "could not read the app's UI",
                            "note": "Nothing is confirmed. Try activate_app / open_target, then read again."}
                return {"status": "ok", "result": _clip_ui(text),
                        "next_step": "This only READ the app. If the goal is not already visible in this "
                                     "list, do not talk: act now (click_element, type_text, press_key, "
                                     "menu_action), then check state_after_action."}
            if name == "fill_form" and isinstance(args.get("fields"), str):
                try:
                    args = dict(args, fields=json.loads(args["fields"]))
                except ValueError:
                    return {"error": "fields must be a JSON object string"}
            text, bad = await self._retry(name, args)
            print(f"[mac-use] {name} {'FAILED' if bad else 'done'}")
            if bad:
                return {"error": _clip_ui(text) or f"mac-use {name} failed",
                        "note": "The action did NOT happen. Read the app again, fix the target "
                                "(exact button name or path from the list) and retry."}
            out = {"status": "ok", "result": _clip_ui(text) or "done"}
            if name in MACUSE_ACTIONS and app and name != "activate_app":
                await asyncio.sleep(0.8)
                after, aerr = await self.read_app(app)
                print(f"[mac-use] auto re-read {app} after {name}")
                out["state_after_action"] = _clip_ui(after)
                out["note"] = ("state_after_action is the fresh UI after your action. Check it shows the "
                               "expected change. If the goal is not visible yet, do the next action now "
                               "(do not talk yet). Only say it worked if you can name what you saw.")
            return out

    async def close(self):
        stack, self._stack, self._session = self._stack, None, None
        if stack is not None:
            try:
                await stack.aclose()
            except Exception:
                pass


def _fn(name, desc, props=None, required=None):
    return types.FunctionDeclaration(
        name=name, description=desc,
        parameters=types.Schema(type="OBJECT", properties=props or {}, required=required or []) if props else None,
    )


S, N, B = "STRING", "NUMBER", "BOOLEAN"
ACTION_TOOL = types.Tool(function_declarations=[
    _fn("open_target", "Open an app by name (e.g. 'Safari', 'Spotify'), a URL, or a file/folder path.",
        {"target": types.Schema(type=S)}, ["target"]),
    _fn("run_shell", "Run a zsh command on the Mac in the home folder and return its output. Use for files, "
        "git, scripts, curl, system info. Destructive commands are held for the user's spoken yes.",
        {"command": types.Schema(type=S), "timeout": types.Schema(type=N)}, ["command"]),
    _fn("run_applescript", "Run AppleScript to drive Mac apps (Calendar, Reminders, Notes, Messages, Music, "
        "Finder, Safari, volume, etc.). Sending or deleting is held for the user's spoken yes.",
        {"script": types.Schema(type=S)}, ["script"]),
    _fn("notes_create", "Create a new Apple Notes note. Use this, not AppleScript, for any new note.",
        {"title": types.Schema(type=S), "body": types.Schema(type=S)}, ["title"]),
    _fn("notes_append", "Add text to the end of an existing Apple Notes note, found by (part of) its title.",
        {"title": types.Schema(type=S), "text": types.Schema(type=S)}, ["title", "text"]),
    _fn("notes_read", "Read the text of an Apple Notes note, found by (part of) its title.",
        {"title": types.Schema(type=S)}, ["title"]),
    _fn("notes_find", "Search Apple Notes by words in the title or body; returns matching titles.",
        {"query": types.Schema(type=S)}, ["query"]),
    _fn("notes_list", "List the most recent Apple Notes titles.", {"limit": types.Schema(type=N)}),
    _fn("browser_open", "Open a URL in Brave (new tab by default).",
        {"url": types.Schema(type=S), "new_tab": types.Schema(type=B)}, ["url"]),
    _fn("browser_tabs", "List Brave's tabs in the front window (number, title, URL)."),
    _fn("browser_switch", "Switch Brave to a tab by number, or by words in its title or URL.",
        {"index": types.Schema(type=N), "title_contains": types.Schema(type=S)}),
    _fn("browser_close_tab", "Close the active Brave tab."),
    _fn("browser_read", "Read the active Brave page: title, URL and visible text.",
        {"max_chars": types.Schema(type=N)}),
    _fn("browser_click", "Click something in the active Brave page by its visible text (or a CSS selector).",
        {"text": types.Schema(type=S), "selector": types.Schema(type=S)}),
    _fn("browser_type", "Type text into a field in the active Brave page (CSS selector, or the focused/first "
        "field). submit presses Enter.",
        {"text": types.Schema(type=S), "selector": types.Schema(type=S), "submit": types.Schema(type=B)}, ["text"]),
    _fn("browser_js", "Run JavaScript in the active Brave page; the code body should return a value.",
        {"code": types.Schema(type=S)}, ["code"]),
    _fn("screenshot", "Take a screenshot of the whole screen and save it (default: Desktop).",
        {"path": types.Schema(type=S)}),
    _fn("set_volume", "Set output volume 0-100, and/or mute or unmute. Call with no arguments to read it.",
        {"level": types.Schema(type=N), "mute": types.Schema(type=S, enum=["mute", "unmute"])}),
    _fn("notify", "Show a macOS notification.",
        {"message": types.Schema(type=S), "title": types.Schema(type=S)}, ["message"]),
    _fn("arrange_windows", "Arrange app windows. layout: left, right, top, bottom, maximize, center, or split "
        "(app_name on the left half, other_app on the right half).",
        {"layout": types.Schema(type=S), "app_name": types.Schema(type=S), "other_app": types.Schema(type=S)},
        ["layout", "app_name"]),
    _fn("save_routine", "Save a named routine of shell commands (one per line) the user wants to repeat, e.g. "
        "'morning' opens their usual apps. Only when the user asks to save it.",
        {"name": types.Schema(type=S), "steps": types.Schema(type=S)}, ["name", "steps"]),
    _fn("run_routine", "Run a saved routine by name. Prefer this over re-planning when the user asks for one.",
        {"name": types.Schema(type=S)}, ["name"]),
    _fn("list_routines", "List saved routines."),
    _fn("read_file", "Read a text file.", {"path": types.Schema(type=S)}, ["path"]),
    _fn("list_dir", "List the files in a folder.", {"path": types.Schema(type=S)}, ["path"]),
    _fn("write_file", "Write or append text to a file. Replacing an existing file or writing outside the "
        "home folder is held for the user's spoken yes.",
        {"path": types.Schema(type=S), "content": types.Schema(type=S), "append": types.Schema(type=B)},
        ["path", "content"]),
])
I = "INTEGER"
MAC_TOOL = types.Tool(function_declarations=[
    _fn("list_windows", "MAC-USE: list every visible app window: process name, window index, title. "
        "Use the process name as app_name in the other UI tools."),
    _fn("get_ui_elements", "MAC-USE: read an app's UI as a list of controls (role, name, value). Launches the "
        "app if it is not running. Call this first, and again whenever you need to see the current state. "
        "app_name is the process name, e.g. 'Clock', 'Safari', 'System Settings'.",
        {"app_name": types.Schema(type=S), "window_index": types.Schema(type=I),
         "max_depth": types.Schema(type=I), "filter_roles": types.Schema(type=S)}, ["app_name"]),
    _fn("click_element", "MAC-USE: click a control by name. element_description is 'button:Start' style "
        "(role word, colon, part of the control's name as shown by get_ui_elements), or a full path like "
        "'button 1 of group 2 of window 1'. Roles: button, checkbox, radio button, tab group, menu item.",
        {"app_name": types.Schema(type=S), "element_description": types.Schema(type=S)},
        ["app_name", "element_description"]),
    _fn("type_text", "MAC-USE: type text into a text field of an app. field_name is the field's name from "
        "get_ui_elements (leave empty for the focused field).",
        {"app_name": types.Schema(type=S), "text": types.Schema(type=S), "field_name": types.Schema(type=S)},
        ["app_name", "text"]),
    _fn("read_element", "MAC-USE: read the value of one control (text field, label, checkbox).",
        {"app_name": types.Schema(type=S), "element_description": types.Schema(type=S)},
        ["app_name", "element_description"]),
    _fn("activate_app", "MAC-USE: bring an already running app to the front.",
        {"app_name": types.Schema(type=S)}, ["app_name"]),
    _fn("press_key", "MAC-USE: press a key or shortcut in the front app. key: 'return', 'tab', 'escape', "
        "'space', 'delete', arrow names like 'down arrow', 'f1'..'f12', or a character like 'c'. "
        "modifiers: comma list of command, shift, option, control (e.g. 'command' with key 'c').",
        {"key": types.Schema(type=S), "modifiers": types.Schema(type=S), "app_name": types.Schema(type=S)},
        ["key"]),
    _fn("menu_action", "MAC-USE: click a menu bar item, path separated by ' > ', e.g. 'File > New Note'.",
        {"app_name": types.Schema(type=S), "menu_path": types.Schema(type=S)}, ["app_name", "menu_path"]),
    _fn("fill_form", "MAC-USE: fill several named text fields at once. fields is a JSON object mapping "
        "field name to value, passed as a JSON string like {\"First Name\": \"John\"}.",
        {"app_name": types.Schema(type=S), "fields": types.Schema(type=S),
         "window_index": types.Schema(type=I)}, ["app_name", "fields"]),
    _fn("click_at", "MAC-USE: click at screen x,y in points. Last resort when a control is not in the list.",
        {"x": types.Schema(type=I), "y": types.Schema(type=I),
         "click_type": types.Schema(type=S, enum=["single", "double", "right"])}, ["x", "y"]),
])

CONFIRM_TOOL = types.Tool(function_declarations=[
    _fn("ask_confirmation", "Ask the user to approve a risky UI step you are about to do yourself, such as "
        "clicking Send, Buy, Pay, Post or Delete. summary completes 'I'm about to ...'.",
        {"summary": types.Schema(type=S)}, ["summary"]),
    _fn("confirm_yes", "Call only after the user clearly said yes to a pending confirmation. The program "
        "checks what they actually said, then runs the held action."),
    _fn("cancel_pending", "Drop the pending confirmation because the user said no."),
])
STOP_TOOL = types.Tool(function_declarations=[
    _fn("stop_all", "Immediately kill any running command and cancel pending actions. Call when the user "
        "says stop, cancel or abort."),
])

VISION_TOOL = types.Tool(function_declarations=[
    types.FunctionDeclaration(
        name="set_vision",
        description="Turn Jarvis's vision on, switch it between the screen and the camera, or turn "
        "it off. ALWAYS call this when the user asks you to see, look at or watch their "
        "screen or their camera/webcam feed, including questions like 'can you see my "
        "screen?' or 'can you see my cam feed?'. Also call it with 'off' when they say "
        "stop looking or turn vision off. source 'screen' = their Mac display, "
        "'camera' = a webcam or camera feed, 'off' = stop watching.",
        parameters=types.Schema(
            type="OBJECT",
            properties={"source": types.Schema(type="STRING", enum=["screen", "camera", "off"])},
            required=["source"],
        ),
    )
])

ACTION_NAMES = {t.name for tool in (ACTION_TOOL, CONFIRM_TOOL, STOP_TOOL) for t in tool.function_declarations}
if not CONFIRM:
    ACTION_NAMES -= {"ask_confirmation", "confirm_yes", "cancel_pending"}


async def main(args):
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY (get one free at https://aistudio.google.com/apikey)")
    client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
    maccua = MacUse()
    mac_ok = False
    if ACTIONS_ON:
        try:
            import mac_use  # noqa: F401
            await maccua.start()
            mac_ok = True
        except ImportError:
            print("[mac-use] NOT INSTALLED. Run: bash run.sh. UI tools off.")
        except Exception as e:
            print(f"[mac-use] failed to start: {e}. UI tools off.")
            await maccua.close()
    tools = [VISION_TOOL] + (([ACTION_TOOL, STOP_TOOL] + ([MAC_TOOL] if mac_ok else [])
                              + ([CONFIRM_TOOL] if CONFIRM else [])) if ACTIONS_ON else [])
    if SEARCH:
        tools.append(types.Tool(google_search=types.GoogleSearch()))
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=build_system(mac_ok),
        tools=tools,
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE)
            )
        ),
        input_audio_transcription={},
        output_audio_transcription={},
        context_window_compression=types.ContextWindowCompressionConfig(
            sliding_window=types.SlidingWindow()
        ),
    )

    loop = asyncio.get_running_loop()
    ui = {"calls": 0, "acts": 0, "nudges": 0, "said": "", "last": ""}

    def ui_reset():
        ui.update(calls=0, acts=0, nudges=0, said="", last="")

    mic_q: asyncio.Queue = asyncio.Queue(maxsize=50)

    def on_mic(indata, frames, t, status):
        data = bytes(indata)
        loop.call_soon_threadsafe(lambda: mic_q.put_nowait(data) if not mic_q.full() else None)

    headphones = headphones_on()
    # Time until which the speaker is (or may still be) playing; mic is muted until then.
    state = {"mute_until": 0.0}

    speaker = sd.RawOutputStream(samplerate=OUT_RATE, channels=1, dtype="int16")
    mic = sd.RawInputStream(samplerate=IN_RATE, channels=1, dtype="int16",
                            blocksize=CHUNK, callback=on_mic)

    vision = Vision(args.camera)
    vision.set_mode(args.vision)
    acts = Actions()

    # Press Enter in the terminal = emergency stop (works even while Jarvis is talking).
    def enter_watch():
        for _ in sys.stdin:
            acts.stop_all()

    if ACTIONS_ON and sys.stdin.isatty():
        threading.Thread(target=enter_watch, daemon=True).start()

    async with client.aio.live.connect(model=MODEL, config=config) as session:
        mode = "headphones, full duplex" if headphones else "speakers, mic muted while I talk"
        act = ("actions on, " + ("confirm on, " if CONFIRM else "no confirms, ") + "Enter = stop") if ACTIONS_ON else "actions off"
        print(f"Connected ({MODEL}, voice {VOICE}, {mode}, vision {vision.mode}, {act}). Speak! Ctrl+C to quit.\n")
        out_buf = asyncio.Queue()

        async def send_mic():
            while True:
                chunk = await mic_q.get()
                if not headphones and time.monotonic() < state["mute_until"]:
                    continue  # don't let Jarvis hear itself
                await session.send_realtime_input(
                    audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={IN_RATE}")
                )

        async def send_frames():
            warned = False
            while True:
                t0 = time.monotonic()
                if vision.mode != "off":
                    try:
                        jpg = await loop.run_in_executor(None, vision.frame)
                        await session.send_realtime_input(
                            video=types.Blob(data=jpg, mime_type="image/jpeg")
                        )
                        warned = False
                    except Exception as e:
                        if not warned:
                            print(f"[vision {vision.mode} failed: {e}]")
                            warned = True
                await asyncio.sleep(max(0.05, 1.0 / FPS - (time.monotonic() - t0)))

        async def handle_tool_call(tc):
            responses = []
            for fc in tc.function_calls or []:
                a = dict(fc.args or {})
                if fc.name == "set_vision":
                    src = a.get("source", "off")
                    if src not in ("screen", "camera", "off"):
                        result = {"error": "source must be screen, camera or off"}
                    else:
                        vision.set_mode(src)
                        print(f"[vision: {src}]")
                        result = {"status": f"vision is now {src}. A frame arrives about every second."}
                elif ACTIONS_ON and fc.name in MACUSE_TOOLS:
                    if not mac_ok:
                        result = {"error": "mac-use is not running; tell the user to run: bash run.sh"}
                    else:
                        try:
                            ui["calls"] += 1
                            ui["last"] = fc.name
                            if fc.name in MACUSE_ACTIONS:
                                ui["acts"] += 1
                            result = await asyncio.wait_for(maccua.call(fc.name, a), timeout=180)
                        except asyncio.TimeoutError:
                            result = {"error": "mac-use tool timed out"}
                        except Exception as e:
                            result = {"error": str(e)}
                elif ACTIONS_ON and fc.name in ACTION_NAMES:
                    try:
                        if fc.name == "stop_all":
                            result = acts.stop_all()  # never queue behind a running command
                        else:
                            result = await loop.run_in_executor(None, lambda: getattr(acts, fc.name)(**a))
                    except TypeError as e:
                        result = {"error": f"bad arguments: {e}"}
                    except Exception as e:
                        result = {"error": str(e)}
                else:
                    result = {"error": f"unknown tool {fc.name}"}
                responses.append(types.FunctionResponse(id=fc.id, name=fc.name, response=result))
            await session.send_tool_response(function_responses=responses)

        bufs = {"you": "", "jarvis": ""}
        last = [None]

        def flush(who=None):
            for k in ([who] if who else ["you", "jarvis"]):
                if bufs[k].strip():
                    print(f"{k + ':':<8}{' '.join(bufs[k].split())}")
                bufs[k] = ""

        def add(who, text):
            if last[0] and last[0] != who:
                flush(last[0])
            if who == "you" and last[0] != "you":
                ui_reset()  # a new request from the user starts a fresh task loop
            last[0] = who
            bufs[who] += text
            if who == "jarvis":
                ui["said"] += text
            if who == "you":
                acts.hear(text)

        CLAIM_RE = re.compile(r"\b(done|opened|open now|running|started|clicked|closed|set|"
                              r"turned|enabled|disabled|created|i've|i have|all set)\b", re.I)

        async def nudge_if_unfinished():
            """Gemini Live often ends its turn after one tool result. If it only READ the UI (or
            claimed success right after a read), push it back into the get-state/act/verify loop."""
            if not ui["calls"] or ui["nudges"] >= 4:
                return
            said = ui["said"]
            ui["said"] = ""
            read_only = ui["acts"] == 0 and ui["last"] in MACUSE_OBSERVE
            if not (read_only and (CLAIM_RE.search(said) or not said.strip())):
                return
            ui["nudges"] += 1
            print(f"[loop-guard] turn ended after only reading the UI; asking Jarvis to continue ({ui['nudges']}/4)")
            msg = ("SYSTEM CHECK: you only read the app and took no action. Do not tell the user it "
                   "is done. Compare the latest app state with the user's goal. If the goal is not "
                   "visible, call click_element / type_text / press_key / menu_action now and keep going until it is. "
                   "If the user only asked you to read or open something and it is shown, answer briefly.")
            try:
                await session.send_realtime_input(text=msg)
            except Exception:
                try:
                    await session.send_client_content(
                        turns=types.Content(role="user", parts=[types.Part(text=msg)]),
                        turn_complete=True)
                except Exception as e:
                    print(f"[loop-guard] could not nudge: {e}")

        async def receive():
            while True:
                async for msg in session.receive():
                    if msg.tool_call:
                        asyncio.create_task(handle_tool_call(msg.tool_call))
                    sc = msg.server_content
                    if not sc:
                        continue
                    if sc.interrupted:
                        while not out_buf.empty():
                            out_buf.get_nowait()
                        state["mute_until"] = 0.0
                        flush()
                        continue
                    if sc.input_transcription and sc.input_transcription.text:
                        add("you", sc.input_transcription.text)
                    if sc.output_transcription and sc.output_transcription.text:
                        add("jarvis", sc.output_transcription.text)
                    if sc.model_turn:
                        for p in sc.model_turn.parts:
                            if p.inline_data and p.inline_data.data:
                                out_buf.put_nowait(p.inline_data.data)
                    if sc.turn_complete or sc.generation_complete:
                        flush()
                        last[0] = None
                        if sc.turn_complete:
                            asyncio.create_task(nudge_if_unfinished())

        async def play():
            while True:
                data = await out_buf.get()
                dur = len(data) / 2 / OUT_RATE
                now = time.monotonic()
                state["mute_until"] = max(state["mute_until"], now + dur + TAIL)
                await loop.run_in_executor(None, speaker.write, data)
                state["mute_until"] = max(state["mute_until"], time.monotonic() + TAIL)

        with mic, speaker:
            tasks = [asyncio.create_task(c) for c in (send_mic(), receive(), play(), send_frames())]
            def on_sigint():
                maccua.closing = True  # the child got Ctrl+C too; do not restart it
                for t in tasks:
                    t.cancel()
            try:
                loop.add_signal_handler(signal.SIGINT, on_sigint)
            except (NotImplementedError, RuntimeError):
                pass
            try:
                await asyncio.gather(*tasks)
            except asyncio.CancelledError:
                print("[stopped]")
            finally:
                maccua.closing = True
                for t in tasks:
                    t.cancel()
                vision.close()
                acts.stop_all()
                await maccua.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision", choices=["off", "screen", "camera"],
                    default=os.environ.get("JARVIS_VISION", "off"))
    ap.add_argument("--camera", type=int, default=int(os.environ.get("JARVIS_CAMERA", "0")))
    ap.add_argument("--list-cameras", action="store_true")
    a = ap.parse_args()
    if a.list_cameras:
        list_cameras()
        sys.exit(0)
    try:
        asyncio.run(main(a))
    except KeyboardInterrupt:
        print("\nBye.")
