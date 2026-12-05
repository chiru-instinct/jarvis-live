"""Jarvis steps 1-3: realtime voice + vision + action mode with Gemini Live on your Mac.

Mic -> Gemini Live (16 kHz PCM) -> voice reply (24 kHz PCM) -> speakers.
With speakers, the mic is muted while Jarvis talks (no echo loop). With headphones,
it stays open so you can interrupt. Force with JARVIS_HEADPHONES=1 or 0.

Vision (step 2): starts OFF. Say "can you see my screen?", "see my cam feed" or
"stop looking" to switch it.

Action mode (steps 3-4): Jarvis can open apps and links, run shell commands, run AppleScript,
type, press keys, click, move and drag the mouse, switch apps, control Apple Notes, drive the
Brave browser (tabs, read, click, type), take screenshots, set volume, show notifications,
and read/write files. No confirmation prompts by default; set JARVIS_CONFIRM=1 to hold risky
actions until you say "yes". Say "stop" (or press Enter in the terminal) to cancel whatever is
running. Turn actions off with JARVIS_ACTIONS=0.
"""
import argparse
import asyncio
import io
import json
import os
import re
import shlex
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


def build_system() -> str:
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
            "asking permission, then report the result in one short sentence. For ANY work inside an app's "
            "window (buttons, fields, menus, dialogs, lists, Notes editing beyond create/append, Settings, "
            "Finder, Safari, Mail) use the Peekaboo ui_ tools: ui_see to read what is on screen, then "
            "ui_click by visible text, ui_type or ui_paste, ui_press, ui_menu, ui_scroll, ui_window, ui_app; "
            "see again after each step to check it worked. Use ui_run for other peekaboo commands. Do NOT "
            "use the coordinate click tool when ui_ tools work: always ui_see then ui_click by text or id. Fall "
            "back to the older tools only if a ui_ tool errors twice. Prefer the specific "
            "tools: notes_create, notes_append, notes_read, notes_find and notes_list for Apple Notes "
            "(never script Notes yourself and never click around in it); browser_open, browser_tabs, "
            "browser_switch, browser_close_tab, browser_read, browser_click, browser_type and "
            "browser_js for the Brave browser (read a page with browser_read, do not guess what is on "
            "it); screenshot, set_volume, notify, mouse_move, mouse_drag, click, list_apps, "
            "switch_app, quit_app, type_text and press_keys (e.g. pagedown to scroll); open_target "
            "to open apps, links and files; run_shell for terminal commands; run_applescript for "
            "other Mac apps (Calendar, Reminders, Messages, Music, Finder, Safari); read_file, "
            "list_dir and write_file for files. For clicks on screen, give x and y as fractions 0 to "
            "1 of the screen and turn vision to the screen first so you can see where things are. "
            "If a tool returns an error, read it, fix the problem and try once more before telling "
            "the user. Never claim you did something unless the tool result says it worked. "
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
RISKY_KEYS = {"cmd+q", "cmd+delete", "cmd+shift+delete", "cmd+option+esc", "ctrl+cmd+q", "cmd+option+q"}
YES_RE = re.compile(r"\b(yes|yeah|yep|yup|confirm|confirmed|go ahead|do it|proceed|sure|okay|ok|correct|affirmative)\b", re.I)
NO_RE = re.compile(r"\b(no|nope|don'?t|do not|cancel|stop|wait|never mind|abort|negative)\b", re.I)
KEYCODES = {"return": 36, "enter": 36, "tab": 48, "space": 49, "delete": 51, "backspace": 51, "escape": 53,
            "esc": 53, "left": 123, "right": 124, "down": 125, "up": 126, "pagedown": 121, "pageup": 116,
            "home": 115, "end": 119, "forwarddelete": 117}
MODS = {"cmd": "command down", "command": "command down", "ctrl": "control down", "control": "control down",
        "option": "option down", "alt": "option down", "shift": "shift down"}

CLICK_JS = """
ObjC.import('CoreGraphics'); ObjC.import('AppKit');
function run(a) {
  var f = $.NSScreen.screens.objectAtIndex(0).frame;
  var p = {x: parseFloat(a[0]) * f.size.width, y: parseFloat(a[1]) * f.size.height};
  var right = a[2] == 'right', n = a[3] == '2' ? 2 : 1;
  var dn = right ? $.kCGEventRightMouseDown : $.kCGEventLeftMouseDown;
  var up = right ? $.kCGEventRightMouseUp : $.kCGEventLeftMouseUp;
  var btn = right ? $.kCGMouseButtonRight : $.kCGMouseButtonLeft;
  $.CGEventPost($.kCGHIDEventTap, $.CGEventCreateMouseEvent(null, $.kCGEventMouseMoved, p, 0));
  $.NSThread.sleepForTimeInterval(0.1);
  for (var i = 1; i <= n; i++) {
    var d = $.CGEventCreateMouseEvent(null, dn, p, btn);
    $.CGEventSetIntegerValueField(d, $.kCGMouseEventClickState, i);
    $.CGEventPost($.kCGHIDEventTap, d);
    var u = $.CGEventCreateMouseEvent(null, up, p, btn);
    $.CGEventSetIntegerValueField(u, $.kCGMouseEventClickState, i);
    $.CGEventPost($.kCGHIDEventTap, u);
  }
  return 'clicked at ' + Math.round(p.x) + ',' + Math.round(p.y);
}
"""


MOUSE_JS = """
ObjC.import('CoreGraphics'); ObjC.import('AppKit');
function pt(f, x, y) { return {x: parseFloat(x) * f.size.width, y: parseFloat(y) * f.size.height}; }
function post(t, p, b) { $.CGEventPost($.kCGHIDEventTap, $.CGEventCreateMouseEvent(null, t, p, b)); }
function run(a) {
  var f = $.NSScreen.screens.objectAtIndex(0).frame;
  if (a[0] == 'move') {
    var p = pt(f, a[1], a[2]);
    post($.kCGEventMouseMoved, p, 0);
    return 'moved to ' + Math.round(p.x) + ',' + Math.round(p.y);
  }
  var s = pt(f, a[1], a[2]), e = pt(f, a[3], a[4]);
  post($.kCGEventMouseMoved, s, 0);
  $.NSThread.sleepForTimeInterval(0.15);
  post($.kCGEventLeftMouseDown, s, $.kCGMouseButtonLeft);
  $.NSThread.sleepForTimeInterval(0.1);
  for (var i = 1; i <= 12; i++) {
    var q = {x: s.x + (e.x - s.x) * i / 12, y: s.y + (e.y - s.y) * i / 12};
    post($.kCGEventLeftMouseDragged, q, $.kCGMouseButtonLeft);
    $.NSThread.sleepForTimeInterval(0.02);
  }
  post($.kCGEventLeftMouseUp, e, $.kCGMouseButtonLeft);
  return 'dragged';
}
"""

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
        if RISKY_SHELL.search(cmd):
            return self._park(f"I'm about to run this command: {cmd[:200]}.", lambda: self._run(argv, timeout))
        print(f"[shell: {cmd[:120]}]")
        return self._run(argv, timeout)

    def run_applescript(self, script: str):
        s = (script or "").strip()
        if not s:
            return {"error": "empty script"}
        argv = ["osascript", "-e", s]
        if RISKY_APPLESCRIPT.search(s):
            return self._park(f"I'm about to run an AppleScript that may send, delete or quit something: {s[:200]}.",
                              lambda: self._run(argv, 30))
        print("[applescript]")
        return self._run(argv, 30)

    def type_text(self, text: str):
        if not text:
            return {"error": "empty text"}
        print(f"[typing {len(text)} chars]")
        return self._run(["osascript", "-e", "on run argv", "-e",
                          'tell application "System Events" to keystroke (item 1 of argv)', "-e", "end run", text], 30)

    def press_keys(self, keys: str):
        parts = [p.strip().lower() for p in (keys or "").replace(" ", "").split("+") if p.strip()]
        if not parts:
            return {"error": "no keys"}
        key, mods = parts[-1], [MODS[m] for m in parts[:-1] if m in MODS]
        if any(m not in MODS for m in parts[:-1]):
            return {"error": "modifiers must be cmd, ctrl, option or shift"}
        using = f" using {{{', '.join(mods)}}}" if mods else ""
        if key in KEYCODES:
            body = f"key code {KEYCODES[key]}{using}"
        elif len(key) == 1:
            body = f'keystroke "{key}"{using}'
        else:
            return {"error": f"unknown key {key}"}
        argv = ["osascript", "-e", f'tell application "System Events" to {body}']
        norm = "+".join(parts)
        if norm in RISKY_KEYS:
            return self._park(f"I'm about to press {norm}.", lambda: self._run(argv, 15))
        print(f"[keys: {norm}]")
        return self._run(argv, 15)

    def click(self, x: float, y: float, button: str = "left", double: bool = False):
        if self._pk_available():
            print("[peekaboo] Peekaboo is installed: prefer ui_see + ui_click over coordinate click")
        try:
            x, y = float(x), float(y)
        except Exception:
            return {"error": "x and y must be numbers between 0 and 1"}
        if not (0 <= x <= 1 and 0 <= y <= 1):
            return {"error": "x and y are fractions of the screen, between 0 and 1"}
        print(f"[click {x:.3f},{y:.3f}]")
        return self._run(["osascript", "-l", "JavaScript", "-e", CLICK_JS, str(x), str(y),
                          "right" if button == "right" else "left", "2" if double else "1"], 15)

    # ---- mouse
    def mouse_move(self, x: float, y: float):
        pt = self._frac(x, y)
        if isinstance(pt, dict):
            return pt
        print(f"[mouse move {pt[0]:.3f},{pt[1]:.3f}]")
        return self._run(["osascript", "-l", "JavaScript", "-e", MOUSE_JS, "move", str(pt[0]), str(pt[1])], 15)

    def mouse_drag(self, x1: float, y1: float, x2: float, y2: float):
        a, b = self._frac(x1, y1), self._frac(x2, y2)
        for p in (a, b):
            if isinstance(p, dict):
                return p
        print(f"[mouse drag {a} -> {b}]")
        return self._run(["osascript", "-l", "JavaScript", "-e", MOUSE_JS, "drag",
                          str(a[0]), str(a[1]), str(b[0]), str(b[1])], 20)

    @staticmethod
    def _frac(x, y):
        try:
            x, y = float(x), float(y)
        except Exception:
            return {"error": "x and y must be numbers between 0 and 1"}
        if not (0 <= x <= 1 and 0 <= y <= 1):
            return {"error": "x and y are fractions of the screen, between 0 and 1"}
        return (x, y)

    # ---- apps
    def list_apps(self):
        r = self._run(["osascript", "-e", 'tell application "System Events" to get name of (every process whose '
                       'background only is false)'], 15)
        front = self._run(["osascript", "-e", 'tell application "System Events" to get name of first process '
                           'whose frontmost is true'], 15)
        if r.get("status") == "ok":
            r["frontmost"] = (front.get("output") or "").strip()
        return r

    def switch_app(self, name: str):
        if not (name or "").strip():
            return {"error": "empty app name"}
        return self._run(["osascript", "-e", "on run argv", "-e", "tell application (item 1 of argv) to activate",
                          "-e", "end run", name.strip()], 20)

    def quit_app(self, name: str):
        if not (name or "").strip():
            return {"error": "empty app name"}
        return self._park(f"I'm about to quit {name}.", lambda: self._run(
            ["osascript", "-e", "on run argv", "-e", "tell application (item 1 of argv) to quit", "-e", "end run",
             name.strip()], 20))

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

    # ---- Peekaboo (https://peekaboo.sh): accessibility-tree UI automation. Preferred for UI work.
    # Needs: brew install openclaw/tap/peekaboo, Screen Recording + Accessibility for Terminal.
    @staticmethod
    def _pk_available():
        return bool(shutil.which("peekaboo") or any(os.path.exists(c) for c in (
            os.path.expanduser("~/.jarvis/peekaboo/peekaboo"), "/opt/homebrew/bin/peekaboo", "/usr/local/bin/peekaboo")))

    def _pk(self, args, timeout=30):
        exe = shutil.which("peekaboo") or next(
            (c for c in (os.path.expanduser("~/.jarvis/peekaboo/peekaboo"), "/opt/homebrew/bin/peekaboo",
                         "/usr/local/bin/peekaboo") if os.path.exists(c)), None)
        if not exe:
            print("[peekaboo] NOT INSTALLED, falling back to older tools. Run: bash run.sh")
            return {"error": "Peekaboo is not installed (needs macOS 15+). Tell the user to run bash run.sh "
                    "again. Meanwhile use the older click/type_text/press_keys tools."}
        print("[peekaboo] " + " ".join(str(a) for a in args if a not in (None, ""))[:200])
        return self._run([exe] + [str(a) for a in args if a not in (None, "")], timeout)

    @staticmethod
    def _target(app=None, window_title=None):
        a = []
        if app:
            a += ["--app", app]
        if window_title:
            a += ["--window-title", window_title]
        return a

    def ui_see(self, app: str = "", window_title: str = ""):
        res = self._pk(["see", "--json"] + self._target(app, window_title), 45)
        out = res.get("output") if isinstance(res, dict) else None
        if out:
            try:
                data = json.loads(out)
                items, seen = [], set()

                def walk(o):
                    if isinstance(o, dict):
                        eid = o.get("id") or o.get("element_id")
                        if eid and eid not in seen and any(k in o for k in ("role", "label", "title", "description", "value")):
                            seen.add(eid)
                            items.append({k: o[k] for k in ("id", "element_id", "role", "label", "title", "value", "description")
                                          if o.get(k) not in (None, "")})
                        for v in o.values():
                            walk(v)
                    elif isinstance(o, list):
                        for v in o:
                            walk(v)
                walk(data)
                snap = None
                m = re.search(r"ps1_[0-9a-f]{32}", out)
                if m:
                    snap = m.group(0)
                if items:
                    return {"status": "ok", "snapshot": snap, "elements": _clip(json.dumps(items, ensure_ascii=False)),
                            "note": "click or set by element id or by its visible label"}
            except Exception:
                pass
        return res

    def ui_click(self, query: str = "", element: str = "", app: str = "", window_title: str = "",
                 double: bool = False, right: bool = False):
        a = ["click"]
        if element:
            a += ["--on", element]
        elif query:
            a += [query]
        else:
            return {"error": "give a query (visible text) or an element id from ui_see"}
        a += self._target(app, window_title)
        if double:
            a.append("--double")
        if right:
            a.append("--right")
        res = self._pk(a + ["--foreground"], 30)
        if "error" in res and "foreground" in (res.get("output") or "").lower():
            res = self._pk(a, 30)
        return res

    def ui_type(self, text: str, app: str = "", window_title: str = "", clear: bool = False, enter: bool = False):
        a = ["type", (text or "") + ("\n" if enter else "")] + self._target(app, window_title)
        if clear:
            a.append("--clear")
        return self._pk(a + ["--foreground"], 30)

    def ui_set_value(self, value: str, element: str, app: str = ""):
        return self._pk(["set-value", value, "--on", element] + self._target(app), 30)

    def ui_paste(self, text: str, app: str = ""):
        return self._pk(["paste", text] + self._target(app) + ["--foreground"], 30)

    def ui_press(self, keys: str, app: str = "", count: int = 1):
        a = ["press"] + (keys or "").split()
        a += self._target(app)
        if int(count or 1) > 1:
            a += ["--count", int(count)]
        return self._pk(a + ["--foreground"], 30)

    def ui_menu(self, path: str = "", app: str = "", list_only: bool = False):
        if list_only or not path:
            return self._pk(["menu", "list"] + self._target(app), 30)
        return self._pk(["menu", "click", "--path", path] + self._target(app), 30)

    def ui_scroll(self, direction: str, amount: int = 5, app: str = "", element: str = ""):
        a = ["scroll", "--direction", direction, "--amount", int(amount or 5)] + self._target(app)
        if element:
            a += ["--on", element]
        else:
            a.append("--foreground")
        return self._pk(a, 30)

    def ui_window(self, action: str, app: str = "", x: int = None, y: int = None, width: int = None,
                  height: int = None):
        action = (action or "").strip()
        if action == "list":
            return self._pk(["window", "list"] + self._target(app), 30)
        a = ["window", action] + self._target(app)
        if action == "move" and x is not None and y is not None:
            a += ["-x", int(x), "-y", int(y)]
        if action == "resize" and width is not None and height is not None:
            a += ["-w", int(width), "--height", int(height)]
        if action == "set-bounds":
            a += ["--x", int(x or 0), "--y", int(y or 0), "--width", int(width or 800), "--height", int(height or 600)]
        if action == "focus":
            a.append("--foreground")
        return self._pk(a, 30)

    def ui_app(self, action: str, name: str = ""):
        action = (action or "").strip()
        if action == "list":
            return self._pk(["app", "list"], 30)
        a = ["app", action]
        if name:
            a.append(name)
        if action in ("launch", "switch", "focus", "relaunch"):
            a.append("--foreground")
        if action == "launch":
            a.append("--wait-ready")
        return self._pk(a, 45)

    def ui_screenshot(self, path: str = "", app: str = ""):
        path = _path(path) if path else os.path.join(HOME, "Desktop", f"jarvis-{int(time.time())}.png")
        res = self._pk(["see", "--no-elements", "--path", path] + (self._target(app) if app else ["--mode", "screen"]), 45)
        if isinstance(res, dict) and "error" not in res:
            return {"status": "ok", "saved": path}
        return res

    def ui_run(self, args: str):
        """Escape hatch: any other peekaboo subcommand, e.g. 'dialog list' or 'space list'."""
        try:
            parts = shlex.split(args or "")
        except ValueError as e:
            return {"error": str(e)}
        if not parts:
            return {"error": "empty"}
        return self._pk(parts, 45)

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
    _fn("type_text", "Type text into whatever app is in front, as if on the keyboard.",
        {"text": types.Schema(type=S)}, ["text"]),
    _fn("press_keys", "Press a key or shortcut in the front app, e.g. 'return', 'cmd+t', 'cmd+shift+4', 'tab'.",
        {"keys": types.Schema(type=S)}, ["keys"]),
    _fn("click", "Click on the main screen. x and y are fractions from 0 to 1 (0,0 top left; 1,1 bottom right), "
        "estimated from the screen frame, so turn vision to screen first.",
        {"x": types.Schema(type=N), "y": types.Schema(type=N),
         "button": types.Schema(type=S, enum=["left", "right"]), "double": types.Schema(type=B)}, ["x", "y"]),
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
    _fn("mouse_move", "Move the mouse pointer. x,y are fractions 0 to 1 of the screen.",
        {"x": types.Schema(type=N), "y": types.Schema(type=N)}, ["x", "y"]),
    _fn("mouse_drag", "Press at x1,y1 and drag to x2,y2 (fractions 0 to 1 of the screen).",
        {"x1": types.Schema(type=N), "y1": types.Schema(type=N), "x2": types.Schema(type=N),
         "y2": types.Schema(type=N)}, ["x1", "y1", "x2", "y2"]),
    _fn("list_apps", "List the running apps and which one is in front."),
    _fn("switch_app", "Bring an app to the front (launches it if needed).",
        {"name": types.Schema(type=S)}, ["name"]),
    _fn("quit_app", "Quit an app.", {"name": types.Schema(type=S)}, ["name"]),
    _fn("ui_see", "PEEKABOO: read the UI of an app (or the front window) as a list of elements with ids, roles and "
        "labels. Use before clicking or typing in any app. Reliable, prefer over coordinate clicks.",
        {"app": types.Schema(type=S), "window_title": types.Schema(type=S)}),
    _fn("ui_click", "PEEKABOO: click a button, field, link, tab, checkbox or row by its visible text (query) or an "
        "element id from ui_see. Much more reliable than click with x,y.",
        {"query": types.Schema(type=S), "element": types.Schema(type=S), "app": types.Schema(type=S),
         "window_title": types.Schema(type=S), "double": types.Schema(type=B), "right": types.Schema(type=B)}),
    _fn("ui_type", "PEEKABOO: type text into the focused field of an app (click the field first with ui_click). "
        "clear replaces existing text, enter presses Return after.",
        {"text": types.Schema(type=S), "app": types.Schema(type=S), "clear": types.Schema(type=B),
         "enter": types.Schema(type=B)}, ["text"]),
    _fn("ui_set_value", "PEEKABOO: set a text field's value directly by element id from ui_see.",
        {"value": types.Schema(type=S), "element": types.Schema(type=S), "app": types.Schema(type=S)},
        ["value", "element"]),
    _fn("ui_paste", "PEEKABOO: paste text through the clipboard into an app. Best for long or multi-line text.",
        {"text": types.Schema(type=S), "app": types.Schema(type=S)}, ["text"]),
    _fn("ui_press", "PEEKABOO: press keys, e.g. 'return', 'tab', 'cmd+n', 'cmd+shift+4', 'down down return'.",
        {"keys": types.Schema(type=S), "app": types.Schema(type=S), "count": types.Schema(type=N)}, ["keys"]),
    _fn("ui_menu", "PEEKABOO: click a menu bar item by path like 'File > New Note', or list an app's menus.",
        {"path": types.Schema(type=S), "app": types.Schema(type=S), "list_only": types.Schema(type=B)}),
    _fn("ui_scroll", "PEEKABOO: scroll up, down, left or right in the front app, or in an element.",
        {"direction": types.Schema(type=S, enum=["up", "down", "left", "right"]), "amount": types.Schema(type=N),
         "app": types.Schema(type=S), "element": types.Schema(type=S)}, ["direction"]),
    _fn("ui_window", "PEEKABOO: list, focus, move, resize, set-bounds, minimize, maximize, restore or close an app's window.",
        {"action": types.Schema(type=S, enum=["list", "focus", "move", "resize", "set-bounds", "minimize",
                                              "maximize", "restore", "close"]),
         "app": types.Schema(type=S), "x": types.Schema(type=N), "y": types.Schema(type=N),
         "width": types.Schema(type=N), "height": types.Schema(type=N)}, ["action"]),
    _fn("ui_app", "PEEKABOO: launch, quit, hide, unhide, switch, focus or list apps.",
        {"action": types.Schema(type=S, enum=["launch", "quit", "hide", "unhide", "switch", "focus", "list"]),
         "name": types.Schema(type=S)}, ["action"]),
    _fn("ui_screenshot", "PEEKABOO: save a screenshot of the screen or one app (default: Desktop).",
        {"path": types.Schema(type=S), "app": types.Schema(type=S)}),
    _fn("ui_run", "PEEKABOO escape hatch: run any other peekaboo subcommand and flags, e.g. 'dialog list', "
        "'space list', 'menubar list', 'drag ...'.", {"args": types.Schema(type=S)}, ["args"]),
    _fn("read_file", "Read a text file.", {"path": types.Schema(type=S)}, ["path"]),
    _fn("list_dir", "List the files in a folder.", {"path": types.Schema(type=S)}, ["path"]),
    _fn("write_file", "Write or append text to a file. Replacing an existing file or writing outside the "
        "home folder is held for the user's spoken yes.",
        {"path": types.Schema(type=S), "content": types.Schema(type=S), "append": types.Schema(type=B)},
        ["path", "content"]),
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
    tools = [VISION_TOOL] + ([ACTION_TOOL, STOP_TOOL] + ([CONFIRM_TOOL] if CONFIRM else []) if ACTIONS_ON else [])
    if SEARCH:
        tools.append(types.Tool(google_search=types.GoogleSearch()))
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=build_system(),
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
            last[0] = who
            bufs[who] += text
            if who == "you":
                acts.hear(text)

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
            try:
                await asyncio.gather(*tasks)
            finally:
                for t in tasks:
                    t.cancel()
                vision.close()
                acts.stop_all()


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
