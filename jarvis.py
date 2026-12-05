"""Jarvis steps 1-3: realtime voice + vision + action mode with Gemini Live on your Mac.

Mic -> Gemini Live (16 kHz PCM) -> voice reply (24 kHz PCM) -> speakers.
With speakers, the mic is muted while Jarvis talks (no echo loop). With headphones,
it stays open so you can interrupt. Force with JARVIS_HEADPHONES=1 or 0.

Vision (step 2): starts OFF. Say "can you see my screen?", "see my cam feed" or
"stop looking" to switch it.

Action mode (step 3): Jarvis can open apps and links, run shell commands, run AppleScript,
type, press keys, click, and read/write files. Anything destructive, sending or spending
needs a spoken "yes" that this program checks itself. Say "stop" (or press Enter in the
terminal) to cancel whatever is running. Turn actions off with JARVIS_ACTIONS=0.
"""
import argparse
import asyncio
import io
import os
import re
import shlex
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
            "ACTIONS: use open_target to open apps and links, run_shell for terminal commands, "
            "run_applescript to drive Mac apps (Calendar, Reminders, Messages, Notes, Music, Finder, "
            "Safari), type_text and press_keys to type into the front app, click to click on the "
            "screen (give x and y as fractions 0 to 1 of the screen; turn vision on to the screen "
            "first so you can see where things are), and read_file, list_dir and write_file for "
            "files. Just do ordinary tasks right away, then report the result in one short sentence. "
            "Never claim you did something unless the tool result says it worked. If a tool result "
            "says needs_confirmation, say its 'say' text out loud as a short yes/no question and wait "
            "for the user's answer. Only after the user clearly says yes, call confirm_yes. If they "
            "say no, call cancel_pending. Before you click or press a Send, Buy, Pay, Order, Post or "
            "Delete button, or press return to send a message or submit a purchase, call "
            "ask_confirmation with a one-line summary, ask the user, and proceed only after "
            "confirm_yes returns approved. Never call confirm_yes on your own. If the user says "
            "stop, cancel or abort, call stop_all at once. "
            "You can read web pages with curl through run_shell, but you cannot see a browser page "
            "unless vision is on."
        )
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

        with mss.mss() as sct:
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
            "esc": 53, "left": 123, "right": 124, "down": 125, "up": 126}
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
        try:
            x, y = float(x), float(y)
        except Exception:
            return {"error": "x and y must be numbers between 0 and 1"}
        if not (0 <= x <= 1 and 0 <= y <= 1):
            return {"error": "x and y are fractions of the screen, between 0 and 1"}
        print(f"[click {x:.3f},{y:.3f}]")
        return self._run(["osascript", "-l", "JavaScript", "-e", CLICK_JS, str(x), str(y),
                          "right" if button == "right" else "left", "2" if double else "1"], 15)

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
    _fn("read_file", "Read a text file.", {"path": types.Schema(type=S)}, ["path"]),
    _fn("list_dir", "List the files in a folder.", {"path": types.Schema(type=S)}, ["path"]),
    _fn("write_file", "Write or append text to a file. Replacing an existing file or writing outside the "
        "home folder is held for the user's spoken yes.",
        {"path": types.Schema(type=S), "content": types.Schema(type=S), "append": types.Schema(type=B)},
        ["path", "content"]),
    _fn("ask_confirmation", "Ask the user to approve a risky UI step you are about to do yourself, such as "
        "clicking Send, Buy, Pay, Post or Delete. summary completes 'I'm about to ...'.",
        {"summary": types.Schema(type=S)}, ["summary"]),
    _fn("confirm_yes", "Call only after the user clearly said yes to a pending confirmation. The program "
        "checks what they actually said, then runs the held action."),
    _fn("cancel_pending", "Drop the pending confirmation because the user said no."),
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

ACTION_NAMES = {"open_target", "run_shell", "run_applescript", "type_text", "press_keys", "click",
                "read_file", "list_dir", "write_file", "ask_confirmation", "confirm_yes",
                "cancel_pending", "stop_all"}


async def main(args):
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY (get one free at https://aistudio.google.com/apikey)")
    client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
    tools = [VISION_TOOL] + ([ACTION_TOOL] if ACTIONS_ON else [])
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
        act = "actions on, Enter = stop" if ACTIONS_ON else "actions off"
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
