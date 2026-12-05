"""Jarvis steps 1-2: realtime voice + vision with Gemini Live on your Mac.

Mic -> Gemini Live (16 kHz PCM) -> voice reply (24 kHz PCM) -> speakers.
With speakers, the mic is muted while Jarvis talks (no echo loop). With headphones,
it stays open so you can interrupt. Force with JARVIS_HEADPHONES=1 or 0.

Vision (step 2): ~1 frame per second of your screen or a camera goes to Gemini.
Vision starts OFF. Say "can you see my screen?", "see my cam feed" or "stop looking"
to switch it. Optional: start with it on using bash run.sh --vision screen (or camera).
"""
import argparse
import asyncio
import io
import os
import re
import sys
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
        "You can: talk in real time (the user can interrupt when on headphones); answer questions "
        "from your general knowledge, which may be out of date; and see the user's Mac screen or a "
        "camera when vision is on. While vision is on you get about one still frame per "
        "second, so describe motion only if you can see it across frames. "
        "Vision starts OFF. The moment the user asks you to see or look at their screen or camera "
        "feed (phrases like 'can you see my screen?', 'look at my screen', 'see my cam feed', 'use "
        "the camera'), treat it as a command: call the set_vision tool with the matching source "
        "first, then confirm in a few words. When they say 'stop looking' or ask to turn vision "
        "off, call set_vision with source 'off'. Never answer that you cannot see when you could "
        "turn vision on instead."
    )
    if SEARCH:
        can += " You can also look things up on the web with Google Search."
    cannot = (
        "You cannot: control the Mac or iPhone, open apps, click or type, manage a calendar or schedule, "
        "set reminders or alarms, send messages, or remember anything after this session ends. "
    )
    if not SEARCH:
        cannot += "You cannot browse the internet or fetch live data like ratings, news or prices. "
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
    print("Pick one with JARVIS_CAMERA=<index>. An iPhone on Continuity Camera shows up as an extra index.")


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


async def main(args):
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY (get one free at https://aistudio.google.com/apikey)")
    client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=build_system(),
        tools=[VISION_TOOL] + ([types.Tool(google_search=types.GoogleSearch())] if SEARCH else []),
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

    async with client.aio.live.connect(model=MODEL, config=config) as session:
        mode = "headphones, full duplex" if headphones else "speakers, mic muted while I talk"
        print(f"Connected ({MODEL}, voice {VOICE}, {mode}, vision {vision.mode}). Speak! Ctrl+C to quit.\n")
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
                if fc.name == "set_vision":
                    src = (fc.args or {}).get("source", "off")
                    if src not in ("screen", "camera", "off"):
                        result = {"error": "source must be screen, camera or off"}
                    else:
                        vision.set_mode(src)
                        print(f"[vision: {src}]")
                        result = {"status": f"vision is now {src}. A frame arrives about every second."}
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

        async def receive():
            while True:
                async for msg in session.receive():
                    if msg.tool_call:
                        await handle_tool_call(msg.tool_call)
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
                state["mute_until"] = max(state["mute_until"], now) + dur + 0.0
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
