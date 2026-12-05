"""Jarvis step 1: realtime voice conversation with Gemini Live on your Mac.

Mic -> Gemini Live (16 kHz PCM) -> voice reply (24 kHz PCM) -> speakers.
With speakers, the mic is muted while Jarvis talks (no echo loop). With headphones,
it stays open so you can interrupt. Force with JARVIS_HEADPHONES=1 or 0.
"""
import asyncio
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


SYSTEM = (
    "You are Jarvis, a fast, witty, concise personal voice assistant. "
    "Keep answers short and spoken-style. Never use markdown or lists out loud."
)


async def main():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY (get one free at https://aistudio.google.com/apikey)")
    client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=SYSTEM,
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

    async with client.aio.live.connect(model=MODEL, config=config) as session:
        mode = "headphones, full duplex" if headphones else "speakers, mic muted while I talk"
        print(f"Connected ({MODEL}, voice {VOICE}, {mode}). Speak! Ctrl+C to quit.\n")
        out_buf = asyncio.Queue()

        async def send_mic():
            while True:
                chunk = await mic_q.get()
                if not headphones and time.monotonic() < state["mute_until"]:
                    continue  # don't let Jarvis hear itself
                await session.send_realtime_input(
                    audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={IN_RATE}")
                )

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
            tasks = [asyncio.create_task(c) for c in (send_mic(), receive(), play())]
            try:
                await asyncio.gather(*tasks)
            finally:
                for t in tasks:
                    t.cancel()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nBye.")
