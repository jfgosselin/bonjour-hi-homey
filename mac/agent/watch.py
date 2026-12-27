"""The watch's way in: the same pipeline, over plain HTTP.

watchOS lets an app keep a live connection (WebSocket, WebRTC) only during a call, and during a call the system's
call screen covers the app, so the sphere can't be seen (Apple TN3135; tried on an Apple Watch Ultra 2). Plain
HTTP is allowed at any time, so the conversation runs on it, as live as on the phone: the watch posts its
microphone ten times a second, and the agent's voice comes back on one streamed response that lasts the whole
conversation. Turns and interruptions are the pipeline's, as on the phone; the watch cancels its own echo.
One conversation at a time; it ends when the watch says so or stops sending. Only the watch that started it can
use it: /watch/start gives an id that the other requests must carry, in the X-Watch-Session header.
"""
import asyncio
import logging
import secrets
import time

import numpy as np
from typing import Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse
from loguru import logger
from pipecat.frames.frames import InputAudioRawFrame, InterruptionFrame, OutputAudioRawFrame, StartFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams

RATE = 16000  # 16-bit mono PCM, both ways
FRAME = RATE * 2 // 50  # 20 ms of audio, as WebRTC delivers it
IDLE = 10  # seconds without microphone audio before the conversation ends: the watch went away
MAX_BODY = 1_000_000  # bytes, about 30 s of microphone audio: more than a Wi-Fi stall can hold back
KEEPALIVE = 2  # seconds of quiet after which the stream sends 20 ms of silence, so the connection stays open
TARGET = 0.1  # -20 dBFS: where the gain puts the loudest speech
MAX_GAIN = 10.0  # +20 dB at most: the watch's microphone is far quieter than the phone's, too quiet to be heard
LEAD = 0.25  # seconds of voice sent ahead of the watch's playback, so a Wi-Fi delay doesn't leave a gap (a crackle)
VOICE_GAIN = 3.0  # +10 dB on the agent's voice, for the watch's small speaker
CEILING = 0.89  # -1 dBFS: where the limiter holds the voice's peaks
RELEASE = float(np.exp(-1 / (0.1 * RATE)))  # after a peak, the limiter lets go over about 100 ms


def louder_voice(pcm: bytes, env: float) -> tuple[bytes, float]:
    """The agent's voice made louder, with a peak limiter so it never clips; `env`, the limiter's state, carries
    from one chunk to the next."""
    x = np.frombuffer(pcm[:len(pcm) - len(pcm) % 2], np.int16).astype(np.float32) / 32768
    gains = np.empty_like(x)
    for i, level in enumerate(np.abs(x).tolist()):
        env = max(level, env * RELEASE)
        gains[i] = min(VOICE_GAIN, CEILING / env) if env else VOICE_GAIN
    return (x * gains * 32768).astype(np.int16).tobytes(), env


class WatchInput(BaseInputTransport):
    def __init__(self, watch: "WatchTransport", params: TransportParams):
        super().__init__(params)
        self._watch = watch

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        self._watch.ready.set()

    async def feed(self, pcm: bytes):
        pcm = self._watch.louder(pcm)
        for i in range(0, len(pcm) - len(pcm) % 2, FRAME):
            await self.push_audio_frame(InputAudioRawFrame(audio=pcm[i:i + FRAME], sample_rate=RATE, num_channels=1))


class WatchOutput(BaseOutputTransport):
    def __init__(self, watch: "WatchTransport", params: TransportParams):
        super().__init__(params)
        self._watch = watch
        self._play_until = 0.0
        self._env = 0.0  # the voice limiter's state

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        audio, self._env = louder_voice(frame.audio, self._env)
        self._watch.voice.put_nowait(audio)
        # At the pace a speaker plays it, so the pipeline knows when the agent has stopped speaking.
        now = time.monotonic()
        await asyncio.sleep(max(0.0, self._play_until - LEAD - now))
        self._play_until = max(self._play_until, now) + len(frame.audio) / (self.sample_rate * 2)
        return True

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):  # you spoke over the agent: what it had not yet sent is dropped
            while not self._watch.voice.empty():
                self._watch.voice.get_nowait()


class WatchTransport(BaseTransport):
    def __init__(self):
        super().__init__()
        params = TransportParams(audio_in_enabled=True, audio_out_enabled=True,
                                 audio_in_sample_rate=RATE, audio_out_sample_rate=RATE)
        self.ready = asyncio.Event()
        self.voice: asyncio.Queue[bytes] = asyncio.Queue()  # the agent's audio, for the stream
        self.heard = time.monotonic()  # when the microphone last sent audio
        self._window, self._bytes, self._peak = time.monotonic(), 0, 0.0
        self._loudest = TARGET / MAX_GAIN  # recent loudest level, falling slowly; the gain is set from it
        self._input, self._output = WatchInput(self, params), WatchOutput(self, params)
        self._register_event_handler("on_client_disconnected")

    def input(self) -> WatchInput:
        return self._input

    def output(self) -> WatchOutput:
        return self._output

    def louder(self, pcm: bytes) -> bytes:
        """The microphone audio with automatic gain, and every 5 s a log of how much came in and how loud."""
        samples = np.frombuffer(pcm[:len(pcm) - len(pcm) % 2], np.int16).astype(np.float32)
        if not samples.size:
            return pcm
        level = float(np.sqrt(np.mean(samples * samples))) / 32768
        self._loudest = max(level, self._loudest * 0.98)  # about -2 dB a second
        gain = min(MAX_GAIN, max(1.0, TARGET / self._loudest))
        self._peak = max(self._peak, level)
        self._bytes += len(pcm)
        if (elapsed := time.monotonic() - self._window) >= 5:
            logger.debug(f"Watch microphone: {self._bytes / elapsed / 1000:.1f} kB/s (32 expected), "
                         f"loudest {20 * np.log10(self._peak + 1e-9):.0f} dBFS, gain {20 * np.log10(gain):+.0f} dB")
            self._window, self._bytes, self._peak = time.monotonic(), 0, 0.0
        return np.clip(samples * gain, -32768, 32767).astype(np.int16).tobytes()

    async def end(self):
        await self._call_event_handler("on_client_disconnected", None)


def add_routes(app: FastAPI, run: Callable[[WatchTransport], Awaitable[None]], idle: float = IDLE):
    """POST /watch/start opens a conversation and GET /watch/stream carries the agent's voice for all of it;
    POST /watch/audio takes the microphone; POST /watch/stop ends it. `run` runs the pipeline on the transport."""
    logging.getLogger("uvicorn.access").addFilter(lambda r: "/watch/audio" not in r.getMessage())  # 10 a second
    current: list = [None, None, ""]  # the transport, the task running its pipeline, and the conversation's id
    tasks: set[asyncio.Task] = set()

    def live(request: Request | None = None) -> WatchTransport | None:
        """The conversation going on; with a request, only if the request carries its id."""
        watch, task, session = current
        if request and not secrets.compare_digest(request.headers.get("X-Watch-Session", ""), session):
            return None
        return watch if watch and not task.done() else None

    async def expire(watch: WatchTransport, task: asyncio.Task):
        while not task.done():
            await asyncio.sleep(min(1.0, idle))
            if time.monotonic() - watch.heard > idle:
                await watch.end()
                return

    @app.post("/watch/start")
    async def start():
        if old := live():
            await old.end()
        watch = WatchTransport()
        task = asyncio.create_task(run(watch))
        current[:] = watch, task, secrets.token_urlsafe(16)
        for t in (task, asyncio.create_task(expire(watch, task))):  # held, or the loop may drop them
            tasks.add(t)
            t.add_done_callback(tasks.discard)
        await asyncio.wait_for(watch.ready.wait(), 30)
        return Response(current[2], media_type="text/plain")

    @app.post("/watch/audio")
    async def audio(request: Request):
        if not (watch := live(request)):
            return Response(status_code=410)  # the conversation has ended: the watch stops
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY:
                return Response(status_code=413)
        watch.heard = time.monotonic()
        await watch.input().feed(bytes(body))
        return Response(status_code=204)

    @app.post("/watch/stop")
    async def stop(request: Request):
        if watch := live(request):
            await watch.end()
        return Response(status_code=204)

    @app.get("/watch/stream")
    async def stream(request: Request):
        if not (watch := live(request)):
            return Response(status_code=410)
        task = current[1]

        async def chunks():
            while not task.done():
                try:
                    yield await asyncio.wait_for(watch.voice.get(), KEEPALIVE)
                except TimeoutError:
                    yield bytes(FRAME)

        return StreamingResponse(chunks(), media_type="application/octet-stream",
                                 headers={"X-Sample-Rate": str(RATE)})
