import asyncio

import httpx
import numpy as np
from fastapi import FastAPI
from pipecat.frames.frames import (
    InputAudioRawFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.workers.runner import WorkerRunner

from agent.watch import CEILING, MAX_BODY, RATE, VOICE_GAIN, add_routes, louder_voice

TONE = (8000 * np.sin(2 * np.pi * 220 * np.arange(480) / 24000)).astype(np.int16).tobytes()  # 20 ms at 24 kHz


class FakeAgent(FrameProcessor):
    """Hears 10 frames of audio, ends the user's turn and answers with 0.3 s of 24 kHz audio."""

    def __init__(self):
        super().__init__()
        self.frames = 0

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if not isinstance(frame, InputAudioRawFrame):
            await self.push_frame(frame, direction)
            return
        self.frames += 1
        if self.frames == 10:
            await self.broadcast_frame(UserStoppedSpeakingFrame)
            await self.push_frame(TTSStartedFrame())
            for _ in range(15):
                await self.push_frame(TTSAudioRawFrame(TONE, 24000, 1))
            await self.push_frame(TTSStoppedFrame())


def test_a_conversation_over_http_streams_the_agents_voice_until_stopped_or_idle():
    ended = []

    async def run(watch):  # as bot.run_bot does it, with a fake agent in the middle
        worker = PipelineWorker(Pipeline([watch.input(), FakeAgent(), watch.output()]))

        @watch.event_handler("on_client_disconnected")
        async def gone(transport, client):
            await worker.cancel()

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await runner.run()
        ended.append(True)

    async def main():
        app = FastAPI()
        add_routes(app, run, idle=1.0)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://watch") as client:
            started = await client.post("/watch/start")
            assert started.status_code == 200
            ids = {"X-Watch-Session": started.text}
            # Another device on the network can't listen, talk or hang up without the conversation's id.
            assert (await client.get("/watch/stream")).status_code == 410
            assert (await client.post("/watch/audio", content=bytes(320))).status_code == 410
            assert (await client.post("/watch/stop", headers={"X-Watch-Session": "guess"})).status_code == 204
            assert (await client.post("/watch/audio", content=bytes(MAX_BODY + 2), headers=ids)).status_code == 413
            stream = asyncio.create_task(client.get("/watch/stream", headers=ids))
            for _ in range(5):  # 100 ms of microphone audio at a time
                assert (await client.post("/watch/audio", content=bytes(RATE // 5), headers=ids)).status_code == 204
                await asyncio.sleep(0.1)
            await asyncio.sleep(0.5)  # the reply plays in real time
            assert (await client.post("/watch/stop", headers=ids)).status_code == 204
            response = await asyncio.wait_for(stream, 5)
            assert response.headers["x-sample-rate"] == "16000"
            samples = np.frombuffer(response.content, np.int16)
            assert abs(np.count_nonzero(samples) - RATE * 0.3) < RATE * 0.05  # 0.3 s of voice, resampled to 16 kHz
            assert (await client.post("/watch/audio", content=bytes(320), headers=ids)).status_code == 410
            assert ended == [True]

            ids = {"X-Watch-Session": (await client.post("/watch/start")).text}  # then the watch goes silent
            await asyncio.sleep(2.5)
            assert (await client.post("/watch/audio", content=bytes(320), headers=ids)).status_code == 410
            assert ended == [True, True]

    asyncio.run(main())


def test_the_agents_voice_is_made_louder_but_never_clipped():
    tone = np.sin(2 * np.pi * 220 * np.arange(RATE) / RATE)
    peak = lambda pcm: np.abs(np.frombuffer(pcm, np.int16)).max() / 32768
    quiet, _ = louder_voice((0.05 * 32767 * tone).astype(np.int16).tobytes(), 0.0)
    loud, _ = louder_voice((0.9 * 32767 * tone).astype(np.int16).tobytes(), 0.0)
    assert abs(peak(quiet) - 0.05 * VOICE_GAIN) < 0.002
    assert CEILING - 0.01 < peak(loud) <= CEILING
