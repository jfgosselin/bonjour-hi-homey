"""The agent's voice level for the phone's visualizer, measured after the output transport has played the audio,
so the sphere on the phone moves with the voice it hears, not with speech still waiting in the queue."""
import time
from typing import Callable

import numpy as np
from pipecat.frames.frames import BotStoppedSpeakingFrame, OutputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame

PERIOD = 0.05  # 20 levels a second: smooth enough for the eye, small for the data channel


def level(pcm: bytes) -> float:
    """0 (silent) to 1 (loud) from 16-bit PCM: -50 dBFS and below is 0, -10 dBFS and above is 1."""
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if not samples.size:
        return 0.0
    rms = float(np.sqrt(np.mean(samples * samples))) / 32768
    return min(1.0, max(0.0, (20 * float(np.log10(rms + 1e-9)) + 50) / 40))


class VoiceLevel(FrameProcessor):
    """After transport.output(): sends {"voice": level} to the client as an RTVI server message."""

    def __init__(self, period: float = PERIOD, clock: Callable[[], float] = time.monotonic):
        super().__init__()
        self._period, self._clock = period, clock
        self._sent, self._peak = float("-inf"), 0.0

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, OutputAudioRawFrame):
            self._peak = max(self._peak, level(frame.audio))
            now = self._clock()
            if now - self._sent >= self._period:
                await self.push_frame(RTVIServerMessageFrame(data={"voice": round(self._peak, 3)}))
                self._sent, self._peak = now, 0.0
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._peak = 0.0
            await self.push_frame(RTVIServerMessageFrame(data={"voice": 0.0}))
