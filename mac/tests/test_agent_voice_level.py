import asyncio

import numpy as np
from pipecat.frames.frames import BotStoppedSpeakingFrame, OutputAudioRawFrame
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.tests.utils import run_test

from agent.voice_level import VoiceLevel, level


def tone(db: float, ms: int = 20, rate: int = 24000) -> bytes:
    t = np.arange(rate * ms // 1000) / rate
    amplitude = 10 ** (db / 20) * np.sqrt(2) * 32767  # a sine's RMS is its peak over the square root of 2
    return (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.int16).tobytes()


def test_level_maps_minus_50_to_minus_10_dbfs_onto_0_to_1():
    assert level(b"") == 0.0
    assert level(bytes(960)) == 0.0
    assert abs(level(tone(-30)) - 0.5) < 0.02
    assert level(tone(-3)) == 1.0
    assert level(tone(-70)) == 0.0


def test_levels_are_sent_at_most_once_per_period_and_zero_when_the_voice_stops():
    now = [0.0]

    def clock():
        now[0] += 0.02  # one 20 ms frame per call
        return now[0]

    frames = [OutputAudioRawFrame(tone(-30), 24000, 1) for _ in range(10)] + [BotStoppedSpeakingFrame()]
    down, _ = asyncio.run(run_test(VoiceLevel(period=0.05, clock=clock), frames_to_send=frames,
                                   expected_down_frames=None))
    levels = [f.data["voice"] for f in down if isinstance(f, RTVIServerMessageFrame)]
    # BotStoppedSpeakingFrame is a system frame: the test harness delivers it ahead of the queued audio
    assert levels.count(0.0) == 1
    voiced = [v for v in levels if v]
    assert 3 <= len(voiced) <= 4 and all(abs(v - 0.5) < 0.02 for v in voiced)
    assert sum(isinstance(f, OutputAudioRawFrame) for f in down) == 10  # the audio itself passes on
