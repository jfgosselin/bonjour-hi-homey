import asyncio

import numpy as np
from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.tests.utils import run_test
from pipecat.transcriptions.language import Language

from agent.stt import LocalSTTService
from bench.stt import STTEvent


class FakeRecognizer:
    """The start/feed/finish shape of bench.stt_adapters.Nemotron, without the model."""

    def __init__(self, final: STTEvent):
        self.final, self.fed, self.heard = final, 0, ""

    def start(self):
        self.fed, self.heard = 0, ""

    def feed(self, samples):
        self.fed += len(samples)
        self.heard = (self.heard + " mot").strip()
        return [STTEvent(self.heard, False, None)]

    def finish(self):
        return self.final


def audio(ms: int) -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=np.full(16 * ms, 1000, np.int16).tobytes(), sample_rate=16000, num_channels=1)


def transcripts(final: STTEvent, frames) -> tuple[list, FakeRecognizer]:
    rec = FakeRecognizer(final)
    down, _ = asyncio.run(run_test(LocalSTTService(rec), frames_to_send=frames))
    return [f for f in down if isinstance(f, (InterimTranscriptionFrame, TranscriptionFrame))], rec


def test_partials_while_speaking_then_final_text_with_language():
    out, _ = transcripts(STTEvent("bonjour tout le monde", True, "fr"),
                         [VADUserStartedSpeakingFrame(), audio(20), audio(20), VADUserStoppedSpeakingFrame()])
    assert [type(f) for f in out[:-1]] == [InterimTranscriptionFrame] * len(out[:-1]) and len(out) >= 3
    assert out[-1].text == "bonjour tout le monde" and out[-1].language == Language.FR and out[-1].finalized


def test_english_final():
    out, _ = transcripts(STTEvent("turn on the light", True, "en"),
                         [VADUserStartedSpeakingFrame(), audio(20), VADUserStoppedSpeakingFrame()])
    assert out[-1].language == Language.EN


def test_audio_just_before_the_voice_detector_fires_is_heard():
    # The detector starts a turn about 0.2 s after the first word: that audio must reach the model.
    _, rec = transcripts(STTEvent("oui", True, "fr"),
                         [audio(200), VADUserStartedSpeakingFrame(), audio(20), VADUserStoppedSpeakingFrame()])
    assert rec.fed == 16 * 220


def test_no_transcript_outside_speech_nor_when_nothing_was_heard():
    out, rec = transcripts(STTEvent("", True, None),
                           [audio(20), VADUserStartedSpeakingFrame(), VADUserStoppedSpeakingFrame(), audio(20)])
    assert [f for f in out if isinstance(f, TranscriptionFrame)] == []


def test_the_language_is_guessed_from_the_words():
    from agent.stt import guess_language
    # owner's mixed speech: English device names in a French sentence stay French
    assert guess_language("Mets les Shelf Lights à dix pour cent.") == "fr"
    assert guess_language("Est-ce que le Dryer Leak Sensor a détecté une fuite ?") == "fr"
    assert guess_language("Allume la lumière du salon") == "fr"
    assert guess_language("Turn off the dining lights, please.") == "en"
    assert guess_language("What did I tell you last month about my sister's birthday?") == "en"
    assert guess_language("Okay.") is None


class FakeParakeet:
    """The start/feed/finish shape of bench.stt_adapters.Parakeet: text only when asked, from all the audio."""

    def start(self):
        self.samples = 0

    def feed(self, samples):
        self.samples += len(samples)
        return []

    def finish(self):
        return STTEvent(" ".join("turn on the light".split()[:self.samples // 8000]), True, None)


def test_parakeet_gives_partial_text_every_half_second_so_barge_in_can_count_words():
    from agent.stt import LiveParakeet
    rec = LiveParakeet(FakeParakeet())
    rec.start()
    partials = [e for _ in range(15) for e in rec.feed(np.zeros(1600, np.float32))]  # 1.5 s in 0.1 s pieces
    assert [e.text for e in partials] == ["turn", "turn on", "turn on the"] and not any(e.final for e in partials)
    final = rec.finish()
    assert final.final and final.text == "turn on the" and final.language == "en"


def test_partial_text_stops_after_15_s_so_a_long_noise_does_not_grow_the_work():
    from agent.stt import LiveParakeet

    class Counting(FakeParakeet):
        calls = 0

        def finish(self):
            self.calls += 1
            return STTEvent("turn on the light", True, None)

    inner = Counting()
    rec = LiveParakeet(inner)
    rec.start()
    for _ in range(600):  # 60 s in 0.1 s pieces
        rec.feed(np.zeros(1600, np.float32))
    assert inner.calls == 30  # one every 0.5 s for the first 15 s
