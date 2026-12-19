import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bench.tts import measure, synthesize_checked


class Fake:
    name = "fake"

    def __init__(self, chunks, delay=0.05):
        self.chunks, self.delay = chunks, delay

    def load(self):
        pass

    def synthesize(self, text, lang, voice_wav, voice_text):
        for _ in range(self.chunks):
            time.sleep(self.delay)
            yield np.zeros(24000, dtype=np.float32), 24000  # 1 s of audio per chunk


def test_measure_streaming(tmp_path):
    r = measure(Fake(3), "bonjour", "fr", Path("fr/v.wav"), "ref", tmp_path / "o.wav")
    assert r["status"] == "ok" and r["streams"] is True
    assert 0.04 < r["ttfa_s"] < 0.12
    assert r["audio_s"] == 3.0 and 0.03 < r["rtf"] < 0.1
    assert sf.info(tmp_path / "o.wav").frames == 72000


def test_single_chunk_is_not_streaming(tmp_path):  # Review Focus 4
    r = measure(Fake(1), "hello", "en", Path("en/v.wav"), "ref", tmp_path / "o.wav")
    assert r["status"] == "ok" and r["streams"] is False and r["cancel_s"] is None


def test_no_audio_is_did_not_run(tmp_path):  # Review Focus 4
    r = measure(Fake(0), "hello", "en", Path("en/v.wav"), "ref", tmp_path / "o.wav")
    assert r["status"] == "did not run" and r["rtf"] is None and r["ttfa_s"] is None
    assert not (tmp_path / "o.wav").exists()


def test_cancel_time_is_measured(tmp_path):
    r = measure(Fake(50, delay=0.02), "hello", "en", Path("en/v.wav"), "ref", tmp_path / "o.wav")
    assert r["cancel_s"] is not None and r["cancel_s"] < 0.5


def test_a_voice_never_speaks_another_language():
    with pytest.raises(ValueError, match="French voice"):
        next(synthesize_checked(Fake(1), "hello", "en", Path("data/voices/fr/claire.wav"), "Bonjour."))
    audio, rate = next(synthesize_checked(Fake(1), "bonjour", "fr", Path("data/voices/fr/claire.wav"), "Bonjour."))
    assert rate == 24000


def test_a_voice_outside_a_language_folder_is_refused():
    with pytest.raises(ValueError):
        next(synthesize_checked(Fake(1), "hello", "en", Path("somewhere/claire.wav"), "Hello."))
