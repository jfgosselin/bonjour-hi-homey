import time

import numpy as np
import pytest
import soundfile as sf

from bench.stt import Clip, STTEvent, load_audio_16k_mono, load_clips, measure_clip, summarize


def _wav(path, rate=16000, channels=1, seconds=1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros((int(rate * seconds), channels), dtype=np.float32), rate)


def test_load_clips(tmp_path):
    _wav(tmp_path / "fr" / "01.wav")
    (tmp_path / "fr" / "01.txt").write_text("allume la lumière\n")
    assert load_clips(tmp_path) == [Clip(tmp_path / "fr" / "01.wav", "allume la lumière", "fr")]


def test_missing_reference_names_the_file(tmp_path):
    _wav(tmp_path / "en" / "07.wav")
    with pytest.raises(FileNotFoundError, match="07.txt"):
        load_clips(tmp_path)


def test_stereo_48k_becomes_16k_mono(tmp_path):
    _wav(tmp_path / "x.wav", rate=48000, channels=2, seconds=2.0)
    a = load_audio_16k_mono(tmp_path / "x.wav")
    assert a.ndim == 1 and a.dtype == np.float32 and abs(len(a) - 32000) <= 1


class Fake:
    name, streaming = "fake", True

    def __init__(self, feed_s=0.0, finish_s=0.05, language="en"):
        self.feed_s, self.finish_s, self.language = feed_s, finish_s, language

    def load(self):
        pass

    def start(self):
        self.n = 0

    def feed(self, samples):
        time.sleep(self.feed_s)
        self.n += 1
        return [STTEvent("turn on", False, None)] if self.n == 2 else []

    def finish(self):
        time.sleep(self.finish_s)
        return STTEvent("turn on the light", True, self.language)


def test_measure_clip(tmp_path):
    _wav(tmp_path / "c.wav", seconds=2.0)
    r = measure_clip(Fake(), Clip(tmp_path / "c.wav", "Turn off the light.", "en"), pace=20)
    assert (r["errors"], r["words"]) == (1, 4) and r["lang_ok"] is True and r["text"] == "turn on the light"
    assert 0.04 < r["final_delay_s"] < 0.15 and r["first_partial_s"] < 0.1


def test_slow_recognizer_delay_counts(tmp_path):  # Review Focus 3
    _wav(tmp_path / "c.wav", seconds=2.0)  # 20 pieces; at pace 20 the audio lasts 0.1 s
    r = measure_clip(Fake(feed_s=0.02), Clip(tmp_path / "c.wav", "turn on the light", "en"), pace=20)
    assert r["final_delay_s"] > 0.3  # 20 x 0.02 s of work, minus 0.1 s of audio, plus finish


def test_language_is_scored_only_when_it_can_be(tmp_path):
    _wav(tmp_path / "c.wav")
    clip = lambda lang: Clip(tmp_path / "c.wav", "turn on the light", lang)
    assert measure_clip(Fake(), clip("mixed"), pace=20)["lang_ok"] is None
    assert measure_clip(Fake(language=None), clip("en"), pace=20)["lang_ok"] is None
    assert measure_clip(Fake(), clip("fr"), pace=20)["lang_ok"] is False
    assert measure_clip(Fake(language="de"), clip("fr"), pace=20)["lang_ok"] is False  # a third language is a wrong answer


def test_summarize_per_language():
    rows = [{"lang": "fr", "errors": 1, "words": 10, "final_delay_s": 0.2, "first_partial_s": 0.5, "lang_ok": True},
            {"lang": "fr", "errors": 3, "words": 5, "final_delay_s": 0.4, "first_partial_s": None, "lang_ok": False},
            {"lang": "mixed", "errors": 2, "words": 4, "final_delay_s": 0.9, "first_partial_s": 0.7, "lang_ok": None}]
    s = summarize(rows)
    assert s["wer_fr"] == 0.2667 and s["wer_mixed"] == 0.5 and s["wer_en"] is None  # 4 errors in 15 words, not the mean of 0.1 and 0.6
    assert s["final_delay_s_median"] == 0.4 and s["first_partial_s_median"] == 0.6 and s["lang_accuracy"] == 0.5
