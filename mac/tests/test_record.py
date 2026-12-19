import numpy as np

from bench.record import plan_clips, trim_trailing_silence

SENTENCES = [{"lang": "fr", "text": "Allume la lampe."}, {"lang": "en", "text": "Turn it off."},
             {"lang": "fr", "text": "Éteins tout."}, {"lang": "mixed", "text": "Allume le living room light."}]


def test_clips_are_numbered_per_language(tmp_path):
    plan = plan_clips(SENTENCES, tmp_path)
    assert [(p["lang"], p["wav"].name) for p in plan] == [("fr", "01.wav"), ("en", "01.wav"), ("fr", "02.wav"), ("mixed", "01.wav")]
    assert plan[2]["wav"] == tmp_path / "fr" / "02.wav" and plan[2]["text"] == "Éteins tout."


def test_recorded_clips_are_marked_done(tmp_path):
    (tmp_path / "fr").mkdir()
    (tmp_path / "fr" / "01.wav").write_bytes(b"x")
    (tmp_path / "fr" / "01.txt").write_text("Allume la lampe.")
    assert [p["done"] for p in plan_clips(SENTENCES, tmp_path)] == [True, False, False, False]


def test_silence_after_the_last_word_is_cut_to_a_short_tail():
    rate = 16000
    speech = (0.5 * np.sin(np.arange(rate) * 0.1)).astype(np.float32)  # 1 s of sound
    cut = trim_trailing_silence(np.concatenate([speech, np.zeros(2 * rate, dtype=np.float32)]), rate)
    assert abs(len(cut) / rate - 1.2) < 0.03
    assert len(trim_trailing_silence(speech, rate)) == rate  # nothing to cut
    assert len(trim_trailing_silence(np.zeros(rate, dtype=np.float32), rate)) == rate  # no sound at all: left alone


def test_the_reader_is_told_to_speak_only_once_sound_arrives(tmp_path):
    # live recording 2026-12-18: the iPhone microphone sent sound about 1 s late and first words were lost
    import threading
    from bench.record import wait_for_sound
    wav = tmp_path / "01.wav"
    wav.write_bytes(b"\0" * 44)  # ffmpeg writes the header before any sound
    assert not wait_for_sound(wav, timeout_s=0.3)
    threading.Timer(0.2, lambda: wav.write_bytes(b"\0" * 44 + b"\1" * 3200)).start()
    assert wait_for_sound(wav, timeout_s=2)
