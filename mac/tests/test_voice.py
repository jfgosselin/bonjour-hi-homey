import json

import numpy as np
import pytest
import soundfile as sf

from bench.voice import active_voices, add_voice, list_voices, say, use_voice


def _src(path, seconds, rate=44100):
    sf.write(path, np.zeros((int(rate * seconds), 2), dtype=np.float32), rate)
    return path


def test_add_voice_converts_cuts_and_saves(tmp_path):
    out = add_voice(_src(tmp_path / "in.wav", 30), "claire", lambda wav: ("Bonjour à tous.", "fr"), root=tmp_path / "v")
    info = sf.info(out)
    assert out == tmp_path / "v" / "fr" / "claire.wav" and info.samplerate == 24000 and info.channels == 1
    assert abs(info.duration - 20.0) < 0.1
    assert out.with_suffix(".txt").read_text().strip() == "Bonjour à tous."
    assert list_voices(tmp_path / "v") == {"fr": [out], "en": []}


def test_given_language_wins_over_detected(tmp_path):
    out = add_voice(_src(tmp_path / "in.wav", 10), "tom", lambda wav: ("Hello.", None), lang="en", root=tmp_path / "v")
    assert out.parent.name == "en"


@pytest.mark.parametrize("seconds,result,lang,word", [
    (1, ("Hi.", "en"), None, "short"),
    (10, ("Hola.", "es"), None, "language"),
    (10, ("Hi.", None), None, "language"),
    (10, ("  ", "en"), None, "speech")])
def test_bad_voice_files_give_clear_errors(tmp_path, seconds, result, lang, word):
    with pytest.raises(ValueError, match=word):
        add_voice(_src(tmp_path / "in.wav", seconds), "x", lambda wav: result, lang=lang, root=tmp_path / "v")
    assert list_voices(tmp_path / "v") == {"fr": [], "en": []}  # nothing half-saved


def test_unreadable_file(tmp_path):
    (tmp_path / "in.mp3").write_text("not audio")
    with pytest.raises(ValueError, match="read"):
        add_voice(tmp_path / "in.mp3", "x", lambda wav: ("Hi.", "en"), root=tmp_path / "v")


def test_name_must_be_a_plain_word(tmp_path):
    with pytest.raises(ValueError, match="name"):
        add_voice(_src(tmp_path / "in.wav", 10), "../evil", lambda wav: ("Hi.", "en"), root=tmp_path / "v")


def test_an_existing_voice_is_not_overwritten(tmp_path):
    add = lambda: add_voice(_src(tmp_path / "in.wav", 10), "claire", lambda wav: ("Bonjour.", "fr"), root=tmp_path / "v")
    out = add()
    out.with_suffix(".txt").write_text("Transcript corrected by hand.\n")
    with pytest.raises(ValueError, match="exists"):
        add()
    assert out.with_suffix(".txt").read_text() == "Transcript corrected by hand.\n"


def test_add_voice_activates_by_default_and_respects_no_activate(tmp_path):
    root = tmp_path / "v"
    first = add_voice(_src(tmp_path / "a.wav", 6), "claire", lambda wav: ("Bonjour.", "fr"), root=root)
    assert active_voices(root) == {"fr": first}
    second = add_voice(_src(tmp_path / "b.wav", 6), "marc", lambda wav: ("Salut.", "fr"), root=root, activate=False)
    assert second.exists() and active_voices(root) == {"fr": first}


def test_add_voice_slices_from_start_and_normalizes_quiet_audio(tmp_path):
    rate = 24000
    t = np.arange(rate * 5) / rate
    silence = np.zeros(rate * 5, dtype=np.float32)
    quiet_tone = (0.01 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)  # about -43 dB RMS
    src = tmp_path / "quiet.wav"
    sf.write(src, np.concatenate([silence, quiet_tone]), rate)
    out = add_voice(src, "alice", lambda wav: ("Hello there.", "en"), root=tmp_path / "v", start_s=5.0, max_s=4.0)
    audio, sr = sf.read(out, dtype="float32")
    rms_db = 20 * np.log10(np.sqrt(np.mean(audio**2)) + 1e-12)
    assert sr == 24000 and abs(len(audio) / sr - 4.0) < 0.1
    assert rms_db > -25.0


def test_add_voice_rejects_negative_start(tmp_path):
    with pytest.raises(ValueError, match="start"):
        add_voice(_src(tmp_path / "a.wav", 6), "claire", lambda wav: ("Bonjour.", "fr"),
                  root=tmp_path / "v", start_s=-1.0)


def test_use_voice_switches_per_language_validates_and_resets(tmp_path):
    root = tmp_path / "v"
    fr1 = add_voice(_src(tmp_path / "fr1.wav", 5), "claire", lambda wav: ("Bonjour.", "fr"), root=root)
    en1 = add_voice(_src(tmp_path / "en1.wav", 5), "sam", lambda wav: ("Hello.", "en"), root=root)
    en2 = add_voice(_src(tmp_path / "en2.wav", 5), "alex", lambda wav: ("Hi there.", "en"), root=root, activate=False)
    assert active_voices(root) == {"fr": fr1, "en": en1}
    assert use_voice("en", "alex", root=root) == en2
    assert active_voices(root) == {"fr": fr1, "en": en2}
    with pytest.raises(ValueError, match="no English voice"):
        use_voice("en", "claire", root=root)  # French voice cannot be used for English
    with pytest.raises(ValueError, match="no French voice"):
        use_voice("fr", "missing", root=root)
    assert use_voice("en", "default", root=root) is None
    assert active_voices(root) == {"fr": fr1}


def test_active_voices_ignores_missing_and_invalid_entries(tmp_path):
    root = tmp_path / "v"
    root.mkdir()
    (root / "active.json").write_text(json.dumps({"fr": "../evil", "en": "ghost"}))
    assert active_voices(root) == {}
    (root / "active.json").write_text("not json")
    assert active_voices(root) == {}


def test_say_speaks_with_the_active_or_named_voice_and_refuses_a_missing_one(tmp_path):
    class Fake:
        def synthesize(self, text, lang, wav, voice_text):
            self.used = wav
            yield np.zeros(100, dtype=np.float32), 24000
            yield np.zeros(50, dtype=np.float32), 24000

    for name in ("a", "b"):
        (tmp_path / "en").mkdir(exist_ok=True)
        sf.write(tmp_path / "en" / f"{name}.wav", np.zeros(24000, dtype=np.float32), 24000)
    use_voice("en", "a", root=tmp_path)
    fake, out = Fake(), tmp_path / "out" / "p.wav"
    assert say("Hello.", "en", fake, root=tmp_path, out=out) == out and fake.used.stem == "a"
    assert sf.info(out).frames == 150
    say("Hello.", "en", fake, name="b", root=tmp_path, out=out)
    assert fake.used.stem == "b"
    with pytest.raises(ValueError, match="is active"):
        say("Bonjour.", "fr", fake, root=tmp_path, out=out)
    with pytest.raises(ValueError, match="letters"):
        say("Hello.", "en", fake, name="../a", root=tmp_path, out=out)
