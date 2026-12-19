import numpy as np
import soundfile as sf

from bench.combined import first_sentence, run_turn, verdict
from bench.stt import Clip, STTEvent


def test_first_sentence_stops_at_boundary():
    assert first_sentence(iter(["Bien", " sûr. ", "Je", " l'allume."])) == "Bien sûr."
    assert first_sentence(iter(["It is 21.5 degrees", " in the room. Next"])) == "It is 21.5 degrees in the room."


def test_first_sentence_does_not_read_past_the_boundary():
    read = []

    def pieces():
        for p in ["D'accord ! ", "Je m'en occupe.", " Autre chose ?"]:
            read.append(p)
            yield p

    assert first_sentence(pieces()) == "D'accord !" and read == ["D'accord ! "]


def test_first_sentence_without_boundary():
    assert first_sentence(iter(["ok"])) == "ok"
    assert first_sentence(iter([])) == ""
    assert len(first_sentence(iter(["a"] * 500))) == 120


def test_verdict():
    assert verdict(30.0, 0.0, [1.5] * 20)["result"] == "pass"
    assert verdict(30.1, 0.0, [1.0] * 20)["result"] == "fail"  # RAM is strict
    assert verdict(25.0, 0.5, [1.0] * 20)["result"] == "fail"  # swap grew
    assert verdict(25.0, 0.0, [1.6] * 20)["result"] == "M6 candidate"
    assert verdict(25.0, 0.0, [1.0] * 18 + [2.6, 2.6])["result"] == "M6 candidate"
    assert verdict(25.0, 0.0, [2.3] * 20)["result"] == "fail"
    v = verdict(25.0, 0.0, [1.0, 2.0, 3.0])
    assert v["median_s"] == 2.0 and v["ram_peak_gb"] == 25.0 and v["swap_growth_gb"] == 0.0


def test_first_sentence_leaves_thinking_out():
    assert first_sentence(iter(["<think>The user", " greets. Reply.</think>", "Bonjour. ", "Suite"])) == "Bonjour."
    assert first_sentence(iter(["<think>never closed. Still thinking. "])) == ""


class Recognizer:
    name, streaming = "fake", True

    def start(self):
        pass

    def feed(self, samples):
        return []

    def finish(self):
        return STTEvent("allume la lampe", True, "fr")


class Notes:
    def recall(self, query):
        return f"notes for: {query}"


class Speaker:
    name = "fake"

    def synthesize(self, text, lang, voice_wav, voice_text):
        self.said = (text, lang, voice_text)
        yield np.zeros(2400, dtype=np.float32), 24000


def _turn(tmp_path, pieces):
    (tmp_path / "fr").mkdir(exist_ok=True)
    sf.write(tmp_path / "fr" / "01.wav", np.zeros(3200, dtype=np.float32), 16000)  # 0.2 s
    sf.write(tmp_path / "fr" / "claire.wav", np.zeros(2400, dtype=np.float32), 24000)
    (tmp_path / "fr" / "claire.txt").write_text("Bonjour, je suis Claire.\n")
    asked, speaker = [], Speaker()

    def reply(recalled, heard):
        asked.append((recalled, heard))
        yield from pieces

    stage = run_turn(Clip(tmp_path / "fr" / "01.wav", "allume la lampe", "fr"), Recognizer(), Notes(), reply, speaker,
                     tmp_path / "fr" / "claire.wav")
    return stage, asked, speaker


def test_one_turn_goes_through_recognition_recall_reply_and_speech(tmp_path):
    stage, asked, speaker = _turn(tmp_path, ["Bien sûr. ", "Je l'allume."])
    assert asked == [("notes for: allume la lampe", "allume la lampe")]
    assert speaker.said == ("Bien sûr.", "fr", "Bonjour, je suis Claire.")
    assert stage["heard"] == "allume la lampe" and stage["said"] == "Bien sûr."
    parts = stage["stt_s"] + stage["recall_s"] + stage["llm_s"] + stage["tts_s"]
    assert stage["delay_s"] >= 0 and abs(stage["delay_s"] - parts) < 0.01  # the four stages add up to the response delay


def test_a_reply_that_is_only_a_tool_call_still_speaks(tmp_path):
    stage, _, speaker = _turn(tmp_path, [])
    assert stage["said"] == "D'accord." and speaker.said[0] == "D'accord."


def test_text_stops_as_soon_as_the_model_starts_an_action():
    from types import SimpleNamespace as NS

    from bench.combined import _text_pieces

    def chunk(content=None, tool_calls=None):
        return NS(choices=[NS(delta=NS(content=content, tool_calls=tool_calls))])

    read = []

    def stream():
        for c in [chunk("Je m'en occupe. "), chunk(tool_calls=[NS(index=0)]), chunk(tool_calls=[NS(index=0)])]:
            read.append(c)
            yield c

    assert list(_text_pieces(stream())) == ["Je m'en occupe. "]
    assert len(read) == 2  # the rest of the action is not waited for
