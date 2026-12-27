import asyncio
from types import SimpleNamespace

from pipecat.frames.frames import LLMContextFrame, TTSAudioRawFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import run_test

from agent.bot import AckLLM, LanguageSwitch, SpokenPocketTTSService, TurnPrompt, system_prompt
from agent.soul import PAUSE_SECONDS, Soul, clean_spoken, load_soul, parse_soul

SAMPLE_SOUL = """# Soul

You are Nova.
- **"Sure"** is your signature. Short and warm.

## Character Reinforcement Note

<!-- a note for the author -->
You are Nova. Short sentences.
"""


def test_parse_soul_extracts_body_reinforcement_and_signature_ack():
    soul = parse_soul(SAMPLE_SOUL)
    assert "You are Nova." in soul.body
    assert "Character Reinforcement Note" not in soul.body
    assert soul.reinforcement == "You are Nova. Short sentences."
    assert "<!--" not in soul.reinforcement
    assert soul.ack == "Sure."


SAMPLE_FR_SOUL = """# Soul
<!-- ack: C'est parti! -->

Tu es Gaston.

## Note de renforcement du personnage

<!-- une note pour l'auteur -->
Parle comme un animateur de radio.
"""


def test_parse_soul_supports_explicit_ack_comment():
    soul = parse_soul("<!-- ack: Ouais -->\nTu es direct.")
    assert soul.body == "Tu es direct." and soul.ack == "Ouais."


def test_parse_soul_handles_french_reinforcement_heading():
    soul = parse_soul(SAMPLE_FR_SOUL)
    assert "Tu es Gaston." in soul.body
    assert "Note de renforcement" not in soul.body
    assert soul.reinforcement == "Parle comme un animateur de radio."
    assert soul.ack == "C'est parti!"


def test_load_soul_is_per_language(tmp_path):
    (tmp_path / "en.md").write_text(SAMPLE_SOUL)
    assert load_soul("en", tmp_path) is not None
    assert load_soul("fr", tmp_path) is None


def test_clean_spoken_handles_pauses_stage_directions_and_bold():
    assert clean_spoken("...") == ("", True)
    assert clean_spoken("*pauses*") == ("", True)
    assert clean_spoken("   ") == ("", False)
    assert clean_spoken("*pauses* Done.") == ("Done.", False)
    assert clean_spoken("**Yeah.** [quietly] Noted.") == ("Yeah. Noted.", False)
    assert clean_spoken("On va *Let's go*, mon chum!") == ("On va Let's go, mon chum!", False)
    assert clean_spoken("...No.") == ("...No.", False)


def test_system_prompt_places_soul_after_instructions():
    soul = parse_soul(SAMPLE_SOUL)
    prompt = system_prompt("Base.", [], "en", soul=soul)
    assert prompt.index("Base.") < prompt.index("You are Nova.")
    assert "Short sentences." not in prompt  # the reminder goes with the user's words, late in the conversation


def test_turn_prompt_applies_soul_to_english_only_and_reinforces_at_ten_messages(tmp_path):
    (tmp_path / "en.md").write_text(SAMPLE_SOUL)
    souls = lambda lang: load_soul(lang, tmp_path)

    switch = LanguageSwitch({})
    switch.language = "fr"
    fr_ctx = LLMContext([{"role": "system", "content": ""}, {"role": "user", "content": "Bonjour"}])
    asyncio.run(run_test(TurnPrompt("Base.", [], None, switch, souls=souls), frames_to_send=[LLMContextFrame(fr_ctx)]))
    assert "You are Nova." not in fr_ctx.messages[0]["content"]

    switch.language = "en"
    en_ctx = LLMContext([{"role": "system", "content": ""}, {"role": "user", "content": "Hello"}])
    asyncio.run(run_test(TurnPrompt("Base.", [], None, switch, souls=souls), frames_to_send=[LLMContextFrame(en_ctx)]))
    assert "You are Nova." in en_ctx.messages[0]["content"]
    assert "Short sentences." not in en_ctx.messages[0]["content"]

    history = [{"role": "system", "content": ""}]
    for i in range(5):
        history += [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]
    long_ctx = LLMContext(history)
    asyncio.run(run_test(TurnPrompt("Base.", [], None, switch, souls=souls), frames_to_send=[LLMContextFrame(long_ctx)]))
    assert "Short sentences." not in long_ctx.messages[0]["content"]  # the system message never changes
    assert long_ctx.messages[-2]["content"].startswith("u4") and "Short sentences." in long_ctx.messages[-2]["content"]
    asyncio.run(run_test(TurnPrompt("Base.", [], None, switch, souls=souls), frames_to_send=[LLMContextFrame(long_ctx)]))
    assert sum("Short sentences." in str(m["content"]) for m in long_ctx.messages) == 1  # once


def test_ack_llm_uses_soul_ack_in_english_and_keeps_french_default(tmp_path):
    (tmp_path / "en.md").write_text(SAMPLE_SOUL)
    souls = lambda lang: load_soul(lang, tmp_path)

    class Stream:
        async def __aiter__(self):
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[SimpleNamespace(index=0)]))])

        async def close(self):
            pass

    for lang, expected in [("en", "Sure."), ("fr", "D'accord.")]:
        llm = AckLLM(SimpleNamespace(language=lang), souls=souls, api_key="local",
                     base_url="http://127.0.0.1:1/v1", settings=AckLLM.Settings(model="m"))
        pushed = []

        async def push_frame(frame, direction=None):
            pushed.append(frame.text)

        llm.push_frame = push_frame

        async def drain():
            return [c async for c in llm._ack_first_action(Stream())]

        asyncio.run(drain())
        assert pushed == [expected]


def test_spoken_tts_emits_silence_on_pause_and_cleans_stage_directions(monkeypatch):
    svc = object.__new__(SpokenPocketTTSService)
    svc._model = SimpleNamespace(sample_rate=24000)
    seen = []

    async def fake_parent(self, text, context_id):
        seen.append((text, context_id))
        yield TTSAudioRawFrame(audio=b"\x01\x02", sample_rate=24000, num_channels=1, context_id=context_id)

    monkeypatch.setattr("pipecat.services.pocket_tts.tts.PocketTTSService.run_tts", fake_parent)

    async def collect(text):
        return [f async for f in svc.run_tts(text, "ctx")]

    pause_frames = asyncio.run(collect("..."))
    assert len(pause_frames) == 1 and isinstance(pause_frames[0], TTSAudioRawFrame)
    assert len(pause_frames[0].audio) == int(24000 * PAUSE_SECONDS) * 2
    assert set(pause_frames[0].audio) == {0}
    assert seen == []

    assert asyncio.run(collect("   ")) == []

    spoken = asyncio.run(collect("*pauses* Done."))
    assert len(spoken) == 1 and seen == [("Done.", "ctx")]
