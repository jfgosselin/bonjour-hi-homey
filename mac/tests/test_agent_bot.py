import asyncio
import json
import os
from types import SimpleNamespace

from pipecat.frames.frames import LLMContextFrame, ManuallySwitchServiceFrame, TranscriptionFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language

from agent.bot import (
    DEVICE_NOTE,
    MEMORY_NOTE,
    PLAY_AGAIN,
    AckLLM,
    LanguageSwitch,
    TurnPrompt,
    _cached_voice_state,
    action_asked,
    configured_voices,
    is_local,
    same_origin,
    system_prompt,
)


class FakeSkill:
    """The Skill protocol of agent/skill.py."""

    name = "homey"

    def instructions(self) -> str:
        return "Devices\n[Salon]\nd1 Lampe (light): onoff"

    def tools(self):
        return []

    def register(self, llm) -> None:
        pass


class FakeMemory:
    """The recall part of LongTermMemory (plan, T16): dated passages, "" when none."""

    def __init__(self, passages: str):
        self.passages, self.asked = passages, []

    def recall(self, text: str) -> str:
        self.asked.append(text)
        return self.passages


def test_prompt_order_instructions_then_skills_then_language():
    prompt = system_prompt("You are a voice assistant.", [FakeSkill()], "fr")
    assert prompt.index("You are a voice assistant.") < prompt.index("Devices") < prompt.index("French")


def test_prompt_without_memory_or_skills():
    prompt = system_prompt("Base.", [], "en")
    assert prompt.startswith("Base.") and "English" in prompt and "remember" not in prompt


def run_turns(turns: list, memory: FakeMemory, tts: dict):
    """Each (words heard, language detected) is one user turn, in one connection;
    returns the voice switches and the prompt of each turn."""
    switch, frames, contexts = LanguageSwitch(tts), [], []
    for said, language in turns:
        contexts.append(LLMContext([{"role": "system", "content": ""}, {"role": "user", "content": said}]))
        frames += [TranscriptionFrame(said, "", "", language=language, finalized=True),
                   LLMContextFrame(contexts[-1]), SleepFrame(0.05)]  # the user speaks again later
    pipeline = Pipeline([switch, TurnPrompt("Base.", [FakeSkill()], memory, switch)])
    down, _ = asyncio.run(run_test(pipeline, frames_to_send=frames))
    switched = [f.service for f in down if isinstance(f, ManuallySwitchServiceFrame)]
    return switched, [c.messages[0]["content"] for c in contexts], [c.messages[1]["content"] for c in contexts]


def two_voices():
    return {"fr": FrameProcessor(), "en": FrameProcessor()}


def test_the_first_sentence_sets_the_language_of_the_conversation():
    tts, memory = two_voices(), FakeMemory("2026-12-01: the cat is Mimi")
    switched, prompts, said = run_turns([("what is my cat called", Language.EN),
                                         ("et le chien", None)], memory, tts)
    assert switched == [tts["en"]]
    assert all("English" in p for p in prompts)
    assert prompts[0] == prompts[1]  # the system message stays the same, so llama.cpp reuses what it has read
    assert said[0].startswith("what is my cat called") and said[0].endswith("the cat is Mimi]")
    assert memory.asked == ["what is my cat called", "et le chien"]  # memory is read at every user turn


def test_a_french_sentence_corrects_a_conversation_heard_as_english():
    tts = two_voices()
    switched, prompts, _ = run_turns([("what a nice day", Language.EN), ("raconte une histoire de dragon", Language.FR),
                                      ("yeah I was only kidding", Language.EN)], FakeMemory(""), tts)
    assert switched == [tts["en"], tts["fr"]]  # and French then stays
    assert "French" in prompts[-1]


def test_english_asked_for_stays_english():
    tts = two_voices()
    switched, _, _ = run_turns([("speak English please", Language.EN), ("raconte une histoire", Language.FR)],
                               FakeMemory(""), tts)
    assert switched == [tts["en"]]


def test_the_language_changes_when_the_user_asks_for_it():
    start = {"en": ("hello there my friend", Language.EN), "fr": ("bonjour mon ami cher", Language.FR)}
    for asked, heard_as, before, wanted in [("Parle-moi en français s'il te plaît", Language.FR, "en", "fr"),
                                           ("Speak English please", Language.EN, "fr", "en"),
                                           ("tu peux me répondre en anglais", Language.FR, "fr", "en"),
                                           ("can you talk in French", Language.EN, "en", "fr")]:
        tts = two_voices()
        switched, prompts, _ = run_turns([start[before], (asked, heard_as)], FakeMemory(""), tts)
        assert switched and switched[-1] is tts[wanted], asked
        assert ("French" if wanted == "fr" else "English") in prompts[-1], asked


def test_a_question_about_the_other_language_keeps_the_conversation_language():
    tts = two_voices()
    switched, prompts, _ = run_turns([("bonjour comment ça va", Language.FR),
                                   ("comment dit-on pain en anglais", Language.EN)], FakeMemory(""), tts)
    assert switched == [] and all("French" in p for p in prompts)


def test_a_reply_of_one_or_two_words_or_no_language_keeps_the_voice():
    # live test 2026-12-18: a French "Oui" was heard as the English "We." and the voice went English
    switched, prompts, _ = run_turns([("We.", Language.EN), ("what is my cat called", None)], FakeMemory(""), two_voices())
    assert switched == [] and all("French" in p for p in prompts)


def test_only_this_network_and_the_tailnet_reach_the_agent():
    for host in ["127.0.0.1", "192.168.1.20", "10.0.0.5", "100.101.102.103", "fd7a:115c:a1e0::1"]:
        assert is_local(host), host
    for host in ["8.8.8.8", "2001:4860:4860::8888", "::ffff:8.8.8.8", None, "not an address"]:
        assert not is_local(host), host
    assert is_local("::ffff:192.168.1.20")


def test_a_page_from_another_site_cannot_call_the_agent():
    assert same_origin(None, "mac.local:7860")  # the iPhone app and scripts send no Origin
    assert same_origin("http://mac.local:7860", "mac.local:7860")  # Pipecat's test page on the agent itself
    assert same_origin(None, "my-mac.tail1234.ts.net:7860") and same_origin(None, "192.168.1.20:7860")
    assert not same_origin("https://evil.example", "mac.local:7860")
    assert not same_origin("http://evil.example:7860", "evil.example:7860")  # a name rebound to this Mac
    assert not same_origin(None, "evil.example:7860")
    assert same_origin(None, "[::1]:7860") and same_origin(None, "[fd7a:115c:a1e0::1]:7860")  # IPv6, tailnet


def test_start_up_reads_devices_warms_the_engine_then_summarizes(monkeypatch):
    import agent.bot as bot

    calls = []

    class Homey:
        name = "homey"

        async def refresh(self):
            calls.append("refresh")
            return True

    class Memory:
        async def warm_up(self):
            calls.append("memory warm up")
            raise ConnectionError("Ollama is not up yet")  # the rest of the start goes on

        async def summarize_pending(self, url, model):
            calls.append("summaries")

    async def warm_up(skills):
        calls.append("warm up")

    async def nightly(homey, skills):
        calls.append("nightly")

    monkeypatch.setattr(bot, "warm_up", warm_up)
    monkeypatch.setattr(bot, "nightly_refresh", nightly)
    homey = Homey()
    asyncio.run(bot.start_up(homey, Memory(), [homey]))
    assert calls == ["refresh", "memory warm up", "warm up", "summaries", "nightly"]


def test_a_stop_word_alone_stops_the_agent_without_an_answer():
    context = LLMContext([{"role": "system", "content": ""}, {"role": "user", "content": "Arrête."}])
    down, _ = asyncio.run(run_test(TurnPrompt("Base.", [], FakeMemory(""), LanguageSwitch({})),
                                   frames_to_send=[LLMContextFrame(context)]))
    assert not any(isinstance(f, LLMContextFrame) for f in down)


def chunk(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content, tool_calls=tool_calls))])


class FakeStream:
    def __init__(self, chunks):
        self.chunks, self.closed = chunks, False

    async def __aiter__(self):
        for c in self.chunks:
            yield c

    async def close(self):
        self.closed = True


def test_a_request_for_the_home_is_recognized_and_small_talk_is_not():
    for text in ("Euh, peux-tu me jouer Chet Baker dans la cuisine?", "Play Chet Baker in my kitchen.",
                 "La musique elle ne joue toujours pas dans la cuisine.", "Turn on kitchen light", "Light at 10% in the kitchen.",
                 "Mets la lumière à 10 % dans la cuisine.", "Éteins le salon.", "Turn the desk lamp off, please.",
                 "Arrête la musique.", "Mele Harbor Lights à soixante pour cent.", "Quelle est la météo dehors ?",
                 "Lights in the kitchen.", "Music in the salon, something relaxing.",
                 "Met du jazz dans la cuisine.", "Is the kitchen light on?", "Quelle est la température dans le bureau?"):
        assert action_asked(text), text
    for text in ("Talk in French.", "Do you play chess?", "Qui a inventé la lumière?", "I love jazz music.",
                 "Mets-toi à ma place.", "What is a jazz standard?", "Combien font dix-sept pour cent de deux cents ?", "Je suis dans la cuisine.", "Okay, that's it.",
                 "Raconte-moi une histoire.", "Mets le thermostat en mode away.", "Play Chet Baker."):  # no room: the assistant may ask for it
        assert not action_asked(text), text


def test_music_reported_missing_is_asked_for_again():
    def told(text):
        _, _, said = run_turns([(text, Language.FR)], FakeMemory(""), two_voices())
        return PLAY_AGAIN in said[0]

    for text in ("La musique elle ne joue toujours pas dans la cuisine.", "La musique ne joue pas.",
                 "Il n'y a toujours pas de musique qui joue dans la cuisine.", "There is still no music playing.",
                 "The music isn't playing in the kitchen.", "J'entends pas la musique."):
        assert told(text) and action_asked(text), text
    for text in ("Arrête la musique.", "Ne joue pas de musique dans la cuisine.", "Don't play music in the kitchen.",
                 "Joue du jazz dans la cuisine.", "J'aime la musique."):
        assert not told(text), text


def test_a_request_for_the_home_must_call_an_action():
    llm = AckLLM(SimpleNamespace(language="fr"), api_key="local", base_url="http://127.0.0.1:1/v1",
                 settings=AckLLM.Settings(model="m"))

    def choice(*messages, tools=("a tool",)):
        return llm.build_chat_completion_params(
            {"messages": list(messages), "tools": list(tools), "tool_choice": "auto"})["tool_choice"]

    asked = {"role": "user", "content": "Joue du jazz dans la cuisine."}
    assert choice(asked) == "required"
    assert choice(asked, {"role": "tool", "content": "error"}) == "auto"  # it can now say what went wrong
    assert choice(asked, tools=()) == "auto"
    assert choice({"role": "user", "content": f"Milli harbor lights.{DEVICE_NOTE}d1 Harbor Lights]"}) == "required"
    assert choice({"role": "user", "content": f"Bonjour.{MEMORY_NOTE}[2026-12-21] Allume la cuisine.]"}) == "auto"


def spoken_acks(chunks, language="en") -> list[str]:
    llm = AckLLM(SimpleNamespace(language=language), api_key="local", base_url="http://127.0.0.1:1/v1",
                 settings=AckLLM.Settings(model="m"))
    pushed = []

    async def push_frame(frame, direction=None):
        pushed.append(frame.text)

    llm.push_frame = push_frame
    stream = FakeStream(chunks)

    async def drain():
        return [c async for c in llm._ack_first_action(stream)]

    assert len(asyncio.run(drain())) == len(chunks) and stream.closed
    return pushed


def test_acknowledgment_as_soon_as_an_action_starts():
    call = [SimpleNamespace(index=0)]
    assert spoken_acks([chunk(tool_calls=call), chunk(tool_calls=call)]) == ["Okay."]
    assert spoken_acks([chunk(tool_calls=call)], "fr") == ["D'accord."]
    assert spoken_acks([chunk(content="Je l'allume."), chunk(tool_calls=call)]) == []  # the model already spoke
    assert spoken_acks([chunk(content="Il fait beau.")]) == []


def test_configured_voices_uses_active_voice_and_falls_back_to_defaults(tmp_path):
    root = tmp_path / "voices"
    assert configured_voices(root) == {"fr": (Language.FR, "estelle"), "en": (Language.EN, "alba")}
    en_wav = root / "en" / "custom.wav"
    en_wav.parent.mkdir(parents=True)
    en_wav.write_bytes(b"wav")
    (root / "active.json").write_text(json.dumps({"en": "custom"}))
    assert configured_voices(root) == {"fr": (Language.FR, "estelle"), "en": (Language.EN, str(en_wav))}
    en_wav.unlink()
    assert configured_voices(root) == {"fr": (Language.FR, "estelle"), "en": (Language.EN, "alba")}


def test_cached_voice_state_reuses_entry_and_refreshes_on_mtime_change(tmp_path, monkeypatch):
    import agent.bot as bot

    wav = tmp_path / "voice.wav"
    wav.write_bytes(b"v1")
    calls = []

    def fake_get(self, audio_conditioning, truncate=False):
        calls.append(str(audio_conditioning))
        return object()

    monkeypatch.setattr(bot, "_voice_states", {})
    monkeypatch.setattr(bot, "_get_voice_state", fake_get)
    model = object()
    s1 = _cached_voice_state(model, str(wav))
    s2 = _cached_voice_state(model, str(wav))
    assert s1 is s2 and len(calls) == 1
    stat = wav.stat()
    os.utime(wav, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    s3 = _cached_voice_state(model, str(wav))
    assert s3 is not s1 and len(calls) == 2


def test_warm_up_caches_exactly_the_start_every_conversation_shares(monkeypatch):
    # live test 2026-12-21: a warm-up ending with its own "Bonjour" was never reused, the first answer took 8 s
    import httpx
    from agent import bot
    sent = []

    def engine(request):
        body = json.loads(request.content)
        sent.append((request.url.path, body))
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "<sys>" + body["messages"][1]["content"] + "<end>"})
        return httpx.Response(200, json={})
    real = httpx.AsyncClient
    monkeypatch.setattr(bot.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(engine), **kw))
    asyncio.run(bot.warm_up([FakeSkill()]))
    assert [p for p, _ in sent] == ["/apply-template", "/completion"]
    assert sent[1][1] == {"prompt": "<sys>", "n_predict": 0, "cache_prompt": True}


def test_an_answer_starts_speaking_at_its_first_comma_then_goes_by_sentences():
    from agent.bot import FirstClauseAggregator

    async def pieces(chunks):
        agg, out = FirstClauseAggregator(), []
        for c in chunks:
            out += [a.text async for a in agg.aggregate(c)]
        out.append((await agg.flush()).text)
        return out
    said = asyncio.run(pieces(["Avec plaisir", ", voici, pour toi,", " une histoire! Je lance", " du jazz, doux."]))
    assert said == ["Avec plaisir,", "voici, pour toi, une histoire!", "Je lance du jazz, doux."]
    assert asyncio.run(pieces(["Oui, ", "c'est fait."])) == ["Oui, c'est fait."]  # one word is too short to say alone
    assert asyncio.run(pieces(["Bon. Alors, voilà."])) == ["Bon.", "Alors, voilà."]
