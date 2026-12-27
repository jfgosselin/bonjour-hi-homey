"""The voice agent: SmallWebRTC in, Parakeet, turn rules, Gemma on llama.cpp, Pocket TTS, SmallWebRTC out.

Run with: uv run python -m agent.bot -t webrtc --host 0.0.0.0   (agent/start.sh does this)
"""
import asyncio
import functools
import ipaddress
import re
import socket
import os
from datetime import datetime
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from dotenv import load_dotenv
from loguru import logger
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.frames.frames import (
    LLMContextFrame,
    ManuallySwitchServiceFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TranscriptionFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.service_switcher import ServiceSwitcher
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import NOT_GIVEN, LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregatorParams, LLMContextAggregatorPair, LLMUserAggregatorParams)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments, SmallWebRTCRunnerArguments
from pipecat.utils.context.llm_context_summarization import LLMAutoContextSummarizationConfig
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.pocket_tts.tts import PocketTTSService, language_to_pocket_tts_language
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.text.base_text_aggregator import Aggregation, TextType
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator
from pipecat.workers.runner import WorkerRunner
from pocket_tts import TTSModel

import httpx

from agent.homey_skill import REFRESH_AT, ZONE_WORDS, HomeySkill, _plain, seconds_until
from agent.interaction_log import InteractionLog
from agent.memory import LongTermMemory, MemorySkill
from agent.music_skill import ROOM_WORDS, MusicSkill
from agent.skill import Skill
from agent.soul import PAUSE_SECONDS, REINFORCE_AT, Soul, clean_spoken, load_soul, spoken_delivery
from agent.stt import LocalSTTService, load_recognizer
from agent.turns import DropEcho, Echo, HeardSpoken, STOP_WORDS, StopWordsOrMinWords
from agent.voice_level import VoiceLevel
from bench.voice import VOICES as VOICES_DIR, active_voices

load_dotenv(override=True)

PROMPT = Path("data/prompts/system.md")  # your own system prompt, kept out of git; the default is used without it
INSTRUCTIONS = (PROMPT if PROMPT.is_file() else Path(__file__).parent.parent / "bench" / "prompts" / "system.md").read_text()
LLM_URL, LLM_MODEL = "http://127.0.0.1:8082/v1", "gemma-4"
VOICES = {"fr": (Language.FR, "estelle"), "en": (Language.EN, "alba")}  # predefined Pocket TTS voices
NAMES = {"fr": "French", "en": "English"}
ACK = {"fr": "D'accord.", "en": "Okay."}  # decision Q31
TAILSCALE = ipaddress.ip_network("100.64.0.0/10")

# shortcut: one Pocket TTS model per language for the whole process, shared by every connection
# (PocketTTSService loads its own in __init__); move to a pool if two clients ever talk at once.
TTSModel.load_model = staticmethod(functools.cache(TTSModel.load_model))

_voice_states: dict[tuple, object] = {}
_get_voice_state = TTSModel.get_state_for_audio_prompt


def _cached_voice_state(self, audio_conditioning, truncate: bool = False):
    if not isinstance(audio_conditioning, (str, Path)) or truncate:
        return _get_voice_state(self, audio_conditioning, truncate=truncate)
    path = Path(audio_conditioning)
    if path.suffix.lower() in (".wav", ".safetensors", ".mp3", ".flac", ".ogg") and path.is_file():
        key = (id(self), str(path.resolve()), path.stat().st_mtime_ns)
    else:
        key = (id(self), str(audio_conditioning))
    if key not in _voice_states:
        _voice_states[key] = _get_voice_state(self, audio_conditioning, truncate=truncate)
    return _voice_states[key]


TTSModel.get_state_for_audio_prompt = _cached_voice_state


def configured_voices(root: Path = VOICES_DIR) -> dict[str, tuple[Language, str]]:
    """Active cloned voice per language when set, otherwise the predefined Pocket TTS voice."""
    active = active_voices(root)
    return {lang: (language, str(active[lang]) if lang in active else default)
            for lang, (language, default) in VOICES.items()}


# an action the model wrote as words instead of calling it (live test 2026-12-21: "action: set_capability{...}")
ACTION_TEXT = re.compile(r"set_capability|get_device|set_lights|play_music|stop_music|device_id|<\||[{}]|\bd\d{1,3}\b")


class FirstClauseAggregator(SimpleTextAggregator):
    """Sentences, except that an answer's first words go to the voice at its first comma: a long first sentence
    ("Avec plaisir, voici une histoire de dragon!") kept the user waiting up to 0.4 s more (2026-12-21)."""

    MIN_WORDS = 2
    _started = False

    async def aggregate(self, text: str):
        for char in text:  # one character at a time, as SimpleTextAggregator itself works
            if not self._started and char == "," and len(self._text.split()) >= self.MIN_WORDS:
                clause, self._started = (self._text + char).strip(" "), True
                await self.reset()
                yield Aggregation(text=clause, type=TextType.SENTENCE)
                continue
            async for piece in super().aggregate(char):
                self._started = True  # a full sentence came first
                yield piece

    async def flush(self):
        self._started = False  # the next answer starts again
        return await super().flush()

    async def handle_interruption(self):
        self._started = False
        await super().handle_interruption()


class CleanPocketTTSService(PocketTTSService):
    """Pocket TTS that never reads out an action, a device id or template markup."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        old = self._text_aggregator
        self._text_aggregator = FirstClauseAggregator(aggregation_type=old._aggregation_type, language=old.language)

    async def run_tts(self, text: str, context_id: str):
        if ACTION_TEXT.search(text):
            logger.warning(f"not spoken, it looks like an action: {text[:120]!r}")
            return
        async for frame in super().run_tts(text, context_id):
            yield frame


class SpokenPocketTTSService(CleanPocketTTSService):
    """Pocket TTS with soul-friendly delivery: strips stage directions and turns pause-only chunks into silence."""

    async def run_tts(self, text: str, context_id: str):
        cleaned, is_pause = clean_spoken(text)
        if not cleaned:
            if is_pause:
                rate = self._model.sample_rate
                silence = bytes(int(rate * PAUSE_SECONDS) * 2)  # 16-bit mono PCM silence
                yield TTSAudioRawFrame(audio=silence, sample_rate=rate, num_channels=1, context_id=context_id)
            return
        async for frame in super().run_tts(cleaned, context_id):
            yield frame


MEMORY_NOTE = "\n\n[What you remember about the user, for this answer only:\n"


def system_prompt(instructions: str, skills: list[Skill], language: str, soul: Soul | None = None) -> str:
    """Spec 8.5: instructions, then each skill's, then the language. Nothing here changes from turn to turn:
    llama.cpp then reuses the whole conversation it has already read, instead of reading it again at each turn
    (recalled memory and the soul's late reminder go with the user's words; see TurnPrompt)."""
    parts = [instructions.strip()]
    if soul and soul.body:
        parts.append(soul.body)
    parts += [s.instructions().strip() for s in skills]
    parts.append(f"The conversation is in {NAMES[language]}: answer in {NAMES[language]}.")
    if soul and soul.body:
        parts.append(spoken_delivery(language))
    return "\n\n".join(parts)


ASK_VERB = re.compile(r"\b(parle[rsz]?|r[ée]ponds|r[ée]pondre|r[ée]pondez|passe|passons|speak|talk|answer|reply|switch)\b",
                      re.IGNORECASE)
ASK_LANGUAGE = {"fr": re.compile(r"\b(fran[cç]ais|french)\b", re.IGNORECASE),
                "en": re.compile(r"\b(anglais|english)\b", re.IGNORECASE)}


def asked_language(text: str) -> str | None:
    """The language the user asks to speak ("Parle-moi en français", "Speak English"), or None."""
    named = [code for code, pattern in ASK_LANGUAGE.items() if pattern.search(text)]
    return named[0] if len(named) == 1 and ASK_VERB.search(text) else None


ROOM = "|".join(sorted({*ZONE_WORDS, *ZONE_WORDS.values(), *ROOM_WORDS.values()}, key=len, reverse=True))
THING = (r"lumieres?|lampes?|lights?|lamps?|musique|music|volume|portes?|doors?|stores?|blinds?|temperature|thermostat|"
         r"chauffage|heating|ventilateur|fan|tele|tv")
SWITCH = r"allumer?|eteins|eteint|eteindre|meteo|weather|(?:turn|switch)(?: \w+){0,4} (?:on|off)"
ORDER = (r"fermer?|ouvre|ouvrir|mets?|mettre|joue[rs]?|baisser?|monter?|augmenter?|tamiser?|arreter?|play|put|set|dim|stop|"
         r"open|close|lock|unlock|raise|lower|turn")
ACTION_ASKED = re.compile(
    rf"(?=.*\b(?:{SWITCH})\b)"  # "turn on the desk lamp", "la météo?": enough alone
    rf"|(?=.*\b(?:{ORDER})\b)(?=.*\b(?:{THING}|{ROOM})\b)"  # "play Chet Baker in my kitchen"
    rf"|(?=.*\b(?:{THING})\b)(?=.*(?:%|\bpercent\b|\bpour ?cent\b))"  # "light at 10% in the kitchen"
    rf"|(?=.*\b(?:{THING})\b)(?=.*\b(?:{ROOM})\b)(?=.*\?|(?:\W*\w+){{1,8}}\W*$)", re.DOTALL)  # "is the kitchen light on?", "lights in the kitchen"


# "La musique ne joue toujours pas", "there is still no music playing"; not "ne joue pas de musique"
MUSIC_MISSING = re.compile(
    r"\bmusique\b.*\bjoue (?:toujours |encore )?(?:pas|plus)\b|\b(?:pas|plus|aucune) (?:de )?musique qui\b"
    r"|\bentends (?:toujours |encore )?(?:pas|rien|aucune)\b.*\bmusique\b"
    r"|\bno music\b.*\bplaying\b|\bmusic\b.*\b(?:not|isn.?t|stopped) playing\b|\b(?:don.?t|can.?t) hear\b.*\bmusic\b", re.DOTALL)
PLAY_AGAIN = "\n\n[The music asked for is not playing: start it again with play_music.]"


DEVICE_NOTE = "\n\n[Named here, to set one by one with set_capability, not the whole room: "


def action_asked(text: str) -> bool:
    """The user's words ask for the home to be changed or read."""
    said = _plain(text)
    if re.search(r"\bthermostat\b.*\bmode\b", said):  # only its temperature can be set: the answer says so
        return False
    return bool(ACTION_ASKED.match(said) or MUSIC_MISSING.search(said))


class LanguageSwitch(FrameProcessor):
    """The first sentence of 3 words or more sets the conversation's language; after it, only the user's
    request changes it (owner decision, live test 2026-12-18: a French "Oui" heard as "We." switched the voice).

    English set that way still gives way to a French sentence: across a noisy room, French was heard as English
    first and the whole conversation stayed in English (kiosk, 2026-12-24)."""

    def __init__(self, tts: dict[str, FrameProcessor]):
        super().__init__()
        self._tts, self.language, self._set = tts, "fr", False

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame):
            language = asked = asked_language(frame.text)
            if language is None and not self._set and frame.language and len(re.findall(r"\w+", frame.text)) >= 3:
                language = str(frame.language)[:2]
            if language in self._tts:
                self._set = bool(asked) or language == "fr"
                if language != self.language:
                    self.language = language
                    await self.push_frame(ManuallySwitchServiceFrame(service=self._tts[language]))
        await self.push_frame(frame, direction)


class TurnPrompt(FrameProcessor):
    """Before each answer: recall long-term memory for what the user said and rewrite the system message."""

    def __init__(self, instructions: str, skills: list[Skill], memory, language: LanguageSwitch,
                 souls: Callable[[str], Soul | None] | None = None):
        super().__init__()
        self._instructions, self._skills, self._memory, self._language = instructions, skills, memory, language
        self._souls = souls

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            messages = frame.context.messages
            user = next((m for m in reversed(messages)
                         if m.get("role") == "user" and isinstance(m.get("content"), str)), {"content": ""})
            heard = user["content"]
            if heard and set(re.findall(r"\w+", heard.lower())) <= STOP_WORDS:
                return  # "arrête" alone stopped the agent; it is not a question to answer
            # shortcut: recall blocks the event loop while Ollama embeds (about 0.1 s), because the SQLite connection
            # is not shared across threads; give memory its own thread and connection if recall gets slower
            if self._memory and heard and MEMORY_NOTE not in heard:  # not again on the answer after a tool call
                if recalled := self._memory.recall(heard):
                    user["content"] = f"{heard}{MEMORY_NOTE}{recalled}]"
            if PLAY_AGAIN not in heard and MUSIC_MISSING.search(_plain(heard.split("\n\n[")[0])):
                user["content"] += PLAY_AGAIN  # without it the model chose stop_music (replay of 2026-12-21)
            if DEVICE_NOTE not in heard:
                said = heard.split("\n\n[")[0]
                lights = [d for s in self._skills if isinstance(s, HomeySkill) for d in s.sounds_like(said)]
                if lights:
                    user["content"] += DEVICE_NOTE + ", ".join(f"{d['id']} {d['name']}" for d in lights) + "]"
            lang = self._language.language
            soul = self._souls(lang) if self._souls else None
            turns = sum(1 for m in messages if m.get("role") in ("user", "assistant"))
            # once, in the history: in the system message it made the engine read the conversation again (4.5 s)
            if (heard and soul and soul.reinforcement and turns >= REINFORCE_AT
                    and not any(soul.reinforcement in str(m.get("content")) for m in messages)):
                user["content"] += f"\n\n[{soul.reinforcement}]"
            messages[0] = {"role": "system", "content": system_prompt(self._instructions, self._skills, lang, soul=soul)}
        await self.push_frame(frame, direction)


class AckLLM(OpenAILLMService):
    """Decision Q31: speak "D'accord" or "Okay" (or the active soul's ack) as soon as the model starts an action."""

    def __init__(self, language: LanguageSwitch, souls: Callable[[str], Soul | None] | None = None, **kwargs):
        super().__init__(**kwargs)
        self._language, self._souls = language, souls

    def _ack(self) -> str:
        lang = self._language.language
        soul = self._souls(lang) if self._souls else None
        return (soul.ack if soul and soul.ack else None) or ACK[lang]

    def build_chat_completion_params(self, params_from_context) -> dict:
        """A request for the home must call an action. Left free after some small talk, Gemma answers "C'est parti, on
        met Chet Baker!" and calls nothing: 0 calls for 11 requests, 11 for 11 when forced (measured 2026-12-23)."""
        params = super().build_chat_completion_params(params_from_context)
        last = params["messages"][-1]
        if params.get("tools") and last["role"] == "user" and isinstance(last.get("content"), str):
            # a light named without a clear verb too: Gemma said "j'allume" and called nothing
            if action_asked(last["content"].split("\n\n[")[0]) or DEVICE_NOTE in last["content"]:
                params["tool_choice"] = "required"
        return params

    async def get_chat_completions(self, context):
        return self._ack_first_action(await super().get_chat_completions(context))

    async def _ack_first_action(self, stream):
        spoke = False
        try:
            async for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.tool_calls and not spoke:
                    await self.push_frame(TTSSpeakFrame(self._ack()))
                spoke = spoke or bool(delta and (delta.content or delta.tool_calls))
                yield chunk
        finally:
            await stream.close()


def is_local(host: str | None) -> bool:
    """Spec 8.7: only this network and the tailnet reach the agent, never the internet."""
    try:
        ip = ipaddress.ip_address(host or "")
    except ValueError:
        return False
    ip = getattr(ip, "ipv4_mapped", None) or ip  # ::ffff:8.8.8.8 is 8.8.8.8
    return ip.is_private or ip.is_loopback or ip in TAILSCALE


def own_name(host: str | None) -> bool:
    """This Mac's address or name: a local IP, localhost, a .local name, a Tailscale .ts.net name, or its host name."""
    name = urlsplit(f"//{host or ''}").hostname or ""  # also takes "[::1]:7860" apart
    return (is_local(name) or name in ("localhost", socket.gethostname().lower())
            or name.endswith((".local", ".ts.net")))


def same_origin(origin: str | None, host: str | None) -> bool:
    """A page from another site, opened in a browser on this network, must not start a session. A site whose
    name is made to point at this Mac (DNS rebinding) sends its own name as Host, so the Host is checked too."""
    return own_name(host) and (origin is None or origin.split("://", 1)[-1] == host)


@functools.cache
def recognizer():
    return load_recognizer()


_background: set[asyncio.Task] = set()  # tasks that live as long as the process


@functools.cache
def skills_and_memory() -> tuple[list[Skill], LongTermMemory]:
    """Built once per process, shared by every connection."""
    memory, homey = LongTermMemory(), None
    skills: list[Skill] = [MemorySkill(memory)]
    if os.getenv("HOMEY_URL") and os.getenv("HOMEY_API_KEY"):
        homey = HomeySkill(os.environ["HOMEY_URL"], os.environ["HOMEY_API_KEY"])
        skills.append(homey)
    if (music := MusicSkill()).players:  # the Sonos speakers found on this network
        skills.append(music)
    _background.add(asyncio.get_running_loop().create_task(start_up(homey, memory, skills)))
    return skills, memory


async def summarize(memory) -> None:
    try:
        await memory.summarize_pending(LLM_URL, LLM_MODEL)
    except Exception as e:  # the transcripts are kept; the next start tries again
        logger.warning(f"conversation summaries not written: {type(e).__name__}")


async def warm_up(skills: list[Skill]) -> None:
    """Spec 8.5: the engine reads the instructions, the tools and the device list once now, not at the first request.

    It reads exactly the start every conversation shares, cut where the user's words begin: llama.cpp reuses a
    cached prompt only when the new one starts with all of it, so a warm-up ending with its own "Bonjour" was
    never reused and the first answer read 4,600 tokens again (8 s, measured 2026-12-21).
    """
    mark = "\u2063WARM-UP\u2063"
    tools = OpenAILLMAdapter().to_provider_tools_format(ToolsSchema(standard_tools=[t for s in skills for t in s.tools()]))
    messages = [{"role": "system", "content": system_prompt(INSTRUCTIONS, skills, "fr", soul=load_soul("fr"))},
                {"role": "user", "content": mark}]
    server = LLM_URL.removesuffix("/v1")
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            shown = await client.post(f"{server}/apply-template", json={
                "messages": messages, "tools": tools, "chat_template_kwargs": {"enable_thinking": False}})
            prompt = shown.raise_for_status().json()["prompt"]
            (await client.post(f"{server}/completion", json={
                "prompt": prompt[:prompt.index(mark)], "n_predict": 0, "cache_prompt": True})).raise_for_status()
    except Exception as e:
        logger.warning(f"engine warm-up failed: {type(e).__name__}")


async def nightly_refresh(homey: HomeySkill, skills: list[Skill]) -> None:
    """Decision Q28: the device list is read again every night; the engine reads a changed list at once."""
    while True:
        await asyncio.sleep(seconds_until(REFRESH_AT, datetime.now()))
        if await homey.refresh():
            await warm_up(skills)


async def start_up(homey: HomeySkill | None, memory: LongTermMemory, skills: list[Skill]) -> None:
    """Device ids before the first action, the engine warmed up, summaries a crash left behind, then nightly refreshes."""
    if homey:
        await homey.refresh()
    try:
        await memory.warm_up()
    except Exception as e:  # Ollama is not up yet: the first question loads the model
        logger.warning(f"memory warm-up failed: {type(e).__name__}")
    await warm_up(skills)
    await summarize(memory)
    if homey:
        await nightly_refresh(homey, skills)


async def run_bot(transport, skills: list[Skill], memory: LongTermMemory | None = None):
    tts = {lang: (SpokenPocketTTSService if load_soul(lang) else CleanPocketTTSService)(
               settings=PocketTTSService.Settings(language=language, voice=voice))
           for lang, (language, voice) in configured_voices().items()}
    language = LanguageSwitch(tts)
    llm = AckLLM(language, souls=load_soul, api_key="local", base_url=LLM_URL, settings=AckLLM.Settings(
        model=LLM_MODEL, temperature=0,
        # the budget too: Gemma still thought for 3 s before some actions (measured 2026-12-23)
        extra={"extra_body": {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_budget_tokens": 0}}))
    for skill in skills:
        skill.register(llm)
    tools = [t for s in skills for t in s.tools()]
    context = LLMContext([{"role": "system", "content": ""}], tools=ToolsSchema(standard_tools=tools) if tools else NOT_GIVEN)
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context, user_params=LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(),
        audio_idle_timeout=3,  # the watch's microphone comes over Wi-Fi, which stalls for a second at times
        # The end of turn is left to the default stop rule: Smart Turn v3, run locally.
        user_turn_strategies=UserTurnStrategies(start=[StopWordsOrMinWords(min_words=3)])),
        # spec 8.4: short-term memory is summarized as it nears the 16k context. The count is an estimate that leaves
        # out the tools: 10,068 for 16,609 real tokens, and every request failed (kiosk, 2026-12-24). 7,000 is about
        # 11,000 real, which leaves room for the turns that come while the summary is written
        assistant_params=LLMAssistantAggregatorParams(
            enable_auto_context_summarization=True,
            auto_context_summarization_config=LLMAutoContextSummarizationConfig(
                max_context_tokens=7000, max_unsummarized_messages=None)))

    echo = Echo()
    pipeline = Pipeline([
        transport.input(),
        LocalSTTService(recognizer()),
        DropEcho(echo),
        language,
        user_aggregator,
        TurnPrompt(INSTRUCTIONS, skills, memory, language, souls=load_soul),
        llm,
        ServiceSwitcher(services=list(tts.values())),  # the first one, French, speaks until a switch
        transport.output(),
        VoiceLevel(),  # the voice level the phone's sphere moves with
        HeardSpoken(echo),
        assistant_aggregator,
    ])
    latency = UserBotLatencyObserver()
    worker = PipelineWorker(pipeline, params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
                            observers=[latency])
    log = InteractionLog(type(transport).__name__)

    @latency.event_handler("on_latency_breakdown")
    async def on_latency_breakdown(observer, breakdown):
        lines = breakdown.turn_contribution_lines()
        logger.info("user waited:\n" + "\n".join(lines))
        log.latency = {"total_secs": round(breakdown.total_secs, 3), "parts": lines}

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def log_interaction(aggregator, message):
        log.write(context.messages)

    if memory:  # each turn on disk as it ends, not the context: the context is cut down by its summaries
        cid = memory.open_conversation(datetime.now())

        @user_aggregator.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(aggregator, strategy, message):
            memory.add_turn(cid, "user", message.content)

        @assistant_aggregator.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn_stopped(aggregator, message):
            memory.add_turn(cid, "assistant", message.content)

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    try:
        await runner.run()
    finally:
        if memory:
            memory.close_conversation(cid, datetime.now())  # same thread as recall: see TurnPrompt
    if memory:
        await summarize(memory)


async def bot(runner_args: RunnerArguments):
    if not isinstance(runner_args, SmallWebRTCRunnerArguments):
        logger.error(f"Unsupported runner arguments type: {type(runner_args)}")
        return
    transport = SmallWebRTCTransport(webrtc_connection=runner_args.webrtc_connection,
                                     params=TransportParams(audio_in_enabled=True, audio_out_enabled=True))
    await run_bot(transport, *skills_and_memory())


if __name__ == "__main__":
    from fastapi.responses import PlainTextResponse
    from pipecat.runner import run

    @run.app.middleware("http")
    async def local_only(request, call_next):
        if not is_local(request.client.host if request.client else None) or not same_origin(
                request.headers.get("origin"), request.headers.get("host")):
            return PlainTextResponse("forbidden", status_code=403)
        return await call_next(request)

    from agent.watch import add_routes as add_watch_routes

    add_watch_routes(run.app, lambda transport: run_bot(transport, *skills_and_memory()))  # the watch app, over HTTP

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def skills_at_start(app):
        skills_and_memory()  # Homey refresh, engine warm-up and summaries start with the server, not the first call
        yield

    # shortcut: a private Pipecat function (1.18), the only way to run code at server start; check it on each upgrade
    run._add_lifespan_to_app(run.app, skills_at_start)
    recognizer()  # load the speech models before the first connection, not during it
    for language, voice in configured_voices().values():
        model = TTSModel.load_model(language=language_to_pocket_tts_language(language), quantize=False)
        model.get_state_for_audio_prompt(voice)
    import uvicorn

    # shortcut: Pipecat 1.18 starts uvicorn with no shutdown limit, so a stop waited for each connected phone to hang up;
    # after 5 s uvicorn cancels the sessions (run_bot's finally still saves them). Check on each upgrade.
    uvicorn.run = functools.partial(uvicorn.run, timeout_graceful_shutdown=5)
    run.main()
