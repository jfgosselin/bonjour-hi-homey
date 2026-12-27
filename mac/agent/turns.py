"""Turn rules (spec 8.2): while the agent speaks, short words such as "ok" or "hmm" do not
interrupt it, but a stop word always does, even alone."""
import re
import time
from collections import deque

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy
from pipecat.utils.text.word_count import count_spoken_words

STOP_WORDS = {"stop", "arrête", "arrete", "attends", "wait"}


def has_stop_word(text: str) -> bool:
    return not STOP_WORDS.isdisjoint(re.findall(r"\w+", text.lower()))


class StopWordsOrMinWords(MinWordsUserTurnStartStrategy):
    """An answer being prepared is protected like one being spoken: one "Yeah", or a word from someone else in the
    room, cancelled it before it was heard (kiosk, 2026-12-24: 8 answers of 8)."""

    prepare_s = 4.0  # an answer that never comes, such as after "stop", must not block the next short words for long
    _answer_due = 0.0

    async def handle_user_turn_started(self):
        await super().handle_user_turn_started()
        self._answer_due = 0.0

    async def handle_user_turn_stopped(self):
        await super().handle_user_turn_stopped()
        self._answer_due = time.monotonic() + self.prepare_s

    async def process_frame(self, frame: Frame):
        if isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)):
            if has_stop_word(frame.text):
                await self.report_user_turn_started()
                return
            if time.monotonic() < self._answer_due and count_spoken_words(frame.text) < self._min_words:
                await self.trigger_reset_aggregation()
                return
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._answer_due = 0.0
        return await super().process_frame(frame)


class Echo:
    """The agent's own voice heard back through the phone's microphone (live session 2026-12-18: "I have the"
    while it said "I have set the lights"). The phone's echo cancellation leaves enough for Parakeet to transcribe.

    While the agent speaks, and 1.5 s after, a transcript is an echo when half its words or more were said by the
    agent in the last 10 s. A stop word is never an echo.
    """

    tail_s, memory_s = 1.5, 10.0

    def __init__(self):
        self.said: deque[tuple[float, list[str]]] = deque()
        self.speaking, self.stopped_at = False, float("-inf")

    def add(self, text: str, now: float) -> None:
        self.said.append((now, re.findall(r"\w+", text.lower())))
        while self.said and now - self.said[0][0] > self.memory_s:
            self.said.popleft()

    def is_echo(self, text: str, now: float) -> bool:
        words = re.findall(r"\w+", text.lower())
        if not words or has_stop_word(text) or not (self.speaking or now - self.stopped_at < self.tail_s):
            return False
        said = {w for t, ws in self.said if now - t <= self.memory_s for w in ws}
        # "light" heard for "lights": a word of 4 letters or more matches the start of a longer one
        hits = sum(any(w == s or (min(len(w), len(s)) >= 4 and (s.startswith(w) or w.startswith(s))) for s in said)
                   for w in words)
        return hits * 2 >= len(words)


class HeardSpoken(FrameProcessor):
    """After the output transport: notes what the agent says, and when it speaks."""

    def __init__(self, echo: Echo):
        super().__init__()
        self._echo = echo

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStartedSpeakingFrame):
            self._echo.speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._echo.speaking, self._echo.stopped_at = False, time.monotonic()
        elif isinstance(frame, TTSTextFrame):
            self._echo.add(frame.text, time.monotonic())
        await self.push_frame(frame, direction)


class DropEcho(FrameProcessor):
    """After speech recognition: an echo transcript neither interrupts the agent nor becomes a user turn."""

    def __init__(self, echo: Echo):
        super().__init__()
        self._echo = echo

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)) and \
                self._echo.is_echo(frame.text, time.monotonic()):
            return
        await self.push_frame(frame, direction)
