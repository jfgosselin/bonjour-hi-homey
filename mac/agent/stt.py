"""LocalSTTService: Pipecat speech recognition around a recognizer of bench.stt_adapters (Parakeet v3, Q34).

Partial text while the user speaks, then the final text with its language.
The voice activity detector opens and closes each utterance.
"""
import asyncio
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from bench.stt import RATE, STTEvent

PREROLL = RATE  # the detector fires about 0.2 s after speech starts; keep 1 s of audio from before it
# MLX keeps its GPU stream per thread: every call to the model runs on this one thread.
MLX = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")


FR_WORDS = set("""le la les un une des du de et est je tu il elle nous vous ils on ce cette ces mon ma mes ton ta
    son sa ses que qui quoi quel quelle est-ce dans sur avec pour pas ne oui non allume éteins mets monte baisse
    combien comment pourquoi quand où au aux y en à""".split())
EN_WORDS = set("""the a an and is are was were i you he she we they it this that these my your his her our their
    what which who when where why how in on at to of for with not no yes do does did please turn switch set
    dim can could will would be have has""".split())


def guess_language(text: str) -> str | None:
    """"fr" or "en" from the common words of a sentence; None when it holds neither.

    Parakeet reports no language. Device names are often English inside French sentences,
    so the short common words decide, and an accent counts for French.
    """
    words = re.findall(r"[\w'-]+", text.lower())
    fr = sum(w in FR_WORDS or bool(re.search(r"[àâçéèêëîïôûùüÿœ]", w)) for w in words)
    en = sum(w in EN_WORDS for w in words)
    return "fr" if fr > en else "en" if en > fr else None


class LiveParakeet:
    """Parakeet gives text only when asked: ask every half second while the user speaks, so barge-in
    can count words before the user stops, then guess the language of the final text."""

    every = RATE // 2
    partial_limit = 15 * RATE  # each partial transcribes all the audio so far: a long noise must not grow the work

    def __init__(self, parakeet):
        self._rec = parakeet

    def start(self) -> None:
        self._rec.start()
        self._new = self._heard = 0

    def feed(self, samples: np.ndarray) -> list[STTEvent]:
        self._rec.feed(samples)
        self._new += len(samples)
        self._heard += len(samples)
        if self._new < self.every or self._heard > self.partial_limit:
            return []
        self._new = 0
        text = self._rec.finish().text  # transcribes all the audio so far; the next start() clears it
        return [STTEvent(text, False, None)] if text else []

    def finish(self) -> STTEvent:
        text = self._rec.finish().text
        return STTEvent(text, True, guess_language(text))


def load_recognizer():
    """The recognizer, loaded and warmed up on the MLX thread. Load once per process."""
    from bench.stt_adapters import Parakeet

    rec = LiveParakeet(Parakeet())
    MLX.submit(rec._rec.load).result()
    return rec


class LocalSTTService(STTService):
    def __init__(self, recognizer, **kwargs):
        # 0.3 s: the benchmark measured 0.14 s from the end of speech to Parakeet's final text.
        super().__init__(sample_rate=RATE, ttfs_p99_latency=0.3,
                         settings=STTSettings(model=None, language=None), **kwargs)  # the language is detected
        self._rec = recognizer
        self._speaking = False
        self._before = np.zeros(0, np.float32)

    async def _on_mlx(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(MLX, fn, *args)

    async def _feed(self, samples: np.ndarray):
        for event in await self._on_mlx(self._rec.feed, samples):
            yield InterimTranscriptionFrame(event.text, self._user_id, time_now_iso8601())

    async def run_stt(self, audio: bytes):
        samples = np.frombuffer(audio, np.int16).astype(np.float32) / 32768
        if not self._speaking:
            self._before = np.concatenate([self._before, samples])[-PREROLL:]
            return
        async for frame in self._feed(samples):
            yield frame

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, VADUserStartedSpeakingFrame) and not self._speaking:
            await self._on_mlx(self._rec.start)
            self._speaking = True
            if self._before.size:
                async for interim in self._feed(self._before):
                    await self.push_frame(interim)
            self._before = np.zeros(0, np.float32)
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStoppedSpeakingFrame) and self._speaking:
            self._speaking = False
            final = await self._on_mlx(self._rec.finish)
            if final.text:
                language = Language(final.language) if final.language in ("fr", "en") else None
                await self.push_frame(TranscriptionFrame(final.text, self._user_id, time_now_iso8601(),
                                                         language=language, finalized=True))
