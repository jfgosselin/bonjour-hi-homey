"""Speech synthesis candidates behind one shape. Each factory takes no argument and returns a TTSAdapter.

The model libraries (mlx, mlx_audio, torch, pocket_tts) are imported inside the methods, so importing this module stays fast.
"""
import threading
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from bench.tts import TTSAdapter

LANG_NAMES = {"fr": "french", "en": "english"}
Chunks = Iterator[tuple[np.ndarray, int]]


class Qwen3TTS:
    license = "Apache-2.0"
    pipecat_connector = "no"  # Pipecat's "qwen" service is the cloud LLM, not this model

    def __init__(self, name: str, repo: str):
        self.name, self.repo = name, repo
        self.version = f"mlx-audio {version('mlx-audio')}, {repo}"
        self._refs = {}

    def load(self) -> None:
        from mlx_audio.tts.utils import load_model

        self.model = load_model(self.repo)
        for _ in self.model.generate(text="Bonjour.", lang_code="french", stream=True):  # first run is slow: do it here
            pass

    def synthesize(self, text: str, lang: str, voice_wav: Path, voice_text: str) -> Chunks:
        if voice_wav not in self._refs:
            from mlx_audio.utils import load_audio

            self._refs[voice_wav] = load_audio(str(voice_wav), sample_rate=self.model.sample_rate)
        # The model keeps the encoded reference itself, keyed by the audio and its transcript.
        # streaming_interval is the length of each chunk: 0.32 s is 4 codec frames, the smallest the README shows.
        for r in self.model.generate(text=text, lang_code=LANG_NAMES[lang], ref_audio=self._refs[voice_wav],
                                     ref_text=voice_text, stream=True, streaming_interval=0.32):
            yield np.asarray(r.audio, dtype=np.float32), r.sample_rate


class OmniVoice:
    name = "omnivoice"
    repo = "mlx-community/OmniVoice-bf16"
    license = "CC-BY-NC (k2-fsa/OmniVoice card; the mlx-community repository has no card)"
    pipecat_connector = "no"

    def __init__(self):
        self.version = f"mlx-audio {version('mlx-audio')}, {self.repo}"
        self._refs = {}

    def load(self) -> None:
        from mlx_audio.tts.utils import load_model

        self.model = load_model(self.repo)
        next(self.model.generate(text="Bonjour.", language="fr"))  # first run is slow: do it here

    def synthesize(self, text: str, lang: str, voice_wav: Path, voice_text: str) -> Chunks:
        import mlx.core as mx

        if voice_wav not in self._refs:
            from mlx_audio.tts.models.omnivoice.utils import create_voice_clone_prompt

            self._refs[voice_wav] = create_voice_clone_prompt(str(voice_wav), tokenizer=self.model.audio_tokenizer,
                                                              ref_text=voice_text)
        # The model fills in the whole sentence at once (masked diffusion), so there is one chunk and no streaming.
        # language is the two-letter code: mlx-audio puts it in the prompt as is, and the model was trained on codes.
        for r in self.model.generate(text=text, language=lang, ref_tokens=self._refs[voice_wav], ref_text=voice_text):
            audio = np.asarray(r.audio, dtype=np.float32)
            mx.clear_cache()  # mlx-audio never frees MLX's buffer cache for this model: 14.7 GB after six sentences
            yield audio, r.sample_rate


class PocketTTS:
    name = "pocket-tts"
    license = "CC-BY-4.0"
    pipecat_connector = "yes"

    def __init__(self):
        self.version = f"pocket-tts {version('pocket-tts')}"
        self._models, self._states = {}, {}

    def _model(self, lang: str):
        if lang not in self._models:
            from pocket_tts import TTSModel

            model = TTSModel.load_model(language=LANG_NAMES[lang])  # one set of weights per language
            if not model.has_voice_cloning:  # pocket-tts falls back to weights that only speak its own voices
                raise RuntimeError("the voice cloning weights are gated: accept the terms at "
                                   "https://huggingface.co/kyutai/pocket-tts, then run `uvx hf auth login`")
            self._models[lang] = model
        return self._models[lang]

    def load(self) -> None:
        for lang in LANG_NAMES:
            self._model(lang)

    def synthesize(self, text: str, lang: str, voice_wav: Path, voice_text: str) -> Chunks:
        model = self._model(lang)
        if voice_wav not in self._states:  # the transcript is not used: the model clones from the audio alone
            self._states[voice_wav] = model.get_state_for_audio_prompt(Path(voice_wav))
        stop = threading.Event()
        stream = model.generate_audio_stream(self._states[voice_wav], text, stop=stop)
        try:
            for chunk in stream:
                yield chunk.numpy(), model.sample_rate
        finally:
            stop.set()
            for _ in stream:  # the model works in threads: wait until they stop, so the time to cancel is real
                pass


ADAPTERS: dict[str, Callable[[], TTSAdapter]] = {
    "qwen3-tts-0.6b": partial(Qwen3TTS, "qwen3-tts-0.6b", "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"),
    "qwen3-tts-1.7b": partial(Qwen3TTS, "qwen3-tts-1.7b", "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"),
    "omnivoice": OmniVoice,
    "pocket-tts": PocketTTS,
}
