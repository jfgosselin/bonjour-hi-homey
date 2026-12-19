"""The five speech recognizers behind the STTAdapter shape of bench.stt.

mlx and mlx_audio are imported inside load(), so importing this module stays fast.
A partial event carries all the text heard so far in the sentence, not only the new words.
"""
import base64
import json
import subprocess
from importlib.metadata import version
from typing import Callable

import numpy as np

from bench.stt import RATE, STTAdapter, STTEvent

MLX_AUDIO = f"mlx-audio {version('mlx-audio')}"


def _lang(reported: str | None) -> str | None:
    """ "fr-FR", "French", "en-US", "english" ... -> "fr", "en". Another language keeps its
    first two letters, so a wrong detection is scored as wrong; None only when nothing is reported."""
    return (reported or "").strip().lower()[:2] or None


def _warm_up(adapter) -> None:
    # The first MLX call compiles the graphs (measured: about 9 times slower than the
    # next ones); pay that here so the first clip is timed like the others.
    adapter.start()
    adapter.feed(np.zeros(RATE, dtype=np.float32))
    adapter.finish()


def _load(model_id: str):
    import mlx.core as mx
    from mlx_audio.stt import load

    # Without a limit MLX keeps every freed buffer: Voxtral's cache reached 12.7 GB within
    # one 5 s sentence and the Mac swapped. With 1 GB each step took twice as long.
    mx.set_cache_limit(4 * 2**30)
    return load(model_id)


class _MlxSession:
    """Shared by the two mlx-audio recognizers that take audio piece by piece."""

    streaming, version, pipecat_connector = True, MLX_AUDIO, "no"

    def load(self) -> None:
        self.model = _load(self.model_id)
        _warm_up(self)

    def start(self) -> None:
        self.session, self.text = self.model.create_streaming_session(), ""
        # Voxtral encodes 2.6 s of leading silence on its first step (0.8 s measured);
        # do it before the speech starts, as a pipeline that keeps a session open would.
        self.session.step()

    def feed(self, samples: np.ndarray) -> list[STTEvent]:
        self.session.feed(samples)
        new = self._catch_up()
        self.text += new
        return [STTEvent(self.text.strip(), False, None)] if new else []

    def finish(self) -> STTEvent:
        self.session.close()
        while not self.session.done:
            self.text += "".join(self.session.step(max_decode_tokens=64))
        return STTEvent(self.text.strip(), True, self._language())

    def _language(self) -> str | None:
        return None


class Nemotron(_MlxSession):
    # Default session settings: language "auto", 1.12 s of look-ahead (the most accurate mode).
    name, model_id = "nemotron-3.5-streaming", "mlx-community/nemotron-3.5-asr-streaming-0.6b"

    def _catch_up(self) -> str:
        s, new = self.session, ""
        # Private fields: the session has no public way to say "all fed audio is decoded".
        while s._queued or s._encoded:
            new += "".join(s.step(max_decode_tokens=64))
        return new

    def _language(self) -> str | None:
        # The model closes a sentence with a tag such as <fr-FR>; the session removes it
        # from the text, so read it from the last token.
        # shortcut: only the last token is read (the tag was last on all nine smoke clips);
        # step one token at a time and keep every tag if real clips end otherwise.
        from mlx_audio.stt.models.nemotron_asr.tokenizer import detected_language

        return _lang(detected_language([self.session._last_token], self.model.vocabulary))


class Voxtral(_MlxSession):
    # Default session settings: 480 ms behind the audio. The model reports no language.
    name, model_id = "voxtral-realtime", "mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit"

    def _catch_up(self) -> str:
        # One step takes in all fed audio and stops by itself when the text has caught up.
        return "".join(self.session.step(max_decode_tokens=4096))


class Parakeet:
    """Accuracy baseline: no piece-by-piece mode, and the model reports no language."""

    name, streaming, version, pipecat_connector = "parakeet-v3", False, MLX_AUDIO, "no"

    def load(self) -> None:
        import mlx.core as mx

        self._mx, self.model = mx, _load("mlx-community/parakeet-tdt-0.6b-v3")
        _warm_up(self)

    def start(self) -> None:
        self.pieces = []

    def feed(self, samples: np.ndarray) -> list[STTEvent]:
        self.pieces.append(samples)
        return []

    def finish(self) -> STTEvent:
        if not self.pieces:  # speech detection can end a turn before any audio came (the watch's Wi-Fi stalls)
            return STTEvent("", True, None)
        result = self.model.generate(self._mx.array(np.concatenate(self.pieces)))
        return STTEvent(result.text.strip(), True, None)


# Runs in its own environment: moshi_mlx pins sounddevice==0.5 and mlx-audio needs >=0.5.3.
# One JSON line in ({"op": "start" | "feed" | "finish", "pcm": base64 float32 at 24 kHz}),
# one JSON line out ({"text": new text}).
KYUTAI_WORKER = r'''
import base64, json, os, sys
out = os.fdopen(os.dup(1), "w")  # replies only; whatever a library prints goes to stderr
os.dup2(2, 1)
import mlx.core as mx, numpy as np, rustymimi, sentencepiece
from huggingface_hub import hf_hub_download
from moshi_mlx import models, utils

mx.set_cache_limit(4 * 2**30)  # same reason as in _load
repo = sys.argv[1]
cfg = json.load(open(hf_hub_download(repo, "config.json")))
lm_cfg = models.LmConfig.from_config_dict(cfg)
model = models.Lm(lm_cfg)
model.set_dtype(mx.bfloat16)
model.load_weights(hf_hub_download(repo, cfg.get("moshi_name", "model.safetensors")), strict=True)
model.warmup()
pieces = sentencepiece.SentencePieceProcessor(hf_hub_download(repo, cfg["tokenizer_name"]))
mimi = rustymimi.Tokenizer(hf_hub_download(repo, cfg["mimi_name"]), num_codebooks=lm_cfg.other_codebooks)
FRAME = 1920  # the model takes 80 ms frames at 24 kHz
# The text runs audio_delay_seconds (0.5 s) behind the audio, so the last words need silence
# pushed through. Measured: with a 0.25 s margin a clip lost its last word; with 1 s none did.
flush = np.zeros(int((cfg["stt_config"]["audio_delay_seconds"] + 1) * 24000 / FRAME + 1) * FRAME, np.float32)

def run(pcm):
    global buf
    buf, new = np.concatenate([buf, pcm]), ""
    while len(buf) >= FRAME:
        frame, buf = buf[:FRAME], buf[FRAME:]
        codes = mx.array(mimi.encode_step(frame[None, None, :])).transpose(0, 2, 1)
        token = gen.step(codes[0])[0].item()
        if token not in (0, 3):  # padding tokens
            new += pieces.id_to_piece(token).replace("\u2581", " ")
    return new

print(json.dumps({"text": "ready"}), file=out, flush=True)
for line in sys.stdin:
    msg = json.loads(line)
    if msg["op"] == "start":
        # mimi.reset() leaves an 8192-step buffer filling across clips: 60 clips of 4 s overflowed it
        mimi = rustymimi.Tokenizer(hf_hub_download(repo, cfg["mimi_name"]), num_codebooks=lm_cfg.other_codebooks)
        for c in model.transformer_cache:  # the decoder's memory is kept on the model, not on LmGen
            c.reset()
        buf = np.zeros(0, np.float32)
        gen = models.LmGen(model=model, max_steps=4096, text_sampler=utils.Sampler(top_k=25, temp=0),
                           audio_sampler=utils.Sampler(top_k=250, temp=0.8), check=False)
        # Measured: without about 1 s of silence first, a clip that starts on speech lost its first word.
        run(np.zeros(12 * FRAME, np.float32))
        new = ""
    elif msg["op"] == "feed":
        new = run(np.frombuffer(base64.b64decode(msg["pcm"]), np.float32))
    else:
        new = run(flush)
    print(json.dumps({"text": new}), file=out, flush=True)
'''


class Kyutai:
    """kyutai/stt-1b-en_fr, in its MLX build, in a worker process. The model reports no language."""

    name, streaming, pipecat_connector = "kyutai-stt-1b", True, "no"
    version = "moshi_mlx 0.3.0"

    def _ask(self, op: str, **fields) -> str:
        self.worker.stdin.write(json.dumps({"op": op, **fields}) + "\n")
        self.worker.stdin.flush()
        reply = self.worker.stdout.readline()
        if not reply:
            raise RuntimeError("the Kyutai worker stopped; its error is printed above")
        return json.loads(reply)["text"]

    def load(self) -> None:
        self.worker = subprocess.Popen(
            ["uv", "run", "--isolated", "--no-project", "--python", "3.12", "--with", "moshi_mlx==0.3.0",
             "python", "-u", "-c", KYUTAI_WORKER, "kyutai/stt-1b-en_fr-mlx"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)  # ends when our end of stdin closes
        if not self.worker.stdout.readline():
            raise RuntimeError("the Kyutai worker did not start; its error is printed above")
        _warm_up(self)

    def start(self) -> None:
        self.text = self._ask("start")

    def feed(self, samples: np.ndarray) -> list[STTEvent]:
        # shortcut: linear resampling to 24 kHz piece by piece, with a one-sample error at
        # each joint; use a real streaming resampler if the word error rate looks off.
        n = len(samples)
        pcm = np.interp(np.arange(n * 3 // 2) / 1.5, np.arange(n), samples).astype(np.float32)
        new = self._ask("feed", pcm=base64.b64encode(pcm.tobytes()).decode())
        self.text += new
        return [STTEvent(self.text.strip(), False, None)] if new else []

    def finish(self) -> STTEvent:
        self.text += self._ask("finish")
        return STTEvent(self.text.strip(), True, None)


class GemmaAudio:
    """Gemma 4 E4B, the agent's LLM, transcribing through llama-server's audio input. No language is reported.

    It runs its own llama-server, so its RAM figure is the whole model; next to the agent's LLM only
    the audio encoder (mmproj, about 1 GB) would be added.
    """

    name, streaming, pipecat_connector = "gemma-4-e4b-audio", False, "no"
    port, repo = 8093, "unsloth/gemma-4-E4B-it-GGUF"
    prompt = ("Transcribe this audio exactly, word for word, keeping each word in the language it is spoken. "
              "Output only the transcript.")

    @property
    def version(self) -> str:
        out = subprocess.run(["llama-server", "--version"], capture_output=True, text=True)
        return "llama.cpp " + ((out.stdout + out.stderr).split("build ")[-1].split(",")[0] or "unknown")

    def _post(self, wav: bytes) -> str:
        import urllib.request

        body = {"messages": [{"role": "user", "content": [
                    {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode(), "format": "wav"}},
                    {"type": "text", "text": self.prompt}]}],
                "temperature": 0, "max_tokens": 200,
                "chat_template_kwargs": {"enable_thinking": False}}  # thinking took 7 s and the whole budget
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)["choices"][0]["message"]["content"] or ""

    def load(self) -> None:
        import atexit
        import time
        import urllib.request

        from huggingface_hub import hf_hub_download

        self.server = subprocess.Popen(
            ["llama-server", "-m", hf_hub_download(self.repo, "gemma-4-E4B-it-Q4_K_M.gguf"),
             "--mmproj", hf_hub_download(self.repo, "mmproj-F16.gguf"), "--jinja", "-c", "8192",
             "--host", "127.0.0.1", "--port", str(self.port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        atexit.register(self.server.terminate)
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1)
                break
            except OSError:
                if self.server.poll() is not None:
                    raise RuntimeError("llama-server stopped while loading Gemma")
                time.sleep(1)
        else:
            raise RuntimeError("llama-server did not answer in 120 s")
        _warm_up(self)

    def start(self) -> None:
        self.pieces = []

    def feed(self, samples: np.ndarray) -> list[STTEvent]:
        self.pieces.append(samples)
        return []

    def finish(self) -> STTEvent:
        import io

        import soundfile as sf

        wav = io.BytesIO()
        sf.write(wav, np.concatenate(self.pieces), RATE, format="WAV", subtype="PCM_16")
        return STTEvent(self._post(wav.getvalue()).strip(), True, None)


ADAPTERS: dict[str, Callable[[], STTAdapter]] = {
    "nemotron-3.5-streaming": Nemotron,
    "voxtral-realtime": Voxtral,
    "parakeet-v3": Parakeet,
    "kyutai-stt-1b": Kyutai,
    "gemma-4-e4b-audio": GemmaAudio,
}
