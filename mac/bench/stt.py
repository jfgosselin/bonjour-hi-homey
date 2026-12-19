"""Speech recognition benchmark (spec 9.3).

Each clip is fed to the recognizer at speaking speed. The finalization delay runs from
the scheduled end of the audio to the final text, so a recognizer that falls behind
the audio shows it in that delay.
"""
import argparse
import json
import shlex
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf

from bench.metrics import RamSampler, quiet_enough, word_errors
from bench.report import append_result, did_not_run

RATE = 16000
LANGS = ("fr", "en", "mixed")


@dataclass
class Clip:
    wav: Path
    reference: str
    lang: str  # "fr", "en" or "mixed"


@dataclass
class STTEvent:
    text: str
    final: bool
    language: str | None  # two-letter code such as "fr" or "en"; None when the recognizer does not say


class STTAdapter(Protocol):
    name: str
    streaming: bool  # False: keeps the pieces and transcribes in finish()

    def load(self) -> None: ...
    def start(self) -> None: ...  # a new sentence begins
    def feed(self, samples: np.ndarray) -> list[STTEvent]: ...  # one piece of 16 kHz float32 audio
    def finish(self) -> STTEvent: ...  # the final text and language


def load_clips(root: Path) -> list[Clip]:
    clips = []
    for lang in LANGS:
        for wav in sorted((Path(root) / lang).glob("*.wav")):
            txt = wav.with_suffix(".txt")
            if not txt.exists():
                raise FileNotFoundError(f"missing reference text {txt}")
            clips.append(Clip(wav, txt.read_text().strip(), lang))
    return clips


def load_audio_16k_mono(wav: Path) -> np.ndarray:
    audio, rate = sf.read(wav, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != RATE:
        # shortcut: linear resampling, fine for 48k to 16k speech benchmarks;
        # use a proper resampler if a model is sensitive to it.
        n = round(len(audio) * RATE / rate)
        audio = np.interp(np.arange(n) * rate / RATE, np.arange(len(audio)), audio)
    return audio.astype(np.float32)


def feed_paced(adapter: STTAdapter, audio: np.ndarray, pace: float = 1.0, chunk_s: float = 0.1):
    """Feed audio the way a live microphone delivers it: each piece when its last sample exists.

    Returns (final event, seconds from the audio's scheduled end to the final text,
    seconds from the start to the first partial text or None, clock time of the audio's scheduled end).
    """
    n = max(1, int(RATE * chunk_s))
    adapter.start()
    start, first_partial = time.perf_counter(), None
    for i in range(0, len(audio), n):
        piece = audio[i:i + n]
        wait = start + (i + len(piece)) / RATE / pace - time.perf_counter()
        if wait > 0:  # never sleep when the recognizer is already late
            time.sleep(wait)
        events = adapter.feed(piece)
        if first_partial is None and any(e.text.strip() for e in events):
            first_partial = time.perf_counter() - start
    final = adapter.finish()
    audio_end = start + len(audio) / RATE / pace
    return final, time.perf_counter() - audio_end, first_partial, audio_end


def measure_clip(adapter: STTAdapter, clip: Clip, pace: float = 1.0, chunk_s: float = 0.1) -> dict:
    final, delay, first_partial, _ = feed_paced(adapter, load_audio_16k_mono(clip.wav), pace, chunk_s)
    lang_ok = None if clip.lang == "mixed" or final.language is None else final.language == clip.lang
    errors, words = word_errors(clip.reference, final.text)
    return {"lang": clip.lang, "errors": errors, "words": words, "final_delay_s": delay,
            "first_partial_s": first_partial, "lang_ok": lang_ok, "text": final.text}


def summarize(rows: list[dict]) -> dict:
    def mean(values):
        values = list(values)
        return round(sum(values) / len(values), 4) if values else None

    def pooled_wer(lang):  # all the errors over all the words: a short clip does not weigh as much as a long one
        words = sum(r["words"] for r in rows if r["lang"] == lang)
        return round(sum(r["errors"] for r in rows if r["lang"] == lang) / words, 4) if words else None

    def median(values):
        values = [v for v in values if v is not None]
        return round(statistics.median(values), 3) if values else None

    out = {f"wer_{lang}": pooled_wer(lang) for lang in LANGS}
    out["final_delay_s_median"] = median(r["final_delay_s"] for r in rows)
    out["first_partial_s_median"] = median(r["first_partial_s"] for r in rows)
    out["lang_accuracy"] = mean(float(r["lang_ok"]) for r in rows if r["lang_ok"] is not None)
    return out


def main() -> int:
    from bench.stt_adapters import ADAPTERS

    ap = argparse.ArgumentParser(description="Benchmark one speech recognizer on the recorded clips.")
    ap.add_argument("--candidate", required=True, choices=sorted(ADAPTERS))
    ap.add_argument("--clips", type=Path, default=Path("data/stt_clips"))
    ap.add_argument("--root", type=Path, default=Path("../private/benchmarks"))
    ap.add_argument("--out", type=Path, default=Path("data/stt_out"))
    ap.add_argument("--force", action="store_true", help="run even when the Mac is not quiet (smoke runs)")
    a = ap.parse_args()
    adapter = ADAPTERS[a.candidate]()  # nothing is loaded yet
    row = {"candidate": a.candidate, "version": adapter.version, "streaming": adapter.streaming,
           "pipecat_connector": adapter.pipecat_connector,
           "command": "uv run python -m bench.stt " + " ".join(shlex.quote(x) for x in sys.argv[1:])}
    if not quiet_enough(a.force):
        return 3
    clips = load_clips(a.clips)
    if not clips:
        print(f"no clips under {a.clips}; record them with: uv run python -m bench.record")
        return 2
    try:  # a candidate is third-party code: any failure in it is a "did not run" row, not a crash
        with RamSampler() as ram:
            adapter.load()
            results = [measure_clip(adapter, clip) for clip in clips]
    except Exception as e:
        return did_not_run("stt", row, type(e).__name__, a.root, str(e)[:500])
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / f"{a.candidate}.jsonl", "w") as f:  # what was heard for each clip, outside git
        for clip, r in zip(clips, results):
            f.write(json.dumps({"clip": str(clip.wav), "reference": clip.reference, **r}, ensure_ascii=False) + "\n")
    row.update({"status": "ok", **summarize(results),
                "baseline_gb": round(ram.baseline_gb, 2), "ram_added_gb": round(ram.added_gb, 2)})
    append_result("stt", row, a.root)
    print(json.dumps(row, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
