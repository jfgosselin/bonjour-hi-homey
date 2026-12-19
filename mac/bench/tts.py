"""Speech synthesis benchmark (spec 9.2): every candidate speaks the same sentences in the owner's voices."""
import argparse
import json
import shlex
import statistics
import sys
import time
from pathlib import Path
from typing import Iterator, Protocol

import numpy as np
import soundfile as sf

from bench.metrics import RamSampler, quiet_enough
from bench.report import append_result, did_not_run
from bench.voice import LANGS, list_voices

HERE = Path(__file__).parent


class TTSAdapter(Protocol):
    name: str

    def load(self) -> None: ...
    def synthesize(self, text: str, lang: str, voice_wav: Path, voice_text: str) -> Iterator[tuple[np.ndarray, int]]:
        """Yield float32 mono chunks with their sample rate."""


def synthesize_checked(adapter: TTSAdapter, text: str, lang: str, voice_wav: Path, voice_text: str):
    """Synthesize, after checking that the voice belongs to the language to speak."""
    owner = Path(voice_wav).parent.name  # voices are saved as <language>/<name>.wav
    if owner != lang:
        raise ValueError(f"{Path(voice_wav).stem!r} is a {LANGS.get(owner, 'unknown-language')} voice "
                         f"and cannot speak {LANGS[lang]}")
    return adapter.synthesize(text, lang, voice_wav, voice_text)


def measure(adapter: TTSAdapter, text: str, lang: str, voice_wav: Path, voice_text: str, out_wav: Path) -> dict:
    start = time.perf_counter()
    chunks, rate, ttfa = [], None, None
    for audio, rate in synthesize_checked(adapter, text, lang, voice_wav, voice_text):
        if ttfa is None:
            ttfa = time.perf_counter() - start
        chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))
    wall = time.perf_counter() - start
    samples = sum(len(c) for c in chunks)
    if not samples:
        return {"status": "did not run", "reason": "no audio returned", "ttfa_s": None, "rtf": None,
                "audio_s": 0.0, "streams": False, "cancel_s": None}
    sf.write(out_wav, np.concatenate(chunks), rate)
    audio_s = samples / rate
    streams, cancel_s = len(chunks) > 1, None
    if streams:  # an interruption mid-sentence: how long until the model stops working
        stream = synthesize_checked(adapter, text, lang, voice_wav, voice_text)
        next(stream)
        t = time.perf_counter()
        stream.close()
        cancel_s = time.perf_counter() - t
    return {"status": "ok", "ttfa_s": ttfa, "rtf": wall / audio_s, "audio_s": audio_s, "streams": streams,
            "cancel_s": cancel_s}


def main() -> int:
    from bench.tts_adapters import ADAPTERS

    ap = argparse.ArgumentParser(description="Benchmark one speech synthesis model on every saved voice.")
    ap.add_argument("--candidate", required=True, choices=sorted(ADAPTERS))
    ap.add_argument("--voices", type=Path, default=Path("data/voices"))
    ap.add_argument("--root", type=Path, default=Path("../private/benchmarks"))
    ap.add_argument("--out", type=Path, default=Path("data/tts_out"))
    ap.add_argument("--force", action="store_true", help="run even when the Mac is not quiet (smoke runs)")
    a = ap.parse_args()
    adapter = ADAPTERS[a.candidate]()  # nothing is loaded yet
    row = {"candidate": a.candidate, "version": adapter.version, "license": adapter.license,
           "pipecat_connector": adapter.pipecat_connector,
           "command": "uv run python -m bench.tts " + " ".join(shlex.quote(x) for x in sys.argv[1:])}
    if not quiet_enough(a.force):
        return 3
    voices = {lang: wavs[:2] for lang, wavs in list_voices(a.voices).items()}  # at most two voices per language
    if not all(voices.values()):
        print(f"each language needs at least one voice under {a.voices}; add one with: uv run python -m bench.voice add")
        return 2
    sentences = json.loads((HERE / "cases" / "tts_sentences.json").read_text())
    out = a.out / a.candidate
    out.mkdir(parents=True, exist_ok=True)
    try:  # a candidate is third-party code: any failure in it is a "did not run" row, not a crash
        with RamSampler() as ram:
            adapter.load()
            results = [measure(adapter, text, lang, wav, wav.with_suffix(".txt").read_text().strip(),
                               out / f"{lang}__{wav.stem}__{n}.wav")
                       for lang, wavs in voices.items() for wav in wavs for n, text in enumerate(sentences[lang], 1)]
    except Exception as e:
        return did_not_run("tts", row, type(e).__name__, a.root, str(e)[:500])
    good = [r for r in results if r["status"] == "ok"]
    if not good:
        return did_not_run("tts", row, "no audio returned", a.root)

    def median(key):
        values = [r[key] for r in good if r[key] is not None]
        return round(statistics.median(values), 3) if values else None

    row.update({"status": "ok", "ttfa_s": median("ttfa_s"), "rtf": median("rtf"), "cancel_s": median("cancel_s"),
                "streams": all(r["streams"] for r in good), "samples": len(good), "failed_samples": len(results) - len(good),
                "baseline_gb": round(ram.baseline_gb, 2), "ram_added_gb": round(ram.added_gb, 2)})
    append_result("tts", row, a.root)
    print(json.dumps(row, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
