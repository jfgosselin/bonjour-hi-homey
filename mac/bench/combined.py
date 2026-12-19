"""Combined run (spec 9.6): the chosen winners loaded together and chained end to end.

Per clip: recognition at speaking speed, long-term memory recall, the first sentence of
the LLM's reply, speech synthesis. The response delay runs from the scheduled end of the
clip's audio to the first audio of the answer.
"""
import argparse
import json
import re
import shlex
import statistics
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np

from bench.llm import MAX_TOKENS, THINK, _version, add_run_options, load_engine
from bench.metrics import RamSampler, quiet_enough
from bench.report import append_result, did_not_run
from bench.stt import Clip, feed_paced, load_audio_16k_mono, load_clips
from bench.tts import synthesize_checked

HERE = Path(__file__).parent
RAM_LIMIT_GB, SWAP_TOLERANCE_GB = 30.0, 0.1
FALLBACK = {"fr": "D'accord.", "en": "Okay."}  # spoken when the reply is only a tool call
_BOUNDARY = re.compile(r"[.?!](?=\s)")


def first_sentence(stream: Iterator[str], limit: int = 120) -> str:
    """The first sentence of a streamed reply, returned as soon as it is complete."""
    raw = ""
    for piece in stream:
        raw += piece
        text = THINK.sub("", raw).lstrip()  # thinking is never spoken
        match = _BOUNDARY.search(text)
        if match:
            return text[:match.end()].strip()
        if len(text) >= limit:
            return text[:limit]
    return THINK.sub("", raw).strip()


def verdict(ram_peak_gb: float, swap_growth_gb: float, delays_s: list[float]) -> dict:
    median, p95 = float(statistics.median(delays_s)), float(np.percentile(delays_s, 95))
    ram_ok = ram_peak_gb <= RAM_LIMIT_GB and swap_growth_gb <= SWAP_TOLERANCE_GB
    if ram_ok and median <= 1.5 and p95 <= 2.5:
        result = "pass"
    elif ram_ok and median <= 2.25 and p95 <= 3.75:
        result = "M6 candidate"  # near-miss on delay: judged again on the faster Mac mini
    else:
        result = "fail"
    return {"median_s": round(median, 3), "p95_s": round(p95, 3), "ram_peak_gb": round(ram_peak_gb, 2),
            "swap_growth_gb": round(swap_growth_gb, 2), "result": result}


def _text_pieces(stream) -> Iterator[str]:
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.tool_calls:
            return  # owner decision Q31: an action has started, so the acknowledgment is spoken now
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def run_turn(clip: Clip, stt, memory, reply, tts, voice: Path) -> dict:
    """One clip through the whole chain, with the time each stage took.

    `reply(recalled, heard)` gives the LLM's answer as a stream of text pieces.
    """
    final, stt_delay, _, audio_end = feed_paced(stt, load_audio_16k_mono(clip.wav))
    t = time.perf_counter()
    recalled = memory.recall(final.text)
    t_recall = time.perf_counter()
    pieces = reply(recalled, final.text)
    sentence = first_sentence(pieces) or FALLBACK[clip.lang]
    pieces.close()  # the rest of the answer is not needed
    t_llm = time.perf_counter()
    audio = synthesize_checked(tts, sentence, clip.lang, voice, voice.with_suffix(".txt").read_text().strip())
    next(audio)
    t_audio = time.perf_counter()
    audio.close()
    return {"delay_s": t_audio - audio_end, "stt_s": stt_delay, "recall_s": t_recall - t, "llm_s": t_llm - t_recall,
            "tts_s": t_audio - t_llm, "heard": final.text, "said": sentence}


def main() -> int:
    import openai

    from bench.homey import ACTIONS, SNAPSHOT, device_list
    from bench.memory_adapters import ADAPTERS as MEMORY
    from bench.memory_adapters import version_of
    from bench.stt_adapters import ADAPTERS as STT
    from bench.tts_adapters import ADAPTERS as TTS
    from bench.voice import list_voices

    ap = argparse.ArgumentParser(description="Run the chosen winners together on the recorded clips.")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stt", required=True, choices=sorted(STT))
    ap.add_argument("--memory", required=True, choices=sorted(MEMORY))
    ap.add_argument("--tts", required=True, choices=sorted(TTS))
    ap.add_argument("--embed-model", default="nomic-embed-text")
    ap.add_argument("--clips", type=Path, default=Path("data/stt_clips"))
    ap.add_argument("--voices", type=Path, default=Path("data/voices"))
    ap.add_argument("--root", type=Path, default=Path("../private/benchmarks"))
    ap.add_argument("--data", type=Path, default=Path("data/combined"))
    add_run_options(ap)
    a = ap.parse_args()
    engine, model_id = load_engine(a.engine, a.model)
    stt, tts = STT[a.stt](), TTS[a.tts]()  # nothing is loaded yet
    row = {"engine": a.engine, "engine_version": _version(engine.get("version_cmd")), "model": a.model,
           "stt": a.stt, "stt_version": stt.version, "memory": a.memory, "memory_version": version_of(a.memory),
           "tts": a.tts, "tts_version": tts.version, "note": a.note,
           "command": "uv run python -m bench.combined " + " ".join(shlex.quote(x) for x in sys.argv[1:])}
    if not quiet_enough(a.force, a.baseline_gb):
        return 3
    clips = [c for c in load_clips(a.clips) if c.lang in FALLBACK]
    voices = {lang: wavs[0] for lang, wavs in list_voices(a.voices).items() if wavs}
    if not clips or set(voices) != set(FALLBACK):
        print("the combined run needs recorded French and English clips and one voice per language")
        return 2
    if not SNAPSHOT.exists():
        print(f"{SNAPSHOT} is missing; save it with: uv run --env-file .env python -m bench.homey probe")
        return 2
    # What changes at every turn (the recalled text) comes after this, so the engine keeps its reading of the list.
    system = (HERE / "prompts" / "system.md").read_text() + "\nDevices\n" + device_list(json.loads(SNAPSHOT.read_text()))
    script = json.loads((HERE / "cases" / "memory_script.json").read_text())
    client = openai.OpenAI(base_url=engine["base_url"], api_key="local", max_retries=0, timeout=300)
    extra = {"extra_body": engine["extra_body"]} if engine.get("extra_body") else {}

    def reply(recalled: str, heard: str) -> Iterator[str]:
        stream = client.chat.completions.create(
            model=model_id, stream=True, temperature=0, max_tokens=MAX_TOKENS, tools=ACTIONS, messages=[
            {"role": "system", "content": f"{system}\n\nWhat you remember about the user:\n{recalled}"},
            {"role": "user", "content": heard}], **extra)
        try:
            yield from _text_pieces(stream)
        finally:
            stream.close()

    try:  # candidates are third-party code: any failure in them is a "did not run" row, not a crash
        with RamSampler(a.baseline_gb) as ram:
            stt.load()
            tts.load()
            memory = MEMORY[a.memory]({"data": a.data / a.memory, "llm_base_url": engine["base_url"],
                                       "llm_model": model_id, "embed_model": a.embed_model})
            memory.reset()
            for session in script["sessions"]:
                memory.add_conversation(session["id"], session["date"], session["turns"])
            # One untimed turn per language first: the agent runs all day, so what only the first
            # turn pays (the engine reading the system prompt, the voice being encoded) is not a response delay.
            for clip in {c.lang: c for c in reversed(clips)}.values():
                run_turn(clip, stt, memory, reply, tts, voices[clip.lang])
            stages = [run_turn(clip, stt, memory, reply, tts, voices[clip.lang]) for clip in clips]
    except Exception as e:
        return did_not_run("combined", row, type(e).__name__, a.root, str(e)[:500])
    a.data.mkdir(parents=True, exist_ok=True)
    (a.data / "stages.json").write_text(json.dumps(stages, ensure_ascii=False, indent=1))  # per clip, outside git
    row.update({"status": "ok", "clips": len(stages), **verdict(ram.peak_gb, ram.swap_growth_gb, [s["delay_s"] for s in stages]),
                **{f"{k}_median": round(statistics.median(s[k] for s in stages), 3) for k in ("stt_s", "recall_s", "llm_s", "tts_s")},
                "baseline_gb": round(ram.baseline_gb, 2)})
    append_result("combined", row, a.root)
    print(json.dumps(row, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
