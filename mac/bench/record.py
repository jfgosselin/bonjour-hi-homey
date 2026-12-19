"""Show one sentence at a time, record it from a named microphone, save audio and text together."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf


def plan_clips(sentences: list[dict], root: Path) -> list[dict]:
    """One entry per sentence, numbered per language: root/<lang>/NN.wav with NN.txt beside it."""
    counts, plan = {}, []
    for s in sentences:
        counts[s["lang"]] = counts.get(s["lang"], 0) + 1
        wav = Path(root) / s["lang"] / f"{counts[s['lang']]:02d}.wav"
        plan.append({"lang": s["lang"], "text": s["text"], "wav": wav,
                     "done": wav.exists() and wav.with_suffix(".txt").exists()})
    return plan


def trim_trailing_silence(audio: np.ndarray, rate: int, keep_s: float = 0.2) -> np.ndarray:
    """Cut the silence after the last word, keeping a short tail.

    The benchmark's delay clock starts at the end of the file: silence recorded before
    Enter was pressed would give a streaming recognizer that much head start.
    """
    frame = rate // 50  # 20 ms
    count = len(audio) // frame
    if not count:
        return audio
    level = np.sqrt((audio[:count * frame].reshape(count, frame) ** 2).mean(axis=1))
    # shortcut: "sound" is any 20 ms above 10% of the loudest 20 ms, so a noise after the last word
    # (the Enter key) counts as speech; use a voice activity detector if clips keep a noisy tail.
    loud = np.nonzero(level > 0.1 * level.max())[0]
    if not len(loud):
        return audio
    return audio[:(loud[-1] + 1) * frame + int(keep_s * rate)]


def wait_for_sound(wav: Path, timeout_s: float = 15.0) -> bool:
    """True once the file holds 0.1 s of sound after its 44-byte header, False after timeout_s."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if wav.exists() and wav.stat().st_size >= 44 + 3200:
            return True
        time.sleep(0.05)
    return False


def record(device: str, wav: Path) -> None:
    wav.parent.mkdir(parents=True, exist_ok=True)
    input("    Enter to start recording... ")
    wav.unlink(missing_ok=True)  # a clip from an earlier take must not count as sound arriving
    ffmpeg = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "avfoundation", "-i", f":{device}",
                               "-ar", "16000", "-ac", "1", "-flush_packets", "1", str(wav)], stdin=subprocess.PIPE)
    if not wait_for_sound(wav):  # the iPhone microphone starts about 1 s late: words read before that are lost
        ffmpeg.kill()
        raise SystemExit(f"No sound came from {device!r}. Unlock the iPhone, keep it near the Mac, run again.")
    input("    Recording. Read the sentence, then Enter to stop... ")
    try:
        ffmpeg.communicate(b"q", timeout=5)  # "q" makes ffmpeg close the file cleanly
    except subprocess.TimeoutExpired:  # the microphone stopped sending sound (iPhone locked or out of range)
        ffmpeg.kill()
        raise SystemExit(f"No sound came from {device!r}. Unlock the iPhone, keep it near the Mac, run again.")
    if ffmpeg.returncode != 0 or not wav.exists():
        raise SystemExit(f"ffmpeg could not record from {device!r}. List microphones with --list.")
    audio, rate = sf.read(wav, dtype="float32")
    kept = trim_trailing_silence(audio, rate)
    sf.write(wav, kept, rate)
    print(f"    {len(kept) / rate:.1f} s kept, {(len(audio) - len(kept)) / rate:.1f} s of silence cut at the end.")


def main():
    ap = argparse.ArgumentParser(description="Record the test sentences for the speech recognition benchmark.")
    ap.add_argument("--device", help="microphone name as ffmpeg lists it, for example the iPhone microphone")
    ap.add_argument("--list", action="store_true", help="list the microphones and stop")
    ap.add_argument("--sentences", type=Path, default=Path("data/cases/stt_sentences.json"))
    ap.add_argument("--clips", type=Path, default=Path("data/stt_clips"))
    a = ap.parse_args()
    if a.list or not a.device:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                             capture_output=True, text=True).stderr
        print(out[out.find("AVFoundation audio devices"):] or out)
        print('Run again with --device "<name>".')
        return
    plan = plan_clips(json.loads(a.sentences.read_text()), a.clips)
    todo = [p for p in plan if not p["done"]]
    print(f"{len(todo)} sentences to record ({len(plan) - len(todo)} already recorded). Ctrl-C stops; progress is kept.")
    for n, p in enumerate(todo, 1):
        while True:
            print(f"\n[{n}/{len(todo)}] ({p['lang']})\n\n    {p['text']}\n")
            record(a.device, p["wav"])
            if input("    Enter keeps it, r records it again: ").strip().lower() != "r":
                break
        p["wav"].with_suffix(".txt").write_text(p["text"] + "\n")  # the text is written last: a clip without it is not done


if __name__ == "__main__":
    main()
