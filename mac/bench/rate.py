"""Blind ratings by the owner, for text answers (llm) and for audio samples (tts)."""
import argparse
import hashlib
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

from bench.report import append_result, load_results


def make_trials(items: list[dict], seed: int) -> list[dict]:
    trials = list(items)
    random.Random(seed).shuffle(trials)
    return trials


def aggregate(rows: list[dict], group: list[str], scores: list[str]) -> dict[tuple, dict[str, float]]:
    buckets = defaultdict(list)
    for r in rows:
        buckets[tuple(r[g] for g in group)].append(r)
    return {key: {s: sum(r[s] for r in rs) / len(rs) for s in scores} for key, rs in buckets.items()}


def _ask(label: str) -> int:
    while True:
        answer = input(f"  {label} (1-5): ").strip()
        if answer in {"1", "2", "3", "4", "5"}:
            return int(answer)


def llm_items(data: Path) -> list[dict]:
    items = []
    for path in sorted((data / "llm_out").glob("*.jsonl")):
        if path.name.endswith(".cases.jsonl"):
            continue
        for line in path.read_text().splitlines():
            a = json.loads(line)
            items.append({"id": f"{path.stem}#{a['prompt_id']}", "candidate": path.stem, **a})
    return items


def tts_items(data: Path) -> list[dict]:
    items = []
    for wav in sorted((data / "tts_out").glob("*/*.wav")):
        lang, voice, _ = wav.stem.split("__")
        # the id goes into a tracked file: hashed, because the file name holds the voice's name
        items.append({"id": hashlib.sha1(f"{wav.parent.name}/{wav.stem}".encode()).hexdigest()[:12],
                      "candidate": wav.parent.name, "lang": lang,
                      "sample": str(wav), "original": str(data / "voices" / lang / f"{voice}.wav")})
    return items


def summary(kind: str, root: Path) -> list[str]:
    """One line per candidate and language with the average of each score."""
    scores = ["quality"] if kind == "llm" else ["likeness", "naturalness"]
    means = aggregate(load_results(f"{kind}_ratings", root), ["candidate", "lang"], scores)
    return [f"{' '.join(key)}: " + ", ".join(f"{s} {v:.2f}" for s, v in means[key].items()) for key in sorted(means)]


def main():
    ap = argparse.ArgumentParser(description="Rate benchmark outputs without seeing which candidate made them.")
    ap.add_argument("--kind", choices=["llm", "tts"], required=True)
    ap.add_argument("--summary", action="store_true", help="print the averages of the ratings given so far and stop")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--root", type=Path, default=Path("../private/benchmarks"))
    a = ap.parse_args()
    if a.summary:
        print("\n".join(summary(a.kind, a.root)) or "no ratings yet")
        return
    component = f"{a.kind}_ratings"
    done = {r["id"] for r in load_results(component, a.root)}
    items = llm_items(a.data) if a.kind == "llm" else tts_items(a.data)
    todo = [t for t in make_trials(items, seed=0) if t["id"] not in done]
    print(f"{len(todo)} items to rate ({len(done)} already rated). Ctrl-C stops; progress is kept.")
    for n, t in enumerate(todo, 1):
        print(f"\n[{n}/{len(todo)}] language: {t['lang']}")
        if a.kind == "llm":
            print(f"  You: {t['prompt']}\n  Agent: {t['text']}")
            scores = {"quality": _ask("quality")}
        else:
            input("  Enter plays the original, then the sample... ")
            subprocess.run(["afplay", t["original"]], check=True)  # a sample that did not play must not be rated
            subprocess.run(["afplay", t["sample"]], check=True)
            scores = {"likeness": _ask("likeness"), "naturalness": _ask("naturalness")}
        append_result(component, {"id": t["id"], "candidate": t["candidate"], "lang": t["lang"], **scores}, a.root)


if __name__ == "__main__":
    main()
