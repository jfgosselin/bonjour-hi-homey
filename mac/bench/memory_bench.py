"""Long-term memory benchmark (spec 9.4).

One adapter adds the finished conversations and applies the forgets. A second instance
answers the questions, so recall reads saved data, as in a later conversation.
"""
import argparse
import json
import shlex
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

from bench.llm import MAX_TOKENS, THINK, add_run_options, load_engine
from bench.metrics import RamSampler, quiet_enough
from bench.report import append_result, did_not_run

HERE = Path(__file__).parent
ANSWER_PROMPT = ("Answer the question from these notes only. Reply with the value only. "
                 "If the notes do not say, reply 'unknown'.")


def score(factory: Callable, script: dict, answer: Callable[[str, str], str]) -> dict:
    writer = factory()
    writer.reset()
    add_times = []
    for session in script["sessions"]:
        t = time.perf_counter()
        writer.add_conversation(session["id"], session["date"], session["turns"])
        add_times.append(time.perf_counter() - t)
        for forget in script.get("forgets", []):
            if forget["after"] == session["id"]:
                writer.forget(forget["query"])
    reader = factory()
    details, recall_times = [], []
    for q in script["questions"]:
        t = time.perf_counter()
        recalled = reader.recall(q["query"])
        recall_times.append(time.perf_counter() - t)
        reply = answer(q["query"], recalled).casefold()
        ok = (all(s.casefold() in reply for s in q["must_contain"])
              and not any(s.casefold() in reply for s in q["must_not_contain"]))
        details.append({"kind": q.get("kind", "other"), "query": q["query"], "ok": ok, "reply": reply, "recalled": recalled})
    kinds = {}
    for d in details:
        kinds.setdefault(d["kind"], []).append(d["ok"])
    return {"recall_rate": sum(d["ok"] for d in details) / len(details),
            "recall_by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in kinds.items()},
            "recall_s_median": statistics.median(recall_times),
            "add_s_per_conversation": sum(add_times) / len(add_times),
            "conversations_lost": getattr(writer, "lost", 0), "details": details}


def main() -> int:
    import openai

    from bench.memory_adapters import ADAPTERS, CONNECTOR, version_of

    ap = argparse.ArgumentParser(description="Benchmark one long-term memory candidate on the invented conversations.")
    ap.add_argument("--candidate", required=True, choices=sorted(ADAPTERS))
    ap.add_argument("--engine", required=True, help="engine from candidates.toml that answers from the recalled notes")
    ap.add_argument("--model", required=True)
    ap.add_argument("--embed-model", default="nomic-embed-text")
    ap.add_argument("--script", type=Path, default=HERE / "cases" / "memory_script.json")
    ap.add_argument("--root", type=Path, default=Path("../private/benchmarks"))
    ap.add_argument("--data", type=Path, default=Path("data/memory"))
    add_run_options(ap)
    a = ap.parse_args()
    engine, model_id = load_engine(a.engine, a.model)
    row = {"candidate": a.candidate, "version": version_of(a.candidate), "pipecat_connector": CONNECTOR[a.candidate],
           "llm": f"{a.engine}/{a.model}", "embed_model": a.embed_model, "note": a.note,
           "command": "uv run python -m bench.memory_bench " + " ".join(shlex.quote(x) for x in sys.argv[1:])}
    if not quiet_enough(a.force, a.baseline_gb):
        return 3
    client = openai.OpenAI(base_url=engine["base_url"], api_key="local", max_retries=0, timeout=300)

    def answer(question: str, recalled: str) -> str:
        kw = {"extra_body": engine["extra_body"]} if engine.get("extra_body") else {}
        reply = client.chat.completions.create(model=model_id, temperature=0, max_tokens=MAX_TOKENS, messages=[
            {"role": "system", "content": ANSWER_PROMPT},
            {"role": "user", "content": f"Notes:\n{recalled}\n\nQuestion: {question}"}], **kw)
        return THINK.sub("", reply.choices[0].message.content or "")  # thinking can quote a forgotten value

    adapter_config = {"data": a.data / a.candidate, "llm_base_url": engine["base_url"], "llm_model": model_id,
                      "embed_model": a.embed_model}
    try:  # a candidate is third-party code: any failure in it is a "did not run" row, not a crash
        with RamSampler(a.baseline_gb) as ram:
            result = score(lambda: ADAPTERS[a.candidate](adapter_config), json.loads(a.script.read_text()), answer)
    except Exception as e:
        return did_not_run("memory", row, type(e).__name__, a.root, str(e)[:500])
    details = result.pop("details")
    (a.data / a.candidate).mkdir(parents=True, exist_ok=True)
    (a.data / a.candidate / "details.json").write_text(json.dumps(details, ensure_ascii=False, indent=1))
    row.update({"status": "ok", "recall_rate": round(result["recall_rate"], 3), "recall_by_kind": result["recall_by_kind"],
                "recall_s_median": round(result["recall_s_median"], 3),
                "add_s_per_conversation": round(result["add_s_per_conversation"], 3),
                "conversations_lost": result["conversations_lost"],
                "baseline_gb": round(ram.baseline_gb, 2), "ram_added_gb": round(ram.added_gb, 2)})
    append_result("memory", row, a.root)
    print(json.dumps(row, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
