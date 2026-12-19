"""LLM benchmark: one engine with one model (spec 9.1).

Home-control requests run against a fake Homey with up to three tool steps each.
Conversation prompts run with no tools and are saved for blind rating.
"""
import argparse
import json
import re
import shlex
import statistics
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

from bench.homey import ACTIONS, FakeHomey, device_list
from bench.metrics import RamSampler, quiet_enough
from bench.report import append_result, did_not_run

HERE = Path(__file__).parent
MAX_TOKENS = 1024  # per answer; a spoken answer is far shorter, and a model that loops must stop
THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.S)  # a thinking block, closed or still open


@dataclass
class Case:
    lang: str
    utterance: str
    kind: str  # "set" or "read"
    device: str  # device name
    capability: str | None = None
    value: object = None


def load_cases(path: Path) -> list[Case]:
    return [Case(**json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]


def _same(expected, got) -> bool:
    if isinstance(expected, bool) or isinstance(got, bool):
        return expected is got
    if isinstance(expected, (int, float)) and isinstance(got, (int, float)):
        return abs(expected - got) <= 0.01
    return expected == got


def score_case(case: Case, fake: FakeHomey) -> bool:
    """True when the final action is the right one on the right device."""
    ids = [d["id"] for d in fake.devices.values() if d["name"].casefold() == case.device.casefold()]
    if len(ids) != 1:
        return False
    if case.kind == "read":
        if fake.sets or not fake.calls:
            return False
        name, args = fake.calls[-1]
        return name == "get_device" and bool(args) and args.get("device_id") == ids[0]
    if not fake.sets:
        return False
    device_id, capability, value = fake.sets[-1]
    return device_id == ids[0] and capability == case.capability and _same(case.value, value)


def _consume(stream, start: float) -> dict:
    """Read one streamed reply. Times are seconds since `start`, the moment the request was sent."""
    text, calls, usage_tokens, content_chunks = [], {}, None, 0
    t_first = t_last = t_work = None  # first visible piece, last piece, first piece of any kind
    thinking = False
    for chunk in stream:
        if getattr(chunk, "usage", None) is not None:
            usage_tokens = getattr(chunk.usage, "completion_tokens", None)
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if t_work is None:
            t_work = time.perf_counter() - start
        if getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None):
            thinking = True
        tool_deltas = getattr(delta, "tool_calls", None) or []
        if not delta.content and not tool_deltas:
            continue
        t_last = time.perf_counter() - start
        if t_first is None:
            t_first = t_last
        if delta.content:
            text.append(delta.content)
            content_chunks += 1
        for td in tool_deltas:
            call = calls.setdefault(td.index, {"id": None, "name": "", "arguments": ""})
            if getattr(td, "id", None):
                call["id"] = td.id
            if td.function.name:
                call["name"] += td.function.name
            if td.function.arguments:
                call["arguments"] += td.function.arguments
    full = "".join(text)
    if "<think>" in full:
        thinking = True
    end = time.perf_counter() - start
    return {"text": full, "calls": [calls[i] for i in sorted(calls)], "t_first": t_first if t_first is not None else end,
            "t_last": t_last if t_last is not None else end, "t_work": t_work if t_work is not None else end,
            "tokens": usage_tokens or content_chunks, "thinking": thinking}


def _ask(client, model, messages, tools, extra_body) -> dict:
    """Send one request and read its streamed reply. The clock starts before the request leaves."""
    kw = dict(model=model, messages=list(messages), stream=True, stream_options={"include_usage": True}, temperature=0,
              max_tokens=MAX_TOKENS)
    if tools:
        kw["tools"] = tools
    if extra_body:
        kw["extra_body"] = extra_body
    start = time.perf_counter()
    return _consume(client.chat.completions.create(**kw), start)


def run_case(client, model: str, system: str, tools: list[dict], case: Case, fake: FakeHomey,
             extra_body: dict | None = None, max_steps: int = 3) -> dict:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": case.utterance}]
    start = time.perf_counter()
    steps, ttft, total, thinking = 0, None, 0.0, False
    while steps < max_steps:
        sent = time.perf_counter() - start
        reply = _ask(client, model, messages, tools, extra_body)
        thinking = thinking or reply["thinking"]
        if ttft is None:
            ttft = reply["t_first"]
        if not reply["calls"]:
            break
        steps += 1
        total = sent + reply["t_last"]
        for n, call in enumerate(reply["calls"]):
            call["id"] = call["id"] or f"call_{steps}_{n}"
        messages.append({"role": "assistant", "content": reply["text"] or None, "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in reply["calls"]]})
        for call in reply["calls"]:
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": fake.call(call["name"], call["arguments"])})
    return {"ok": score_case(case, fake), "steps": steps, "ttft_s": ttft, "total_s": max(total, ttft),
            "thinking_seen": thinking, "calls": [[name, args] for name, args in fake.calls]}


def run_chat(client, model: str, system: str, messages: list[dict], extra_body: dict | None = None) -> dict:
    reply = _ask(client, model, [{"role": "system", "content": system}, *messages], None, extra_body)
    # the engine's token count includes thinking tokens, so the time must include the thinking too
    seconds = max(reply["t_last"] - reply["t_work"], 1e-6)
    text = THINK.sub("", reply["text"]).strip()
    return {"ttft_s": reply["t_first"], "tokens_per_s": reply["tokens"] / seconds, "text": text,
            "thinking_seen": reply["thinking"]}


def run_all(client, model: str, system: str, cases: list[Case], devices: list[dict], prompts: list[dict],
            extra_body: dict | None = None, give_up_after: int = 3) -> tuple[list, list, list[str]]:
    """Every home-control request, then every conversation prompt.

    A request the engine fails gives None and its error name. Three failures in a row
    mean the engine is gone: the error is raised and the run stops.
    """
    import openai

    errors, streak = [], 0

    def attempt(fn, *args):
        nonlocal streak
        try:
            out = fn(*args)
        except openai.APIError as e:
            errors.append(type(e).__name__)
            streak += 1
            if streak >= give_up_after:
                raise
            return None
        streak = 0
        return out

    results = [attempt(run_case, client, model, system, ACTIONS, c, FakeHomey(devices), extra_body) for c in cases]
    chats = [attempt(run_chat, client, model, system, p["messages"], extra_body) for p in prompts]
    return results, chats, errors


def load_engine(name: str, model: str) -> tuple[dict, str]:
    """The engine's table in candidates.toml, and the id of the model build that engine loads."""
    config = tomllib.loads((HERE / "candidates.toml").read_text())
    engine = config["engines"].get(name)
    if engine is None:
        raise SystemExit(f"unknown engine {name!r}; known: {', '.join(config['engines'])}")
    builds = config.get("models", {}).get(model, {})  # the engine's own name for the model wins over the format's build
    return engine, builds.get(name) or builds.get(engine.get("format", ""), model)


def add_run_options(ap: argparse.ArgumentParser) -> None:
    """The options shared by every run that talks to an LLM engine."""
    ap.add_argument("--baseline-gb", type=float, help="RAM in use before the engine loaded the model, as printed by: "
                                                      "uv run python -m bench.metrics")
    ap.add_argument("--note", default="", help="what is different in this run, for example a tuned setting")
    ap.add_argument("--force", action="store_true", help="run even when the Mac is not quiet (smoke runs)")


def _version(cmd: str | None) -> str:
    if not cmd:
        return "unknown"
    try:
        out = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20)
        lines = (out.stdout + out.stderr).strip().splitlines()
        return lines[0][:80] if lines else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def main() -> int:
    import openai

    ap = argparse.ArgumentParser(description="Benchmark one engine with one model.")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True, help="a model name from candidates.toml, or a raw model id")
    ap.add_argument("--root", type=Path, default=Path("../private/benchmarks"))
    ap.add_argument("--cases", type=Path, default=Path("data/cases/home_control.jsonl"))
    ap.add_argument("--devices", type=Path, default=Path("data/homey_devices.json"))
    ap.add_argument("--out", type=Path, default=Path("data/llm_out"))
    add_run_options(ap)
    a = ap.parse_args()

    engine, model_id = load_engine(a.engine, a.model)
    row = {"engine": a.engine, "engine_version": _version(engine.get("version_cmd")), "model": a.model,
           "model_id": model_id, "format": engine.get("format"), "pipecat_connector": engine.get("pipecat_connector", "yes"),
           "note": a.note, "command": "uv run python -m bench.llm " + " ".join(shlex.quote(x) for x in sys.argv[1:])}
    if not quiet_enough(a.force, a.baseline_gb):
        return 3
    client = openai.OpenAI(base_url=engine["base_url"], api_key="local", max_retries=0, timeout=300)
    try:
        client.models.list()
    except openai.APIError as e:
        return did_not_run("llm", row, f"engine not reachable at {engine['base_url']}: {type(e).__name__}", a.root)
    for path in (a.cases, a.devices):
        if not path.exists():
            print(f"{path} is missing. See bench/cases/*.example.* for the format.")
            return 2

    cases, devices = load_cases(a.cases), json.loads(a.devices.read_text())
    system = (HERE / "prompts" / "system.md").read_text() + "\nDevices\n" + device_list(devices)
    prompts = json.loads((HERE / "cases" / "chat_prompts.json").read_text())
    extra_body = engine.get("extra_body")
    try:
        with RamSampler(a.baseline_gb) as ram:
            results, chats, errors = run_all(client, model_id, system, cases, devices, prompts, extra_body)
    except openai.APIError as e:
        return did_not_run("llm", row, type(e).__name__, a.root, str(e)[:500])
    done, said = [r for r in results if r], [c for c in chats if c]
    if not done or not said:
        return did_not_run("llm", row, f"every request failed: {errors[0]}", a.root)

    a.out.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", f"{a.engine}__{a.model}")
    with open(a.out / f"{name}.jsonl", "w") as f:
        for p, c in zip(prompts, chats):
            if c is None:  # nothing to rate
                continue
            f.write(json.dumps({"prompt_id": p["id"], "lang": p["lang"], "prompt": p["messages"][-1]["content"],
                                "text": c["text"]}, ensure_ascii=False) + "\n")

    with open(a.out / f"{name}.cases.jsonl", "w") as f:  # why each request passed or failed
        for c, r in zip(cases, results):
            f.write(json.dumps({"utterance": c.utterance, **({"ok": r["ok"], "steps": r["steps"], "calls": r["calls"]}
                                                             if r else {"ok": False, "error": "request failed"})},
                               ensure_ascii=False) + "\n")

    def passed(lang: str | None = None) -> int:  # a request the engine failed counts as not passed
        return sum(bool(r and r["ok"]) for r, c in zip(results, cases) if lang in (None, c.lang))

    row.update({
        "status": "ok",
        "tool_success": f"{passed()}/{len(cases)}",
        "tool_ok_fr": passed("fr"),
        "tool_ok_en": passed("en"),
        "request_errors": len(errors),
        "steps_median": statistics.median(r["steps"] for r in done),
        "ttft_first_s": round(done[0]["ttft_s"], 3),
        "ttft_repeat_median_s": round(statistics.median(r["ttft_s"] for r in done[1:] or done), 3),
        "action_total_s_median": round(statistics.median(r["total_s"] for r in done), 3),
        "chat_ttft_s_median": round(statistics.median(c["ttft_s"] for c in said), 3),
        "tokens_per_s_median": round(statistics.median(c["tokens_per_s"] for c in said), 1),
        "thinking_seen": any(r["thinking_seen"] for r in done) or any(c["thinking_seen"] for c in said),
        "baseline_gb": round(ram.baseline_gb, 2), "ram_added_gb": round(ram.added_gb, 2),
        "swap_growth_gb": round(ram.swap_growth_gb, 2)})
    append_result("llm", row, a.root)
    print(json.dumps(row, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
