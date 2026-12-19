import json
import subprocess
import sys
import time
from types import SimpleNamespace as NS

from bench.homey import FakeHomey
import httpx
import openai
import pytest

from bench.llm import Case, load_cases, load_engine, run_all, run_case, run_chat, score_case

DEV = [{"id": "d1", "name": "Lampe Salon", "zone": "Salon", "class": "light",
        "capabilities": {"onoff": False, "dim": 0.5}}]
SET = Case("fr", "allume la lampe du salon", "set", "Lampe Salon", "onoff", True)
READ = Case("en", "is the living room lamp on?", "read", "Lampe Salon")


def _chunk(content=None, name=None, args=None, usage=None, call_id=None):
    tc = [NS(index=0, id=call_id, function=NS(name=name, arguments=args))] if (name or args) else None
    return NS(choices=[] if usage else [NS(delta=NS(content=content, tool_calls=tc))], usage=usage)


class FakeClient:  # one scripted stream per model step
    def __init__(self, *steps):
        self.steps, self.requests, self.wait_s = list(steps), [], 0.0
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        time.sleep(self.wait_s)  # an engine answers the request only when its first token is ready
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return iter(step)


def test_score_set_and_read():
    h = FakeHomey(DEV)
    h.call("set_capability", '{"device_id": "d1", "capability": "onoff", "value": true}')
    assert score_case(SET, h) and not score_case(READ, h)
    h = FakeHomey(DEV)
    h.call("get_device", '{"device_id": "d1"}')
    assert score_case(READ, h) and not score_case(SET, h)


def test_score_number_tolerance_and_last_set_wins():
    dim = Case("en", "dim the lamp to 30 percent", "set", "lampe salon", "dim", 0.3)
    h = FakeHomey(DEV)
    h.call("set_capability", '{"device_id": "d1", "capability": "dim", "value": 0.9}')
    assert not score_case(dim, h)
    h.call("set_capability", '{"device_id": "d1", "capability": "dim", "value": 0.300001}')
    assert score_case(dim, h)


def test_two_steps_pass_and_the_model_sees_the_homey_answer():
    client = FakeClient([_chunk(name="get_device", args='{"device_id": "d1"}', call_id="c1")],
                        [_chunk(name="set_capability", args='{"device_id": "d1", "capa', call_id="c2"),
                         _chunk(args='bility": "onoff", "value": true}')],
                        [_chunk(content="C'est fait.")])
    r = run_case(client, "m", "sys", [], SET, FakeHomey(DEV))
    assert r["ok"] is True and r["steps"] == 2 and r["ttft_s"] >= 0 and r["total_s"] >= r["ttft_s"]
    second = client.requests[1]["messages"]
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "c1" and "Lampe Salon" in second[-1]["content"]
    assert second[-2]["tool_calls"][0]["function"]["name"] == "get_device"


def test_malformed_then_text_fails_without_raising():  # Review Focus 1
    client = FakeClient([_chunk(name="set_capability", args='{"device_id": "d1", "value": tr', call_id="c1")],
                        [_chunk(content='set_capability(device_id="d1", value=true)')])
    r = run_case(client, "m", "sys", [], SET, FakeHomey(DEV))
    assert r["ok"] is False and r["steps"] == 1


def test_invented_action_fails_without_raising():  # Review Focus 1
    client = FakeClient([_chunk(name="turn_on_light", args='{"room": "salon"}', call_id="c1")],
                        [_chunk(content="Done.")])
    assert run_case(client, "m", "sys", [], SET, FakeHomey(DEV))["ok"] is False


def test_stops_after_three_steps():
    loop = [[_chunk(name="get_device", args='{"device_id": "d1"}', call_id=f"c{i}")] for i in range(5)]
    r = run_case(FakeClient(*loop), "m", "sys", [], SET, FakeHomey(DEV))
    assert r["ok"] is False and r["steps"] == 3


def test_run_chat_measures_and_flags_thinking():
    client = FakeClient([_chunk(content="<think>hm</think>"), _chunk(content="Bonjour."),
                         _chunk(usage=NS(completion_tokens=12))])
    r = run_chat(client, "m", "sys", [{"role": "user", "content": "Salut"}])
    assert r["thinking_seen"] is True and "Bonjour." in r["text"] and r["tokens_per_s"] > 0
    assert client.requests[0]["temperature"] == 0 and client.requests[0]["messages"][0] == {"role": "system", "content": "sys"}


def test_run_chat_without_thinking():
    r = run_chat(FakeClient([_chunk(content="Hello.")]), "m", "sys", [{"role": "user", "content": "Hi"}])
    assert r["thinking_seen"] is False and r["text"] == "Hello."


def test_load_cases(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"lang": "fr", "utterance": "allume", "kind": "set", "device": "Lampe", "capability": "onoff", "value": true}\n'
                 '\n{"lang": "en", "utterance": "is it on?", "kind": "read", "device": "Lampe"}\n')
    assert load_cases(p) == [Case("fr", "allume", "set", "Lampe", "onoff", True), Case("en", "is it on?", "read", "Lampe")]


def test_unreachable_engine_records_did_not_run(tmp_path):  # Review Focus 2
    p = subprocess.run([sys.executable, "-m", "bench.llm", "--engine", "unreachable-test", "--model", "m",
                        "--force", "--root", str(tmp_path)], capture_output=True, text=True)
    row = json.loads((tmp_path / "raw" / "llm.jsonl").read_text().splitlines()[-1])
    assert p.returncode == 1 and row["status"] == "did not run" and row["reason"]
    assert "Traceback" not in p.stderr


def test_time_to_first_token_counts_the_wait_for_the_engine():
    client = FakeClient([_chunk(content="Hello.")])
    client.wait_s = 0.05
    assert run_chat(client, "m", "sys", [{"role": "user", "content": "Hi"}])["ttft_s"] >= 0.05
    client = FakeClient([_chunk(name="get_device", args='{"device_id": "d1"}', call_id="c1")], [_chunk(content="ok")])
    client.wait_s = 0.05
    r = run_case(client, "m", "sys", [], SET, FakeHomey(DEV))
    assert r["ttft_s"] >= 0.05 and r["total_s"] >= 0.05


def _down():
    return openai.APIConnectionError(request=httpx.Request("POST", "http://localhost"))


def test_one_failed_request_does_not_cancel_the_run():
    client = FakeClient(_down(),
                        [_chunk(name="set_capability", args='{"device_id": "d1", "capability": "onoff", "value": true}', call_id="c1")],
                        [_chunk(content="Fait.")], [_chunk(content="Bonjour.")])
    prompts = [{"messages": [{"role": "user", "content": "Salut"}]}]
    results, chats, errors = run_all(client, "m", "sys", [READ, SET], DEV, prompts)
    assert results[0] is None and results[1]["ok"] is True and chats[0]["text"] == "Bonjour."
    assert errors == ["APIConnectionError"]


def test_three_failed_requests_in_a_row_stop_the_run():
    client = FakeClient(_down(), _down(), _down(), [_chunk(content="never asked")])
    with pytest.raises(openai.APIError):
        run_all(client, "m", "sys", [READ, SET, READ, SET], DEV, [])
    assert len(client.requests) == 3


def test_tokens_per_second_counts_the_thinking_time_with_the_thinking_tokens():
    def stream():
        yield NS(choices=[NS(delta=NS(content=None, tool_calls=None, reasoning_content="hm"))], usage=None)
        time.sleep(0.05)
        yield _chunk(content="Bonjour.")
        yield _chunk(usage=NS(completion_tokens=10))

    r = run_chat(FakeClient(stream()), "m", "sys", [{"role": "user", "content": "Salut"}])
    assert r["thinking_seen"] is True and 50 < r["tokens_per_s"] < 250  # 10 tokens in about 0.05 s


def test_an_unclosed_thinking_block_is_not_part_of_the_answer():
    r = run_chat(FakeClient([_chunk(content="<think>still thinking")]), "m", "sys", [{"role": "user", "content": "Hi"}])
    assert r["text"] == ""


def test_load_engine_gives_the_model_build_and_names_the_known_engines():
    engine, model_id = load_engine("mlx-lm", "qwen3.8-27b")
    assert engine["base_url"].endswith("/v1") and model_id == "lmstudio-community/Qwen3.8-27B-MLX-4bit"
    assert load_engine("ollama", "qwen2.5:7b")[1] == "qwen2.5:7b"
    assert load_engine("ollama", "qwen3.8-27b")[1] == "qwen3.8:27b"  # an engine's own name for the model wins over the format's
    assert load_engine("llama.cpp", "qwen3.8-27b")[1] == "unsloth/Qwen3.8-27B-GGUF"
    with pytest.raises(SystemExit, match="omlx"):
        load_engine("omxl", "m")


def test_every_request_limits_the_length_of_the_answer():  # without a limit one engine wrote 32,768 tokens for 18 minutes
    client = FakeClient([_chunk(content="Hello.")])
    run_chat(client, "m", "sys", [{"role": "user", "content": "Hi"}])
    assert client.requests[0]["max_tokens"] == 1024
