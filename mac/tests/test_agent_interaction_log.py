import json
from datetime import datetime

from agent.interaction_log import InteractionLog


def test_each_answer_is_one_line_with_only_the_new_messages(tmp_path):
    log, now = InteractionLog("watch", tmp_path), datetime(2026, 12, 21, 16, 30)
    messages = [{"role": "system", "content": "long"}, {"role": "user", "content": "allume la cuisine"},
                {"role": "assistant", "tool_calls": [{"function": {"name": "set_lights"}}]},
                {"role": "tool", "content": '{"ok": true}'}]
    log.latency = {"total_secs": 1.2}
    log.write(messages, now)
    messages += [{"role": "user", "content": "merci"}, {"role": "assistant", "content": "De rien."}]
    del messages[1:3]  # the summarizer cut old messages: nothing is written twice
    log.write(messages, now)
    log.write(messages, now)  # nothing new: no line
    lines = [json.loads(l) for l in (tmp_path / "2026-12-21.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["client"] == "watch" and lines[0]["latency"] == {"total_secs": 1.2}
    assert [m["role"] for m in lines[0]["messages"]] == ["user", "assistant", "tool"]
    assert lines[1]["messages"] == [{"role": "user", "content": "merci"}, {"role": "assistant", "content": "De rien."}]
    assert "latency" not in lines[1]
    assert (tmp_path / "2026-12-21.jsonl").stat().st_mode & 0o777 == 0o600
