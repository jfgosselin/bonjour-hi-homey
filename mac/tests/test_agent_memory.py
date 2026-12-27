import asyncio
import json
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

import agent.memory
from agent.memory import LongTermMemory, MemorySkill

WORDS = ["chat", "nougat", "garage", "code", "adresse", "pizza", "résumé"]


def fake_embed(texts, model="bge-m3"):  # bag of words over a tiny vocabulary, in place of Ollama
    return np.array([[float(w in t.casefold()) for w in WORDS] + [0.01] for t in texts], dtype=np.float32)


@pytest.fixture(autouse=True)
def no_ollama(monkeypatch):
    monkeypatch.setattr(agent.memory, "ollama_embed", fake_embed)


@pytest.fixture
def fake_llm():
    """An OpenAI-compatible server that answers every chat request with a fixed summary."""
    llm = SimpleNamespace(seen=[], release=threading.Event(),
                          answer="<think>hmm</think>Résumé : le chat s'appelle Nougat.")
    seen, release = llm.seen, llm.release
    release.set()  # a test clears it to hold the answer back

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            release.wait(10)
            body = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
                {"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": llm.answer}}]})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    llm.url = f"http://127.0.0.1:{server.server_port}/v1"
    yield llm
    server.shutdown()


CAT = [{"role": "system", "content": "You are a voice assistant."},
       {"role": "user", "content": "Mon chat s'appelle Nougat."},
       {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
       {"role": "assistant", "content": [{"type": "text", "text": "Nougat, c'est noté."}]}]
GARAGE = [{"role": "user", "content": "Le code du garage est 7402."}]


def test_recall_of_a_saved_conversation_dated_newest_first(tmp_path):
    m = LongTermMemory(tmp_path)
    m.save_conversation([{"role": "user", "content": "Mon adresse est 12 rue Laurier."}], datetime(2026, 1, 5, 9, 0))
    m.save_conversation([{"role": "user", "content": "Nouvelle adresse : 4 rue Cartier."}], datetime(2026, 3, 9, 18, 30))
    lines = LongTermMemory(tmp_path).recall("Quelle est mon adresse ?").splitlines()  # a later start reads saved data
    assert lines[0] == "[2026-03-09 18:30] Nouvelle adresse : 4 rue Cartier."
    assert lines[1] == "[2026-01-05 09:00] Mon adresse est 12 rue Laurier."


def test_recall_keeps_only_spoken_turns_and_k_passages(tmp_path):
    m = LongTermMemory(tmp_path, k=2)
    assert m.recall("chat") == ""
    m.save_conversation(CAT + [{"role": "user", "content": "pizza"}], datetime(2026, 1, 5))
    recalled = m.recall("chat nougat")
    assert recalled.splitlines() == ["[2026-01-05 00:00] Mon chat s'appelle Nougat.", "[2026-01-05 00:00] pizza"]
    assert "c'est noté" not in recalled  # the assistant's own answers are not recalled


def test_transcript_is_on_disk_before_any_summary(tmp_path):
    cid = LongTermMemory(tmp_path).save_conversation(CAT, datetime(2026, 1, 5))
    saved = json.loads((tmp_path / "transcripts" / f"{cid}.json").read_text())
    assert saved["turns"] == [{"role": "user", "content": "Mon chat s'appelle Nougat."},
                              {"role": "assistant", "content": "Nougat, c'est noté."}]


def test_summary_by_the_llm_is_recalled_and_written_once(tmp_path, fake_llm):
    m = LongTermMemory(tmp_path)
    m.save_conversation(CAT, datetime(2026, 1, 5, 9, 0))
    assert asyncio.run(m.summarize_pending(fake_llm.url, "gemma")) == 1
    assert asyncio.run(m.summarize_pending(fake_llm.url, "gemma")) == 0
    assert "Nougat" in fake_llm.seen[0]["messages"][-1]["content"]
    assert fake_llm.seen[0]["chat_template_kwargs"] == {"enable_thinking": False}  # thinking would use the whole budget
    assert "[2026-01-05 09:00] Résumé : le chat s'appelle Nougat." in m.recall("résumé chat").splitlines()


def test_catch_up_after_a_crash(tmp_path, fake_llm, monkeypatch):
    LongTermMemory(tmp_path).save_conversation(CAT, datetime(2026, 1, 5))  # the server stops before the summary
    m = LongTermMemory(tmp_path)  # next start

    def ollama_down(texts, model="bge-m3"):
        raise ConnectionError("Ollama is down")

    monkeypatch.setattr(agent.memory, "ollama_embed", ollama_down)
    with pytest.raises(ConnectionError):  # Ollama fails while indexing this one; the transcript is kept
        m.save_conversation(GARAGE, datetime(2026, 1, 6))
    monkeypatch.setattr(agent.memory, "ollama_embed", fake_embed)
    assert asyncio.run(m.summarize_pending(fake_llm.url, "gemma")) == 2
    assert "Le code du garage est 7402." in m.recall("code garage")


def test_forget_removes_matching_passages_and_their_summary_at_once(tmp_path, fake_llm):
    m = LongTermMemory(tmp_path)
    m.save_conversation(CAT, datetime(2026, 1, 5))
    m.save_conversation(GARAGE + [{"role": "assistant", "content": "Code du garage : noté."}], datetime(2026, 1, 6))
    asyncio.run(m.summarize_pending(fake_llm.url, "gemma"))
    assert m.forget("le code du garage") == {  # the fact, its echo and the summary of that conversation
        "Le code du garage est 7402.", "Code du garage : noté.", "Résumé : le chat s'appelle Nougat."}
    assert "garage" not in m.recall("code du garage")
    assert "Nougat" in m.recall("chat")
    assert asyncio.run(m.summarize_pending(fake_llm.url, "gemma")) == 0  # a forgotten fact never comes back


def test_memory_skill_forget_tool(tmp_path):
    m = LongTermMemory(tmp_path)
    m.save_conversation(GARAGE, datetime(2026, 1, 6))
    skill = MemorySkill(m)
    assert [t.name for t in skill.tools()] == ["forget_memory"]
    handlers = {}
    skill.register(SimpleNamespace(register_function=lambda name, handler: handlers.setdefault(name, handler)))
    results = []

    async def result_callback(result):
        results.append(result)

    context = SimpleNamespace(messages=[{"role": "user", "content": "Le code du garage est 7402."},
                                        {"role": "user", "content": "Oublie le code du garage."}])
    asyncio.run(handlers["forget_memory"](SimpleNamespace(
        arguments={"query": "code garage"}, context=context, result_callback=result_callback)))
    asyncio.run(handlers["forget_memory"](SimpleNamespace(arguments={}, context=context, result_callback=result_callback)))
    assert results[0] == {"forgotten": 1}
    assert context.messages[0]["content"] == "[forgotten]"  # the model no longer sees it in this conversation
    assert "error" in results[1]
    assert m.recall("garage") == ""
    assert "forget_memory" in skill.instructions()


def test_forget_before_the_summary_keeps_the_fact_out_of_summaries_and_transcripts(tmp_path, fake_llm):
    m = LongTermMemory(tmp_path)
    cid = m.save_conversation(GARAGE + [{"role": "user", "content": "pizza ce soir"}], datetime(2026, 1, 6))
    assert m.forget("le code du garage") == {"Le code du garage est 7402."}
    assert asyncio.run(m.summarize_pending(fake_llm.url, "gemma")) == 0  # never summarized: the summary would bring it back
    assert fake_llm.seen == []
    saved = (tmp_path / "transcripts" / f"{cid}.json").read_text()
    assert "7402" not in saved and "pizza ce soir" in saved


def test_a_fact_forgotten_while_its_summary_is_written_does_not_come_back(tmp_path, fake_llm):
    m = LongTermMemory(tmp_path)
    m.save_conversation(CAT, datetime(2026, 1, 5))
    fake_llm.release.clear()

    async def forget_during_the_summary():
        summary = asyncio.create_task(m.summarize_pending(fake_llm.url, "gemma"))
        while not fake_llm.seen:
            await asyncio.sleep(0.01)
        m.forget("mon chat nougat")
        fake_llm.release.set()
        return await summary

    assert asyncio.run(forget_during_the_summary()) == 0
    assert "Résumé" not in m.recall("résumé chat nougat")  # no summary written from the old transcript


def test_a_server_stop_in_the_middle_of_a_conversation_loses_nothing(tmp_path, fake_llm):
    m = LongTermMemory(tmp_path)
    cid = m.open_conversation(datetime(2026, 1, 6))
    m.add_turn(cid, "user", "Le code du garage est 7402.")
    m.add_turn(cid, "assistant", None)  # a tool call: nothing to keep
    restarted = LongTermMemory(tmp_path)  # the server stopped before the conversation ended
    assert asyncio.run(restarted.summarize_pending(fake_llm.url, "gemma")) == 1
    assert "7402" in restarted.recall("code du garage")


def test_a_conversation_going_on_is_indexed_when_it_ends_not_before(tmp_path, fake_llm):
    m = LongTermMemory(tmp_path)
    cid = m.open_conversation(datetime(2026, 1, 6, 9, 0))
    m.add_turn(cid, "user", "On mange de la pizza ce soir.")
    assert asyncio.run(m.summarize_pending(fake_llm.url, "gemma")) == 0 and m.recall("pizza") == ""
    m.close_conversation(cid, datetime(2026, 1, 6, 9, 5))
    assert m.recall("pizza") == "[2026-01-06 09:05] On mange de la pizza ce soir."
    empty = m.open_conversation(datetime(2026, 1, 7))
    m.add_turn(empty, "assistant", "Bonjour.")
    m.close_conversation(empty, datetime(2026, 1, 7))  # the user said nothing: no transcript is kept
    assert not (tmp_path / "transcripts" / f"{empty}.json").exists()


def test_forget_reaches_the_conversation_going_on(tmp_path):
    m = LongTermMemory(tmp_path)
    cid = m.open_conversation(datetime(2026, 1, 6))
    m.add_turn(cid, "user", "Le code du garage est 7402.")
    m.add_turn(cid, "user", "On mange de la pizza ce soir.")
    assert m.forget("le code du garage") == {"Le code du garage est 7402."}
    assert "7402" not in (tmp_path / "transcripts" / f"{cid}.json").read_text()
    m.close_conversation(cid, datetime(2026, 1, 6))
    assert "7402" not in m.recall("code du garage") and "pizza" in m.recall("pizza")


def test_forget_with_no_match_keeps_every_memory(tmp_path):
    m = LongTermMemory(tmp_path)
    m.save_conversation(CAT, datetime(2026, 1, 5))
    assert m.forget("mon numéro de passeport") == set()
    assert "Nougat" in m.recall("chat nougat")


def test_an_empty_summary_is_not_stored_and_is_tried_again(tmp_path, fake_llm):
    m = LongTermMemory(tmp_path)
    m.save_conversation(CAT, datetime(2026, 1, 5))
    fake_llm.answer = "<think>the whole budget went on thinking</think>"
    assert asyncio.run(m.summarize_pending(fake_llm.url, "gemma")) == 0
    fake_llm.answer = "Résumé : le chat s'appelle Nougat."
    assert asyncio.run(m.summarize_pending(fake_llm.url, "gemma")) == 1
