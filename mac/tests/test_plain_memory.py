import httpx
import numpy as np

from bench.plain_memory import PlainMemory, ollama_embed

WORDS = ["montréal", "adresse", "pizza", "rue", "québec"]


def fake_embed(texts):  # bag of words over a tiny vocabulary
    return np.array([[float(w in t.casefold()) for w in WORDS] + [0.01] for t in texts], dtype=np.float32)


def test_add_recall_with_dates_newest_first(tmp_path):
    m = PlainMemory(tmp_path / "m.db", fake_embed)
    m.add_conversation("s1", "2026-01-05", [{"role": "user", "content": "Mon adresse est 12 rue Laurier à Montréal"}])
    m.add_conversation("s2", "2026-03-09", [{"role": "user", "content": "Nouvelle adresse: 4 rue Cartier à Québec"}])
    lines = m.recall("Quelle est mon adresse ?").splitlines()
    assert lines[0].startswith("[2026-03-09]") and "4 rue Cartier" in lines[0]
    assert any("12 rue Laurier" in line for line in lines)


def test_recall_returns_at_most_ten_lines(tmp_path):
    m = PlainMemory(tmp_path / "m.db", fake_embed)
    m.add_conversation("s1", "2026-01-05", [{"role": "user", "content": f"pizza numéro {i}"} for i in range(14)])
    assert len(m.recall("pizza").splitlines()) == 10


def test_persists_forget_and_reset(tmp_path):
    PlainMemory(tmp_path / "m.db", fake_embed).add_conversation(
        "s1", "2026-01-05", [{"role": "user", "content": "J'aime la pizza"}])
    m = PlainMemory(tmp_path / "m.db", fake_embed)
    assert "pizza" in m.recall("pizza")
    m.forget("pizza")
    assert "pizza" not in m.recall("pizza")
    m.add_conversation("s2", "2026-01-06", [{"role": "user", "content": "rue Laurier"}])
    m.reset()
    assert m.recall("rue") == ""


def test_the_embedding_model_stays_loaded_between_questions(monkeypatch):
    sent = {}

    def post(url, json, timeout):
        sent.update(json)
        return httpx.Response(200, json={"embeddings": [[1.0]]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    ollama_embed(["x"], "bge-m3")
    assert sent["keep_alive"] == -1
