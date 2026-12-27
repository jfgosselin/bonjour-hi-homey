"""The plain long-term memory: dated chunks with embeddings in one SQLite file."""
import sqlite3
from pathlib import Path
from typing import Callable

import httpx
import numpy as np


def ollama_embed(texts: list[str], model: str = "nomic-embed-text") -> np.ndarray:
    # keep_alive: Ollama unloads a model after 5 idle minutes, and loading it again froze the agent for 7 s at the
    # next question (measured 2026-12-26)
    r = httpx.post("http://localhost:11434/api/embed", json={"model": model, "input": texts, "keep_alive": -1}, timeout=120)
    r.raise_for_status()
    return np.array(r.json()["embeddings"], dtype=np.float32)


class PlainMemory:
    name = "plain"

    def __init__(self, db_path: Path, embed: Callable[[list[str]], np.ndarray]):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db_path)
        self.db.execute("CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, session_id TEXT, date TEXT, "
                        "role TEXT, content TEXT, embedding BLOB)")
        self.embed = embed

    def reset(self) -> None:
        self.db.execute("DELETE FROM chunks")
        self.db.commit()

    def add_conversation(self, session_id: str, date: str, turns: list[dict]) -> None:
        vectors = self.embed([t["content"] for t in turns])
        self.db.executemany("INSERT INTO chunks (session_id, date, role, content, embedding) VALUES (?, ?, ?, ?, ?)",
                            [(session_id, date, t["role"], t["content"], np.asarray(v, dtype=np.float32).tobytes())
                             for t, v in zip(turns, vectors)])
        self.db.commit()

    def _nearest(self, query: str, k: int) -> list[tuple]:
        # shortcut: brute-force cosine over all rows, fine below about 100k rows; move to sqlite-vec above that.
        rows = self.db.execute("SELECT id, date, content, embedding FROM chunks").fetchall()
        if not rows:
            return []
        matrix = np.stack([np.frombuffer(r[3], dtype=np.float32) for r in rows])
        q = np.asarray(self.embed([query])[0], dtype=np.float32)
        scores = matrix @ q / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(q) + 1e-9)
        return [rows[i] for i in np.argsort(-scores)[:k]]

    def recall(self, query: str) -> str:
        nearest = sorted(self._nearest(query, 10), key=lambda r: r[1], reverse=True)  # newest first
        return "\n".join(f"[{date}] {content}" for _, date, content, _ in nearest)

    def forget(self, query: str) -> None:
        # shortcut: deletes the single nearest chunk, so a fact said twice survives once;
        # delete every chunk above a similarity threshold if the forget questions fail.
        # Upgrade when extracted facts exist in build phase 3.
        for row in self._nearest(query, 1):
            self.db.execute("DELETE FROM chunks WHERE id = ?", (row[0],))
        self.db.commit()
