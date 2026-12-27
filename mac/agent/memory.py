"""Long-term memory (spec 8.4): transcripts on disk, passages and summaries in the plain store (decision Q29).

Layout under the root: transcripts/<id>.json, one file per conversation, and memory.db, the plain store
plus a progress table (indexed: has a row; summarized: 1). Call every method from one thread: the
SQLite connection is not shared across threads.
"""
import asyncio
import json
import os
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import openai
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema

from bench.llm import THINK
from bench.plain_memory import PlainMemory, ollama_embed

SUMMARY_PROMPT = ("Summarize this conversation in at most three sentences, in its own language. "
                  "Keep every name, number, date, place and decision.")
# shortcut: passages within 0.05 cosine of the best match are forgotten with it (an echo such as "Code 7402, noted");
# measured once on bge-m3 with the benchmark script, tune if "forget" leaves echoes behind or removes too much.
FORGET_MARGIN = 0.05
# shortcut: nothing scoring under 0.72 is forgotten, so "forget X" with no match keeps every memory. Measured once on
# bge-m3 (8 French and English passages): a match scored 0.73 or more, an unrelated query 0.70 or less. Tune on real data.
FORGET_MIN = 0.72
FORGOTTEN = "[forgotten]"


def _text(content) -> str:
    """Pipecat messages carry a string, a list of parts, or None (a tool call)."""
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict)).strip()
    return content.strip() if isinstance(content, str) else ""


class LongTermMemory:
    def __init__(self, root: Path = Path("data/memory/agent"), embed_model: str = "bge-m3", k: int = 5):
        self.transcripts = Path(root) / "transcripts"
        self.transcripts.mkdir(parents=True, exist_ok=True)
        self.store = PlainMemory(Path(root) / "memory.db", lambda texts: ollama_embed(texts, embed_model))
        self.db = self.store.db
        self.db.execute("CREATE TABLE IF NOT EXISTS progress (session_id TEXT PRIMARY KEY, summarized INTEGER)")
        self.k = k
        self.open: dict[str, list[dict]] = {}  # conversations still going on: their turns so far

    @staticmethod
    def _new_id(at: datetime) -> str:
        return f"{at:%Y-%m-%dT%H-%M-%S}-{uuid.uuid4().hex[:6]}"

    def _write(self, record: dict) -> None:
        path = self.transcripts / f"{record['id']}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1))
        os.replace(tmp, path)

    def open_conversation(self, started: datetime) -> str:
        cid = self._new_id(started)
        self.open[cid] = []
        return cid

    def add_turn(self, cid: str, role: str, content) -> None:
        """Spec 8.4: written after every turn, so a server stop in the middle of a conversation loses nothing.
        The next start indexes and summarizes it."""
        if text := _text(content):
            self.open[cid].append({"role": role, "content": text})
            self._write({"id": cid, "ended": datetime.now().isoformat(), "turns": self.open[cid]})

    def close_conversation(self, cid: str, ended: datetime) -> None:
        turns = self.open.pop(cid)
        if any(t["role"] == "user" for t in turns):
            self.save_conversation(turns, ended, cid)
        else:
            (self.transcripts / f"{cid}.json").unlink(missing_ok=True)

    def save_conversation(self, messages: list[dict], ended: datetime, cid: str | None = None) -> str:
        turns = [{"role": m["role"], "content": _text(m.get("content"))} for m in messages
                 if m.get("role") in ("user", "assistant") and _text(m.get("content"))]
        record = {"id": cid or self._new_id(ended), "ended": ended.isoformat(), "turns": turns}
        self._write(record)  # the transcript is safe before anything else can fail
        self._index(record)
        return record["id"]

    def _index(self, record: dict) -> None:
        with self.db:  # one transaction: a failed embedding leaves no progress row, so the next start retries
            self.db.execute("INSERT INTO progress VALUES (?, 0)", (record["id"],))
            if record["turns"]:
                self.store.add_conversation(record["id"], self._date(record), record["turns"])

    @staticmethod
    def _date(record: dict) -> str:
        return f"{datetime.fromisoformat(record['ended']):%Y-%m-%d %H:%M}"

    async def summarize_pending(self, base_url: str, model: str) -> int:
        client = openai.AsyncOpenAI(base_url=base_url, api_key="local")
        progress = dict(self.db.execute("SELECT session_id, summarized FROM progress"))
        written = 0
        for path in sorted(self.transcripts.glob("*.json")):
            record = json.loads(path.read_text())
            if record["id"] in self.open:  # still going on: indexed when it ends
                continue
            if record["id"] not in progress:  # saved, then the server stopped before indexing it
                self._index(record)
            if progress.get(record["id"]) or not record["turns"]:
                continue
            transcript = "\n".join(f"{t['role']}: {t['content']}" for t in record["turns"])
            reply = await client.chat.completions.create(model=model, temperature=0, max_tokens=400, messages=[
                {"role": "system", "content": SUMMARY_PROMPT}, {"role": "user", "content": transcript}],
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})  # thinking would use the whole budget
            summary = THINK.sub("", reply.choices[0].message.content or "").strip()
            if not summary:  # nothing to keep: tried again at the next summary run
                continue
            with self.db:
                # a forget, or another summary run, during the wait above has already settled this conversation
                if self.db.execute("SELECT summarized FROM progress WHERE session_id = ?", (record["id"],)).fetchone()[0]:
                    continue
                self.db.execute("UPDATE progress SET summarized = 1 WHERE session_id = ?", (record["id"],))
                self.store.add_conversation(record["id"], self._date(record), [{"role": "summary", "content": summary}])
            written += 1
        return written

    @staticmethod
    def _cosine(matrix: np.ndarray, q: np.ndarray) -> list[float]:
        return (matrix @ q / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(q) + 1e-9)).tolist()

    def _scored(self, text: str) -> list[tuple[float, tuple]]:
        """(cosine score, row) for every passage, best first."""
        # shortcut: every passage is scored on each call (milliseconds for a few thousand); add a vector index past ~50k
        rows = self.db.execute("SELECT id, session_id, role, date, content, embedding FROM chunks").fetchall()
        if not rows:
            return []
        matrix = np.stack([np.frombuffer(r[5], dtype=np.float32) for r in rows])
        q = np.asarray(self.store.embed([text])[0], dtype=np.float32)
        return sorted(zip(self._cosine(matrix, q), rows), key=lambda x: -x[0])

    async def warm_up(self) -> None:
        """The embedding model is loaded now, not while the first question waits for it."""
        await asyncio.to_thread(self.store.embed, ["bonjour"])

    def recall(self, text: str) -> str:
        """The user's own words and the summaries, never the assistant's: its old answers ("which lights?") taught
        the model to ask again (live test 2026-12-21), and cost the engine 250 tokens per turn."""
        said = [row for _, row in self._scored(text) if row[2] != "assistant"]
        nearest = sorted(said[:self.k], key=lambda r: r[3], reverse=True)
        return "\n".join(f"[{date}] {content}" for _, _, _, date, content, _ in nearest)

    def forget(self, query: str) -> set[str]:
        """Spec 8.4: the fact leaves stored passages, summaries, transcripts and open conversations at once.
        Returns the texts removed."""
        scored = self._scored(query)
        live = [t["content"] for turns in self.open.values() for t in turns]
        if live:  # the conversation going on is not in the store yet
            vectors = np.asarray(self.store.embed([query] + live), dtype=np.float32)
            live_scored = list(zip(self._cosine(vectors[1:], vectors[0]), live))
        else:
            live_scored = []
        best = max([s for s, _ in scored[:1]] + [s for s, _ in live_scored], default=0)
        if best < FORGET_MIN:
            return set()
        cut = max(best - FORGET_MARGIN, FORGET_MIN)
        matched = [row for score, row in scored if score >= cut]
        sessions = {r[1] for r in matched}
        # a summary of a conversation that held the fact may repeat it: it goes too, and is never rewritten
        ids = {r[0] for r in matched} | {r[0] for _, r in scored if r[2] == "summary" and r[1] in sessions}
        gone = {r[4] for r in matched} | {text for score, text in live_scored if score >= cut}
        with self.db:
            self.db.executemany("DELETE FROM chunks WHERE id = ?", [(i,) for i in ids])
            # never summarized afterwards: a summary written from the transcript would bring the fact back
            self.db.executemany("INSERT OR REPLACE INTO progress VALUES (?, 1)", [(s,) for s in sessions])
        for session in sessions:  # and the transcript on disk no longer holds it
            path = self.transcripts / f"{session}.json"
            if path.exists():
                record = json.loads(path.read_text())
                record["turns"] = [t for t in record["turns"] if t["content"] not in gone]
                self._write(record)
        for cid, turns in self.open.items():
            turns[:] = [t for t in turns if t["content"] not in gone]
            self._write({"id": cid, "ended": datetime.now().isoformat(), "turns": turns})
        return gone | {r[4] for _, r in scored if r[0] in ids}


class MemorySkill:
    name = "long_term_memory"

    def __init__(self, memory: LongTermMemory):
        self.memory = memory

    def instructions(self) -> str:
        return ("Long-term memory\n- Notes from earlier conversations come at the end, each with its date. "
                "When notes disagree, the newest is true.\n"
                "- When the user asks you to forget something, call forget_memory with what to forget, "
                "then confirm in a few words.")

    def tools(self) -> list[FunctionSchema]:
        return [FunctionSchema("forget_memory", "Forget a fact from earlier conversations, at once.",
                               {"query": {"type": "string", "description": "What to forget, in a few words."}},
                               ["query"])]

    def register(self, llm) -> None:
        llm.register_function("forget_memory", self._forget)

    async def _forget(self, params) -> None:
        query = params.arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            await params.result_callback({"error": "query is required: say what to forget"})
            return
        gone = self.memory.forget(query)
        for m in params.context.messages:  # and the model no longer sees it in this conversation
            if m.get("role") in ("user", "assistant") and _text(m.get("content")) in gone:
                m["content"] = FORGOTTEN
        await params.result_callback({"forgotten": len(gone)})
