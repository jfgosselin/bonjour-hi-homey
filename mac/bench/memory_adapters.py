"""Long-term memory candidates behind one shape.

Each factory takes a config dict and returns an adapter:
    {"data": Path to a private folder, "llm_base_url": str, "llm_model": str, "embed_model": str}
Calling a factory twice with the same config must reach the same saved data.
"""
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Callable, Protocol

from bench.plain_memory import PlainMemory, ollama_embed


class MemoryAdapter(Protocol):
    name: str

    def reset(self) -> None: ...
    def add_conversation(self, session_id: str, date: str, turns: list[dict]) -> None: ...  # one finished conversation
    def forget(self, query: str) -> None: ...
    def recall(self, query: str) -> str: ...  # the text that would be given to the LLM


def plain(config: dict) -> MemoryAdapter:
    return PlainMemory(Path(config["data"]) / "plain.db", partial(ollama_embed, model=config["embed_model"]))


OLLAMA = "http://localhost:11434"


class Mem0:
    name = "mem0"
    _open: dict[Path, "Mem0"] = {}  # embedded Qdrant allows one client per folder

    def __init__(self, config: dict):
        self.config, self.data = config, Path(config["data"])
        self.lost = 0  # conversations mem0 failed to store; the results row reports it
        if previous := Mem0._open.get(self.data):
            previous.close()
        Mem0._open[self.data] = self
        self._connect()

    def _connect(self) -> None:
        import atexit
        import os

        self.data.mkdir(parents=True, exist_ok=True)
        os.environ["MEM0_TELEMETRY"] = "False"  # read when mem0 is first imported
        os.environ["MEM0_DIR"] = str(self.data)  # mem0 writes its config.json here, not in ~/.mem0
        os.environ.pop("OPENROUTER_API_KEY", None)  # with it, mem0 sends the conversations to OpenRouter, not to the local engine
        from mem0 import Memory

        dims = ollama_embed(["x"], model=self.config["embed_model"]).shape[1]
        self.memory = Memory.from_config({
            "llm": {"provider": "openai", "config": {"api_key": "local", "openai_base_url": self.config["llm_base_url"],
                                                     "model": self.config["llm_model"], "temperature": 0}},
            # mem0's "ollama" embedder needs one more package; Ollama's OpenAI-compatible address needs none
            "embedder": {"provider": "openai", "config": {"api_key": "local", "openai_base_url": f"{OLLAMA}/v1",
                                                          "model": self.config["embed_model"]}},
            "vector_store": {"provider": "qdrant", "config": {"path": str(self.data / "qdrant"), "on_disk": True,
                                                              "collection_name": "memories", "embedding_model_dims": dims}},
            "history_db_path": str(self.data / "history.db")})
        atexit.register(self.close)

    def close(self) -> None:
        if self.memory:
            self.memory.vector_store.client.close()
            self.memory.close()
            self.memory = None

    def reset(self) -> None:
        import shutil

        self.close()
        shutil.rmtree(self.data, ignore_errors=True)
        self._connect()

    def add_conversation(self, session_id: str, date: str, turns: list[dict]) -> None:
        import sys

        try:
            self.memory.add(turns, user_id="owner", metadata={"date": date, "session_id": session_id})
        except AttributeError as e:
            # mem0 2.2.1 crashes when a small LLM returns the memories as bare strings: that conversation is lost
            self.lost += 1
            print(f"mem0: conversation {session_id} not stored: {e}", file=sys.stderr)

    def _search(self, query: str, k: int) -> list[dict]:
        return self.memory.search(query, filters={"user_id": "owner"}, top_k=k)["results"]

    def recall(self, query: str) -> str:
        return "\n".join(f"[{r['metadata']['date']}] {r['memory']}" for r in self._search(query, 10))

    def forget(self, query: str) -> None:
        for r in self._search(query, 1):
            self.memory.delete(r["id"])


class Hindsight:
    name = "hindsight"
    bank = "owner"
    _servers: dict[Path, str] = {}  # data folder -> address of the server started by this process

    def __init__(self, config: dict):
        from hindsight_client import Hindsight as Client

        data = Path(config["data"]).resolve()
        if data not in Hindsight._servers:
            Hindsight._servers[data] = self._start_server(data, config)
        self.url = Hindsight._servers[data]
        self.client = Client(base_url=self.url, timeout=900)

    @staticmethod
    def _start_server(data: Path, config: dict) -> str:
        import atexit
        import hashlib
        import os
        import socket
        import subprocess
        import sys
        import time

        import httpx
        from pg0 import Pg0

        def free_port() -> int:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                return s.getsockname()[1]

        data.mkdir(parents=True, exist_ok=True)
        # Hindsight's own "pg0" address keeps the database in ~/.pg0, so the database is started here instead.
        db = Pg0(name="bench-" + hashlib.md5(str(data).encode()).hexdigest()[:8], data_dir=str(data / "pg"),
                 port=free_port(), username="hindsight", password="hindsight", database="hindsight")
        database_url = (db.info() if db.running else db.start()).uri  # still running after a crashed run
        url = f"http://127.0.0.1:{free_port()}"
        env = {**os.environ, "HINDSIGHT_API_DATABASE_URL": database_url,
               "HINDSIGHT_API_LLM_PROVIDER": "openai", "HINDSIGHT_API_LLM_API_KEY": "local",
               "HINDSIGHT_API_LLM_BASE_URL": config["llm_base_url"], "HINDSIGHT_API_LLM_MODEL": config["llm_model"],
               "HINDSIGHT_API_EMBEDDINGS_PROVIDER": "openai", "HINDSIGHT_API_EMBEDDINGS_OPENAI_API_KEY": "local",
               "HINDSIGHT_API_EMBEDDINGS_OPENAI_BASE_URL": f"{OLLAMA}/v1",
               "HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL": config["embed_model"],
               # the default reranker is a small local model, downloaded from Hugging Face on the first start
               "HINDSIGHT_API_OTEL_TRACES_ENABLED": "false", "HF_HUB_DISABLE_TELEMETRY": "1"}
        with open(data / "server.log", "w") as log:
            server = subprocess.Popen([sys.executable, "-m", "hindsight_api.main", "--host", "127.0.0.1",
                                       "--port", url.rsplit(":", 1)[1]], env=env, stdout=log, stderr=subprocess.STDOUT)
        atexit.register(lambda: (server.terminate(), server.wait(), db.stop()))
        deadline = time.monotonic() + 180
        while True:
            try:
                if httpx.get(f"{url}/health", timeout=5).status_code == 200:
                    return url
            except httpx.HTTPError:
                pass
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"Hindsight server did not start, see {data / 'server.log'}")
            time.sleep(1)

    def reset(self) -> None:
        self.client.delete_bank(self.bank)

    def add_conversation(self, session_id: str, date: str, turns: list[dict]) -> None:
        self.client.retain(bank_id=self.bank, content="\n".join(f"{t['role']}: {t['content']}" for t in turns),
                           timestamp=date, document_id=session_id,
                           context="conversation between the owner and the home voice assistant")

    def _search(self, query: str, k: int) -> list:
        # client 1.3.2 sends prefer_observations=null, which server 0.8.5 rejects: send the server's default
        return self.client.recall(bank_id=self.bank, query=query, prefer_observations=False).results[:k]

    def recall(self, query: str) -> str:
        return "\n".join(f"[{str(r.mentioned_at or '')[:10]}] {r.text}" for r in self._search(query, 10))

    def forget(self, query: str) -> None:
        import httpx

        # Hindsight 0.8.5 has no delete call for one memory: "invalidated" takes it out of recall, kept for audit.
        for r in self._search(query, 1):
            httpx.patch(f"{self.url}/v1/default/banks/{self.bank}/memories/{r.id}", json={"state": "invalidated"},
                        timeout=60).raise_for_status()


ADAPTERS: dict[str, Callable[[dict], MemoryAdapter]] = {"plain": plain, "mem0": Mem0, "hindsight": Hindsight}
# Ready-made Pipecat connector: Pipecat ships a Mem0 service; Hindsight's README lists one, not checked here.
CONNECTOR = {"plain": "no", "mem0": "yes", "hindsight": "unverified"}
_PACKAGE = {"mem0": "mem0ai", "hindsight": "hindsight-all-slim"}


def version_of(candidate: str) -> str:
    """What the results row records as the candidate's version."""
    package = _PACKAGE.get(candidate)
    return f"{package} {version(package)}" if package else "bench/plain_memory.py"
