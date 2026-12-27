"""Every exchange on disk, to find and fix the assistant's mistakes: data/interactions/<date>.jsonl (kept out of git).

One line per answer: when, which client, the messages added since the last line (what the user said, with the
memory recalled for it; the actions called and their results; what the assistant said), and how long the user waited.
"""
import json
import os
from datetime import datetime
from pathlib import Path

FOLDER = Path("data/interactions")


class InteractionLog:
    def __init__(self, client: str, folder: Path = FOLDER):
        self.client, self.folder = client, Path(folder)
        self.latency: dict | None = None
        self._logged: dict[int, object] = {}  # holds each logged message, so its id is not given to a new one

    def write(self, messages: list, now: datetime | None = None) -> None:
        # by identity, not position: the context summarizer removes old messages
        new = [m for m in messages if id(m) not in self._logged and not (isinstance(m, dict) and m.get("role") == "system")]
        if not new:
            return
        self._logged.update((id(m), m) for m in new)
        now = now or datetime.now()
        record = {"time": now.isoformat(timespec="seconds"), "client": self.client, "messages": new}
        if self.latency:
            record["latency"], self.latency = self.latency, None
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)  # private conversations: this user only
        fd = os.open(self.folder / f"{now:%Y-%m-%d}.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
