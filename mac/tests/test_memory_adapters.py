import subprocess
import sys

from bench.memory_adapters import ADAPTERS


def test_the_three_stores_are_registered():
    assert set(ADAPTERS) == {"plain", "mem0", "hindsight"}


def test_import_does_not_load_the_rival_stores():
    code = ("import sys, bench.memory_adapters; "
            "print(sorted({'mem0', 'qdrant_client', 'hindsight_client', 'hindsight_api', 'pg0'} & set(sys.modules)))")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"


def test_every_store_has_a_version_and_a_connector_answer_for_the_results_row():
    from bench.memory_adapters import CONNECTOR, version_of
    assert version_of("mem0").startswith("mem0ai ") and version_of("hindsight").startswith("hindsight-all-slim ")
    assert version_of("plain") and set(CONNECTOR) == set(ADAPTERS) and CONNECTOR["hindsight"] == "unverified"


def test_mem0_cannot_send_conversations_to_openrouter(monkeypatch, tmp_path):
    import os

    import pytest

    from bench.memory_adapters import Mem0

    def stop(*a, **k):
        raise RuntimeError("stop before any connection")

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")  # mem0's OpenAI client switches to the cloud when it sees this
    monkeypatch.setattr("bench.memory_adapters.ollama_embed", stop)
    with pytest.raises(RuntimeError, match="stop"):
        Mem0({"data": tmp_path / "mem0", "llm_base_url": "http://localhost:1/v1", "llm_model": "m", "embed_model": "e"})
    assert "OPENROUTER_API_KEY" not in os.environ
