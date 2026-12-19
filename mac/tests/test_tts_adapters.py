import subprocess
import sys
from pathlib import Path

from bench.tts_adapters import ADAPTERS


def test_the_four_candidates_are_registered():
    assert set(ADAPTERS) == {"qwen3-tts-0.6b", "qwen3-tts-1.7b", "omnivoice", "pocket-tts"}


def test_import_does_not_load_a_model_library():
    code = ("import sys, bench.tts_adapters as a; [f() for f in a.ADAPTERS.values()]; "
            "print([m for m in ('mlx', 'mlx_audio', 'torch', 'pocket_tts') if m in sys.modules])")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=Path(__file__).parent.parent)
    assert done.stdout.strip() == "[]", done.stdout + done.stderr


def test_each_factory_returns_an_adapter():
    for name, factory in ADAPTERS.items():
        adapter = factory()
        assert adapter.name == name
        assert callable(adapter.load) and callable(adapter.synthesize)
        assert adapter.version and adapter.license and adapter.pipecat_connector in ("yes", "no")
