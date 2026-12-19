import subprocess
import sys

from bench.stt_adapters import ADAPTERS, Parakeet, _lang


def test_the_five_candidates():
    assert set(ADAPTERS) == {"nemotron-3.5-streaming", "voxtral-realtime", "parakeet-v3", "kyutai-stt-1b",
                             "gemma-4-e4b-audio"}


def test_import_does_not_load_mlx():
    code = "import sys, bench.stt_adapters; sys.exit(any(m.split('.')[0] in ('mlx', 'mlx_audio') for m in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_each_factory_gives_the_adapter_shape():
    for name, factory in ADAPTERS.items():
        a = factory()
        assert a.name == name
        assert isinstance(a.streaming, bool) and a.streaming == (name not in ("parakeet-v3", "gemma-4-e4b-audio"))
        assert isinstance(a.version, str) and a.pipecat_connector in ("yes", "no")
        assert all(callable(getattr(a, m)) for m in ("load", "start", "feed", "finish"))


def test_language_names_become_two_letter_codes_and_another_language_is_kept():
    assert [_lang(x) for x in ("fr-FR", "French", "en-US", "english", "de-DE", "", None)] == \
        ["fr", "fr", "en", "en", "de", None, None]


def test_parakeet_gives_no_text_for_a_turn_with_no_audio():
    rec = Parakeet()  # not loaded: with no audio, the model is not needed
    rec.start()
    assert rec.finish().text == ""
