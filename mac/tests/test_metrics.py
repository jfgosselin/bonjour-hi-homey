import unicodedata

import pytest

from bench.metrics import RamSampler, normalize_text, quiet_enough, used_gb, wer, word_errors


def test_normalize_french():
    assert normalize_text("Éteins la lumière, s'il te plaît!") == [
        "éteins", "la", "lumière", "s", "il", "te", "plaît"]


def test_normalize_unicode_forms_match():  # Review Focus 5
    nfd = unicodedata.normalize("NFD", "lumière allumée")
    assert normalize_text(nfd) == normalize_text("lumière allumée")


def test_wer_values():
    assert wer("le chat dort", "le chat dort") == 0.0
    assert wer("turn on the light", "turn off the light") == 0.25
    assert wer("turn on the light", "") == 1.0
    assert wer("s'il te plaît", "s il te plaît") == 0.0  # Review Focus 5


def test_wer_empty_reference_raises():
    with pytest.raises(ValueError):
        wer("", "anything")


def test_ram_sampler():
    with RamSampler(baseline_gb=used_gb() - 1.0, interval_s=0.01) as m:
        pass
    assert m.added_gb >= 0.9 and m.peak_gb >= m.baseline_gb
    assert abs(m.swap_growth_gb) < 1.0


def test_swap_growth_is_the_highest_point_reached(monkeypatch):
    readings = iter([1.0, 3.0])  # at the start, then one peak; back to 1.0 for the rest of the run
    monkeypatch.setattr("bench.metrics.swap_used_gb", lambda: next(readings, 1.0))
    with RamSampler(interval_s=0.01) as m:
        pass
    assert m.swap_growth_gb == 2.0


def test_quiet_check_judges_the_given_baseline_when_the_engine_already_holds_the_model(monkeypatch):
    monkeypatch.setattr("bench.metrics.used_gb", lambda: 25.0)
    assert quiet_enough() is False and quiet_enough(force=True) is True
    assert quiet_enough(baseline_gb=8.0) is True and quiet_enough(baseline_gb=12.0) is False


def test_word_errors_counts_errors_and_reference_words():
    assert word_errors("turn on the light", "turn off the light") == (1, 4)
