"""Measures shared by every benchmark: RAM in use, swap, and word error rate."""
import re
import threading
import unicodedata

import psutil

GB = 2**30
START_LIMIT_GB = 10.0  # a run that starts above this is not on a quiet Mac


# shortcut: system-wide memory, not per process; other apps add noise.
# Upgrade to per-process footprint if repeat runs differ by more than 1 GB.
def used_gb() -> float:
    vm = psutil.virtual_memory()
    return (vm.total - vm.available) / GB


def swap_used_gb() -> float:
    return psutil.swap_memory().used / GB


class RamSampler:
    """Context manager that tracks peak RAM in use and swap growth during a run."""

    def __init__(self, baseline_gb: float | None = None, interval_s: float = 0.2):
        self.baseline_gb = baseline_gb
        self.interval_s = interval_s
        self.peak_gb = 0.0
        self.added_gb = 0.0
        self.swap_growth_gb = 0.0

    def _sample(self):
        self.peak_gb = max(self.peak_gb, used_gb())
        self._swap_peak = max(self._swap_peak, swap_used_gb())  # swap can grow and shrink again within a run

    def _loop(self):
        while not self._stop.wait(self.interval_s):
            self._sample()

    def __enter__(self):
        if self.baseline_gb is None:
            self.baseline_gb = used_gb()
        self._swap_start = self._swap_peak = swap_used_gb()
        self._sample()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._sample()
        self.added_gb = self.peak_gb - self.baseline_gb
        self.swap_growth_gb = self._swap_peak - self._swap_start
        return False


def quiet_enough(force: bool = False, baseline_gb: float | None = None) -> bool:
    """False, with a message, when too much RAM was in use before the run and the run is not forced.

    `baseline_gb` is the RAM in use before the engine loaded the model. Without it the
    check reads the RAM in use now, which is right only when nothing is loaded yet.
    """
    before = used_gb() if baseline_gb is None else baseline_gb
    if before > START_LIMIT_GB and not force:
        print(f"{before:.1f} GB of RAM in use before the run (limit {START_LIMIT_GB:.0f} GB): close other apps. "
              "If the engine already holds the model, pass --baseline-gb with the figure read before it loaded. "
              "--force is for smoke runs.")
        return False
    return True


def normalize_text(s: str) -> list[str]:
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"['’\-‐‑–—]", " ", s)
    s = "".join(c for c in s if c.isalnum() or c.isspace())
    return s.split()


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(word-level edit distance, number of reference words)."""
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    if not ref:
        raise ValueError("reference has no words")
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1], len(ref)


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate: word errors divided by the number of reference words."""
    errors, words = word_errors(reference, hypothesis)
    return errors / words


if __name__ == "__main__":
    print(f"RAM in use: {used_gb():.2f} GB   swap in use: {swap_used_gb():.2f} GB")
