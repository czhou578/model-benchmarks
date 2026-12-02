"""Tests for the mixed load benchmark. A fake client and a fake clock replace the server."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import requests

from benchmarks import mixed_load as ml
from harness.client import GenerationResult


def test_cut_stream_splits_the_stream_at_the_window():
    # Events at 101, 101.5, 102, 102.5, 103, then a 3 s stall, then 106, 106.5, 107, 107.5, 108.
    gaps = [0.5] * 4 + [3.0] + [0.5] * 4
    cut = ml.cut_stream(100.0, 1.0, gaps, [1, 1, 2, 1, 1, 1, 1, 1, 1], (103.25, 106.25))
    assert cut["before"] == {"tokens": 5, "duration_s": 2.25, "tok_per_sec": 2.222}
    assert cut["during"] == {"tokens": 1, "duration_s": 3.0, "tok_per_sec": 0.333}
    assert cut["after"] == {"tokens": 4, "duration_s": 1.75, "tok_per_sec": 2.286}
    assert cut["max_gap_during_s"] == 3.0 and cut["started_before_window"] and cut["covers_window"]
    # Without token deltas, each event counts as one token.
    assert ml.cut_stream(100.0, 1.0, gaps, None, (103.25, 106.25))["before"]["tokens"] == 4


def test_cut_stream_has_no_during_rate_when_the_stream_ends_early_or_starts_late():
    cut = ml.cut_stream(100.0, 1.0, [0.5] * 4, None, (102.5, 110.0))
    assert not cut["covers_window"] and cut["during"]["tok_per_sec"] is None
    assert cut["during"]["tokens"] == 1 and cut["after"]["duration_s"] == 0.0
    late = ml.cut_stream(100.0, 5.0, [0.5] * 4, None, (102.0, 106.0))
    assert not late["started_before_window"] and late["during"]["tok_per_sec"] is None


class _Client:
    """Decodes at 8 tokens/s after a TTFT of 0.5 s. Long requests take the TTFT values of *ttfts* in order."""

    def __init__(self, ttfts: list[float], fail: Exception | None = None) -> None:
        self.ttfts, self.fail = iter(ttfts), fail
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def preflight_cache_salt(self) -> bool:
        return True

    def tokenize_prompt(self, prompt: str) -> SimpleNamespace:
        return SimpleNamespace(count=len(prompt) // 4, tokens=[])

    def generate(self, prompt: str, **kwargs: Any) -> GenerationResult:
        self.calls.append((prompt, kwargs))
        if (n := kwargs["max_tokens"]) > 1:
            return GenerationResult(40, 0.5, 0.5 + (n - 1) / 8, "x", n, per_token_times=[0.125] * (n - 1),
                                    per_event_token_deltas=[1] * (n - 1), finish_reason="length")
        ttft = next(self.ttfts)
        if ttft < 0 and self.fail is not None:
            raise self.fail
        return GenerationResult(len(prompt) // 4, ttft, ttft, "x", 1)


@pytest.fixture(autouse=True)
def _clock(monkeypatch):
    """A fake clock: ``sleep`` moves the time forward. A fake request takes no time."""
    now = [1000.0]
    monkeypatch.setattr(ml, "time", SimpleNamespace(time=lambda: now[0], sleep=lambda s: now.append(now.pop() + s)))


def test_result_follows_the_contract():
    # Baseline 1.0 s and mixed 1.5 s for 1 arrival. Baseline 2.0 s and mixed 3.0 s for 2 arrivals.
    client = _Client([1.0, 1.5, 2.0, 2.0, 3.0, 3.0])
    result = ml.run_mixed_load(client, [64], [1, 2], max_decode_tokens=4096)
    assert result["config"]["cache_isolation_method"] == "cache_salt" and result["baseline_decode"] == {"error": "", "ttft_s": 0.5, "output_tokens": 256, "tok_per_sec": 8.0,
                                         "max_gap_s": 0.125}
    gens = [kw for _, kw in client.calls]
    # 8 tokens/s × (2 s lead + 2 × the longest baseline TTFT + 2 s after).
    assert [kw["max_tokens"] for kw in gens if kw["max_tokens"] > 1] == [256, 48, 64]
    assert len({kw["cache_salt"] for kw in gens}) == len(gens) == 9
    long_prompts = [p for p, kw in client.calls if kw["max_tokens"] == 1]
    assert len(set(long_prompts)) == 6 and all(len(p) // 4 == 64 for p in long_prompts)

    one, two = (result["per_length"]["64"]["per_arrivals"][a] for a in ("1", "2"))
    assert result["per_length"]["64"]["status"] == "success"
    assert (one["status"], one["ttft_ratio_median"], one["ttft_ratio_max"]) == ("ok", 1.5, 1.5)
    # The long prompts arrive 0.5 + 2.0 s after the decode request. The window ends 3.0 s later.
    assert two["decode"]["window_s"] == 3.0 and two["decode"]["during"]["tokens"] == 24
    assert two["decode_rate_ratio"] == 1.0 and two["decode"]["covers_window"]
    assert [r["phase"] for r in two["requests"]] == ["baseline", "baseline", "mixed", "mixed"]
    assert "requests" not in ml.summary_entry(result)["per_length"]["64"]["per_arrivals"]["2"]


def test_an_error_marks_the_entry_and_oom_skips_the_later_lengths():
    client = _Client([1.0, -1.0], fail=ValueError("bad body"))
    entry = ml.run_mixed_load(client, [64], [1])["per_length"]["64"]["per_arrivals"]["1"]
    assert entry["status"] == "prefill_failed" and entry["mixed_ttft"]["median_s"] is None
    assert entry["requests"][1]["error"] == "ValueError: bad body" and entry["decode_rate_ratio"] is None

    oom = requests.exceptions.HTTPError("CUDA out of memory")
    result = ml.run_mixed_load(_Client([1.0, -1.0], fail=oom), [64, 128], [1, 2])
    assert result["per_length"]["64"]["status"] == "oom"
    assert list(result["per_length"]["64"]["per_arrivals"]) == ["1"]
    assert result["per_length"]["128"] == {"status": "skipped_after_oom"}
