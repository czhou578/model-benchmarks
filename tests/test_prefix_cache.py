"""Tests for the prefix cache probes. A fake client with a fake prefix cache replaces the server."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import requests

import benchmarks.prefix_cache as pc

BLOCK = 16


def _tokens(text: str) -> list[int]:
    """12 template tokens, then 1 token per 4 characters."""
    return list(range(12)) + [hash(text[i:i + 4]) for i in range(0, len(text) - 3, 4)]


class _FakeClient:
    """Caches the full blocks of each prompt under its salt. A cached token costs no time."""

    base_url = "http://fake/v1"

    def __init__(self, cache: bool = True, text_salt: bool = False, fail_at: int = 10**9) -> None:
        self.cache, self.text_salt, self.fail_at = cache, text_salt, fail_at
        self.seen: list[tuple[str | None, list[int]]] = []

    def preflight_cache_salt(self) -> bool:
        return not self.text_salt

    def tokenize_prompt(self, prompt: str) -> SimpleNamespace:
        return SimpleNamespace(count=len(_tokens(prompt)), tokens=_tokens(prompt))

    def generate(self, prompt: str, max_tokens: int, cache_salt: str) -> SimpleNamespace:
        if len(_tokens(prompt)) >= self.fail_at:
            raise requests.exceptions.HTTPError("CUDA out of memory")
        key = None if self.text_salt else cache_salt
        tokens = _tokens(prompt + (f" salt={cache_salt}" if self.text_salt else ""))
        cached = max([min(pc.first_change(old, tokens) or 0, len(tokens) - 1) // BLOCK * BLOCK
                      for salt, old in self.seen if salt == key and self.cache], default=0)
        self.seen.append((key, tokens))
        ttft = 0.01 + 0.001 * (len(tokens) - cached)
        return SimpleNamespace(prompt_tokens=len(tokens), cached_tokens=cached, ttft_s=ttft, time_to_first_token_s=ttft)


@pytest.fixture(autouse=True)
def _metrics(monkeypatch):
    monkeypatch.setattr(pc, "server_metrics", lambda url: {"enable_prefix_caching": None, "block_size": BLOCK})


@pytest.mark.parametrize("text_salt", [False, True])
def test_probes_measure_cold_warm_and_edit(text_salt):
    events: list[str] = []
    monitor = SimpleNamespace(start_window=lambda name: events.append(f"start:{name}"),
                              stop_window=lambda name: events.append(f"stop:{name}") or {"energy_wh": 0.1})
    result = pc.run_prefix_cache(_FakeClient(text_salt=text_salt), [512, 2048], repetitions=3, gpu_monitor=monitor)

    assert result["status"] == "completed"
    assert result["config"]["cache_isolation_method"] == ("text_salt" if text_salt else "cache_salt")
    assert events == ["start:prefix_cache_512", "stop:prefix_cache_512", "start:prefix_cache_2048", "stop:prefix_cache_2048"]
    for length in (512, 2048):
        entry = result["per_length"][str(length)]
        assert entry["status"] == "success" and entry["n_success"] == 3 and entry["cold_cache_hits"] == 0
        for row in entry["per_request"]:
            assert row["cold"]["cached_tokens"] == 0
            assert row["warm"]["cached_share"] == row["warm"]["expected_cached_share"] > 0.9
            assert row["edit"]["cached_share"] == row["edit"]["expected_cached_share"]
            assert 0.8 < row["edit"]["expected_cached_share"] < row["warm"]["cached_share"]
            assert abs(row["edit_token_delta"]) <= 2
        assert entry["aggregated"]["warm_speedup"]["median_x"] > entry["aggregated"]["edit_speedup"]["median_x"] > 1
    short = pc.summary_entry(result)["per_length"]["2048"]
    assert short["status"] == "success" and short["warm_speedup"] > 1 and "per_request" not in short


def test_cache_off_sends_no_probe(monkeypatch):
    client = _FakeClient()
    result = pc.run_prefix_cache(client, [512], prefix_caching=False)
    assert result["status"] == "prefix_cache_off" and result["per_length"] == {} and not client.seen

    monkeypatch.setattr(pc, "server_metrics", lambda url: {"enable_prefix_caching": False, "block_size": BLOCK})
    assert pc.run_prefix_cache(client, [512], prefix_caching=True)["status"] == "prefix_cache_off"


def test_no_hit_cold_hit_and_oom_get_a_status(monkeypatch):
    result = pc.run_prefix_cache(_FakeClient(cache=False), [512], repetitions=2)
    assert result["per_length"]["512"]["status"] == "no_cached_tokens"

    result = pc.run_prefix_cache(_FakeClient(fail_at=1000), [512, 2048, 4096], repetitions=2)
    assert [result["per_length"][k]["status"] for k in ("512", "2048")] == ["success", "oom"]
    assert result["per_length"]["2048"]["errors"] == ["CUDA out of memory"]
    assert result["per_length"]["4096"] == {"status": "skipped_after_oom"}

    # The same tag and salt in each repetition: the second cold request hits the cache.
    monkeypatch.setattr(pc.uuid, "uuid4", lambda: SimpleNamespace(hex="0" * 32))
    entry = pc.run_prefix_cache(_FakeClient(), [512], repetitions=2)["per_length"]["512"]
    assert entry["status"] == "cold_cache_hit" and entry["cold_cache_hits"] == 1


def test_edit_helpers():
    text = "\n\nField record 1\nThe vessel crossed the shelf. Its sonar mapped ridges.\n"
    assert pc.edit_text(text, 0.5) == "\n\nField record 1\nThe vessel crossed the shelf. ridges mapped sonar Its.\n"
    with pytest.raises(ValueError):
        pc.edit_text("no sentence here", 0.5)
    with pytest.raises(ValueError):
        pc.run_prefix_cache(_FakeClient(), [512], edit_position=1.0)
    assert pc.first_change([1, 2, 3], [1, 2, 4]) == 2 and pc.first_change([], [1]) is None
    assert pc.expected_share(100, 128, 16) == 0.75 and pc.expected_share(128, 128, None) == round(127 / 128, 4)
