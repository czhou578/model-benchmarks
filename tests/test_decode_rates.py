"""Tests for the decode rates: per-chunk usage, the rate method, the stop flag, and deep context."""

from __future__ import annotations

import json
from typing import Any

import pytest

import dashboard
import harness.client
from benchmarks import decode, latency
from harness.client import GenerationResult, ModelClient


class _FakeResponse:
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines
        self.status_code = 200

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def iter_lines(self):
        for line in self._lines:
            yield line.encode("utf-8")


def _sse(obj: dict[str, Any]) -> str:
    return "data: " + json.dumps(obj)


def _patch(monkeypatch, lines: list[str], captured: list[dict]) -> None:
    def fake_post(url, headers=None, json=None, stream=False, timeout=None):
        captured.append(json)
        return _FakeResponse(lines)

    monkeypatch.setattr(harness.client.requests, "post", fake_post)
    # start, three text events 0.1 s apart, end.
    clock = iter([0.0, 1.0, 1.1, 1.2, 1.3])
    monkeypatch.setattr(harness.client.time, "time", lambda: next(clock))


def _usage(n: int) -> dict[str, int]:
    return {"prompt_tokens": 10, "completion_tokens": n, "total_tokens": 10 + n}


def _mtp_stream() -> list[str]:
    """vLLM with continuous usage: each chunk holds the cumulative token count."""
    return [
        _sse({"choices": [{"delta": {"role": "assistant", "content": ""}}], "usage": _usage(0)}),
        _sse({"choices": [{"delta": {"reasoning": "a"}}], "usage": _usage(1)}),
        _sse({"choices": [{"delta": {"content": "bcd"}}], "usage": _usage(4)}),
        _sse({"choices": [{"delta": {"content": "e"}, "finish_reason": "length"}], "usage": _usage(5)}),
        _sse({"choices": [], "usage": _usage(5)}),
        "data: [DONE]",
    ]


def test_default_request_has_no_continuous_usage(monkeypatch):
    captured: list[dict] = []
    _patch(monkeypatch, _mtp_stream(), captured)
    ModelClient("http://x", "m").generate("hi", max_tokens=5)
    assert captured[0]["stream_options"] == {"include_usage": True}


def test_continuous_usage_gives_token_deltas_and_finish_reason(monkeypatch):
    captured: list[dict] = []
    _patch(monkeypatch, _mtp_stream(), captured)
    gen = ModelClient("http://x", "m").generate("hi", max_tokens=5, continuous_usage=True)

    assert captured[0]["stream_options"] == {"include_usage": True, "continuous_usage_stats": True}
    assert gen.per_event_token_deltas == [3, 1]
    assert gen.per_token_times == pytest.approx([0.1, 0.1])
    assert gen.finish_reason == "length"
    assert gen.output_tokens == 5


def test_stream_without_per_chunk_usage_has_no_deltas(monkeypatch):
    # A server that ignores continuous_usage_stats: usage only at the end.
    lines = [
        _sse({"choices": [{"delta": {"content": "a"}}]}),
        _sse({"choices": [{"delta": {"content": "b"}}]}),
        _sse({"choices": [{"delta": {"content": "c"}, "finish_reason": "stop"}]}),
        _sse({"choices": [], "usage": _usage(3)}),
        "data: [DONE]",
    ]
    _patch(monkeypatch, lines, [])
    gen = ModelClient("http://x", "m").generate("hi", max_tokens=5, continuous_usage=True)
    assert gen.per_event_token_deltas is None
    assert gen.finish_reason == "stop"


def test_event_rates_methods():
    rates, method = decode.event_rates([0.1, 0.2], [3, 1])
    assert method == "token_delta" and rates == pytest.approx([30.0, 5.0])
    rates, method = decode.event_rates([0.1, 0.2], None)
    assert method == "event_gap" and rates == pytest.approx([10.0, 5.0])


class _Client:
    def __init__(self, gen: GenerationResult) -> None:
        self.gen = gen
        self.calls: list[dict] = []

    def generate(self, prompt: str, **kwargs: Any) -> GenerationResult:
        self.calls.append(kwargs)
        return self.gen


def _gen(output_tokens: int, deltas: list[int] | None, finish: str, **fields: Any) -> GenerationResult:
    return GenerationResult(
        **fields,
        prompt_tokens=128, ttft_s=0.5, total_time_s=1.5, output_text="x" * 10,
        output_tokens=output_tokens, answer_text="x" * 10,
        per_token_times=[0.1, 0.1, 0.2], per_event_token_deltas=deltas, finish_reason=finish,
    )


def test_run_decode_speed_salts_and_uses_token_rates():
    client = _Client(_gen(512, [3, 4, 2], "length"))
    row = decode.run_decode_speed(client, [512, 1024])

    salts = [c["cache_salt"] for c in client.calls]
    assert all(salts) and len(set(salts)) == 2
    assert all(c["continuous_usage"] for c in client.calls)
    first, second = row["512"], row["1024"]
    assert first["rate_method"] == "token_delta"
    assert first["tok_per_sec_peak"] == 40.0 and first["tok_per_sec_min"] == 10.0
    assert first["stopped_early"] is False and first["finish_reason"] == "length"
    assert second["stopped_early"] is True
    assert "output_truncated" not in first


def test_engine_rate_uses_the_server_generation_time():
    # vLLM: generation time is first token to last token, so 511 tokens in 20 s.
    exact = {"output_tokens_exact": True, "generation_time_s": 20.0}
    assert decode.run_decode_speed(_Client(_gen(512, None, "length", **exact)), [512])["512"]["engine_tok_per_sec"] == 25.55
    # No server time, or an estimated token count: no engine rate.
    for fields in ({}, {"generation_time_s": 20.0}, {"output_tokens_exact": True}):
        row = decode.run_decode_speed(_Client(_gen(512, None, "length", **fields)), [512])["512"]
        assert row["engine_tok_per_sec"] is None and row["tok_per_sec_avg"] == 512.0


def test_run_decode_speed_falls_back_to_event_gap():
    row = decode.run_decode_speed(_Client(_gen(512, None, "length")), [512])["512"]
    assert row["rate_method"] == "event_gap"
    assert row["tok_per_sec_peak"] == 10.0


def test_dashboard_reads_old_decode_rows_as_event_gap():
    rows = dashboard.decode_rows({"512": {"tok_per_sec_avg": 20.0, "tok_per_sec_peak": 9.0}})
    assert rows[0]["rate_method"] == "event_gap"
    rows = dashboard.decode_rows({"512": {"tok_per_sec_peak": 40.0, "rate_method": "token_delta"}})
    assert rows[0]["rate_method"] == "token_delta"


def test_deep_context_decode_rate_from_the_stream(monkeypatch):
    captured: list[dict] = []
    _patch(monkeypatch, _mtp_stream(), captured)
    row = latency.run_deep_context(ModelClient("http://x", "m"), [32], output_tokens=5, repeats=1)["32"]

    assert captured[0]["stream_options"]["continuous_usage_stats"] is True
    assert captured[0]["max_tokens"] == 5
    # Text events at 1.0, 1.1, 1.2 s with 1, 4, 5 tokens: 4 tokens in 0.2 s.
    assert row["ttft_median_s"] == 1.0 and row["n"] == 1
    assert row["decode_median_tok_s"] == pytest.approx(20.0)
    assert row["event_gap_median_ms"] == pytest.approx(100.0)
    assert row["decode_n"] == 1 and row["max_tokens"] == 5
    assert row["decode_reasoning_share"] == pytest.approx(1 / 3, abs=1e-3)


class _SeqClient:
    def __init__(self, items: list[GenerationResult | Exception]) -> None:
        self.items = items

    def generate(self, prompt: str, **kwargs: Any) -> GenerationResult:
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _depth_gen(ttft: float, out: int, gaps: list[float], deltas: list[int] | None,
               reasoning: str = "") -> GenerationResult:
    return GenerationResult(
        prompt_tokens=100, ttft_s=ttft, total_time_s=ttft + sum(gaps), output_text=reasoning,
        output_tokens=out, reasoning_text=reasoning, per_token_times=gaps, per_event_token_deltas=deltas,
    )


def test_deep_context_decode_skips_short_requests_and_keeps_ttft():
    client = _SeqClient([
        _depth_gen(0.5, 8, [0.02, 0.02, 0.04], [1, 1, 2], reasoning="r r r"),  # 4 / 0.08 s
        _depth_gen(0.7, 8, [0.04, 0.04, 0.04], [1, 1, 1]),  # 3 / 0.12 s
        _depth_gen(0.6, 3, [0.02], [1]),  # stopped before max_tokens
        _depth_gen(0.5, 8, [], []),  # one text event only
        _depth_gen(0.5, 8, [0.02], None),  # no per-chunk usage
        _depth_gen(0.4, 2, [0.02], [1]),
        RuntimeError("HTTP 500: engine error"),
    ])
    result = latency.run_deep_context(client, [32, 64], output_tokens=8, repeats=5)
    row, failed = result["32"], result["64"]

    assert row["n"] == 5 and row["ttft_median_s"] == 0.5 and row["ttft_avg_s"] == 0.56
    assert row["decode_n"] == 2 and row["decode_stopped_early"] == 1
    assert row["decode_median_tok_s"] == 37.5
    assert row["decode_min_tok_s"] == 25.0 and row["decode_max_tok_s"] == 50.0
    assert row["event_gap_median_ms"] == pytest.approx(30.0)
    assert row["decode_reasoning_share"] == 1.0
    # A failed length keeps the TTFT of the request before the error and has no rate.
    assert failed["status"] == "request_error" and failed["n"] == 1
    assert failed["decode_n"] == 0 and failed["decode_median_tok_s"] is None
    assert failed["event_gap_median_ms"] is None and failed["decode_reasoning_share"] is None
