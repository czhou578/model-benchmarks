"""Tests for the decode speed of each prompt class. A fake client replaces the server."""

from __future__ import annotations

from typing import Any

import pytest

from benchmarks import decode_classes
from benchmarks.decode_classes import CLASSES, PROMPTS, run_decode_classes
from harness.client import GenerationResult

# Base rate of each class. Prompt i of a class decodes at base + i tokens/s.
BASE = {"prose": 60.0, "code": 90.0, "json": 70.0, "math": 88.0, "chat": 55.0}


class _Client:
    """Think for 0.5 s after a TTFT of 0.5 s, then answer with 256 tokens at the rate of the prompt class."""

    def __init__(self, fail: set[tuple[str, int]] | None = None, tokens: int = 256, **fields: Any) -> None:
        self.fail, self.tokens, self.fields = fail or set(), tokens, fields
        self.calls: list[dict[str, Any]] = []

    def generate(self, prompt: str, **kwargs: Any) -> GenerationResult:
        self.calls.append(kwargs)
        name, index = next((c, p.index(prompt)) for c, p in PROMPTS.items() if prompt in p)
        if (name, index) in self.fail:
            raise ConnectionError("server gone")
        window_s = 256 / (BASE[name] + index)
        # One reasoning gap of 0.5 s, then 128 answer events: 2 tokens for each event.
        fields = {"output_text": "x y z", "answer_text": "x y z", "answer_start_s": 1.0,
                  "answer_window_s": window_s, "answer_window_tokens": self.tokens,
                  "per_token_times": [0.5] + [window_s / 128] * 128, "answer_first_gap": 1, **self.fields}
        return GenerationResult(prompt_tokens=20, ttft_s=0.5, total_time_s=1.0 + window_s,
                                output_tokens=self.tokens + 50, finish_reason="client_stop", **fields)


def test_prompts_are_three_distinct_short_prompts_per_class():
    assert tuple(PROMPTS) == CLASSES
    all_prompts = [p for prompts in PROMPTS.values() for p in prompts]
    assert len(set(all_prompts)) == 15 and all(len(p) < 250 for p in all_prompts)


def test_result_follows_the_contract():
    client = _Client()
    result = run_decode_classes(client, answer_tokens=256, repeats=2, reasoning_max_tokens=1000)

    config = result["config"]
    assert config["benchmark_version"] == 2 and config["classes"] == list(CLASSES)
    assert (config["answer_tokens"], config["reasoning_max_tokens"]) == (256, 1000)
    assert (config["repeats"], config["temperature"], config["prompts_per_class"]) == (2, 0.0, 3)
    assert config["start_time"] <= config["end_time"]
    assert len(client.calls) == 30 and len({c["cache_salt"] for c in client.calls}) == 30
    # The request limit leaves room for the reasoning. The client stops after 256 answer tokens.
    assert all(c["temperature"] == 0.0 and c["max_tokens"] == 1256 for c in client.calls)
    assert all(c["stop_after_answer_tokens"] == 256 for c in client.calls)

    code = result["per_class"]["code"]
    assert (code["n_requests"], code["n_success"], code["ttft_median_s"]) == (6, 6, 0.5)
    assert (code["tok_per_sec_median"], code["tok_per_sec_min"], code["tok_per_sec_max"]) == pytest.approx((91, 90, 92))
    first = code["per_request"][0]
    assert {k: first[k] for k in ("prompt_index", "repeat", "output_tokens", "finish_reason", "ttft_s")} == {
        "prompt_index": 0, "repeat": 0, "output_tokens": 306, "finish_reason": "client_stop", "ttft_s": 0.5}
    # The rate uses the answer window only, not the 0.5 s of reasoning before it.
    assert (first["decode_time_s"], first["tok_per_sec"]) == pytest.approx((0.5 + 256 / 90, 90.0), abs=1e-3)
    assert (first["answer_start_s"], first["answer_window_s"]) == pytest.approx((1.0, 256 / 90), abs=1e-3)
    assert (first["answer_window_tokens"], first["answer_window_exact"], first["window_scope"]) == (256, True, "answer")
    assert code["answer_window_tokens_median"] == 256
    # The gap and the tokens per event use the answer window only, not the reasoning gap of 500 ms.
    assert (first["event_gap_median_ms"], first["tokens_per_event"]) == pytest.approx((256 / 90 / 128 * 1000, 2.0), abs=0.01)
    assert (code["event_gap_median_ms"], code["tokens_per_event_median"]) == pytest.approx((256 / 91 / 128 * 1000, 2.0), abs=0.01)
    assert [(r["prompt_index"], r["repeat"]) for r in code["per_request"][:3]] == [(0, 0), (0, 1), (1, 0)]
    assert result["class_range"] == {"tok_per_sec_min": pytest.approx(56.0), "tok_per_sec_max": pytest.approx(91.0),
                                     "slowest_class": "chat", "fastest_class": "code"}


def test_failed_requests_are_recorded_and_the_run_continues(capsys):
    result = run_decode_classes(_Client(fail={("chat", 0), ("chat", 1), ("chat", 2), ("math", 1)}))

    math = result["per_class"]["math"]
    assert (math["n_requests"], math["n_success"], math["tok_per_sec_median"]) == (3, 2, pytest.approx(89.0))
    failed = math["per_request"][1]
    assert failed["error"] == "ConnectionError: server gone"
    assert failed["tok_per_sec"] is None and failed["output_tokens"] is None

    chat = result["per_class"]["chat"]
    assert (chat["n_success"], chat["tok_per_sec_median"], chat["ttft_median_s"]) == (0, None, None)
    assert result["class_range"]["slowest_class"] == "prose"
    assert "decode classes chat prompt 0 repeat 0" in capsys.readouterr().out


def test_no_successful_request_gives_an_empty_range():
    for client in (_Client(fail={(c, i) for c in CLASSES for i in range(3)}), _Client(tokens=0)):
        result = run_decode_classes(client)
        assert result["per_class"]["code"]["n_success"] == 0
        assert result["class_range"] == {"tok_per_sec_min": None, "tok_per_sec_max": None,
                                         "slowest_class": None, "fastest_class": None}


def test_request_without_answer_text_has_no_rate():
    # The model spends its whole token limit on reasoning text.
    no_answer = {"answer_text": "", "answer_start_s": None, "answer_window_s": None, "answer_window_tokens": None}
    entry = run_decode_classes(_Client(reasoning_text="think", **no_answer))["per_class"]["code"]
    first = entry["per_request"][0]
    assert (first["tok_per_sec"], first["answer_window_tokens"], first["answer_start_s"]) == (None, None, None)
    assert (entry["n_requests"], entry["n_success"], entry["tok_per_sec_median"]) == (3, 0, None)


def test_window_tokens_are_an_estimate_without_per_chunk_usage():
    fields = {"answer_window_tokens": None, "answer_window_s": 2.0, "answer_text": "one two three four"}
    first = run_decode_classes(_Client(**fields))["per_class"]["code"]["per_request"][0]
    assert (first["answer_window_tokens"], first["answer_window_exact"], first["tok_per_sec"]) == (4, False, 2.0)
    # An estimated token count gives no tokens per event. The event gap needs no token count.
    assert first["tokens_per_event"] is None and first["event_gap_median_ms"] is not None


@pytest.mark.parametrize(("fields", "method", "share"), [
    ({"reasoning_text": "let me think about it", "answer_text": "", "output_text": "let me think"}, "reasoning_parser", 1.0),
    ({"output_text": "<think>plan the proof</think>So n^2."}, "tags", None),
    # A math answer contains marker phrases, but it has no tags: all text is the answer.
    ({"output_text": "To solve this, first, step by step: 1. expand " * 20}, "none", 0.0),
])
def test_reasoning_tokens_are_recorded(fields, method, share):
    entry = run_decode_classes(_Client(**fields))["per_class"]["math"]
    first = entry["per_request"][0]
    assert first["split_method"] == method
    assert first["window_scope"] == ("all_text" if method == "tags" else "answer")
    assert (first["reasoning_tokens"] > 0) is (method != "none")
    if share is not None:
        assert first["reasoning_share"] == entry["reasoning_share_median"] == share


def test_full_text_is_kept_only_on_request():
    rows = run_decode_classes(_Client())["per_class"]["code"]["per_request"]
    assert all("output_text" not in row and row["output_text_preview"] == "x y z" for row in rows)
    kept = run_decode_classes(_Client(), keep_text=True)
    assert kept["per_class"]["code"]["per_request"][0]["output_text"] == "x y z"
    assert "output_text" not in decode_classes.without_text(kept)["per_class"]["code"]["per_request"][0]


def test_summary_entry_drops_the_per_request_lists():
    result = run_decode_classes(_Client())
    short = decode_classes.summary_entry(result)
    assert short["class_range"] == result["class_range"] and short["config"] == result["config"]
    assert all("per_request" not in short["per_class"][name] for name in CLASSES)
    assert short["per_class"]["code"]["tok_per_sec_median"] == result["per_class"]["code"]["tok_per_sec_median"]
    assert "per_request" in result["per_class"]["code"]
