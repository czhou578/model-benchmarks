"""Tests for the answer quality sets. A fake client replaces the server, and no test uses the network."""

from __future__ import annotations

import hashlib
import json
import threading
from decimal import Decimal
from typing import Any

import pytest

from benchmarks import quality
from benchmarks.quality import extract_number, run_quality
from harness.client import GenerationResult

# Invented problems in the format of the GSM8K test file.
PROBLEMS = [
    {"question": "Ana has 3 boxes of 6 pens. How many pens?", "answer": "3*6=<<3*6=18>>18\n#### 18"},
    {"question": "A shirt costs $1,250 and a hat $750. What is the total?", "answer": "1250+750=2000\n#### 2,000"},
    {"question": "The water is at 4 degrees and falls by 9. What is it now?", "answer": "4-9=-5\n#### -5"},
    {"question": "Tom reads 12 pages a day for 5 days. How many pages?", "answer": "12*5=60\n#### 60"},
    {"question": "Lea has 7 cups and breaks 2. How many are left?", "answer": "7-2=5\n#### 5"},
]
FIXTURE = "".join(json.dumps(p) + "\n" for p in PROBLEMS).encode()


@pytest.mark.parametrize(("text", "expected"), [
    ("Answer: 18", "18"), ("So she makes $18.", "18"), ("Total: $1,250,000 dollars", "1250000"), ("= 18.0", "18"),
    ("Answer: 18.50", "18.5"), ("It drops to -5 degrees.", "-5"), ("Answer: \u22127", "-7"), ("-$5", "-5"),
    ("a loss of $-5", "-5"), ("pages 3-4", "4"), ("x = (2)-3", "3"), ("#### 18", "18"), ("#### 2,125", "2125"),
    ("2 + 3 = 5\nAnswer: **20**", "20"), ("\\boxed{42}", "42"), ("items 1,2,3", "3"), ("no number", None), ("", None),
])
def test_extract_number_returns_the_last_number(text, expected):
    assert quality.number_text(extract_number(text)) == expected
    assert extract_number(text) == (Decimal(expected) if expected else None)  # "18.0" equals 18.


class _Client:
    """Answer each problem by its index. *modes* sets the behavior of a problem."""

    def __init__(self, modes: dict[int, str] | None = None, barrier: threading.Barrier | None = None) -> None:
        self.modes, self.barrier, self.calls = modes or {}, barrier or threading.Barrier(1), []

    def generate(self, prompt: str, max_tokens: int = 256, **kwargs: Any) -> GenerationResult:
        index = next(i for i, p in enumerate(PROBLEMS) if p["question"] in prompt)
        self.calls.append((index, max_tokens))
        self.barrier.wait()
        mode, retry = self.modes.get(index, "right"), max_tokens > 2048
        answer = PROBLEMS[index]["answer"].rsplit("#### ", 1)[1]
        if mode == "error" or (mode == "retry_error" and retry):
            raise ConnectionError("server gone")
        text, finish, reasoning = f"Work.\n<think>9</think>Answer: {answer}", "stop", ""
        if mode == "wrong":
            text = "Answer: 1"
        elif mode == "think_cut" and not retry:  # Thinking to the cap: no answer text.
            text, finish, reasoning = "", "length", "Let me think. " * 50
        elif mode in ("cut_twice", "retry_error") or (mode == "cut_number" and not retry):
            text, finish = f"So far {answer}", "length"
        return GenerationResult(60, 0.1, 1.0, reasoning + text, max_tokens if finish == "length" else 99,
                                reasoning_text=reasoning, answer_text=text, finish_reason=finish)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    (tmp_path / "gsm8k").mkdir()
    (tmp_path / "gsm8k" / "test.jsonl").write_bytes(FIXTURE)
    monkeypatch.setattr(quality, "GSM8K_SHA256", hashlib.sha256(FIXTURE).hexdigest())
    monkeypatch.setattr(quality.requests, "get", lambda *a, **k: pytest.fail("network access"))
    return str(tmp_path)


def test_verdicts_cap_counts_retry_and_summary(cache):
    monitor = type("Monitor", (), {"start_window": lambda self, n: None, "stop_window": lambda self, n: {"window": n}})()
    client = _Client({1: "wrong", 2: "think_cut", 3: "cut_number", 4: "error"})
    result = run_quality(client, ["gsm8k"], concurrency=2, cache_dir=cache, gpu_monitor=monitor)
    entry = result["sets"]["gsm8k"]
    rows = entry["per_item"]
    assert [r["passed"] for r in rows] == [True, False, False, False, False]
    assert (rows[0]["got"], rows[1]["got"], rows[1]["expected"]) == ("18", "1", "2000")
    # A cut answer fails, also when its last number matches. The retry does not change the verdict.
    assert rows[3]["got"] == "60" and rows[3]["retry"]["passed"] is True
    assert rows[2]["got"] is None and rows[2]["retry"]["got"] == "-5"
    assert rows[4]["error"] == "ConnectionError: server gone" and "retry" not in rows[0]
    assert sorted(client.calls) == [(0, 2048), (1, 2048), (2, 2048), (2, 8192), (3, 2048), (3, 8192), (4, 2048)]
    assert entry["gpu"] == {"window": "quality_gsm8k"} and entry["config"]["max_tokens"] == 2048
    assert quality.summary_entry(result) == {"status": "completed", "sets": {"gsm8k": {"status": "completed",
        "passed": 1, "total": 5, "at_cap": 2, "retry_completed": 2, "retry_passed": 2, "errors": 1}}}


def test_a_retry_cut_again_or_failed_does_not_count_as_completed(cache):
    entry = run_quality(_Client({0: "cut_twice", 1: "retry_error"}), cache_dir=cache)["sets"]["gsm8k"]
    assert entry["per_item"][0]["retry"]["finish_reason"] == "length"
    assert entry["per_item"][1]["retry"] == {"passed": False, "error": "ConnectionError: server gone"}
    assert (entry["at_cap"], entry["retry_completed"], entry["retry_passed"], entry["errors"]) == (2, 0, 0, 0)
    client = _Client({0: "cut_twice"})
    entry = run_quality(client, cache_dir=cache, retry_max_tokens=2048)["sets"]["gsm8k"]
    assert "retry" not in entry["per_item"][0] and len(client.calls) == 5


def test_limit_cap_override_and_parallel_requests(cache):
    # Each request waits until two requests are open. With one worker, the barrier times out.
    client = _Client(barrier=threading.Barrier(2, timeout=5))
    entry = run_quality(client, cache_dir=cache, limit=2, concurrency=2, max_tokens={"gsm8k": 1024})["sets"]["gsm8k"]
    assert entry["passed"] == 2 and sorted(client.calls) == [(0, 1024), (1, 1024)]


@pytest.mark.parametrize(("content", "error"), [
    (FIXTURE, None), (b"changed\n", "ValueError: GSM8K checksum mismatch"), (None, "ConnectionError: no network")])
def test_download_fills_the_cache_once_or_fails_the_set(tmp_path, monkeypatch, content, error):
    monkeypatch.setattr(quality, "GSM8K_SHA256", hashlib.sha256(FIXTURE).hexdigest())
    monkeypatch.setenv(quality.CACHE_ENV, str(tmp_path))
    downloads = []

    def get(url, timeout):
        downloads.append(url)
        if content is None:
            raise ConnectionError("no network")
        return type("Response", (), {"content": content, "raise_for_status": lambda self: None})()

    monkeypatch.setattr(quality.requests, "get", get)
    sets = run_quality(_Client(), sets=["gsm8k", "nope"])["sets"]
    assert sets["nope"]["error"] == "ValueError: unknown quality set: nope"
    if error:  # The set fails, the next set runs, and the cache stays empty.
        assert sets["gsm8k"]["status"] == "failed" and sets["gsm8k"]["error"].startswith(error)
        assert not (tmp_path / "gsm8k" / "test.jsonl").exists()
    else:
        assert sets["gsm8k"]["passed"] == 5 and len(quality.load_gsm8k(tmp_path, 2)) == 2
        assert downloads == [quality.GSM8K_URL] and (tmp_path / "gsm8k" / "test.jsonl").read_bytes() == FIXTURE


def test_extraction_records_are_fixed_and_their_schemas_match_the_values():
    items = quality.extraction_items(100, "response_format")
    assert [i.expected for i in items] == [i.expected for i in quality.extraction_items(100, "response_format")]
    assert items[0].expected == {"name": "Aiko Quinn", "age": 19, "city": "Krakow", "member": False, "height_m": 1.57}
    assert [i.id for i in quality.extraction_items(4, "prompt")] == [i.id for i in items[:4]]
    assert len({i.prompt for i in items}) == 100 and quality.extraction_items(4, "prompt")[0].extra_body is None
    for item in items:
        assert item.extra_body is not None
        fmt = item.extra_body["response_format"]
        assert fmt["type"] == "json_schema" and fmt["json_schema"]["name"] in quality.FIELDS
        schema = fmt["json_schema"]["schema"]
        assert schema["required"] == list(item.expected) and json.dumps(schema) in item.prompt
        assert item.check(json.dumps(item.expected)) == (True, item.expected)


@pytest.mark.parametrize(("text", "passed"), [
    ('{"a": "x", "n": 3, "f": 2.5, "b": true}', True), ('```json\n{"a": "x", "n": 3, "f": 2.5, "b": true}\n```', True),
    ('{"b": true, "f": 2.50, "n": 3, "a": "x"}', True), ('{"a": "x", "n": 3, "f": 2.5, "b": false}', False),
    ('{"a": "x", "n": 3.0, "f": 2.5, "b": true}', False), ('{"a": "x", "n": true, "f": 2.5, "b": true}', False),
    ('{"a": "x", "n": 3, "f": "2.5", "b": true}', False), ('{"a": "x", "n": 3, "f": 2.5}', False),
    ('{"a": "x", "n": 3, "f": 2.5, "b": true, "c": 1}', False), ("[1, 2]", False), ('{"a": "x", "n": 3,', False),
])
def test_check_json_needs_exact_keys_types_and_values(text, passed):
    assert quality.check_json({"a": "x", "n": 3, "f": 2.5, "b": True}, text)[0] is passed
    assert quality.check_json({"f": 2.0}, '{"f": 2}')[0] is True  # A number field takes an integer.


def test_extraction_set_sends_the_schema_and_grades_the_json():
    by_prompt = {i.prompt: i for i in quality.extraction_items(6, "response_format")}
    calls = []

    class _JsonClient:
        def generate(self, prompt: str, max_tokens: int = 256, extra_body: Any = None, **kwargs: Any):
            calls.append((max_tokens, extra_body))
            item = by_prompt[prompt]
            text = json.dumps({**item.expected, "extra": 1} if item.id == "extraction-1" else item.expected)
            return GenerationResult(60, 0.1, 1.0, text, 40, answer_text=text, finish_reason="stop")

    entry = run_quality(_JsonClient(), ["extraction"], limit=6)["sets"]["extraction"]
    assert (entry["passed"], entry["total"]) == (5, 6) and entry["config"]["mode"] == "response_format"
    assert entry["per_item"][1]["got"]["extra"] == 1 and all(c[0] == 512 and c[1] for c in calls)
    failed = run_quality(_JsonClient(), ["extraction"], extraction_mode="grammar")["sets"]["extraction"]
    assert failed["error"] == "ValueError: unknown extraction mode: grammar"
