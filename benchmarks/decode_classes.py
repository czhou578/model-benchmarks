"""Decode speed for each prompt class: prose, code, JSON, math, and chat.

With speculative decoding, the decode rate depends on the output content.
The rate covers the answer text only, not the reasoning text of a thinking model.
Output file: decode_classes.json. docs/methodology.md describes the method.
"""

from __future__ import annotations

import statistics
import uuid
from datetime import datetime, timezone
from typing import Any

from benchmarks.reasoning import THINK_TAGS, analyze_reasoning_tokens
from harness.client import GenerationResult, ModelClient
from harness.prompts import count_tokens

BENCHMARK_VERSION = 2
CLASSES = ("prose", "code", "json", "math", "chat")

# Short prompts. Each prompt asks for at least 256 tokens of its class.
PROMPTS: dict[str, tuple[str, str, str]] = {
    "prose": (
        "Write a 600-word short story about a lighthouse keeper who finds a message in a bottle. Use full paragraphs and no headings or lists.",
        "Write a 600-word magazine essay on why old city libraries still matter. Use full paragraphs and no headings or lists.",
        "Describe a walk through a mountain village at dawn in about 600 words of prose. Use paragraphs only.",
    ),
    "code": (
        "Write a complete Python module with an LRU cache class: get, put, delete, and resize methods, type hints, docstrings, and unittest tests. Output only the code.",
        "Write a complete TypeScript priority queue backed by a binary heap, with push, pop, peek, and size methods, plus usage examples. Output only the code.",
        "Write a complete C program that reads a CSV file of names and scores, sorts the rows with merge sort, and prints a formatted table. Output only the code.",
    ),
    "json": (
        "Output a JSON array of 20 fictional employees. Each object has id, name, email, department, title, salary, start_date, and a skills array. Output only the JSON.",
        "Output a JSON object for a store catalog with 15 products. Each product has sku, name, category, price, currency, stock, dimensions, and tags. Output only the JSON.",
        "Output a JSON array of 12 flights. Each flight has flight_number, airline, origin, destination, ISO 8601 departure and arrival times, aircraft, and seats_available. Output only the JSON.",
    ),
    "math": (
        "Prove that the sum of the first n odd numbers is n^2, first by induction and then by a direct algebraic argument. Show every step.",
        "Solve the system 2x + 3y - z = 5, x - y + 4z = 6, 3x + 2y + z = 10 by Gaussian elimination. Show each row operation, then check the solution.",
        "Find the antiderivative of x^3 e^(2x) by repeated integration by parts. Show every step, then check the result by differentiation.",
    ),
    "chat": (
        "Hi! I just moved to a new city and feel a bit lonely. Can you chat with me about ways to meet people and settle in? Ask me some questions too.",
        "Hey, my sourdough bread keeps coming out flat and dense. Talk me through what might be wrong, like a friend who bakes would.",
        "I can't decide between a used car and an e-bike for my 8 km commute. Can you talk it through with me in a friendly, casual way?",
    ),
}


def _reasoning_split(gen: GenerationResult) -> tuple[int, int, str]:
    """Return the reasoning tokens, the answer tokens, and the split method.

    The split reads the reasoning parser text, else the think tags, as
    ``run_reasoning_benchmark`` does. It does not read marker phrases: math answers contain "first,".
    """
    if gen.reasoning_text:
        return count_tokens(gen.reasoning_text), count_tokens(gen.answer_text), "reasoning_parser"
    if any(tag in gen.output_text for tag in THINK_TAGS):
        stats = analyze_reasoning_tokens(gen.output_text)
        return stats["thinking_tokens"], stats["answer_tokens"], "tags"
    return 0, count_tokens(gen.output_text), "none"


def _measure(client: ModelClient, prompt: str, answer_tokens: int, reasoning_max_tokens: int) -> dict[str, Any]:
    """Send one request and return the fields of its ``per_request`` entry.

    The rate covers the answer window: the tokens after the first answer
    event / the time from that event to the last text event. The client
    stops the stream after *answer_tokens* tokens in the window. The request
    ``max_tokens`` also gives the model *reasoning_max_tokens* tokens to think.
    """
    gen = client.generate(prompt, max_tokens=reasoning_max_tokens + answer_tokens, temperature=0.0,
                          cache_salt=uuid.uuid4().hex, stop_after_answer_tokens=answer_tokens)
    has_ttft = gen.ttft_s == gen.ttft_s
    decode_time = gen.total_time_s - gen.ttft_s if has_ttft else gen.total_time_s
    reasoning, answer, method = _reasoning_split(gen)
    has_answer = gen.answer_start_s is not None
    # Without per-chunk usage, the window tokens are an estimate from the answer text.
    exact = gen.answer_window_tokens is not None
    window_tokens = gen.answer_window_tokens if exact else count_tokens(gen.answer_text) if has_answer else None
    rate = window_tokens / gen.answer_window_s if window_tokens and gen.answer_window_s else None
    # One stream event is one engine step in vLLM. With speculative decoding, an event can hold several tokens.
    gaps = gen.per_token_times[gen.answer_first_gap:] if gen.answer_first_gap is not None else []
    return {
        "output_tokens": gen.output_tokens,
        "finish_reason": gen.finish_reason,
        "ttft_s": round(gen.ttft_s, 4) if has_ttft else None,
        "decode_time_s": round(decode_time, 3),
        "answer_start_s": round(gen.answer_start_s, 4) if gen.answer_start_s is not None else None,
        "answer_window_s": round(gen.answer_window_s, 3) if gen.answer_window_s is not None else None,
        "answer_window_tokens": window_tokens,
        "answer_window_exact": exact,
        # Think tags in the content: the client cannot tell them from answer text.
        "window_scope": "all_text" if method == "tags" else "answer",
        "tok_per_sec": round(rate, 2) if rate else None,
        "event_gap_median_ms": round(statistics.median(gaps) * 1000, 2) if gaps else None,
        "tokens_per_event": round(window_tokens / len(gaps), 3) if exact and window_tokens and gaps else None,
        "reasoning_tokens": reasoning,
        "answer_tokens": answer,
        "reasoning_share": round(reasoning / (reasoning + answer), 3) if reasoning + answer else None,
        "split_method": method,
        "output_text_preview": gen.output_text[:128],
        # The full text, for the transcript comparison of --compare-spec. ``without_text`` removes it.
        "output_text": gen.output_text,
    }


def _class_entry(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the class statistics over the successful rows (rows with a rate)."""
    ok = [r for r in rows if r["tok_per_sec"] is not None]
    rates = [r["tok_per_sec"] for r in ok]
    ttfts = [r["ttft_s"] for r in ok if r["ttft_s"] is not None]
    shares = [r["reasoning_share"] for r in ok if r["reasoning_share"] is not None]
    windows = [r["answer_window_tokens"] for r in ok]
    gaps = [r["event_gap_median_ms"] for r in ok if r.get("event_gap_median_ms") is not None]
    per_event = [r["tokens_per_event"] for r in ok if r.get("tokens_per_event") is not None]
    return {
        "n_requests": len(rows),
        "n_success": len(ok),
        "tok_per_sec_median": round(statistics.median(rates), 2) if rates else None,
        "tok_per_sec_min": min(rates) if rates else None,
        "tok_per_sec_max": max(rates) if rates else None,
        "answer_window_tokens_median": statistics.median(windows) if windows else None,
        "event_gap_median_ms": round(statistics.median(gaps), 2) if gaps else None,
        "tokens_per_event_median": round(statistics.median(per_event), 3) if per_event else None,
        "ttft_median_s": round(statistics.median(ttfts), 4) if ttfts else None,
        "reasoning_share_median": round(statistics.median(shares), 3) if shares else None,
        "per_request": rows,
    }


def _class_range(per_class: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Return the lowest and highest class medians. Classes without a median do not count."""
    medians = {c: e["tok_per_sec_median"] for c, e in per_class.items() if e["tok_per_sec_median"] is not None}
    slowest = min(medians, key=lambda c: medians[c]) if medians else None
    fastest = max(medians, key=lambda c: medians[c]) if medians else None
    return {"tok_per_sec_min": medians.get(slowest) if slowest else None,
            "tok_per_sec_max": medians.get(fastest) if fastest else None,
            "slowest_class": slowest, "fastest_class": fastest}


def run_decode_classes(client: ModelClient, answer_tokens: int = 256, repeats: int = 1,
                       reasoning_max_tokens: int = 4096, keep_text: bool = False) -> dict[str, Any]:
    """Measure the decode rate of the answer text of each prompt class, one request at a time.

    Each prompt runs *repeats* times, with temperature 0 and a new ``cache_salt``.
    A failed request gets an ``error`` entry with null values. The benchmark
    then goes on to the next request. A request with no answer text in its
    token limit has no rate and is not a successful request.
    """
    config: dict[str, Any] = {
        "benchmark_version": BENCHMARK_VERSION, "answer_tokens": answer_tokens,
        "reasoning_max_tokens": reasoning_max_tokens, "repeats": repeats,
        "temperature": 0.0, "classes": list(CLASSES), "prompts_per_class": len(PROMPTS[CLASSES[0]]),
        "start_time": datetime.now(timezone.utc).isoformat(),
    }
    per_class: dict[str, dict[str, Any]] = {}
    for name in CLASSES:
        rows: list[dict[str, Any]] = []
        for index, prompt in enumerate(PROMPTS[name]):
            for repeat in range(repeats):
                row: dict[str, Any] = {"prompt_index": index, "repeat": repeat}
                try:
                    row.update(_measure(client, prompt, answer_tokens, reasoning_max_tokens))
                except Exception as e:  # Record the error and go to the next request.
                    row.update(dict.fromkeys(("output_tokens", "finish_reason", "ttft_s", "decode_time_s",
                                              "answer_window_tokens", "tok_per_sec")))
                    row["error"] = f"{type(e).__name__}: {e}"
                    print(f"  decode classes {name} prompt {index} repeat {repeat}: {row['error']}")
                rows.append(row)
        per_class[name] = _class_entry(rows)
    config["end_time"] = datetime.now(timezone.utc).isoformat()
    result = {"config": config, "per_class": per_class, "class_range": _class_range(per_class)}
    return result if keep_text else without_text(result)


def without_text(result: dict[str, Any]) -> dict[str, Any]:
    """Return the result without the full ``output_text`` of each request."""
    per_class = {name: {**entry, "per_request": [{k: v for k, v in row.items() if k != "output_text"}
                                                 for row in entry.get("per_request", [])]}
                 for name, entry in result.get("per_class", {}).items()}
    return {**result, "per_class": per_class}


def summary_entry(result: dict[str, Any]) -> dict[str, Any]:
    """Return the result without the ``per_request`` lists, for summary.json."""
    per_class = {name: {k: v for k, v in entry.items() if k != "per_request"}
                 for name, entry in result.get("per_class", {}).items()}
    return {**result, "per_class": per_class}
