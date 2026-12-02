"""Decode speed at fixed output lengths, and the speculative decoding comparison."""

from __future__ import annotations

import statistics
import uuid
from typing import Any

from benchmarks.reasoning import analyze_reasoning_tokens
from harness.client import ModelClient
from harness.prompts import build_prompt_of_length, count_tokens


def event_rates(gaps: list[float], token_deltas: list[int] | None) -> tuple[list[float], str]:
    """Return the rate of each gap between stream events, and the method.

    ``token_delta``: tokens that arrived in the gap / gap. The server sent
    per-chunk usage, so a multi-token event (speculative decoding) counts
    all its tokens. ``event_gap``: 1 / gap, in events per second. The
    fallback when the server sends no per-chunk usage.
    """
    if token_deltas is not None and len(token_deltas) == len(gaps):
        return [d / g for d, g in zip(token_deltas, gaps, strict=True) if g > 0], "token_delta"
    return [1.0 / g for g in gaps if g > 0], "event_gap"


def run_decode_speed(client: ModelClient, output_lengths: list[int],
                      fixed_prompt_tokens: int = 128) -> dict[str, Any]:
    prompt = build_prompt_of_length(fixed_prompt_tokens)
    results = {}
    for n_out in output_lengths:
        # A new salt per request keeps a cached prefill out of the TTFT.
        gen = client.generate(prompt, max_tokens=n_out, temperature=0.0,
                              cache_salt=uuid.uuid4().hex, continuous_usage=True)
        decode_time = gen.total_time_s - gen.ttft_s if gen.ttft_s == gen.ttft_s else gen.total_time_s
        tok_per_sec_overall = gen.output_tokens / decode_time if decode_time > 0 else None
        instant_rates, rate_method = event_rates(gen.per_token_times, gen.per_event_token_deltas)
        # vLLM measures generation_time from the first output token to the last one.
        # So the rate does not count the first token, and it has no client or network time.
        engine_rate = (gen.output_tokens - 1) / gen.generation_time_s if (
            gen.generation_time_s and gen.output_tokens_exact and gen.output_tokens > 1) else None

        # Analyze reasoning tokens (thinking vs answer)
        # Use the already-split reasoning and answer text from the model client
        reasoning_tokens_count: int = 0
        answer_tokens_count: int = 0
        reasoning_ratio: float | None = None
        if gen.reasoning_text:
            reasoning_tokens_count = count_tokens(gen.reasoning_text)
            answer_tokens_count = count_tokens(gen.answer_text)
            if answer_tokens_count:
                reasoning_ratio = round(reasoning_tokens_count / answer_tokens_count, 3)
        elif gen.output_text:
            # Fall back to analyzing combined output_text for models without split
            reasoning_stats = analyze_reasoning_tokens(gen.output_text)
            reasoning_tokens_count = reasoning_stats["thinking_tokens"]
            answer_tokens_count = reasoning_stats["answer_tokens"]
            reasoning_ratio = reasoning_stats.get("ratio_thinking_to_answer")

        text_preview = gen.output_text if len(gen.output_text) <= 512 else (
            gen.output_text[:512] + f"\n  [truncated, total length: {len(gen.output_text)} chars]"
        )
        results[str(n_out)] = {
            "requested_output_tokens": n_out,
            "actual_output_tokens": gen.output_tokens,
            "output_tokens_exact": gen.output_tokens_exact,
            "stopped_early": gen.output_tokens < n_out,
            "finish_reason": gen.finish_reason,
            "rate_method": rate_method,
            "ttft_s": round(gen.ttft_s, 4) if gen.ttft_s == gen.ttft_s else None,
            "decode_time_s": round(decode_time, 3),
            "tok_per_sec_avg": round(tok_per_sec_overall, 2) if tok_per_sec_overall else None,
            "engine_tok_per_sec": round(engine_rate, 2) if engine_rate else None,
            "tok_per_sec_peak": round(max(instant_rates), 2) if instant_rates else None,
            "tok_per_sec_min": round(min(instant_rates), 2) if instant_rates else None,
            "tok_per_sec_median": round(statistics.median(instant_rates), 2) if instant_rates else None,
            "output_text_preview": text_preview,
            "reasoning_tokens": reasoning_tokens_count,
            "answer_tokens": answer_tokens_count,
            "reasoning_ratio": reasoning_ratio,
        }
    return results


def compare_spec_decode_results(spec_results: dict[str, Any],
                                no_spec_results: dict[str, Any],
                                output_lengths: list[int]) -> dict[str, Any]:
    """Compare previously collected speculative and baseline decode results."""

    delta: dict[str, Any] = {}
    for key in spec_results:
        spec_entry = spec_results[key]
        no_spec_entry = no_spec_results.get(key, {})
        spec_tps = spec_entry.get("tok_per_sec_avg")
        no_spec_tps = no_spec_entry.get("tok_per_sec_avg")
        spec_ttft = spec_entry.get("ttft_s")
        no_spec_ttft = no_spec_entry.get("ttft_s")

        tps_pct = None
        if no_spec_tps and no_spec_tps > 0:
            tps_pct = round((spec_tps - no_spec_tps) / no_spec_tps * 100, 2) if spec_tps else None

        ttft_pct = None
        if no_spec_ttft and no_spec_ttft > 0:
            ttft_pct = round((spec_ttft - no_spec_ttft) / no_spec_ttft * 100, 2) if spec_ttft else None

        delta[key] = {
            "tok_s_improvement_pct": tps_pct,
            "ttft_change_pct": ttft_pct,
        }

    return {
        "config": {
            "output_lengths": output_lengths,
        },
        "spec_enabled": spec_results,
        "spec_disabled": no_spec_results,
        "delta": delta,
    }


def compare_spec_class_results(spec_results: dict[str, Any],
                               no_spec_results: dict[str, Any]) -> dict[str, Any]:
    """Compare the per-class decode rates of the two variants.

    The input is the result of ``run_decode_classes`` for each variant. The
    function compares ``tok_per_sec_median`` of each class. A missing class
    or a ``null`` median gives ``null`` for the speed-up and the percentage.
    """

    spec_classes = spec_results.get("per_class") or {}
    no_spec_classes = no_spec_results.get("per_class") or {}
    per_class: dict[str, Any] = {}
    for name in [*spec_classes, *(k for k in no_spec_classes if k not in spec_classes)]:
        spec_tps = (spec_classes.get(name) or {}).get("tok_per_sec_median")
        no_spec_tps = (no_spec_classes.get(name) or {}).get("tok_per_sec_median")
        speedup = tps_pct = None
        if isinstance(spec_tps, (int, float)) and isinstance(no_spec_tps, (int, float)) and no_spec_tps > 0:
            speedup = round(spec_tps / no_spec_tps, 3)
            tps_pct = round((spec_tps - no_spec_tps) / no_spec_tps * 100, 2)
        per_class[name] = {
            "spec_enabled_tok_per_sec_median": spec_tps,
            "spec_disabled_tok_per_sec_median": no_spec_tps,
            "speedup": speedup,
            "tok_s_improvement_pct": tps_pct,
        }

    known = {name: v["speedup"] for name, v in per_class.items() if v["speedup"] is not None}
    min_class = min(known, key=known.__getitem__) if known else None
    max_class = max(known, key=known.__getitem__) if known else None
    return {
        "per_class": per_class,
        "speedup_range": {
            "speedup_min": known[min_class] if min_class else None,
            "speedup_max": known[max_class] if max_class else None,
            "min_class": min_class,
            "max_class": max_class,
        },
    }


def _same_start(a: str, b: str) -> tuple[bool, int]:
    """Return whether the shorter text is the start of the longer text, and the length of the common start."""
    common = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    return common == min(len(a), len(b)), common


def repeat_check(result: dict[str, Any]) -> dict[str, int]:
    """Count the repeats of one variant that give the same text as repeat 0 of their prompt.

    A variant that does not give the same text two times cannot give the
    same text as the other variant. So read this count first.
    """
    out = {"compared": 0, "identical": 0}
    for entry in (result.get("per_class") or {}).values():
        first = {r.get("prompt_index"): r.get("output_text") for r in entry.get("per_request", []) if r.get("repeat") == 0}
        for row in entry.get("per_request", []):
            a, b = first.get(row.get("prompt_index")), row.get("output_text")
            if row.get("repeat") and a and b:
                out["compared"] += 1
                out["identical"] += int(_same_start(a, b)[0])
    return out


def compare_class_transcripts(spec_results: dict[str, Any], no_spec_results: dict[str, Any]) -> dict[str, Any]:
    """Compare the output text of each request of the two variants.

    The input is the result of ``run_decode_classes(..., keep_text=True)`` for
    each variant. The client stops each stream after a number of answer
    tokens, so the two texts can end at different places. Two texts are
    identical when the shorter text is the start of the longer text.
    """
    per_class: dict[str, dict[str, int]] = {}
    differences: list[dict[str, Any]] = []
    for name, entry in (spec_results.get("per_class") or {}).items():
        other = {(r.get("prompt_index"), r.get("repeat")): r.get("output_text")
                 for r in ((no_spec_results.get("per_class") or {}).get(name) or {}).get("per_request", [])}
        counts = {"compared": 0, "identical": 0}
        for row in entry.get("per_request", []):
            a, b = row.get("output_text"), other.get((row.get("prompt_index"), row.get("repeat")))
            if not a or not b:
                continue
            same, common = _same_start(a, b)
            counts["compared"] += 1
            if same:
                counts["identical"] += 1
            else:
                differences.append({"class": name, "prompt_index": row.get("prompt_index"), "repeat": row.get("repeat"),
                                    "common_chars": common, "spec_enabled_chars": len(a), "spec_disabled_chars": len(b)})
        per_class[name] = counts
    return {"compared": sum(c["compared"] for c in per_class.values()),
            "identical": sum(c["identical"] for c in per_class.values()),
            "per_class": per_class, "differences": differences,
            "repeat_check": {"spec_enabled": repeat_check(spec_results), "spec_disabled": repeat_check(no_spec_results)}}
