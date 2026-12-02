"""TTFT, prefill throughput, and decode rate at depth: the latency sweep and the deep context benchmark."""

from __future__ import annotations

import statistics
import uuid
from typing import Any

import requests

from harness.client import GenerationResult, ModelClient
from harness.prompts import build_prompt_of_length, count_tokens
from harness.stats import percentile, stat_summary


def run_latency_sweep(client: ModelClient, prompt_lengths: list[int],
                       repeats: int, decode_tokens_for_ttft: int = 8) -> dict[str, Any]:
    results = {}
    for plen in prompt_lengths:
        prompt = build_prompt_of_length(plen)
        ttfts = []
        prefill_tps = []
        exact = None
        for _ in range(repeats):
            # A fresh salt per request keeps the prefix cache from serving
            # repeats 2..N, which would collapse TTFT to the cache-hit time.
            gen = client.generate(
                prompt, max_tokens=decode_tokens_for_ttft, temperature=0.0,
                cache_salt=uuid.uuid4().hex,
            )
            exact = gen.prompt_tokens_exact
            if gen.ttft_s == gen.ttft_s:
                ttfts.append(gen.ttft_s)
                if gen.ttft_s > 0:
                    prefill_tps.append(gen.prompt_tokens / gen.ttft_s)
        results[str(plen)] = {
            "requested_prompt_tokens": plen,
            "prompt_tokens_exact": exact,
            "n": len(ttfts),
            "ttft_avg_s": round(statistics.mean(ttfts), 4) if ttfts else None,
            "ttft_median_s": round(statistics.median(ttfts), 4) if ttfts else None,
            "ttft_p95_s": round(percentile(ttfts, 95), 4) if ttfts else None,
            "ttft_p99_s": round(percentile(ttfts, 99), 4) if ttfts else None,
            "prefill_tps_avg": round(statistics.mean(prefill_tps), 1) if prefill_tps else None,
        }
    return results


def decode_at_depth(gen: GenerationResult, max_tokens: int) -> tuple[float, float] | None:
    """Return the decode rate (tokens/s) and the median event gap (ms) of one request.

    The rate is the tokens that arrive after the first text event, divided
    by the time after the first text event. Per-chunk usage gives the exact
    token counts. A request has no rate when it stops before *max_tokens*,
    has fewer than two text events, or has no per-chunk usage.
    """
    gaps, deltas = gen.per_token_times, gen.per_event_token_deltas
    if gen.output_tokens < max_tokens or not gaps or deltas is None or len(deltas) != len(gaps):
        return None
    elapsed = sum(gaps)
    if elapsed <= 0:
        return None
    return sum(deltas) / elapsed, statistics.median(gaps) * 1000.0


def run_deep_context(client: ModelClient, context_lengths: list[int],
                      output_tokens: int = 256, repeats: int = 5) -> dict[str, Any]:
    """Measure TTFT, prefill throughput, and the decode rate at long context lengths.

    For each context length, builds a prompt of that length and generates
    ``output_tokens`` tokens. Captures TTFT and prefill TPS. The decode
    fields come from ``decode_at_depth`` and use only the requests that it
    accepts. They do not change the TTFT statistics.
    Each request carries a fresh cache salt, so repeats never hit the
    prefix cache. On OOM it records ``status: "oom"``. On another request
    failure it records ``status: "request_error"``. Both keep the error text
    in ``error`` and go on to the next length.
    """
    results = {}
    for ctx_len in context_lengths:
        label = str(ctx_len)
        prompt = build_prompt_of_length(ctx_len)
        ttfts: list[float] = []
        prefill_tps: list[float] = []
        rates: list[float] = []
        gaps_ms: list[float] = []
        reasoning_tok = answer_tok = stopped_early = 0
        exact = None
        status = "success"
        error: str | None = None
        for _i in range(repeats):
            try:
                gen = client.generate(
                    prompt, max_tokens=output_tokens, temperature=0.0,
                    cache_salt=uuid.uuid4().hex, continuous_usage=True,
                )
                exact = gen.prompt_tokens_exact
                if gen.ttft_s == gen.ttft_s and gen.ttft_s > 0:
                    ttfts.append(gen.ttft_s)
                    prefill_tps.append(gen.prompt_tokens / gen.ttft_s)
                stopped_early += int(gen.output_tokens < output_tokens)
                sample = decode_at_depth(gen, output_tokens)
                if sample is not None:
                    rates.append(sample[0])
                    gaps_ms.append(sample[1])
                    reasoning_tok += count_tokens(gen.reasoning_text)
                    answer_tok += count_tokens(gen.answer_text)
            except Exception as e:  # Record the error and go to the next length.
                error = f"{type(e).__name__}: {e}"
                text = str(e).lower()
                if isinstance(e, requests.exceptions.ConnectionError) or (
                    isinstance(e, requests.exceptions.HTTPError)
                    and ("memory" in text or "oom" in text)
                ):
                    status = "oom"
                else:
                    status = "request_error"
                print(f"  deep context {label}: {status}: {error}")
                break
        results[label] = {
            "requested_context_tokens": ctx_len,
            "prompt_tokens_exact": exact,
            "n": len(ttfts),
            "ttft_avg_s": round(statistics.mean(ttfts), 4) if ttfts else None,
            "ttft_median_s": round(statistics.median(ttfts), 4) if ttfts else None,
            "ttft_p95_s": round(percentile(ttfts, 95), 4) if ttfts else None,
            "prefill_tps_avg": round(statistics.mean(prefill_tps), 1) if prefill_tps else None,
            "status": status,
            "max_tokens": output_tokens,
            "decode_n": len(rates),
            "decode_stopped_early": stopped_early,
            **{f"decode_{k}": v for k, v in stat_summary(rates, "tok_s").items()},
            **{f"event_gap_{k}": v for k, v in stat_summary(gaps_ms, "ms").items()},
            "decode_reasoning_share": (
                round(reasoning_tok / (reasoning_tok + answer_tok), 3)
                if reasoning_tok + answer_tok else None
            ),
        }
        if error is not None:
            results[label]["error"] = error
    return results

