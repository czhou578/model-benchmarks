"""Mixed load: long prompts that arrive while another request decodes.

The benchmark measures the TTFT of the long requests, and the decode rate of the running stream
during their prefill. Output file: mixed_load.json. docs/methodology.md describes the method.
"""

from __future__ import annotations

import concurrent.futures
import itertools
import math
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import requests

from benchmarks import prefill
from harness.client import ModelClient
from harness.stats import stat_summary

BENCHMARK_VERSION = 1
BASELINE_DECODE_TOKENS = 256
LEAD_S = 2.0  # Decode time after the first token of the stream, before the long prompts arrive.
AFTER_S = 2.0  # Decode time that the token budget keeps after the prefill window.
WINDOW_MARGIN = 2.0  # The token budget covers a prefill window of this many times the baseline TTFT.
DECODE_PROMPT = ("Stream {tag}. Write a very long story of at least 5000 words about a crew that maps an "
                 "unknown coast. Use full paragraphs. Do not stop before the story is complete.")


def cut_stream(start: float, ttft_s: float, gaps: list[float], deltas: list[int] | None,
               window: tuple[float, float]) -> dict[str, Any]:
    """Cut a decode stream at the prefill *window* and return the rate of each part.

    *start* is the wall-clock time before the request. Event 0 arrives at ``start + ttft_s``, and
    event k arrives after the first k *gaps*. The tokens of a gap count in the part that holds the
    end of the gap. Without *deltas*, each event counts as one token. The ``during`` rate is
    ``None`` when the stream starts after the window start or ends before the window end.
    """
    times = list(itertools.accumulate(gaps, initial=start + ttft_s))
    tokens = deltas if deltas is not None else [1] * len(gaps)
    w0, w1 = window
    started, covers = times[0] < w0, times[-1] >= w1
    out: dict[str, Any] = {}
    for name, (a, b) in {"before": (times[0], w0), "during": (w0, w1), "after": (w1, times[-1])}.items():
        n = sum(t for t, end in zip(tokens, times[1:], strict=True) if a < end <= b)
        rate = round(n / (b - a), 3) if b > a and (name != "during" or (started and covers)) else None
        out[name] = {"tokens": n, "duration_s": round(max(b - a, 0.0), 4), "tok_per_sec": rate}
    stalls = [g for g, a, b in zip(gaps, times[:-1], times[1:], strict=True) if a < w1 and b > w0]
    return {**out, "max_gap_during_s": round(max(stalls), 4) if stalls else None,
            "started_before_window": started, "covers_window": covers}


def _timed(client: ModelClient, prompt: str, started: threading.Event | None = None, **kwargs: Any) -> dict[str, Any]:
    """Send one request. Return its wall-clock start time and the result or the exception."""
    t0 = time.time()
    if started is not None:
        started.set()
    try:
        return {"t0": t0, "gen": client.generate(prompt, temperature=0.0, **kwargs)}
    except Exception as exc:  # The caller records the error.
        return {"t0": t0, "error": exc}


def _ok(r: dict[str, Any]) -> bool:
    return "gen" in r and r["gen"].ttft_s == r["gen"].ttft_s  # NaN: no first token.


def _fatal(results: list[dict[str, Any]]) -> str | None:
    """Return ``server_unavailable`` or ``oom`` when an error stops the later lengths."""
    for exc in (r.get("error") for r in results):
        if isinstance(exc, requests.exceptions.ConnectionError):
            return "server_unavailable"
        if isinstance(exc, requests.exceptions.HTTPError) and re.search("memory|oom", str(exc).lower()):
            return "oom"
    return None


def _rows(phase: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"phase": phase, "ttft_s": round(r["gen"].ttft_s, 4) if _ok(r) else None,
             "prompt_tokens": r["gen"].prompt_tokens if "gen" in r else None,
             "cached_tokens": r["gen"].cached_tokens if "gen" in r else None,
             "error": f"{type(r['error']).__name__}: {r['error']}" if "error" in r else ""} for r in results]


def _ratio(a: float | None, b: float | None) -> float | None:
    return round(a / b, 3) if a is not None and b else None


def _decode(client: ModelClient, max_tokens: int, use_salt: bool, started: threading.Event | None = None) -> dict[str, Any]:
    return _timed(client, DECODE_PROMPT.format(tag=uuid.uuid4().hex[:12]), started, max_tokens=max_tokens,
                  continuous_usage=True, cache_salt=uuid.uuid4().hex if use_salt else None)


def _arrivals_run(client: ModelClient, texts: list[str], base_rate: float | None, lead_s: float,
                  max_decode_tokens: int, use_salt: bool) -> tuple[dict[str, Any], str | None]:
    """Send the long prompts alone, then beside a decode stream. Return the entry and a fatal status."""
    n = len(texts) // 2

    def send(pool: concurrent.futures.ThreadPoolExecutor, batch: list[str]) -> list[dict[str, Any]]:
        salts = [uuid.uuid4().hex if use_salt else None for _ in batch]
        return list(pool.map(lambda t, s: _timed(client, t, max_tokens=1, cache_salt=s), batch, salts))

    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        base = send(pool, texts[:n])
    if fatal := _fatal(base):
        return {"status": fatal, "requests": _rows("baseline", base)}, fatal
    base_ttfts = [r["gen"].ttft_s for r in base if _ok(r)]
    budget = max_decode_tokens
    if base_rate and base_ttfts:
        budget = min(budget, math.ceil(base_rate * (LEAD_S + WINDOW_MARGIN * max(base_ttfts) + AFTER_S)))
    started = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n + 1) as pool:
        future = pool.submit(_decode, client, budget, use_salt, started)
        started.wait()
        time.sleep(lead_s)
        mixed = send(pool, texts[n:])
        dec = future.result()
    mixed_ttfts = [r["gen"].ttft_s for r in mixed if _ok(r)]
    entry: dict[str, Any] = {"decode_max_tokens": budget, "baseline_ttft": stat_summary(base_ttfts),
                             "mixed_ttft": stat_summary(mixed_ttfts)}
    for stat in ("median", "max"):
        entry[f"ttft_ratio_{stat}"] = _ratio(entry["mixed_ttft"][f"{stat}_s"], entry["baseline_ttft"][f"{stat}_s"])
    decode: dict[str, Any] = {"error": f"{type(dec['error']).__name__}: {dec['error']}" if "error" in dec else ""}
    if _ok(dec) and mixed_ttfts:
        gen = dec["gen"]
        window = (min(r["t0"] for r in mixed), max(r["t0"] + r["gen"].ttft_s for r in mixed if _ok(r)))
        decode.update(output_tokens=gen.output_tokens, finish_reason=gen.finish_reason,
                      rate_method="token_delta" if gen.per_event_token_deltas is not None else "event_count",
                      window_s=round(window[1] - window[0], 4),
                      **cut_stream(dec["t0"], gen.ttft_s, gen.per_token_times, gen.per_event_token_deltas, window))
    during = decode.get("during", {}).get("tok_per_sec")
    entry.update(decode=decode, decode_rate_ratio=_ratio(during, base_rate),
                 requests=_rows("baseline", base) + _rows("mixed", mixed))
    fatal = _fatal([*mixed, dec])
    failed = len(base_ttfts) < n or len(mixed_ttfts) < n
    entry["status"] = (fatal or ("decode_failed" if not _ok(dec) else "prefill_failed" if failed
                       else "stream_not_started" if not decode["started_before_window"]
                       else "stream_ended_early" if not decode["covers_window"] else "ok"))
    return entry, fatal


def run_mixed_load(client: ModelClient, lengths: list[int] | None = None, arrivals: list[int] | None = None,
                   max_decode_tokens: int = 4096, gpu_monitor=None) -> dict[str, Any]:
    """Measure the TTFT of long prompts and the decode rate of a running stream under mixed load.

    One decode stream alone gives the baseline rate. For each length and each number of arrivals,
    the prompts first run alone with ``max_tokens`` 1. Then the same number of new prompts arrive
    together while a decode stream runs. Each prompt has a new tag at its start and a new salt.
    """
    lengths, arrivals = lengths or [8192, 32768], arrivals or [1, 4]
    use_salt = client.preflight_cache_salt() is True
    config: dict[str, Any] = {
        "benchmark_version": BENCHMARK_VERSION, "lengths": lengths, "arrivals": arrivals,
        "definition": "TTFT of long prompts and decode rate of one stream, alone and together",
        "max_decode_tokens": max_decode_tokens, "baseline_decode_tokens": BASELINE_DECODE_TOKENS, "lead_s": LEAD_S,
        "after_s": AFTER_S, "window_margin": WINDOW_MARGIN, "temperature": 0.0, "start_time": datetime.now(timezone.utc).isoformat(),
        "cache_isolation_method": "cache_salt" if use_salt else "distinct_text"}
    dec = _decode(client, BASELINE_DECODE_TOKENS, use_salt)
    baseline: dict[str, Any] = {"error": f"{type(dec['error']).__name__}: {dec['error']}" if "error" in dec else ""}
    base_rate = None
    if _ok(dec) and dec["gen"].per_token_times:
        gen = dec["gen"]
        tokens = sum(gen.per_event_token_deltas) if gen.per_event_token_deltas is not None else len(gen.per_token_times)
        base_rate = round(tokens / sum(gen.per_token_times), 3)
        baseline.update(ttft_s=round(gen.ttft_s, 4), output_tokens=gen.output_tokens, tok_per_sec=base_rate,
                        max_gap_s=round(max(gen.per_token_times), 4))
    lead_s = baseline.get("ttft_s", 0.0) + LEAD_S
    per_length: dict[str, Any] = {}
    fatal = None
    for length in lengths:
        key = str(length)
        if fatal:
            per_length[key] = {"status": "skipped_after_oom"}
            continue
        try:  # Calibrate all prompts before the GPU window opens.
            source = prefill.build_candidate_document(len(prefill.prepare_exact_prompt(client, length).text) + 4096)
            texts = {a: [prefill.calibrate_prompt(client, f"Request {uuid.uuid4().hex[:12]}.\n{source}", length).text
                         for _ in range(2 * a)] for a in arrivals}
        except Exception as exc:
            per_length[key] = {"status": "request_error", "error": str(exc)}
            continue
        if gpu_monitor is not None:
            gpu_monitor.start_window(f"mixed_load_{key}")
        entries: dict[str, Any] = {}
        for a in arrivals:
            entries[str(a)], fatal = _arrivals_run(client, texts[a], base_rate, lead_s, max_decode_tokens, use_salt)
            if fatal:
                break
        gpu = gpu_monitor.stop_window(f"mixed_load_{key}") if gpu_monitor is not None else None
        per_length[key] = {"status": fatal or "success", "requested_tokens": length,
                           "per_arrivals": entries, "gpu": gpu or {}}
    config["end_time"] = datetime.now(timezone.utc).isoformat()
    return {"config": config, "baseline_decode": baseline, "per_length": per_length}


def summary_entry(result: dict[str, Any]) -> dict[str, Any]:
    """Return the result without the ``requests`` list of each entry, for summary.json."""
    def short(entry: dict[str, Any]) -> dict[str, Any]:
        return {**entry, "per_arrivals": {a: {f: x for f, x in e.items() if f != "requests"}
                                          for a, e in entry["per_arrivals"].items()}} if "per_arrivals" in entry else entry
    return {**result, "per_length": {k: short(v) for k, v in result.get("per_length", {}).items()}}
