"""Prefix cache probes: the TTFT of a cold, a warm, and an edited prompt of one document.

An agent loop sends its full history again on each turn, so the prefix cache of vLLM sets
most of its wait time. The other benchmarks miss the cache on purpose. This benchmark
measures the cache hits. Output file: prefix_cache.json. docs/methodology.md describes the method.
"""

from __future__ import annotations

import contextlib
import re
import uuid
from datetime import datetime, timezone
from typing import Any

import requests

from benchmarks import prefill
from benchmarks.sandbox import server_metrics
from harness.client import ModelClient
from harness.stats import stat_summary

BENCHMARK_VERSION = 1
PHASES = ("cold", "warm", "edit")
# A sentence of the document text. It starts after white space and ends at a period.
SENTENCE = re.compile(r"(?<=\s)[A-Z][^.\n]*\.")


def edit_text(text: str, position: float) -> str:
    """Reverse the word order of the first sentence after ``position × len(text)``.

    The edit keeps the words, so the token count stays close to the original count.
    """
    match = SENTENCE.search(text, int(len(text) * position))
    edited = " ".join(reversed(match.group()[:-1].split(" "))) + "." if match else ""
    if match is None or edited == match.group():
        raise ValueError(f"no sentence to edit after position {position}")
    return text[:match.start()] + edited + text[match.end():]


def first_change(a: list[int], b: list[int]) -> int | None:
    """Return the index of the first token that differs, or None without token lists."""
    if not a or not b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))


def expected_share(reusable: int | None, prompt_tokens: int, block_size: int | None) -> float | None:
    """Return the prompt share in full blocks before token *reusable*. vLLM computes the last token again."""
    if reusable is None or prompt_tokens <= 0:
        return None
    block = block_size or 1  # Without a block size, the value is an upper bound.
    return round(min(reusable, prompt_tokens - 1) // block * block / prompt_tokens, 4)


def prepare_probes(client: ModelClient, length: int, repetitions: int, position: float) -> list[dict[str, Any]]:
    """Build the text and the edited text of each repetition, before the GPU window opens.

    A new tag at the start makes each text unique, also when the client appends a text salt at the end.
    """
    source = prefill.build_candidate_document(len(prefill.prepare_exact_prompt(client, length).text) + 4096)
    probes = []
    for _ in range(repetitions):
        text = prefill.calibrate_prompt(client, f"Probe {uuid.uuid4().hex[:12]}.\n{source}", length).text
        edited = edit_text(text, position)
        before, after = client.tokenize_prompt(text), client.tokenize_prompt(edited)
        probes.append({"text": text, "edited": edited, "first_changed_token": first_change(before.tokens, after.tokens),
                       "edit_token_delta": after.count - before.count})
    return probes


def _probe(client: ModelClient, probe: dict[str, Any], block_size: int | None) -> dict[str, Any]:
    """Send the cold, the warm, and the edited request of one repetition with one new salt."""
    salt = uuid.uuid4().hex
    row: dict[str, Any] = {k: probe[k] for k in ("first_changed_token", "edit_token_delta")}
    for phase in PHASES:
        gen = client.generate(probe["edited" if phase == "edit" else "text"], max_tokens=1, cache_salt=salt)
        row[phase] = {"ttft_s": round(gen.ttft_s, 4), "server_ttft_s": gen.time_to_first_token_s,
                      "prompt_tokens": gen.prompt_tokens, "cached_tokens": gen.cached_tokens,
                      "cached_share": round(gen.cached_tokens / gen.prompt_tokens, 4) if gen.prompt_tokens else None}
    for phase, reusable in (("warm", row["warm"]["prompt_tokens"]), ("edit", probe["first_changed_token"])):
        row[phase]["expected_cached_share"] = expected_share(reusable, row[phase]["prompt_tokens"], block_size)
    return row


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def values(phase: str, field: str) -> list[float]:
        return [r[phase][field] for r in rows if r[phase][field] is not None]

    def speedup(phase: str) -> list[float]:
        return [round(r["cold"]["ttft_s"] / r[phase]["ttft_s"], 2) for r in rows if r[phase]["ttft_s"] > 0]

    out: dict[str, Any] = {f"{p}_ttft": stat_summary(values(p, "ttft_s")) for p in PHASES}
    for phase in ("warm", "edit"):
        out[f"{phase}_speedup"] = stat_summary(speedup(phase), "x")
        out[f"{phase}_cached_share"] = stat_summary(values(phase, "cached_share"), "share")
        out[f"{phase}_expected_cached_share"] = stat_summary(values(phase, "expected_cached_share"), "share")
    return out


def run_prefix_cache(client: ModelClient, target_lengths: list[int] | None = None, repetitions: int = 3,
                     edit_position: float = 0.875, gpu_monitor=None, prefix_caching: bool | None = None) -> dict[str, Any]:
    """Measure the TTFT of a cold, a warm, and an edited request at each prompt length.

    Each repetition sends three requests with ``max_tokens=1`` and one new salt: the
    cold text, the same text again, and the text with one sentence edited at
    *edit_position*. *prefix_caching* is the flag of the server command. The cache
    state from ``/metrics`` wins over it. When the cache is off, the benchmark sends
    no probe and sets ``status: prefix_cache_off``.
    """
    target_lengths = target_lengths or [8192, 32768]
    if not 0 < edit_position < 1:
        raise ValueError(f"edit_position must be between 0 and 1, got {edit_position}")
    metrics = server_metrics(client.base_url)
    cache_on = prefix_caching if metrics is None or metrics["enable_prefix_caching"] is None \
        else metrics["enable_prefix_caching"]
    block_size = metrics["block_size"] if metrics else None
    is_header = client.preflight_cache_salt()
    result: dict[str, Any] = {
        "config": {
            "benchmark_version": BENCHMARK_VERSION,
            "definition": "client TTFT of a cold, a warm, and an edited prompt of one document",
            "target_lengths": target_lengths, "repetitions": repetitions, "edit_position": edit_position,
            "edit_method": "reverse the word order of one sentence", "max_tokens": 1, "temperature": 0.0,
            "cache_isolation_method": "cache_salt" if is_header else "text_salt",
            "cache_preflight_supported": is_header, "prefix_caching": cache_on, "block_size": block_size,
            "server_requirement": "vllm serve ... --enable-prefix-caching --enable-prompt-tokens-details",
            "start_time": datetime.now(timezone.utc).isoformat(),
        },
        "status": "prefix_cache_off" if cache_on is False else "completed",
        "per_length": {},
    }
    stopped = False
    for length in target_lengths if cache_on is not False else []:
        key = str(length)
        if stopped:
            result["per_length"][key] = {"status": "skipped_after_oom"}
            continue
        try:
            probes = prepare_probes(client, length, repetitions, edit_position)
        except Exception as exc:
            result["per_length"][key] = {"status": "request_error", "error": str(exc)}
            continue
        if gpu_monitor is not None:
            gpu_monitor.start_window(f"prefix_cache_{key}")
        # The warm-up has its own tag and salt, so it shares no block with a probe. Its error is not a result.
        with contextlib.suppress(Exception):
            client.generate(f"Warm-up {uuid.uuid4().hex[:12]}.\n{probes[0]['text']}", max_tokens=1,
                            cache_salt=uuid.uuid4().hex)
        status = "success"
        rows: list[dict[str, Any]] = []
        errors: list[str] = []
        for probe in probes:
            try:
                rows.append(_probe(client, probe, block_size))
            except Exception as exc:
                lost = isinstance(exc, requests.exceptions.ConnectionError)
                oom = isinstance(exc, requests.exceptions.HTTPError) and bool(re.search("memory|oom", str(exc).lower()))
                errors.append("server_unreachable" if lost else str(exc))
                if lost or oom:
                    status, stopped = "server_unavailable" if lost else "oom", True
                    break
        gpu = gpu_monitor.stop_window(f"prefix_cache_{key}") if gpu_monitor is not None else None
        cold_hits = sum(r["cold"]["cached_tokens"] > 0 for r in rows)
        if status == "success":
            status = ("request_error" if not rows else "cold_cache_hit" if cold_hits
                      else "no_cached_tokens" if not any(r["warm"]["cached_tokens"] for r in rows) else "success")
        result["per_length"][key] = {
            "status": status, "requested_tokens": length, "n_repetitions": len(rows) + len(errors),
            "n_success": len(rows), "cold_cache_hits": cold_hits, "errors": errors,
            "per_request": rows, "aggregated": _aggregate(rows), "gpu": gpu or {},
        }
    result["config"]["end_time"] = datetime.now(timezone.utc).isoformat()
    return result


def summary_entry(result: dict[str, Any]) -> dict[str, Any]:
    """Return the status and, for each length, the status, the counts, and the medians."""
    def short(entry: dict[str, Any]) -> dict[str, Any]:
        medians = {name: next(v for k, v in stats.items() if k.startswith("median_"))
                   for name, stats in entry.get("aggregated", {}).items()}
        return {k: entry[k] for k in ("status", "n_success", "cold_cache_hits") if k in entry} | medians
    return {"status": result["status"], "per_length": {k: short(v) for k, v in result["per_length"].items()}}
