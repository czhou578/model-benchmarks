#!/usr/bin/env python3
"""Build a self-contained HTML dashboard from the runs under results/.

Usage:
    python3 dashboard.py                      # writes reports/dashboard.html
    python3 dashboard.py --out /tmp/d.html    # writes another path
    python3 dashboard.py --fragment           # page body only, for embedding
    python3 dashboard.py --json data.json     # also write the collected data

The script reads results/<model>/<YYYYMMDD_HHMMSS>/ and needs only the
standard library. It joins the CSS and JS modules in reports/dashboard/
into reports/dashboard/page.html and embeds the data, so the page opens
offline from the file system.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PAGE_DIR = ROOT / "reports" / "dashboard"
DATA_MARKER = "/*__BENCH_DATA__*/null"
CSS_MARKER = "/*__BENCH_CSS__*/"
JS_MARKER = "/*__BENCH_JS__*/"
# Joined in this order. The JS modules share one function scope; core.js
# defines start(), which runs after the last module.
CSS_MODULES = [
    "tokens.css",
    "layout.css",
    "frame.css",
    "runs.css",
    "heat.css",
]
JS_MODULES = [
    "core.js",
    "frame.js",
    "runs.js",
    "bars.js",
    "lines.js",
    "scores.js",
    "classes.js",
    "mixed.js",
    "tasks.js",
    "sandbox.js",
]

# PR #42 and PR #44 (merged 2026-11-07) fixed the cache-salt placement and
# the tool-calling scorer. Latency, deep-context, and tool-calling numbers
# from earlier runs (era E0) are not comparable with later runs. The date is
# the last fallback of run_era(), for a run dir without a schema version.
SCORING_FIX_DATE = datetime(2026, 11, 7)
MAX_MEMORY_POINTS = 500


def load_json(path: Path) -> Any:
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def option_value(command: list[str], flag: str) -> str | None:
    if flag in command:
        index = command.index(flag)
        if index + 1 < len(command):
            return command[index + 1]
    return None


def version_key(version: Any) -> list[int] | None:
    """Return the leading release numbers of a version, for example
    ``"0.33.0rc1+cu130"`` -> ``[0, 33, 0]``. The page compares runs with it.
    """
    if not isinstance(version, str):
        return None
    match = re.match(r"\d+(?:\.\d+)*", version.strip())
    return [int(part) for part in match.group().split(".")] if match else None


def by_int_key(mapping: dict[str, Any] | None) -> list[tuple[int, dict[str, Any]]]:
    rows = []
    for key, value in (mapping or {}).items():
        try:
            rows.append((int(key), value if isinstance(value, dict) else {}))
        except (TypeError, ValueError):
            continue
    return sorted(rows)


def ms(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds * 1000, 1)


def prefix_caching_flag(command: list[str]) -> bool | None:
    """Return the prefix caching flag of a vLLM command, or None when the command has none."""
    if "--no-enable-prefix-caching" in command:
        return False
    if "--enable-prefix-caching" in command:
        return True
    return None


def server_info(run_dir: Path) -> dict[str, Any]:
    server = load_json(run_dir / "resolved_server.json") or {}
    command = [str(arg) for arg in server.get("command") or []]
    served = command[2] if len(command) > 2 and command[1] == "serve" else None
    spec = option_value(command, "--speculative-config")
    return {
        "served_model": served,
        "speculative": spec is not None,
        "speculative_config": spec,
        # True or False when the command sets the flag. None: the vLLM default,
        # which differs between versions (0.33.0 turns it on for hybrid models).
        "prefix_caching": prefix_caching_flag(command),
        "gpu_memory_utilization": option_value(command, "--gpu-memory-utilization"),
        "kv_cache_dtype": option_value(command, "--kv-cache-dtype"),
        "max_model_len": option_value(command, "--max-model-len"),
        "tool_call_parser": option_value(command, "--tool-call-parser"),
        "command": " ".join(command) if command else None,
    }


def latency_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "x": length,
            "ttft_median_ms": ms(v.get("ttft_median_s")),
            "ttft_p95_ms": ms(v.get("ttft_p95_s")),
            "ttft_avg_ms": ms(v.get("ttft_avg_s")),
            "prefill_tps": v.get("prefill_tps_avg"),
            "n": v.get("n"),
        }
        for length, v in by_int_key(summary.get("latency"))
    ]


def deep_context_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "x": length,
            "ttft_median_ms": ms(v.get("ttft_median_s")),
            "ttft_p95_ms": ms(v.get("ttft_p95_s")),
            "prefill_tps": v.get("prefill_tps_avg"),
            "status": v.get("status"),
            # Runs before the decode rate at depth have no decode fields.
            "decode_tps": v.get("decode_median_tok_s"),
            "event_gap_ms": v.get("event_gap_median_ms"),
            "reasoning_share": v.get("decode_reasoning_share"),
        }
        for length, v in by_int_key(summary.get("deep_context"))
    ]


def decode_rows(decode: dict[str, Any] | None) -> list[dict[str, Any]]:
    return [
        {
            "x": length,
            "avg": v.get("tok_per_sec_avg"),
            "peak": v.get("tok_per_sec_peak"),
            "min": v.get("tok_per_sec_min"),
            "median": v.get("tok_per_sec_median"),
            # Old runs have no rate_method. Their peak is in events/s.
            "rate_method": v.get("rate_method") or "event_gap",
            "ttft_ms": ms(v.get("ttft_s")),
            "output_tokens": v.get("actual_output_tokens"),
        }
        for length, v in by_int_key(decode)
    ]


def decode_class_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one row per prompt class, in the order of the result.

    The rows hold rates of the answer text (``benchmark_version`` 2 or later).
    Version 1 measured all output tokens, so a version 1 result gives no rows.
    """
    result = summary.get("decode_classes")
    if not isinstance(result, dict) or ((result.get("config") or {}).get("benchmark_version") or 0) < 2:
        return []
    return [
        {
            "x": name,
            "median": v.get("tok_per_sec_median"),
            "min": v.get("tok_per_sec_min"),
            "max": v.get("tok_per_sec_max"),
            "n_success": v.get("n_success"),
            "n_requests": v.get("n_requests"),
            "reasoning_share": v.get("reasoning_share_median"),
            "event_gap_ms": v.get("event_gap_median_ms"),
            "tokens_per_event": v.get("tokens_per_event_median"),
        }
        for name, v in (result.get("per_class") or {}).items()
    ]


def concurrency_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    levels = (summary.get("concurrency") or {}).get("per_concurrency_level")
    return [
        {
            "x": level,
            "throughput": v.get("aggregate_throughput_tok_s"),
            "ttft_median_ms": ms((v.get("ttft") or {}).get("median_s")),
            "latency_median_s": (v.get("total_time_s") or {}).get("median_s"),
            "success_rate": v.get("success_rate"),
        }
        for level, v in by_int_key(levels)
    ]


def concurrency_prompt_mode(summary: dict[str, Any]) -> str | None:
    """Return ``distinct`` or ``shared``, or None for a run without concurrency data.

    Old runs have no ``prompt_mode``. They sent one prompt to every request.
    """
    conc = summary.get("concurrency") or {}
    if not conc.get("per_concurrency_level"):
        return None
    return (conc.get("config") or {}).get("prompt_mode", "shared")


def median(values: list[float]) -> float | None:
    values = sorted(v for v in values if isinstance(v, (int, float)))
    if not values:
        return None
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def ttft_breakdown_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    # vLLM reports TTFT and queue time per request, but no prefill time.
    # The vLLM TTFT starts after the queue, so the post-queue time is the
    # server TTFT. Runs before the fix store post_queue_ms as TTFT minus
    # queue, which subtracts the queue two times. The dashboard thus reads
    # server_ttft_s from the per-request rows and ignores post_queue_ms.
    per_length = (summary.get("ttft_breakdown") or {}).get("per_length")
    rows = []
    for length, v in by_int_key(per_length):
        agg = v.get("aggregated") or {}
        requests = [r for r in v.get("per_request") or [] if r.get("success")]
        server_ttft_ms = [
            r["server_ttft_s"] * 1000.0 for r in requests
            if isinstance(r.get("server_ttft_s"), (int, float))
        ]
        post_queue = median(server_ttft_ms)
        rows.append({
            "x": length,
            "ttft_median_ms": (agg.get("ttft") or {}).get("median_ms"),
            "queue_median_ms": (agg.get("scheduler_delay") or {}).get("median_ms"),
            "post_queue_median_ms": None if post_queue is None else round(post_queue, 1),
        })
    return rows


def reasoning_info(summary: dict[str, Any]) -> dict[str, Any] | None:
    r = summary.get("reasoning")
    if not isinstance(r, dict):
        return None
    return {
        "thinking_avg": r.get("thinking_tokens_avg"),
        "thinking_median": r.get("thinking_tokens_median"),
        "thinking_max": r.get("thinking_tokens_max"),
        "answer_avg": r.get("answer_tokens_avg"),
        "answer_median": r.get("answer_tokens_median"),
        "prompts": len(r.get("per_prompt") or []),
    }


def tool_calling_info(summary: dict[str, Any], run_dir: Path) -> dict[str, Any] | None:
    tc = summary.get("tool_calling")
    if not isinstance(tc, dict):
        return None
    info = {
        "composite": tc.get("composite_score"),
        "components": tc.get("composite_components") or {},
        "total": tc.get("total_tasks"),
        "correct": tc.get("total_correct"),
        "failure_modes": tc.get("failure_modes"),
        "categories": None,
        # "lite" runs at most 8 single-tool tasks; its composite is not
        # comparable with "full". Runs without tool_calling.json are full.
        "task_set": "full",
    }
    detail = load_json(run_dir / "tool_calling.json")
    if not isinstance(detail, dict):
        return info
    config = detail.get("config")
    if isinstance(config, dict) and config.get("task_set"):
        info["task_set"] = config["task_set"]
    if isinstance(detail.get("category_scores"), dict):
        info["categories"] = {
            name: {"pass_rate": score.get("pass_rate"), "total": score.get("total")}
            for name, score in detail["category_scores"].items()
            if isinstance(score, dict)
        }
        info["failure_modes"] = info["failure_modes"] or detail.get("failure_modes")
    return info


def mixed_load_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one row per prompt length and arrival count of the mixed load step."""
    rows = []
    for length, entry in by_int_key((summary.get("mixed_load") or {}).get("per_length")):
        for arrivals, e in by_int_key(entry.get("per_arrivals")):
            decode = e.get("decode") or {}
            rows.append({
                "x": f"{length}x{arrivals}",
                "length": length,
                "arrivals": arrivals,
                "status": e.get("status"),
                "ttft_alone_ms": ms((e.get("baseline_ttft") or {}).get("median_s")),
                "ttft_mixed_ms": ms((e.get("mixed_ttft") or {}).get("median_s")),
                "ttft_ratio": e.get("ttft_ratio_median"),
                "rate_before": (decode.get("before") or {}).get("tok_per_sec"),
                "rate_during": (decode.get("during") or {}).get("tok_per_sec"),
                "rate_ratio": e.get("decode_rate_ratio"),
                "max_gap_ms": ms(decode.get("max_gap_during_s")),
            })
    return rows


def quality_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one row per set of the answer quality step. A failed set has no counts."""
    rows = []
    for name, v in ((summary.get("quality") or {}).get("sets") or {}).items():
        total = v.get("total")
        rows.append({
            "x": name,
            "status": v.get("status"),
            "passed": v.get("passed"),
            "total": total,
            "pass_rate": v["passed"] / total if total and v.get("passed") is not None else None,
            "at_cap": v.get("at_cap"),
            "retry_completed": v.get("retry_completed"),
            "retry_passed": v.get("retry_passed"),
        })
    return rows


def prefix_cache_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one row per prompt length of the prefix cache probes, from the summary medians."""
    result = summary.get("prefix_cache")
    if not isinstance(result, dict):
        return []
    return [
        {
            "x": length,
            "status": v.get("status"),
            "cold_ms": ms(v.get("cold_ttft")),
            "warm_ms": ms(v.get("warm_ttft")),
            "edit_ms": ms(v.get("edit_ttft")),
            "warm_speedup": v.get("warm_speedup"),
            "edit_speedup": v.get("edit_speedup"),
            "warm_cached_share": v.get("warm_cached_share"),
            "edit_cached_share": v.get("edit_cached_share"),
        }
        for length, v in by_int_key(result.get("per_length"))
    ]


def sandbox_info(summary: dict[str, Any], run_dir: Path) -> dict[str, Any] | None:
    """The agent results of the sandbox step: the rates of each task set, the stops, the times and the cache."""
    entry = summary.get("sandbox")
    if not isinstance(entry, dict):
        return None
    info: dict[str, Any] = {
        "status": entry.get("status"), "error": entry.get("error"), "sets": entry.get("sets") or {},
        "hit_rate": entry.get("prefix_cache_hit_rate"), "best_rate": entry.get("prefix_cache_best_rate"),
    }
    detail = load_json(run_dir / "sandbox.json")
    if isinstance(detail, dict):
        config = detail.get("config") or {}
        info["agents"], info["seeds"] = config.get("agents"), config.get("seeds")
        info["commits"] = {k: str(v)[:12] for k, v in (config.get("commits") or {}).items()}
        for group in (detail.get("report") or {}).get("groups", []):
            target = info["sets"].get(group.get("set"))
            if group.get("family") == "all" and isinstance(target, dict):
                secs = group.get("median_s")
                target.update(stops=group.get("stops"), median_tokens=group.get("median_completion_tokens"),
                              median_min=round(secs / 60, 2) if isinstance(secs, (int, float)) else None)
    return info


def spec_info(summary: dict[str, Any]) -> list[dict[str, Any]] | None:
    comparison = summary.get("spec_comparison")
    if not isinstance(comparison, dict):
        return None
    enabled = dict(by_int_key(comparison.get("spec_enabled")))
    disabled = dict(by_int_key(comparison.get("spec_disabled")))
    rows = []
    for length in sorted(set(enabled) | set(disabled)):
        rows.append({
            "x": length,
            "spec": enabled.get(length, {}).get("tok_per_sec_avg"),
            "baseline": disabled.get(length, {}).get("tok_per_sec_avg"),
        })
    return rows


def spec_class_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one row per prompt class of a completed ``spec_comparison.by_class``."""
    by_class = (summary.get("spec_comparison") or {}).get("by_class")
    if not isinstance(by_class, dict) or by_class.get("status") != "completed":
        return []
    return [
        {
            "x": name,
            "spec": v.get("spec_enabled_tok_per_sec_median"),
            "baseline": v.get("spec_disabled_tok_per_sec_median"),
            "speedup": v.get("speedup"),
        }
        for name, v in (by_class.get("per_class") or {}).items()
    ]


def memory_info(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "memory_samples.csv"
    if not path.exists():
        return None
    samples = []
    try:
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                samples.append((
                    float(row["elapsed_s"]),
                    float(row["mem_available_gib"]),
                    float(row["mem_total_gib"]),
                ))
    except (OSError, KeyError, ValueError):
        return None
    if not samples:
        return None
    step = max(1, len(samples) // MAX_MEMORY_POINTS)
    points = samples[::step]
    if points[-1] is not samples[-1]:
        points.append(samples[-1])
    guard = load_json(run_dir / "memory_guard.json") or {}
    return {
        "total_gib": samples[0][2],
        "min_available_gib": min(s[1] for s in samples),
        "floor_gib": guard.get("floor_gib"),
        "warn_gib": guard.get("warn_gib"),
        "stopped_for_memory": guard.get("stopped_for_memory"),
        "duration_min": round(samples[-1][0] / 60, 1),
        "points": [[round(t / 60, 2), avail] for t, avail, _ in points],
    }


def run_era(summary: dict[str, Any], run_dir: Path,
            started: datetime) -> tuple[int | None, str]:
    """Return the schema version of a run (N for era EN) and its source.

    The sources in order: ``harness.schema_version`` in summary.json (E3 and
    later), ``schema_version`` in provenance.json (published E0 to E2 runs),
    else the run dir date: before SCORING_FIX_DATE gives 0, after it None.
    """
    for source, record in (("summary", summary.get("harness")),
                           ("provenance", load_json(run_dir / "provenance.json"))):
        version = record.get("schema_version") if isinstance(record, dict) else None
        if isinstance(version, int) and not isinstance(version, bool):
            return version, source
    return (0 if started < SCORING_FIX_DATE else None), "date"


def collect_run(run_dir: Path) -> dict[str, Any] | None:
    summary = load_json(run_dir / "summary.json")
    if not isinstance(summary, dict):
        return None
    try:
        started = datetime.strptime(run_dir.name, "%Y%m%d_%H%M%S")
    except ValueError:
        return None
    env = load_json(run_dir / "environment.json") or {}
    gpu = summary.get("gpu") or {}
    schema_version, era_source = run_era(summary, run_dir, started)
    # The server version wins: the local import can differ from the server.
    vllm = env.get("vllm_server_version") or env.get("vllm_version")
    return {
        "id": f"{run_dir.parent.name}/{run_dir.name}",
        "model": summary.get("model") or run_dir.parent.name,
        "run_label": summary.get("run_label"),
        "run_dir": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
        "started": started.isoformat(timespec="minutes"),
        "status": summary.get("status"),
        "error": summary.get("error"),
        "schema_version": schema_version,
        "era": None if schema_version is None else f"E{schema_version}",
        "era_source": era_source,
        "pre_fix": schema_version == 0,
        "env": {
            "gpu": env.get("gpu_name"),
            "vllm": vllm,
            "vllm_key": version_key(vllm),
            "torch": env.get("torch_version"),
            "driver": env.get("driver_version"),
        },
        "server": server_info(run_dir),
        "latency": latency_rows(summary),
        "deep_context": deep_context_rows(summary),
        "ttft_breakdown": ttft_breakdown_rows(summary),
        "decode": decode_rows(summary.get("decode")),
        "decode_classes": decode_class_rows(summary),
        "concurrency": concurrency_rows(summary),
        "concurrency_prompt_mode": concurrency_prompt_mode(summary),
        "reasoning": reasoning_info(summary),
        "tool_calling": tool_calling_info(summary, run_dir),
        "spec": spec_info(summary),
        "spec_classes": spec_class_rows(summary),
        "sandbox": sandbox_info(summary, run_dir),
        "gpu": {
            "power_avg_w": gpu.get("gpu_power_avg_w"),
            "power_peak_w": gpu.get("gpu_power_peak_w"),
            "util_avg_pct": gpu.get("gpu_util_avg_pct"),
            "energy_wh": gpu.get("energy_wh"),
            # Runs before the temperature samples have no temperature fields.
            "gpu_temp_peak_c": gpu.get("gpu_temp_peak_c"),
            "gpu_temp_avg_c": gpu.get("gpu_temp_avg_c"),
            "sys_temp_peak_c": gpu.get("sys_temp_peak_c"),
            "sys_temp_avg_c": gpu.get("sys_temp_avg_c"),
            "cpu_busy_cores_avg": gpu.get("cpu_busy_cores_avg"),
            # Old runs store `energy_per_token_wh`: whole-run energy over decode
            # tokens only. That value is many times too high, so skip it.
            "decode_energy_per_token_wh": (summary.get("decode_energy") or {}).get(
                "energy_per_output_token_wh"
            ),
        },
        "memory": memory_info(run_dir),
        "prefix_cache": prefix_cache_rows(summary),
        "mixed_load": mixed_load_rows(summary),
        "quality": quality_rows(summary),
        # Optional task-level results, written by hand or by a test script.
        "task_eval": load_json(run_dir / "task_eval.json"),
    }


def collect_runs(results_dir: Path) -> list[dict[str, Any]]:
    runs = []
    for summary_path in sorted(results_dir.glob("*/*/summary.json")):
        run = collect_run(summary_path.parent)
        if run is not None:
            runs.append(run)
    # Oldest first, so a new run takes the next color and old runs keep theirs.
    runs.sort(key=lambda r: (r["started"], r["model"]))
    return runs


def host_memory_gib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024**2, 1)
    except OSError:
        pass
    return None


def build_payload(results_dir: Path) -> dict[str, Any]:
    runs = collect_runs(results_dir)
    gpu_names = [r["env"]["gpu"] for r in runs if r["env"].get("gpu")]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scoring_fix_date": SCORING_FIX_DATE.date().isoformat(),
        "host": {
            "gpu": gpu_names[-1] if gpu_names else None,
            "memory_gib": host_memory_gib(),
        },
        "runs": runs,
    }


def read_modules(names: list[str]) -> str:
    return "\n".join((PAGE_DIR / name).read_text(encoding="utf-8") for name in names)


def render(payload: dict[str, Any], fragment: bool) -> str:
    page = (PAGE_DIR / "page.html").read_text(encoding="utf-8")
    for marker in (CSS_MARKER, JS_MARKER, DATA_MARKER):
        if marker not in page:
            raise SystemExit(f"page.html has no {marker} marker")
    script = '(function () {\n  "use strict";\n' + read_modules(JS_MODULES) + "\n  start();\n})();"
    # "</" inside a <script> block would end it early.
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    body = page.replace(CSS_MARKER, read_modules(CSS_MODULES)).replace(JS_MARKER, script)
    body = body.replace(DATA_MARKER, data)
    if fragment:
        return body
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, "
        "viewport-fit=cover\">\n</head>\n<body>\n" + body + "\n</body>\n</html>\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--out", default=str(ROOT / "reports" / "dashboard.html"))
    parser.add_argument("--fragment", action="store_true",
                        help="Write the page body without the html/head/body skeleton")
    parser.add_argument("--json", help="Also write the collected data to this path")
    args = parser.parse_args()

    payload = build_payload(Path(args.results))
    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(payload, args.fragment), encoding="utf-8")
    print(f"dashboard: {len(payload['runs'])} runs -> {out}")


if __name__ == "__main__":
    main()
