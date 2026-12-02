"""Tests for the dashboard data collector and the page build."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import dashboard


def _write_run(root: Path, model: str, stamp: str, *, spec: bool, memory: bool) -> Path:
    run_dir = root / model / stamp
    run_dir.mkdir(parents=True)
    summary = {
        "model": model,
        "status": "completed",
        "latency": {"2048": {"ttft_median_s": 0.25, "ttft_p95_s": 0.4, "n": 10},
                    "512": {"ttft_median_s": 0.1, "n": 10}},
        "decode": {"512": {"tok_per_sec_avg": 20.0, "tok_per_sec_peak": 25.0},
                   "1024": {"tok_per_sec_avg": 22.0, "tok_per_sec_peak": 26.0}},
        "concurrency": {"per_concurrency_level": {
            "1": {"aggregate_throughput_tok_s": 20.0, "ttft": {"median_s": 0.1}},
            "16": {"aggregate_throughput_tok_s": 200.0, "ttft": {"median_s": 0.5}},
        }},
        "ttft_breakdown": {"per_length": {"2048": {
            "aggregated": {"ttft": {"median_ms": 250.0}, "scheduler_delay": {"median_ms": 0.02}},
            # post_queue_ms holds old, wrong TTFT - queue values. The
            # dashboard must use server_ttft_s.
            "per_request": [{"success": True, "server_ttft_s": v / 1000.0, "post_queue_ms": v - 100.0}
                            for v in (240.0, 250.0, 260.0)],
        }}},
        "tool_calling": {"composite_score": 3.5, "total_tasks": 85, "total_correct": 50,
                         "composite_components": {"tool_accuracy": 0.9}},
        "spec_comparison": {
            "spec_enabled": {"512": {"tok_per_sec_avg": 40.0}},
            "spec_disabled": {"512": {"tok_per_sec_avg": 20.0}},
        },
        "gpu": {"gpu_power_avg_w": 30.0, "energy_wh": 5.0},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary))
    command = ["vllm", "serve", "org/Model", "--port", "8000"]
    if spec:
        command += ["--speculative-config", '{"method":"mtp"}']
    (run_dir / "resolved_server.json").write_text(json.dumps({"command": command}))
    (run_dir / "tool_calling.json").write_text(json.dumps(
        {"category_scores": {"weather_basic": {"pass_rate": 0.5, "total": 4}}}
    ))
    if memory:
        rows = ["elapsed_s,timestamp,mem_total_gib,mem_available_gib,mem_used_gib,swap_used_gib"]
        rows += [f"{i * 5}.0,t,121.7,{100 - i},{21.7 + i},1.0" for i in range(4)]
        (run_dir / "memory_samples.csv").write_text("\n".join(rows) + "\n")
        (run_dir / "memory_guard.json").write_text(json.dumps({"floor_gib": 8.0, "warn_gib": 16.0}))
    return run_dir


def _two_runs(root: Path) -> list[dict]:
    _write_run(root, "new-model", "20261107_100000", spec=True, memory=True)
    _write_run(root, "old-model", "20260729_150000", spec=False, memory=False)
    return dashboard.collect_runs(root)


def test_collect_runs_normalizes_and_orders(tmp_path: Path) -> None:
    old, new = _two_runs(tmp_path)

    assert (old["model"], new["model"]) == ("old-model", "new-model")
    assert old["pre_fix"] is True and new["pre_fix"] is False
    assert old["server"]["speculative"] is False and new["server"]["speculative"] is True
    assert [p["x"] for p in new["latency"]] == [512, 2048]
    assert new["latency"][1]["ttft_median_ms"] == 250.0
    assert [d["avg"] for d in new["decode"]] == [20.0, 22.0]
    assert new["concurrency"][-1] == {
        "x": 16, "throughput": 200.0, "ttft_median_ms": 500.0,
        "latency_median_s": None, "success_rate": None,
    }
    assert new["gpu"]["energy_wh"] == 5.0
    # The test runs have no concurrency config, as in runs before distinct prompts.
    assert new["concurrency_prompt_mode"] == "shared"


def test_concurrency_prompt_mode_reads_old_and_new_runs() -> None:
    levels = {"1": {"aggregate_throughput_tok_s": 20.0}}
    new = {"concurrency": {"config": {"prompt_mode": "distinct"}, "per_concurrency_level": levels}}

    assert dashboard.concurrency_prompt_mode(new) == "distinct"
    assert dashboard.concurrency_prompt_mode({"concurrency": {"per_concurrency_level": levels}}) == "shared"
    assert dashboard.concurrency_prompt_mode({}) is None


def test_version_key_orders_release_numbers() -> None:
    assert dashboard.version_key("0.33.0") == [0, 33, 0]
    assert dashboard.version_key(" 0.25.1.dev12+gabc123 ") == [0, 25, 1]
    assert dashboard.version_key("0.33.0rc1+cu130") == [0, 33, 0]
    assert dashboard.version_key("0.9.2") < dashboard.version_key("0.25.1")
    assert dashboard.version_key("unknown") is None
    assert dashboard.version_key(None) is None


def test_run_env_has_the_vllm_version_key(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, "m", "20261107_100000", spec=False, memory=False)
    assert dashboard.collect_run(run_dir)["env"]["vllm_key"] is None

    (run_dir / "environment.json").write_text(json.dumps({"vllm_version": "0.33.0"}))
    env = dashboard.collect_run(run_dir)["env"]
    assert env["vllm"] == "0.33.0" and env["vllm_key"] == [0, 33, 0]

    # The version that the server reports wins over the local import.
    (run_dir / "environment.json").write_text(
        json.dumps({"vllm_version": "0.25.1", "vllm_server_version": "0.33.1"}))
    assert dashboard.collect_run(run_dir)["env"]["vllm_key"] == [0, 33, 1]


def _set_summary(run_dir: Path, **fields) -> None:
    summary = json.loads((run_dir / "summary.json").read_text())
    summary.update(fields)
    (run_dir / "summary.json").write_text(json.dumps(summary))


def test_era_comes_from_summary_then_provenance_then_date(tmp_path: Path) -> None:
    old = _write_run(tmp_path, "m", "20260729_150000", spec=False, memory=False)
    new = _write_run(tmp_path, "m", "20261108_100000", spec=False, memory=False)
    # Date fallback: before the scoring fix is E0; after it, unknown.
    assert (dashboard.collect_run(old)["era"], dashboard.collect_run(old)["pre_fix"]) == ("E0", True)
    run = dashboard.collect_run(new)
    assert (run["era"], run["era_source"], run["pre_fix"]) == (None, "date", False)

    (new / "provenance.json").write_text(json.dumps({"schema_version": 2, "era": "E2"}))
    run = dashboard.collect_run(new)
    assert (run["era"], run["era_source"], run["schema_version"]) == ("E2", "provenance", 2)

    _set_summary(new, harness={"schema_version": 3, "git_commit": "abc", "git_dirty": False})
    run = dashboard.collect_run(new)
    assert (run["era"], run["era_source"]) == ("E3", "summary")

    # A run from an old checkout after the date is still E0 by its record.
    (new / "provenance.json").write_text(json.dumps({"schema_version": 0}))
    _set_summary(new, harness=None)
    assert dashboard.collect_run(new)["pre_fix"] is True


def test_task_eval_reaches_the_page_data(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, "m", "20261110_100000", spec=False, memory=False)
    assert dashboard.collect_run(run_dir)["task_eval"] is None
    data = {"tests": {"judge_score": 0.33}, "reference": [{"label": "ref", "judge_score": 0.5}]}
    (run_dir / "task_eval.json").write_text(json.dumps(data))
    assert dashboard.collect_run(run_dir)["task_eval"] == data


def test_run_label_reaches_the_page_data(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, "m", "20261110_100000", spec=False, memory=False)
    assert dashboard.collect_run(run_dir)["run_label"] is None
    _set_summary(run_dir, run_label="prefill rerun")
    assert dashboard.collect_run(run_dir)["run_label"] == "prefill rerun"


def test_published_runs_have_an_era() -> None:
    eras = {r["id"]: (r["era"], r["era_source"]) for r in dashboard.collect_runs(dashboard.ROOT / "results")
            if not r["id"].startswith("qwen3.8-27b-nvidia-nvfp4-vllm033-gate/")}
    assert eras["qwen3.8-27b-nvidia-nvfp4/20261108_132808"] == ("E2", "provenance")
    assert eras["qwen3.8-27b-nvidia-nvfp4-prefill/20261107_125906"] == ("E1", "provenance")
    assert eras["qwen3.8-27b-nvidia-nvfp4/20261109_143107"] == ("E4", "summary")
    # Each published run gets its era from a record: provenance.json for the
    # E0 to E2 runs, summary.harness from E3 on. None uses the date rule.
    assert all(source in ("provenance", "summary") for _, source in eras.values())
    assert sum(era == "E0" for era, _ in eras.values()) == 5


def test_only_the_decode_window_energy_per_token_is_shown(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, "m", "20261107_100000", spec=False, memory=False)
    summary = json.loads((run_dir / "summary.json").read_text())
    # An old run stores whole-run energy over decode tokens. Do not show it.
    summary["energy_per_token_wh"] = 0.0158
    (run_dir / "summary.json").write_text(json.dumps(summary))
    assert dashboard.collect_run(run_dir)["gpu"]["decode_energy_per_token_wh"] is None

    summary["decode_energy"] = {"energy_per_output_token_wh": 0.0009}
    (run_dir / "summary.json").write_text(json.dumps(summary))
    assert dashboard.collect_run(run_dir)["gpu"]["decode_energy_per_token_wh"] == 0.0009


def test_gpu_temperature_reaches_the_page_data(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, "m", "20261202_100000", spec=False, memory=False)
    assert dashboard.collect_run(run_dir)["gpu"]["sys_temp_peak_c"] is None  # a run before the temperature samples

    summary = json.loads((run_dir / "summary.json").read_text())
    summary["gpu"].update({"gpu_temp_avg_c": 55.5, "gpu_temp_peak_c": 61.0, "sys_temp_avg_c": 70.2, "sys_temp_peak_c": 88.4})
    (run_dir / "summary.json").write_text(json.dumps(summary))
    gpu = dashboard.collect_run(run_dir)["gpu"]
    assert (gpu["gpu_temp_avg_c"], gpu["gpu_temp_peak_c"], gpu["sys_temp_avg_c"], gpu["sys_temp_peak_c"]) == (55.5, 61.0, 70.2, 88.4)
    assert gpu["power_avg_w"] == 30.0
    assert 'id: "temperature"' in dashboard.render(dashboard.build_payload(tmp_path), fragment=False)


def test_cli_writes_the_collected_data(tmp_path: Path) -> None:
    _two_runs(tmp_path / "results")
    out = tmp_path / "data.json"
    proc = subprocess.run(
        [sys.executable, str(Path(dashboard.__file__)), "--results", str(tmp_path / "results"),
         "--out", str(tmp_path / "page.html"), "--json", str(out)],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert [r["model"] for r in json.loads(out.read_text())["runs"]] == ["old-model", "new-model"]


def test_render_escapes_script_end_tags() -> None:
    payload = {"runs": [{"error": "bad </script><script>alert(1)</script>"}]}
    html = dashboard.render(payload, fragment=True)
    data_block = html.split("window.BENCH = ", 1)[1].split(";\n", 1)[0]
    assert "</script>" not in data_block
    assert json.loads(data_block.replace("<\\/", "</")) == payload


def test_render_full_page_joins_the_modules() -> None:
    html = dashboard.render({"runs": []}, fragment=False)
    assert html.startswith("<!doctype html>")
    assert "<title>Spark Inference Benchmarks</title>" in html
    for marker in (dashboard.CSS_MARKER, dashboard.JS_MARKER, dashboard.DATA_MARKER):
        assert marker not in html
    assert html.rstrip().endswith("start();\n})();\n</script>\n\n</body>\n</html>".rstrip())


def test_mixed_load_and_quality_rows(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, "m", "20261202_100000", spec=False, memory=False)
    bare = dashboard.collect_run(run_dir)
    assert bare["mixed_load"] == [] and bare["quality"] == []  # a run before the two steps

    summary = json.loads((run_dir / "summary.json").read_text())
    entry = {"status": "ok", "baseline_ttft": {"median_s": 16.78}, "mixed_ttft": {"median_s": 18.27},
             "ttft_ratio_median": 1.089, "decode_rate_ratio": 0.087,
             "decode": {"before": {"tok_per_sec": 109.2}, "during": {"tok_per_sec": 8.9}, "max_gap_during_s": 0.4263}}
    summary["mixed_load"] = {"per_length": {
        "32768": {"status": "success", "per_arrivals": {"4": entry, "1": {"status": "stream_ended_early"}}},
        "8192": {"status": "skipped_after_oom"}}}
    summary["quality"] = {"status": "completed", "sets": {
        "gsm8k": {"status": "completed", "passed": 292, "total": 300, "at_cap": 4, "retry_completed": 3, "retry_passed": 3},
        "extraction": {"status": "failed", "error": "ValueError: x"}}}
    summary["gpu"]["cpu_busy_cores_avg"] = 1.2
    (run_dir / "summary.json").write_text(json.dumps(summary))
    run = dashboard.collect_run(run_dir)

    # The rows are in the order of the length and the arrival count. A length without entries gives no row.
    early, row = run["mixed_load"]
    assert (early["x"], early["status"], early["rate_ratio"]) == ("32768x1", "stream_ended_early", None)
    assert (row["x"], row["length"], row["arrivals"], row["rate_ratio"], row["ttft_ratio"]) == ("32768x4", 32768, 4, 0.087, 1.089)
    assert (row["rate_before"], row["rate_during"], row["max_gap_ms"]) == (109.2, 8.9, 426.3)
    assert (row["ttft_alone_ms"], row["ttft_mixed_ms"]) == (16780.0, 18270.0)
    gsm8k, failed = run["quality"]
    assert (gsm8k["x"], gsm8k["passed"], gsm8k["total"], gsm8k["at_cap"], gsm8k["retry_passed"]) == ("gsm8k", 292, 300, 4, 3)
    assert gsm8k["pass_rate"] == pytest.approx(292 / 300)
    assert (failed["x"], failed["status"], failed["pass_rate"]) == ("extraction", "failed", None)
    assert run["gpu"]["cpu_busy_cores_avg"] == 1.2
    html = dashboard.render(dashboard.build_payload(tmp_path), fragment=False)
    assert 'id: "mixed_load"' in html and 'id: "quality"' in html


def test_prefix_cache_rows_come_from_the_summary_medians(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, "m", "20261202_100000", spec=False, memory=False)
    assert dashboard.collect_run(run_dir)["prefix_cache"] == []  # a run before the step

    summary = json.loads((run_dir / "summary.json").read_text())
    summary["prefix_cache"] = {"status": "completed", "per_length": {
        "32768": {"status": "no_cached_tokens", "cold_ttft": 6.53, "warm_ttft": 0.166, "edit_ttft": 6.53,
                  "warm_speedup": 39.42, "edit_speedup": 1.0, "warm_cached_share": 0.0, "edit_cached_share": 0.0},
        "8192": {"status": "skipped_after_oom"},
    }}
    (run_dir / "summary.json").write_text(json.dumps(summary))
    skipped, row = dashboard.collect_run(run_dir)["prefix_cache"]
    assert (skipped["x"], skipped["status"], skipped["warm_speedup"], skipped["cold_ms"]) == (8192, "skipped_after_oom", None, None)
    assert (row["x"], row["cold_ms"], row["warm_ms"], row["edit_ms"]) == (32768, 6530.0, 166.0, 6530.0)
    assert (row["warm_speedup"], row["edit_speedup"], row["status"]) == (39.42, 1.0, "no_cached_tokens")
    assert 'id: "prefix_cache"' in dashboard.render(dashboard.build_payload(tmp_path), fragment=False)

    # A step with the cache off has no per_length entries.
    summary["prefix_cache"] = {"status": "prefix_cache_off", "per_length": {}}
    (run_dir / "summary.json").write_text(json.dumps(summary))
    assert dashboard.collect_run(run_dir)["prefix_cache"] == []


def test_collect_memory_samples(tmp_path: Path) -> None:
    old, new = _two_runs(tmp_path)

    assert old["memory"] is None
    assert new["memory"]["min_available_gib"] == 97.0
    assert new["memory"]["floor_gib"] == 8.0
    assert new["memory"]["points"][-1] == [0.25, 97.0]


def test_collect_tool_calling_spec_and_ttft_split(tmp_path: Path) -> None:
    _, new = _two_runs(tmp_path)

    assert new["tool_calling"]["correct"] == 50
    assert new["tool_calling"]["categories"]["weather_basic"]["pass_rate"] == 0.5
    assert new["tool_calling"]["task_set"] == "full"
    assert new["spec"] == [{"x": 512, "spec": 40.0, "baseline": 20.0}]
    assert new["ttft_breakdown"] == [{
        "x": 2048, "ttft_median_ms": 250.0, "queue_median_ms": 0.02, "post_queue_median_ms": 250.0,
    }]


def test_deep_context_rows_hold_the_decode_rate_at_depth(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, "m", "20261202_100000", spec=False, memory=False)
    summary = json.loads((run_dir / "summary.json").read_text())
    summary["deep_context"] = {
        "65536": {"ttft_median_s": 20.0, "status": "success", "decode_median_tok_s": 37.2,
                  "event_gap_median_ms": 100.7, "decode_reasoning_share": 0.25},
        "32768": {"ttft_median_s": 9.0, "status": "success"},  # a run before the decode fields
    }
    (run_dir / "summary.json").write_text(json.dumps(summary))
    short, deep = dashboard.collect_run(run_dir)["deep_context"]
    assert (short["x"], short["decode_tps"], short["event_gap_ms"]) == (32768, None, None)
    assert (deep["x"], deep["decode_tps"], deep["event_gap_ms"], deep["reasoning_share"]) == (65536, 37.2, 100.7, 0.25)
    assert deep["ttft_median_ms"] == 20000.0
    assert 'id: "deep_decode"' in dashboard.render(dashboard.build_payload(tmp_path), fragment=False)


def test_tool_calling_task_set_comes_from_the_detail_file(tmp_path: Path) -> None:
    lite_dir = _write_run(tmp_path, "lite-model", "20261107_120000", spec=False, memory=False)
    (lite_dir / "tool_calling.json").write_text(json.dumps({
        "config": {"task_set": "lite"},
        "category_scores": {"weather_basic": {"pass_rate": 1.0, "total": 1}},
    }))
    bare_dir = _write_run(tmp_path, "bare-model", "20261107_130000", spec=False, memory=False)
    (bare_dir / "tool_calling.json").unlink()

    runs = {r["model"]: r for r in dashboard.collect_runs(tmp_path)}

    assert runs["lite-model"]["tool_calling"]["task_set"] == "lite"
    assert runs["lite-model"]["tool_calling"]["categories"]["weather_basic"]["total"] == 1
    assert runs["bare-model"]["tool_calling"]["task_set"] == "full"
    assert runs["bare-model"]["tool_calling"]["categories"] is None


def test_prefix_caching_flag_reads_the_explicit_flag_only():
    base = ["vllm", "serve", "m"]
    assert dashboard.prefix_caching_flag([*base, "--enable-prefix-caching"]) is True
    assert dashboard.prefix_caching_flag([*base, "--no-enable-prefix-caching"]) is False
    assert dashboard.prefix_caching_flag(base) is None


def test_sandbox_reaches_the_page_data(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, "m", "20261123_210000", spec=False, memory=False)
    assert dashboard.collect_run(run_dir)["sandbox"] is None
    rate = {"rate": 50.0, "lo": 0.0, "hi": 100.0}
    summary = json.loads((run_dir / "summary.json").read_text())
    summary["sandbox"] = {"status": "completed", "prefix_cache_hit_rate": 29.6, "prefix_cache_best_rate": 29.6,
                          "sets": {"dev": {"runs": 2, "tasks": 2, "pass": rate, "hallucination": rate}}}
    (run_dir / "summary.json").write_text(json.dumps(summary))
    group = {"set": "dev", "family": "all", "stops": {"report": 2}, "median_s": 90.0, "median_completion_tokens": 900}
    (run_dir / "sandbox.json").write_text(json.dumps({
        "config": {"agents": 8, "seeds": 3, "commits": {"agent_eval": "48a3dcfa48eaff6addcf"}},
        "report": {"groups": [group, group | {"family": "C", "median_s": 1.0}]}}))
    sb = dashboard.collect_run(run_dir)["sandbox"]
    assert sb["hit_rate"] == 29.6 and sb["agents"] == 8 and sb["commits"] == {"agent_eval": "48a3dcfa48ea"}
    assert sb["sets"]["dev"] == {"runs": 2, "tasks": 2, "pass": rate, "hallucination": rate, "stops": {"report": 2},
                                 "median_tokens": 900, "median_min": 1.5}
    assert "agentpass" in dashboard.render(dashboard.build_payload(tmp_path), fragment=True)


def _class_summary(run_dir: Path, version: int, by_class: dict) -> None:
    """Add a decode-per-class result and a by_class comparison to the summary of *run_dir*."""
    summary = json.loads((run_dir / "summary.json").read_text())
    summary["decode_classes"] = {"config": {"benchmark_version": version}, "per_class": {
        "prose": {"n_requests": 3, "n_success": 3, "tok_per_sec_median": 60.0, "tok_per_sec_min": 58.0,
                  "tok_per_sec_max": 63.0, "reasoning_share_median": 0.9},
        "math": {"n_requests": 3, "n_success": 0, "tok_per_sec_median": None},
    }}
    summary["spec_comparison"]["by_class"] = by_class
    (run_dir / "summary.json").write_text(json.dumps(summary))


def test_collect_decode_classes_and_spec_by_class(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, "m", "20261202_100000", spec=True, memory=False)
    _class_summary(run_dir, 2, {"status": "completed", "per_class": {"code": {
        "spec_enabled_tok_per_sec_median": 80.0, "spec_disabled_tok_per_sec_median": 40.0, "speedup": 2.0}}})
    run = dashboard.collect_run(run_dir)

    # The rows keep the class order of the result. A class without a rate keeps its row.
    assert [row["x"] for row in run["decode_classes"]] == ["prose", "math"]
    assert run["decode_classes"][0] == {"x": "prose", "median": 60.0, "min": 58.0, "max": 63.0,
                                        "n_success": 3, "n_requests": 3, "reasoning_share": 0.9,
                                        "event_gap_ms": None, "tokens_per_event": None}
    assert run["decode_classes"][1]["median"] is None
    assert run["spec_classes"] == [{"x": "code", "spec": 80.0, "baseline": 40.0, "speedup": 2.0}]
    html = dashboard.render(dashboard.build_payload(tmp_path), fragment=False)
    assert 'id: "decode_classes"' in html and 'id: "spec_classes"' in html


def test_old_or_failed_class_results_give_no_rows(tmp_path: Path) -> None:
    # Version 1 measured reasoning text too. A failed by_class has no per_class.
    run_dir = _write_run(tmp_path, "m", "20261202_100000", spec=True, memory=False)
    _class_summary(run_dir, 1, {"status": "failed", "errors": {"spec_enabled": "RuntimeError: x"}})
    run = dashboard.collect_run(run_dir)
    assert run["decode_classes"] == [] and run["spec_classes"] == []

    bare = dashboard.collect_run(_write_run(tmp_path, "bare", "20261202_110000", spec=False, memory=False))
    assert bare["decode_classes"] == [] and bare["spec_classes"] == []
