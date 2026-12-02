"""Tests for the step order and the run-dir files of core_runner.main().

Fake benchmark functions replace the real ones. No server, no GPU.
"""

from __future__ import annotations

import json
import sys

import pytest
import yaml

import benchmarks.architecture_flops
import benchmarks.concurrency
import benchmarks.decode
import benchmarks.decode_classes
import benchmarks.latency
import benchmarks.mixed_load
import benchmarks.prefill
import benchmarks.prefix_cache
import benchmarks.quality
import benchmarks.reasoning
import benchmarks.tool_calling
import benchmarks.ttft_breakdown
import core_runner
from harness.provenance import SCHEMA_VERSION

ALL_STEPS = [
    "latency", "deep_context", "ttft_breakdown", "decode", "decode_classes", "reasoning",
    "concurrency", "mixed_load", "prefill_scaling", "prefix_cache", "flops_analysis", "tool_calling",
    "quality",
]


class _FakeMonitor:
    idle_records = 0

    def __init__(self, run_dir, interval_s=1.0):
        self.samples = []

    def start(self):
        pass

    def start_idle(self):
        pass

    def record_idle(self):
        _FakeMonitor.idle_records += 1

    def stop(self):
        return {"samples": 0}


class _FakeClient:
    base_url = "http://127.0.0.1:1"

    def wait_until_ready(self, **kwargs):
        pass


def _patch(monkeypatch, module, name, fn):
    """Patch *name* in its module and in core_runner, wherever core_runner reads it."""
    monkeypatch.setattr(module, name, fn)
    if hasattr(core_runner, name):
        monkeypatch.setattr(core_runner, name, fn)


def _run_main(tmp_path, monkeypatch, *flags, tool_calling_error=None, extra_cfg=None, seen=None):
    calls: list[str] = []
    _FakeMonitor.idle_records = 0

    def fake(step, result):
        def run(*args, **kwargs):
            calls.append(step)
            if seen is not None:
                seen[step] = kwargs
            return result
        return run

    def fake_tool_calling(*args, **kwargs):
        calls.append("tool_calling")
        if tool_calling_error:
            raise tool_calling_error
        return {"composite_score": 1.0, "total_correct": 1, "total_tasks": 1}

    monkeypatch.setattr(core_runner, "make_client", lambda cfg: _FakeClient())
    monkeypatch.setattr(core_runner, "GpuMonitor", _FakeMonitor)
    monkeypatch.setattr(core_runner, "collect_environment", lambda: {"gpu_name": "fake"})
    monkeypatch.setattr(core_runner, "fetch_server_version", lambda *args: "0.33.0")
    monkeypatch.setattr(core_runner, "server_setup", lambda *args: {
        "model": {"id": "m"}, "server_limits": {}, "reasoning_setup": {"reasoning_parser": "qwen3"}})
    monkeypatch.setattr(core_runner.time, "sleep", lambda s: None)
    _patch(monkeypatch, benchmarks.latency, "run_latency_sweep", fake("latency", {}))
    _patch(monkeypatch, benchmarks.latency, "run_deep_context", fake("deep_context", {}))
    _patch(monkeypatch, benchmarks.ttft_breakdown, "run_ttft_breakdown", fake("ttft_breakdown", {}))
    _patch(monkeypatch, benchmarks.decode, "run_decode_speed", fake("decode", {}))
    _patch(monkeypatch, benchmarks.decode_classes, "run_decode_classes", fake("decode_classes", {
        "config": {}, "per_class": {"code": {"n_success": 1, "per_request": [{}]}}, "class_range": {}}))
    _patch(monkeypatch, benchmarks.reasoning, "run_reasoning_benchmark", fake("reasoning", {}))
    _patch(monkeypatch, benchmarks.concurrency, "run_concurrency_test", fake("concurrency", {}))
    _patch(monkeypatch, benchmarks.mixed_load, "run_mixed_load", fake("mixed_load", {"per_length": {}}))
    _patch(monkeypatch, benchmarks.prefill, "run_prefill_scaling", fake("prefill_scaling", {"per_length": {}}))
    _patch(monkeypatch, benchmarks.prefix_cache, "run_prefix_cache",
           fake("prefix_cache", {"status": "completed", "per_length": {}}))
    _patch(monkeypatch, benchmarks.architecture_flops, "run_flops_analysis",
           fake("flops_analysis", {"estimate_status": "unsupported"}))
    _patch(monkeypatch, benchmarks.tool_calling, "run_tool_calling_benchmark", fake_tool_calling)
    _patch(monkeypatch, benchmarks.quality, "run_quality", fake("quality", {"status": "completed", "sets": {
        "gsm8k": {"status": "completed", "passed": 1, "total": 1, "per_item": [{}]}}}))

    config = tmp_path / "model.yml"
    config.write_text(yaml.safe_dump({
        "name": "fake-model",
        "server": {"mode": "external"},
        "endpoint": {"base_url": "http://127.0.0.1:1"},
        "context_lengths": [32],
        **(extra_cfg or {}),
    }))
    results = tmp_path / "results"
    argv = ["core_runner.py", "--model", str(config), "--results-dir", str(results), *flags]
    monkeypatch.setattr(sys, "argv", argv)
    core_runner.main()
    (run_dir,) = (results / "fake-model").iterdir()
    summary = json.loads((run_dir / "summary.json").read_text())
    return calls, run_dir, summary


def test_main_runs_all_steps_in_order(tmp_path, monkeypatch):
    calls, run_dir, summary = _run_main(tmp_path, monkeypatch)
    assert calls == ALL_STEPS
    assert summary["status"] == "completed"
    assert summary["tool_calling"]["status"] == "completed"
    for step in ALL_STEPS:
        assert (run_dir / f"{step}.json").exists(), step
    for name in ("model_config.yml", "environment.json"):
        assert (run_dir / name).exists(), name


def test_skip_flags_leave_out_their_steps(tmp_path, monkeypatch):
    flags = ["--skip-latency", "--skip-ttft", "--skip-decode", "--skip-decode-classes", "--skip-reasoning",
             "--skip-concurrency", "--skip-mixed-load", "--skip-prefill", "--skip-prefix-cache"]
    calls, run_dir, summary = _run_main(tmp_path, monkeypatch, *flags)
    assert calls == ["deep_context", "flops_analysis", "tool_calling", "quality"]
    assert "latency" not in summary and "decode" not in summary and "decode_classes" not in summary
    assert not (run_dir / "decode_classes.json").exists()


def test_decode_classes_keys_and_short_summary(tmp_path, monkeypatch):
    seen: dict = {}
    _, run_dir, summary = _run_main(tmp_path, monkeypatch, seen=seen)
    assert seen["decode_classes"] == {"answer_tokens": 256, "reasoning_max_tokens": 4096, "repeats": 1}
    assert summary["decode_classes"]["per_class"]["code"] == {"n_success": 1}
    assert "per_request" in json.loads((run_dir / "decode_classes.json").read_text())["per_class"]["code"]

    (tmp_path / "custom").mkdir()
    extra = {"decode_class_answer_tokens": 128, "decode_class_reasoning_max_tokens": 512, "decode_class_repeats": 3}
    _run_main(tmp_path / "custom", monkeypatch, extra_cfg=extra, seen=seen)
    assert seen["decode_classes"] == {"answer_tokens": 128, "reasoning_max_tokens": 512, "repeats": 3}


def test_new_skip_flags_leave_out_their_steps(tmp_path, monkeypatch):
    flags = ["--skip-deep-context", "--skip-flops", "--skip-tool-calling"]
    calls, run_dir, summary = _run_main(tmp_path, monkeypatch, *flags)
    assert calls == [s for s in ALL_STEPS if s not in ("deep_context", "flops_analysis", "tool_calling")]
    for step in ("deep_context", "flops_analysis", "tool_calling"):
        assert step not in summary
        assert not (run_dir / f"{step}.json").exists()


def test_config_keys_set_deep_context_tokens_and_idle_baseline(tmp_path, monkeypatch):
    seen: dict = {}
    _run_main(tmp_path, monkeypatch, seen=seen)
    assert seen["deep_context"]["output_tokens"] == 256
    assert _FakeMonitor.idle_records == 5

    extra = {"deep_context_output_tokens": 16, "idle_baseline_s": 2.0, "monitor_interval_s": 0.5}
    (tmp_path / "custom").mkdir()
    _run_main(tmp_path / "custom", monkeypatch, extra_cfg=extra, seen=seen)
    assert seen["deep_context"]["output_tokens"] == 16
    assert _FakeMonitor.idle_records == 4


def test_zero_monitor_interval_fails_before_the_idle_baseline(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="monitor_interval_s"):
        _run_main(tmp_path, monkeypatch, extra_cfg={"monitor_interval_s": 0})


def test_tool_calling_failure_is_recorded_and_the_run_completes(tmp_path, monkeypatch):
    _, _, summary = _run_main(tmp_path, monkeypatch, tool_calling_error=RuntimeError("boom"))
    assert summary["status"] == "completed"
    assert summary["tool_calling"] == {"status": "failed", "error": "RuntimeError: boom"}


def test_quality_keys_slot_count_and_short_summary(tmp_path, monkeypatch):
    seen: dict = {}
    _, run_dir, summary = _run_main(tmp_path, monkeypatch, seen=seen)
    assert seen["quality"]["concurrency"] == 8 and summary["quality"]["sets"]["gsm8k"]["passed"] == 1
    assert seen["quality"]["extraction_mode"] == "response_format" and seen["quality"]["sets"] is None
    assert "per_item" in json.loads((run_dir / "quality.json").read_text())["sets"]["gsm8k"]
    (tmp_path / "slots").mkdir()
    cfg = {"server": {"mode": "external", "command": ["vllm", "--max-num-seqs=16"]}}
    _run_main(tmp_path / "slots", monkeypatch, extra_cfg=cfg, seen=seen)
    assert seen["quality"]["concurrency"] == 16 and core_runner.max_num_seqs(["--max-num-seqs"]) is None


def test_quality_failure_is_recorded_and_the_run_completes(tmp_path, monkeypatch):
    calls, _, summary = _run_main(tmp_path, monkeypatch, extra_cfg={"quality_concurrency": "x"})
    assert summary["status"] == "completed" and calls[-1] == "tool_calling"
    assert summary["quality"] == {"status": "failed", "error": "ValueError: invalid literal for int() with base 10: 'x'"}
    _, _, summary = _run_main(tmp_path / "results", monkeypatch, "--skip-quality")
    assert "quality" not in summary


def test_compare_spec_needs_managed_mode(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="managed server mode"):
        _run_main(tmp_path, monkeypatch, "--compare-spec")
    (run_dir,) = (tmp_path / "results" / "fake-model").iterdir()
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["status"] == "failed"


def test_summary_and_environment_record_the_provenance(tmp_path, monkeypatch):
    harness = {"schema_version": 3, "git_commit": "abc123", "git_dirty": False}
    monkeypatch.setattr(core_runner, "harness_provenance", lambda: harness)
    _, run_dir, summary = _run_main(tmp_path, monkeypatch, extra_cfg={"run_label": "prefill rerun"})
    assert summary["harness"] == harness
    assert summary["run_label"] == "prefill rerun"
    env = json.loads((run_dir / "environment.json").read_text())
    assert env["gpu_name"] == "fake" and env["vllm_server_version"] == "0.33.0"


def test_run_label_is_absent_when_not_set(tmp_path, monkeypatch):
    _, _, summary = _run_main(tmp_path, monkeypatch)
    assert "run_label" not in summary
    assert summary["harness"]["schema_version"] == SCHEMA_VERSION


def _fake_sandbox(seen, error=None):
    def run_sandbox(sandbox_cfg, **kwargs):
        seen.append(kwargs["label"])
        if error:
            raise error
        return {"exit_code": 0, "prefix_cache": {"hit_rate": 52.2}, "report": {"groups": []}}
    return run_sandbox


def test_only_sandbox_runs_only_the_sandbox_step(tmp_path, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(core_runner, "run_sandbox", _fake_sandbox(seen))
    calls, run_dir, summary = _run_main(tmp_path, monkeypatch, "--only-sandbox")
    assert calls == [] and seen == ["fake-model"] and (run_dir / "sandbox.json").exists()
    assert summary["sandbox"]["status"] == "completed" and summary["sandbox"]["prefix_cache_hit_rate"] == 52.2


def test_only_prefix_cache_runs_only_the_prefix_cache_step(tmp_path, monkeypatch):
    calls, run_dir, summary = _run_main(tmp_path, monkeypatch, "--only-prefix-cache")
    assert calls == ["prefix_cache"] and (run_dir / "prefix_cache.json").exists()
    assert summary["status"] == "completed" and "decode" not in summary


def test_sandbox_runs_last_and_a_failure_does_not_stop_the_run(tmp_path, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(core_runner, "run_sandbox", _fake_sandbox(seen, RuntimeError("no checkout")))
    calls, _, summary = _run_main(tmp_path, monkeypatch, "--sandbox")
    assert calls == ALL_STEPS and seen == ["fake-model"]
    assert summary["status"] == "completed"
    assert summary["sandbox"] == {"status": "failed", "error": "RuntimeError: no checkout"}


def test_environment_records_the_model_and_summary_records_memory(tmp_path, monkeypatch):
    points = iter([{"swap_used_kib": 10}, {"swap_used_kib": 25}])
    monkeypatch.setattr(core_runner, "memory_point", lambda: next(points))
    _, run_dir, summary = _run_main(tmp_path, monkeypatch)
    env = json.loads((run_dir / "environment.json").read_text())
    assert env["model"] == {"id": "m"} and env["server_limits"] == {}
    assert env["reasoning_setup"] == {"reasoning_parser": "qwen3"}
    assert env["gpu_name"] == "fake" and env["vllm_server_version"] == "0.33.0"
    assert summary["memory"]["swap_used_delta_kib"] == 15
