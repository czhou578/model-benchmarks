"""Tests for the spec comparison: the flags of each variant, and the per-class speed-up."""

from __future__ import annotations

import argparse
import json

import core_runner
from benchmarks.decode import compare_class_transcripts, compare_spec_class_results

BASE = ["vllm", "serve", "m", "--port", "8000"]


class _FakeServer:
    def __init__(self, command: list[str]) -> None:
        self.command = command

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def check_running(self) -> None:
        pass

    def save_metadata(self, path) -> None:
        pass


def test_strip_spec_flags_removes_every_form():
    command = [*BASE, "--speculative-config", "{}", "-sc={}", "--spec-tokens", "3",
               "--speculative-config.method", "mtp", "--async-scheduling"]
    kept, removed = core_runner.strip_spec_flags(command)
    assert kept == [*BASE, "--async-scheduling"]
    assert removed == ["--speculative-config", "{}", "-sc={}", "--spec-tokens", "3",
                       "--speculative-config.method", "mtp"]
    assert core_runner.strip_spec_flags(BASE) == (BASE, [])


def test_speculative_config_arg_sends_json_for_a_mapping():
    value = {"method": "mtp", "num_speculative_tokens": 3}
    assert json.loads(core_runner.speculative_config_arg(value)) == value
    text = '{"method":"mtp","num_speculative_tokens":3}'
    assert core_runner.speculative_config_arg(text) == text


def test_disabled_variant_has_no_spec_flag(tmp_path, monkeypatch):
    commands: dict[str, list[str]] = {}

    def fake_server(cfg, run_dir, log_name="vllm.log", command=None):
        commands[log_name] = command
        return _FakeServer(command)

    monkeypatch.setattr(core_runner, "make_managed_server", fake_server)
    monkeypatch.setattr(core_runner, "make_client", lambda cfg: object())
    monkeypatch.setattr(core_runner, "wait_for_endpoint", lambda *args: None)
    monkeypatch.setattr(core_runner, "run_decode_speed", lambda client, lengths: {})
    monkeypatch.setattr(core_runner, "run_decode_classes", lambda client, **kw: _classes({}))

    cfg ={"speculative_config": {"method": "mtp", "num_speculative_tokens": 3}, "decode_lengths": [512]}
    run = core_runner.Run(cfg=cfg, args=argparse.Namespace(), run_dir=tmp_path,
                          summary={"server_mode": "managed"},
                          server=_FakeServer([*BASE, "--speculative-config", '{"method":"ngram"}']))
    core_runner.step_spec_comparison(run)

    enabled = commands["vllm_spec_enabled.log"]
    assert enabled == [*BASE, "--speculative-config", '{"method": "mtp", "num_speculative_tokens": 3}']
    assert commands["vllm_spec_disabled.log"] == BASE
    removed = run.summary["spec_comparison"]["config"]["removed_server_flags"]
    assert removed == ["--speculative-config", '{"method":"ngram"}']


def _classes(medians: dict[str, float | None]) -> dict:
    """Return a result of run_decode_classes with the given medians."""
    return {"config": {"answer_tokens": 256}, "per_class": {
        name: {"n_success": 3 if tps else 0, "tok_per_sec_median": tps,
               "per_request": [{"prompt_index": 0, "repeat": 0, "tok_per_sec": tps, "output_text": "def f():"}]}
        for name, tps in medians.items()}}


def _texts(rows: dict[tuple[int, int], str | None]) -> dict:
    return {"per_class": {"code": {"per_request": [
        {"prompt_index": i, "repeat": r, "output_text": text} for (i, r), text in rows.items()]}}}


def test_compare_class_transcripts_counts_identical_texts():
    spec = _texts({(0, 0): "think. def f(): return 1", (1, 0): "think. x = 1", (2, 0): "abc", (0, 1): None})
    plain = _texts({(0, 0): "think. def f(): ret", (1, 0): "think. x = 2", (2, 0): None, (0, 1): "abc"})
    result = compare_class_transcripts(spec, plain)
    # (0, 0): the shorter text is the start of the longer text. (1, 0) differs at character 11.
    # A request without text in one variant is not compared.
    assert result["per_class"] == {"code": {"compared": 2, "identical": 1}}
    assert (result["compared"], result["identical"]) == (2, 1)
    assert result["differences"] == [{"class": "code", "prompt_index": 1, "repeat": 0, "common_chars": 11,
                                      "spec_enabled_chars": 12, "spec_disabled_chars": 12}]
    # Repeat 1 of prompt 0 has no text in the first variant. In the second variant it differs from repeat 0.
    assert result["repeat_check"] == {"spec_enabled": {"compared": 0, "identical": 0},
                                      "spec_disabled": {"compared": 1, "identical": 0}}
    same = _texts({(0, 0): "abc def", (0, 1): "abc", (0, 2): "abd"})
    assert compare_class_transcripts(same, same)["repeat_check"]["spec_enabled"] == {"compared": 2, "identical": 1}
    assert compare_class_transcripts({}, {})["compared"] == 0


def test_compare_spec_class_results_gives_speedup_and_range():
    result = compare_spec_class_results(_classes({"prose": 62.7, "code": 89.0, "chat": 56.1}),
                                        _classes({"prose": 42.6, "code": 42.6, "chat": 42.7}))
    code = result["per_class"]["code"]
    assert code == {"spec_enabled_tok_per_sec_median": 89.0, "spec_disabled_tok_per_sec_median": 42.6,
                    "speedup": 2.089, "tok_s_improvement_pct": 108.92}
    assert result["speedup_range"] == {"speedup_min": 1.314, "speedup_max": 2.089,
                                       "min_class": "chat", "max_class": "code"}


def test_compare_spec_class_results_handles_null_and_missing_class():
    result = compare_spec_class_results(_classes({"prose": None, "code": 80.0}),
                                        _classes({"prose": 40.0, "code": 40.0, "json": 40.0}))
    assert list(result["per_class"]) == ["prose", "code", "json"]
    assert result["per_class"]["prose"]["speedup"] is None
    assert result["per_class"]["prose"]["tok_s_improvement_pct"] is None
    assert result["per_class"]["json"]["spec_enabled_tok_per_sec_median"] is None
    assert result["per_class"]["json"]["speedup"] is None
    assert result["speedup_range"]["min_class"] == result["speedup_range"]["max_class"] == "code"
    empty = compare_spec_class_results({}, {"per_class": None})
    assert empty == {"per_class": {}, "speedup_range": {
        "speedup_min": None, "speedup_max": None, "min_class": None, "max_class": None}}


def _run_step(tmp_path, monkeypatch, args: argparse.Namespace, fail_label: str | None = None):
    """Run the step with fakes. Return the run and the (server, kwargs) of each class call."""
    servers: list[_FakeServer] = []
    calls: list[tuple] = []

    def fake_server(cfg, run_dir, log_name="vllm.log", command=None):
        servers.append(_FakeServer(command))
        return servers[-1]

    def fake_classes(client, **kwargs):
        calls.append((servers[-1], kwargs))
        if servers[-1] is servers[0] and fail_label == "spec_enabled":
            raise RuntimeError("server died")
        return _classes({"code": 80.0 if len(servers) == 1 else 40.0})

    monkeypatch.setattr(core_runner, "make_managed_server", fake_server)
    monkeypatch.setattr(core_runner, "make_client", lambda cfg: object())
    monkeypatch.setattr(core_runner, "wait_for_endpoint", lambda *a: None)
    monkeypatch.setattr(core_runner, "run_decode_speed",
                        lambda client, lengths: {"512": {"tok_per_sec_avg": 40.0, "ttft_s": 0.1}})
    monkeypatch.setattr(core_runner, "run_decode_classes", fake_classes)
    cfg = {"speculative_config": {"method": "mtp"}, "decode_lengths": [512],
           "decode_class_answer_tokens": 128, "decode_class_repeats": 2}
    run = core_runner.Run(cfg=cfg, args=args, run_dir=tmp_path,
                          summary={"server_mode": "managed"}, server=_FakeServer(BASE))
    core_runner.step_spec_comparison(run)
    return run, servers, calls


def test_step_runs_classes_once_per_variant_on_the_same_server(tmp_path, monkeypatch):
    run, servers, calls = _run_step(tmp_path, monkeypatch, argparse.Namespace())
    assert len(servers) == 2
    assert [server for server, _ in calls] == servers
    assert all(kwargs == {"answer_tokens": 128, "reasoning_max_tokens": 4096, "repeats": 2, "keep_text": True}
               for _, kwargs in calls)
    for name in ("spec_enabled", "spec_disabled", "spec_comparison", "spec_enabled_classes",
                 "spec_disabled_classes"):
        assert (tmp_path / f"{name}.json").exists()
    summary = run.summary["spec_comparison"]
    assert set(summary) == {"config", "spec_enabled", "spec_disabled", "delta", "by_class"}
    assert summary["delta"]["512"] == {"tok_s_improvement_pct": 0.0, "ttft_change_pct": 0.0}
    by_class = summary["by_class"]
    assert by_class["status"] == "completed"
    assert by_class["config"] == {"answer_tokens": 128, "reasoning_max_tokens": 4096, "repeats": 2}
    assert by_class["per_class"]["code"]["speedup"] == 2.0
    assert "per_request" not in json.dumps(by_class)
    none = {"compared": 0, "identical": 0}
    assert by_class["transcripts"] == {"compared": 1, "identical": 1, "per_class": {"code": {"compared": 1, "identical": 1}},
                                       "differences": [], "repeat_check": {"spec_enabled": none, "spec_disabled": none}}
    # The full text is for the comparison only. The saved class files do not hold it.
    assert "output_text" not in (tmp_path / "spec_enabled_classes.json").read_text()
    saved = json.loads((tmp_path / "spec_comparison.json").read_text())
    assert saved["by_class"] == by_class


def test_skip_flag_leaves_the_class_part_out(tmp_path, monkeypatch):
    run, _, calls = _run_step(tmp_path, monkeypatch, argparse.Namespace(skip_decode_classes=True))
    assert calls == []
    assert "by_class" not in run.summary["spec_comparison"]
    assert set(run.summary["spec_comparison"]) == {"config", "spec_enabled", "spec_disabled", "delta"}
    assert not (tmp_path / "spec_enabled_classes.json").exists()


def test_failed_class_run_keeps_the_length_comparison(tmp_path, monkeypatch):
    run, _, calls = _run_step(tmp_path, monkeypatch, argparse.Namespace(), fail_label="spec_enabled")
    assert len(calls) == 2
    summary = run.summary["spec_comparison"]
    assert summary["delta"]["512"]["tok_s_improvement_pct"] == 0.0
    assert summary["by_class"] == {"status": "failed", "config": {"answer_tokens": 128, "reasoning_max_tokens": 4096, "repeats": 2},
                                   "errors": {"spec_enabled": "RuntimeError: server died"}}
    assert not (tmp_path / "spec_enabled_classes.json").exists()
    assert (tmp_path / "spec_disabled_classes.json").exists()
