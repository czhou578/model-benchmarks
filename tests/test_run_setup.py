"""Tests for harness/run_setup.py with a fake HF cache, a fake server, and a fake /proc/meminfo."""

from __future__ import annotations

from harness import run_setup as rs

COMMIT = "a" * 40
METRICS = ('vllm:cache_config_info{block_size="16",cache_dtype="fp8_e4m3",gpu_memory_utilization="0.5",'
           'kv_cache_memory_bytes="2000000000",kv_cache_size_tokens="99000"} 1.0\n')


def _fake_hub(tmp_path, blob="b" * 64):
    """Make models--acme--tiny-7b with refs/main and one snapshot of symlinks into blobs/."""
    repo = tmp_path / "hub" / "models--acme--tiny-7b"
    snap = repo / "snapshots" / COMMIT
    for d in (repo / "refs", repo / "blobs", snap):
        d.mkdir(parents=True)
    (repo / "refs" / "main").write_text(COMMIT + "\n")
    (repo / "blobs" / blob).write_bytes(b"weights")
    (snap / "model.safetensors").symlink_to(f"../../blobs/{blob}")
    (snap / "config.json").symlink_to("../../blobs/" + "c" * 40)
    (snap / "README.md").symlink_to("../../blobs/" + "e" * 40)
    return tmp_path / "hub", snap


class _Response:
    status_code = 200

    def __init__(self, body):
        self.body, self.text = body, body if isinstance(body, str) else ""

    def json(self):
        return self.body


def _fake_server(monkeypatch, models, metrics=METRICS):
    pages = {"/v1/models": models, "/metrics": metrics}
    monkeypatch.setattr(rs.requests, "get", lambda url, **kw: _Response(pages[url[len("http://h:9"):]]))


def test_repo_id_uses_refs_main_and_the_blob_names(tmp_path):
    hub, snap = _fake_hub(tmp_path)
    first = rs.model_identity("acme/tiny-7b", hub=hub)
    assert first["source"] == "hf_cache" and first["revision"] == COMMIT and len(first["fingerprint"]) == 64
    # The blob name goes into the fingerprint, the blob content does not.
    (hub / "models--acme--tiny-7b" / "blobs" / ("b" * 64)).write_bytes(b"other")
    assert rs.model_identity("acme/tiny-7b", hub=hub) == first
    assert rs.model_identity("acme/tiny-7b", hub=_fake_hub(tmp_path / "x", blob="d" * 64)[0]) != first
    # A snapshot path, also one inside a container, gives the same record.
    assert rs.model_identity(str(snap), hub=hub) == first
    assert rs.model_identity(f"/root/.cache/huggingface/hub/models--acme--tiny-7b/snapshots/{COMMIT}", hub=hub) == first


def test_local_path_keeps_the_folder_name_and_hashes_config(tmp_path):
    model = tmp_path / "work" / "my-finetune"
    model.mkdir(parents=True)
    (model / "config.json").write_text('{"a": 1}')
    (model / "model-00001-of-00001.safetensors").write_bytes(b"x" * 10)
    first = rs.model_identity(str(model), hub=tmp_path)
    assert first["root"] == "my-finetune" and first["source"] == "local_path" and first["fingerprint"]
    (model / "config.json").write_text('{"a": 2}')
    assert rs.model_identity(str(model), hub=tmp_path)["fingerprint"] != first["fingerprint"]


def test_unknown_model_and_missing_path_give_null(tmp_path):
    assert rs.model_identity("acme/not-cached", hub=tmp_path)["revision"] is None
    gone = rs.model_identity("/srv/models/gone", hub=tmp_path)
    assert gone == {"root": "gone", "source": "local_path", "revision": None, "fingerprint": None}
    assert rs.model_identity(None, hub=tmp_path)["fingerprint"] is None


def test_server_values_come_before_command_flags(tmp_path, monkeypatch):
    hub, _ = _fake_hub(tmp_path)
    _fake_server(monkeypatch, {"data": [{"id": "x"}, {"id": "tiny", "root": "acme/tiny-7b", "max_model_len": 32768}]})
    command = ["vllm", "serve", "acme/tiny-7b", "--max-model-len", "65536", "--max-num-seqs", "4",
               "--kv-cache-memory-bytes", "16G", "--kv-cache-dtype", "fp8", "--quantization", "fp4"]
    setup = rs.server_setup("http://h:9", None, "tiny", command, hub=hub)
    assert setup["model"]["id"] == "tiny" and setup["model"]["revision"] == COMMIT
    limits = setup["server_limits"]
    assert limits["max_model_len"] == 32768 and limits["source"]["max_model_len"] == "/v1/models"
    assert limits["kv_cache_memory_bytes"] == 2_000_000_000 and limits["kv_cache_dtype"] == "fp8_e4m3"
    assert limits["gpu_memory_utilization"] == 0.5 and limits["kv_cache_tokens"] == 99000
    assert limits["max_num_seqs"] == 4 and limits["source"]["max_num_seqs"] == "command"
    assert limits["quantization"] == "fp4" and limits["dtype"] is None and limits["source"]["dtype"] is None
    # The command has no flag that sets the thinking mode: each field is None.
    assert setup["reasoning_setup"] == dict.fromkeys(rs.REASONING_FLAGS)
    thinking = [*command, "--reasoning-parser", "qwen3", "--default-chat-template-kwargs={\"enable_thinking\": false}"]
    assert rs.server_setup("http://h:9", None, "tiny", thinking, hub=hub)["reasoning_setup"] == {
        "reasoning_parser": "qwen3", "default_chat_template_kwargs": '{"enable_thinking": false}',
        "chat_template": None, "generation_config": None}
    assert rs.option_value(["--dtype", "auto", "--dtype=bf16"], "--dtype") == "bf16"
    assert rs.option_value(["--dtype"], "--dtype") is None


def test_external_mode_without_metrics_and_without_server(tmp_path, monkeypatch):
    _fake_server(monkeypatch, {"data": [{"id": "tiny", "max_model_len": 8192}]}, metrics="")
    limits = rs.server_setup("http://h:9", None, "tiny", None, hub=tmp_path)["server_limits"]
    assert limits["max_model_len"] == 8192
    assert all(v is None for k, v in limits.items() if k not in ("max_model_len", "source"))
    monkeypatch.setattr(rs.requests, "get", lambda url, **kw: (_ for _ in ()).throw(OSError("refused")))
    setup = rs.server_setup("http://h:9", None, "tiny", None, hub=tmp_path)
    assert setup["model"]["id"] is None and setup["server_limits"]["max_model_len"] is None
    assert setup["reasoning_setup"] is None  # external mode: no server command


def test_memory_points_and_swap_change():
    start = rs.memory_point("MemTotal: 1000 kB\nMemAvailable: 800 kB\nSwapTotal: 500 kB\nSwapFree: 500 kB\n")
    end = rs.memory_point("MemAvailable:  300 kB\nSwapTotal: 500 kB\nSwapFree: 380 kB\n")
    assert start == {"mem_available_kib": 800, "swap_total_kib": 500, "swap_used_kib": 0}
    assert rs.memory_change(start, end)["swap_used_delta_kib"] == 120
    assert rs.memory_point("MemTotal: 1000 kB\n") is None
    assert rs.memory_change(start, None) == {"start": start, "end": None, "swap_used_delta_kib": None}
