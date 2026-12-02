"""The setup record of a run: the model identity, the server limits, and the host memory.

Each lookup gives None when its data is not available. The server can run in
another Python, in a container, or on a path that the runner cannot see."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import requests

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf", ".pt", ".pth")
_LABEL = re.compile(r'(\w+)="([^"]*)"')
_SNAPSHOT = re.compile(r"models--([^/]+)/snapshots/([^/]+)$")
# Each server limit: the server page and the field in it, and the flag of the
# server command. A value that the server reports comes before the flag value.
LIMITS: dict[str, tuple[str | None, str | None, str | None]] = {
    "max_model_len": ("/v1/models", "max_model_len", "--max-model-len"),
    "max_num_seqs": (None, None, "--max-num-seqs"),
    "kv_cache_memory_bytes": ("/metrics", "kv_cache_memory_bytes", "--kv-cache-memory-bytes"),
    "kv_cache_tokens": ("/metrics", "kv_cache_size_tokens", None),
    "kv_cache_dtype": ("/metrics", "cache_dtype", "--kv-cache-dtype"),
    "gpu_memory_utilization": ("/metrics", "gpu_memory_utilization", "--gpu-memory-utilization"),
    "dtype": (None, None, "--dtype"),
    "quantization": (None, None, "--quantization"),
}


# The server flags that set the thinking mode of the model. vLLM reports none of them.
REASONING_FLAGS = {
    "reasoning_parser": "--reasoning-parser",
    "default_chat_template_kwargs": "--default-chat-template-kwargs",
    "chat_template": "--chat-template",
    "generation_config": "--generation-config",
}


def option_value(command: list[str] | None, flag: str) -> str | None:
    """Return the value of *flag* (``--flag value`` or ``--flag=value``). The last one wins."""
    args, value = command or [], None
    for i, arg in enumerate(args):
        if arg == flag and i + 1 < len(args):
            value = args[i + 1]
        elif arg.startswith(flag + "="):
            value = arg.split("=", 1)[1]
    return value


def _number(text: Any) -> Any:
    """Return *text* as an int or a float when it is a plain number. Return other values as they are."""
    if not isinstance(text, str):
        return text
    for kind in (int, float):
        with contextlib.suppress(TypeError, ValueError):
            return kind(text)
    return None if text == "None" else text


def _get(base_url: str, path: str, headers: Mapping[str, str] | None) -> requests.Response | None:
    try:
        r = requests.get(f"{base_url.rstrip('/')}{path}", headers=dict(headers or {}), timeout=5.0)
    except Exception:
        return None
    return r if r.status_code == 200 else None


def cache_config_labels(metrics_text: str) -> dict[str, str]:
    """Return the labels of the first ``vllm:cache_config_info`` line in a /metrics text."""
    for line in metrics_text.splitlines():
        if line.startswith("vllm:cache_config_info{"):
            return dict(_LABEL.findall(line))
    return {}


def hub_dir() -> Path:
    """Return the Hugging Face hub cache dir of the runner (HF_HUB_CACHE, HF_HOME, or the default)."""
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    return Path(os.environ.get("HF_HUB_CACHE") or home / "hub")


def weights_fingerprint(model_dir: Path) -> str | None:
    """Return a SHA-256 of ``config.json`` and the weight files in *model_dir*, or None.

    It reads no weight data. A symlink (HF cache) gives its blob name, which is a content
    hash. A plain ``config.json`` gives the hash of its content, a weight file its size."""
    try:
        lines = []
        for path in sorted(model_dir.iterdir()):
            if path.name != "config.json" and not path.name.endswith(WEIGHT_SUFFIXES):
                continue
            if path.is_symlink():
                lines.append(f"{path.name} blob:{os.path.basename(os.readlink(path))}")
            elif path.name == "config.json":
                lines.append(f"{path.name} sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}")
            else:
                lines.append(f"{path.name} size:{path.stat().st_size}")
    except OSError:
        return None
    return hashlib.sha256("\n".join(lines).encode()).hexdigest() if lines else None


def model_identity(root: str | None, revision: str | None = None, hub: Path | None = None) -> dict[str, Any]:
    """Return the identity of the model that the server loaded from *root*.

    For a local path, ``root`` holds only the folder name, so the record holds
    no home directory path. *revision* is the ``--revision`` flag."""
    out: dict[str, Any] = {"root": root, "source": None, "revision": None, "fingerprint": None}
    if not isinstance(root, str) or not root:
        return out
    snapshot = None
    hub = hub or hub_dir()
    match = _SNAPSHOT.search(root.rstrip("/"))
    if match:
        # A container path is not visible here: look up the same snapshot in the local cache.
        out.update(root=match.group(1).replace("--", "/"), source="hf_cache", revision=match.group(2))
        snapshot = Path(root)
        if not os.path.isdir(snapshot):
            snapshot = hub / f"models--{match.group(1)}" / "snapshots" / match.group(2)
    elif os.path.isabs(root):
        out.update(root=Path(root).name, source="local_path")
        snapshot = Path(root)
    else:
        repo = hub / f"models--{root.replace('/', '--')}"
        ref = revision or "main"
        commit: str | None = ref if os.path.isdir(repo / "snapshots" / ref) else None
        if commit is None:
            with contextlib.suppress(OSError):
                commit = (repo / "refs" / ref).read_text().strip() or None
        if commit and os.path.isdir(repo / "snapshots" / commit):
            out.update(source="hf_cache", revision=commit)
            snapshot = repo / "snapshots" / commit
    if snapshot is not None and os.path.isdir(snapshot):
        out["fingerprint"] = weights_fingerprint(snapshot)
    return out


def server_setup(base_url: str, headers: Mapping[str, str] | None, model_name: str | None,
                 command: list[str] | None, hub: Path | None = None) -> dict[str, Any]:
    """Return the ``model``, ``server_limits``, and ``reasoning_setup`` blocks of environment.json.

    ``server_limits.source`` names the source of each value (see LIMITS).
    ``reasoning_setup`` holds the flags of the server command that set the
    thinking mode. Without a command (external mode), it is None."""
    entries: list[Any] = []
    r = _get(base_url, "/v1/models", headers)
    with contextlib.suppress(ValueError, AttributeError, TypeError):
        entries = [e for e in r.json().get("data", []) if isinstance(e, dict)] if r else []
    entry = next((e for e in entries if e.get("id") == model_name), entries[0] if entries else {})
    m = _get(base_url, "/metrics", headers)
    pages: dict[str | None, Mapping[str, Any]] = {
        "/v1/models": entry, "/metrics": cache_config_labels(m.text) if m else {}}

    model = {"id": entry.get("id"),
             **model_identity(entry.get("root"), option_value(command, "--revision"), hub)}
    limits: dict[str, Any] = {}
    source: dict[str, str | None] = {}
    for key, (page, field, flag) in LIMITS.items():
        value = _number(pages.get(page, {}).get(field or ""))
        source[key] = page if value is not None else None
        if value is None and flag:
            value = _number(option_value(command, flag))
            source[key] = "command" if value is not None else None
        limits[key] = value
    reasoning = {key: option_value(command, flag) for key, flag in REASONING_FLAGS.items()} if command else None
    return {"model": model, "server_limits": {**limits, "source": source}, "reasoning_setup": reasoning}


def memory_point(meminfo_text: str | None = None) -> dict[str, int] | None:
    """Return the available memory, the swap size, and the swap used from /proc/meminfo, or None."""
    try:
        text = Path("/proc/meminfo").read_text() if meminfo_text is None else meminfo_text
        rows = (line.partition(":") for line in text.splitlines())
        kib = {key.strip(): int(rest.split()[0]) for key, _, rest in rows if rest.split()}
        return {"mem_available_kib": kib["MemAvailable"], "swap_total_kib": kib["SwapTotal"],
                "swap_used_kib": kib["SwapTotal"] - kib["SwapFree"]}
    except (OSError, KeyError, ValueError):
        return None


def memory_change(start: dict[str, int] | None, end: dict[str, int] | None) -> dict[str, Any]:
    """Return the ``memory`` block of summary.json: both points and the change of swap used."""
    delta = end["swap_used_kib"] - start["swap_used_kib"] if start and end else None
    return {"start": start, "end": end, "swap_used_delta_kib": delta}
