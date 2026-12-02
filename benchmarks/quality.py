"""Answer quality: GSM8K at a token cap, with one retry at a higher cap. Output: quality.json (docs/methodology.md)."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import requests

from harness.client import ModelClient

BENCHMARK_VERSION = 1
SET_SIZE = {"gsm8k": 300}
MAX_TOKENS = {"gsm8k": 2048}
# The test file of github.com/openai/grade-school-math (MIT license), pinned to one commit.
GSM8K_URL = ("https://raw.githubusercontent.com/openai/grade-school-math/"
             "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl")
GSM8K_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
CACHE_ENV = "MODEL_BENCHMARKS_CACHE"
GSM8K_PROMPT = ("Solve the math word problem below. Reason step by step. On the last line, write the final "
                'answer as "Answer: <number>", with the number only and no units.\n\nProblem: {question}')
# A number with optional thousands commas and decimals, after an optional "$". A minus sign
# counts only without a word character or a closing bracket directly before it: "3-4" gives 4.
NUMBER = re.compile(r"(?:(?<![\w)\]])(?P<minus>[-\u2212])\s*)?(?:\$\s*(?P<minus2>[-\u2212])?\s*)?"
                    r"(?P<digits>[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)")


@dataclass
class Item:  # *check* takes the final answer text and returns the verdict and the parsed answer.
    id: str
    prompt: str
    expected: Any
    check: Callable[[str], tuple[bool, Any]]


def extract_number(text: str) -> Decimal | None:
    """Return the last number in *text*, or None. "1,000" is 1000, "18.0" equals 18, and "18." is 18."""
    *_, match = [None, *NUMBER.finditer(text)]
    if match is None:
        return None
    return Decimal(match["digits"].replace(",", "")) * (-1 if match["minus"] or match["minus2"] else 1)


def number_text(value: Decimal | None) -> str | None:
    """Return *value* as plain text without trailing zeros, for the JSON record."""
    return None if value is None else format(value.normalize(), "f")


def _check_number(expected: Decimal | None, text: str) -> tuple[bool, str | None]:
    return extract_number(text) == expected, number_text(extract_number(text))


def load_gsm8k(cache_dir: Path, limit: int) -> list[Item]:
    """Return the first *limit* GSM8K test problems. Download the file once, and check its SHA-256."""
    path = cache_dir / "gsm8k" / "test.jsonl"
    data = path.read_bytes() if path.exists() else b""
    if hashlib.sha256(data).hexdigest() != GSM8K_SHA256:
        response = requests.get(GSM8K_URL, timeout=60)
        response.raise_for_status()
        data = response.content
        digest = hashlib.sha256(data).hexdigest()
        if digest != GSM8K_SHA256:
            raise ValueError(f"GSM8K checksum mismatch: got {digest}, expected {GSM8K_SHA256} from {GSM8K_URL}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    items = []
    for index, line in enumerate(data.decode("utf-8").splitlines()[:limit]):
        problem = json.loads(line)
        expected = extract_number(problem["answer"].rsplit("####", 1)[1])  # The answer ends with "#### <number>".
        items.append(Item(f"gsm8k-{index}", GSM8K_PROMPT.format(question=problem["question"]), number_text(expected),
                          functools.partial(_check_number, expected)))
    return items


def _ask(client: ModelClient, item: Item, max_tokens: int) -> dict[str, Any]:
    """Send one request. Check the answer text after ``</think>``. A cut answer fails, also when it matches."""
    gen = client.generate(item.prompt, max_tokens=max_tokens, temperature=0.0)
    text = gen.answer_text.rsplit("</think>", 1)[-1]
    passed, got = item.check(text)
    return {"passed": passed and gen.finish_reason != "length", "got": got, "finish_reason": gen.finish_reason,
            "output_tokens": gen.output_tokens, "answer_tail": text[-200:]}


def _run_item(client: ModelClient, item: Item, max_tokens: int, retry_max_tokens: int) -> dict[str, Any]:
    """Return the record of one item. An error fails the item, and the set goes on."""
    row: dict[str, Any] = {"id": item.id, "expected": item.expected}
    try:
        row.update(_ask(client, item, max_tokens))
    except Exception as e:
        return {**row, "passed": False, "error": f"{type(e).__name__}: {e}"}
    if row["finish_reason"] == "length" and retry_max_tokens > max_tokens:
        try:
            row["retry"] = _ask(client, item, retry_max_tokens)
        except Exception as e:
            row["retry"] = {"passed": False, "error": f"{type(e).__name__}: {e}"}
    return row


def counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the counts of a set. A completed retry ends with a ``finish_reason`` other than ``length``."""
    completed = [r["retry"] for r in rows if r.get("retry", {}).get("finish_reason") not in (None, "length")]
    passed = sum(r["passed"] for r in rows)
    return {"total": len(rows), "passed": passed, "pass_rate": round(passed / len(rows), 4) if rows else None,
            "errors": sum("error" in r for r in rows), "at_cap": sum(r.get("finish_reason") == "length" for r in rows),
            "retry_completed": len(completed), "retry_passed": sum(r["passed"] for r in completed)}


def run_quality(client: ModelClient, sets: list[str] | None = None, concurrency: int = 8,
                retry_max_tokens: int = 8192, max_tokens: dict[str, int] | None = None,
                limit: int | None = None, cache_dir: str | None = None, gpu_monitor: Any = None) -> dict[str, Any]:
    """Run each set (at most *limit* items) with *concurrency* workers. A failed set does not stop the next set."""
    sets, caps = list(sets or MAX_TOKENS), {**MAX_TOKENS, **(max_tokens or {})}
    cache = Path(cache_dir or os.environ.get(CACHE_ENV) or Path.home() / ".cache" / "model-benchmarks").expanduser()
    config: dict[str, Any] = {"benchmark_version": BENCHMARK_VERSION, "sets": sets, "concurrency": concurrency,
                              "limit": limit, "retry_max_tokens": retry_max_tokens, "temperature": 0.0,
                              "start_time": datetime.now(timezone.utc).isoformat()}
    results: dict[str, Any] = {}
    for name in sets:
        start = time.time()
        if gpu_monitor is not None:
            gpu_monitor.start_window(f"quality_{name}")
        try:
            if name != "gsm8k":
                raise ValueError(f"unknown quality set: {name}")
            items = load_gsm8k(cache, min(SET_SIZE[name], limit or SET_SIZE[name]))
            source = {"source": GSM8K_URL, "sha256": GSM8K_SHA256, "max_tokens": caps[name]}
            run = functools.partial(_run_item, client, max_tokens=caps[name], retry_max_tokens=retry_max_tokens)
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                rows = list(pool.map(run, items))
            entry: dict[str, Any] = {"status": "completed", "config": source, **counts(rows), "per_item": rows}
        except Exception as e:
            entry = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        entry["elapsed_s"] = round(time.time() - start, 1)
        if gpu_monitor is not None:
            entry["gpu"] = gpu_monitor.stop_window(f"quality_{name}")
        results[name] = entry
    config["end_time"] = datetime.now(timezone.utc).isoformat()
    return {"status": "completed", "config": config, "sets": results}


def summary_entry(result: dict[str, Any]) -> dict[str, Any]:
    """Return the status and the counts of each set, for summary.json."""
    keys = ("status", "passed", "total", "at_cap", "retry_completed", "retry_passed", "errors", "error")
    return {"status": result.get("status"), "sets": {n: {k: e[k] for k in keys if k in e} for n, e in result["sets"].items()}}
