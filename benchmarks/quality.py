"""Answer quality: GSM8K and schema extraction at a token cap, with one retry at a higher cap.

Output file: quality.json. docs/methodology.md describes the method.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import random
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
SET_SIZE = {"gsm8k": 300, "extraction": 100}
MAX_TOKENS = {"gsm8k": 2048, "extraction": 512}
EXTRACTION_SEED = 20261202
EXTRACTION_MODES = ("response_format", "prompt")
EXTRACTION_PROMPT = ("Extract the facts of the text into one JSON object that matches the JSON schema. "
                     "Output only the JSON object.\n\nSchema: {schema}\n\nText: {text}")
# The fields of each record kind, with the schema description of each field.
FIELDS = {
    "person": {"name": "Full name", "age": "Age in years", "city": "City of residence",
               "member": "True if the person is a club member", "height_m": "Height in meters"},
    "order": {"order_id": "Order number", "customer": "Full name of the customer", "quantity": "Number of units",
              "unit_price": "Price of one unit in dollars", "express": "True for express shipping"},
    "event": {"title": "Event name", "date": "Date as YYYY-MM-DD", "venue": "City of the event",
              "attendees": "Expected number of attendees", "online": "True if the event is also streamed online"},
}
NAMES = (("Maria", "James", "Aiko", "Omar", "Lena", "Diego", "Priya", "Tomas", "Sofia", "Kwame"),
         ("Chen", "Okafor", "Novak", "Silva", "Berg", "Haddad", "Ito", "Moreau", "Patel", "Quinn"))
CITIES = ("Lisbon", "Osaka", "Denver", "Nairobi", "Krakow", "Toronto", "Perth", "Bergen", "Quito", "Tunis")
TITLES = ("Spring Gala", "Data Summit", "Jazz Night", "Book Fair", "Chess Open", "Film Week", "Robot Cup")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December")
JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}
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
    extra_body: dict[str, Any] | None = None  # Top-level request fields, for example ``response_format``.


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


def _record(rng: random.Random, kind: str) -> tuple[str, dict[str, Any]]:
    """Return the text and the values of one invented record of *kind*."""
    name, city = f"{rng.choice(NAMES[0])} {rng.choice(NAMES[1])}", rng.choice(CITIES)
    if kind == "person":
        v: dict[str, Any] = {"name": name, "age": rng.randint(18, 90), "city": city, "member": rng.random() < 0.5,
                             "height_m": round(rng.uniform(1.5, 2.0), 2)}
        return (f"{name} is {v['age']} years old and lives in {city}. {name.split()[0]} is "
                f"{'a member' if v['member'] else 'not a member'} of the chess club and is {v['height_m']} m tall."), v
    if kind == "order":
        v = {"order_id": f"ORD-{rng.randint(10000, 99999)}", "customer": name, "quantity": rng.randint(2, 40),
             "unit_price": round(rng.uniform(1, 200), 2), "express": rng.random() < 0.5}
        return (f"{name} placed order {v['order_id']} for {v['quantity']} lamps at ${v['unit_price']:.2f} each, "
                f"with {'express' if v['express'] else 'standard'} shipping."), v
    month, day = rng.randint(1, 12), rng.randint(1, 28)
    v = {"title": rng.choice(TITLES), "date": f"2027-{month:02d}-{day:02d}", "venue": city,
         "attendees": rng.randint(20, 5000), "online": rng.random() < 0.5}
    return (f"Event: {v['title']}. It takes place on {day} {MONTHS[month - 1]} 2027 in {city}. The organizers expect "
            f"{v['attendees']:,} attendees. The event is {'also streamed online' if v['online'] else 'in person only'}."), v


def check_json(expected: dict[str, Any], text: str) -> tuple[bool, Any]:
    """Parse *text* as one JSON object. Pass when it has exactly the expected keys, types, and values.

    A number field takes an integer or a float. An integer field takes no float and no boolean.
    """
    body = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        got = json.loads(body)
    except ValueError:
        return False, None
    if not isinstance(got, dict) or set(got) != set(expected):
        return False, got
    return all(type(got[k]) in (int, float) and abs(got[k] - v) < 1e-6 if isinstance(v, float)
               else type(got[k]) is type(v) and got[k] == v for k, v in expected.items()), got


def extraction_items(limit: int, mode: str) -> list[Item]:
    """Return the first *limit* of 100 records from a fixed seed. Person, order, and event records alternate.

    In the ``response_format`` mode, the request also sends the schema as a vLLM structured-output field.
    """
    if mode not in EXTRACTION_MODES:
        raise ValueError(f"unknown extraction mode: {mode}")
    rng, items = random.Random(EXTRACTION_SEED), []
    for index in range(SET_SIZE["extraction"]):
        kind = tuple(FIELDS)[index % 3]
        text, values = _record(rng, kind)
        schema = {"type": "object", "additionalProperties": False, "required": list(values), "properties": {
            k: {"type": JSON_TYPES[type(v)], "description": FIELDS[kind][k]} for k, v in values.items()}}
        extra = {"response_format": {"type": "json_schema", "json_schema": {"name": kind, "schema": schema}}}
        items.append(Item(f"extraction-{index}", EXTRACTION_PROMPT.format(schema=json.dumps(schema), text=text),
                          values, functools.partial(check_json, values), extra if mode == "response_format" else None))
    return items[:limit]


def _ask(client: ModelClient, item: Item, max_tokens: int) -> dict[str, Any]:
    """Send one request. Check the answer text after ``</think>``. A cut answer fails, also when it matches."""
    gen = client.generate(item.prompt, max_tokens=max_tokens, temperature=0.0, extra_body=item.extra_body)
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
                limit: int | None = None, cache_dir: str | None = None, extraction_mode: str = "response_format",
                gpu_monitor: Any = None) -> dict[str, Any]:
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
            size = min(SET_SIZE.get(name, 0), limit or SET_SIZE.get(name, 0))
            source: dict[str, Any] = {"max_tokens": caps.get(name)}
            if name == "gsm8k":
                items = load_gsm8k(cache, size)
                source.update(source=GSM8K_URL, sha256=GSM8K_SHA256)
            elif name == "extraction":
                items = extraction_items(size, extraction_mode)
                prompts = "".join(item.prompt for item in items).encode()
                source.update(seed=EXTRACTION_SEED, mode=extraction_mode, prompts_sha256=hashlib.sha256(prompts).hexdigest())
            else:
                raise ValueError(f"unknown quality set: {name}")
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
