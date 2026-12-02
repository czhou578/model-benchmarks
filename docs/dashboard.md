# Dashboard

`dashboard.py` reads every run dir under `results/` and writes one self-contained HTML page. The page needs no server and no network. The script needs only the Python standard library.

## Build the page

Run these commands from the repo root:

```bash
python3 dashboard.py                      # write reports/dashboard.html
python3 dashboard.py --out /tmp/d.html    # write the page to another path
python3 dashboard.py --results my_runs/   # read run dirs from another folder
python3 dashboard.py --fragment           # write the page body only, to embed it
python3 dashboard.py --json data.json     # also write the collected data as JSON
```

Open `reports/dashboard.html` in a browser.

## Serve the page

`serve_dashboard.py` builds the page and serves it over HTTP. It rebuilds the page on each request for the page. Thus a browser reload after a run shows the new run.

```bash
python3 serve_dashboard.py                  # http://127.0.0.1:8080/dashboard.html
python3 serve_dashboard.py --port 8090      # use another port
```

The script also takes `--results` and `--out`, with the same meaning as in `dashboard.py`. Stop the server with Ctrl+C. If the port is in use, the script prints the page URL and stops. It assumes that a dashboard server already runs on that port.

WARNING: The server has no access control. With `--host 0.0.0.0`, every host on the network can read your results. Use that option only on a trusted network.

```bash
python3 serve_dashboard.py --host 0.0.0.0   # reachable from other machines
```

### Serve the page from VS Code

The "Dashboard" entry in `.vscode/launch.json` runs `serve_dashboard.py`.

1. Open the Run and Debug view.
2. Select **Dashboard**.
3. Press the green arrow, or F5.

VS Code forwards the port and opens the page in your browser. Reload the page after a run. To stop the server, click the red square in the debug toolbar.

## What the page shows

- One card per run. Each card shows the start time, the vLLM version, the `run_label` from `summary.json` when the run has one, and the badges below.
- The chart legends add the vLLM version to each run label when the shown runs use more than one version. The page reads the version from `environment.json`: `vllm_server_version`, else `vllm_version`.
- The card numbers: decode speed, TTFT at 2K tokens, peak throughput, tool tasks passed, lowest free memory, and mean GPU power.
- Charts for decode speed, TTFT, throughput under load, long-context TTFT, thinking tokens, and the MTP speed-up.
- A chart for the decode speed of each prompt class (prose, code, JSON, math, chat), from `decode_classes` in `summary.json`. It shows the median rate of the answer text. A class with no bar has no request with answer text. The chart needs `benchmark_version` 2 or later, because version 1 also measured reasoning text.
- A chart for the MTP speed-up of each prompt class, from `spec_comparison.by_class`. A bar shows the rate with MTP on divided by the rate with MTP off. The chart appears when a shown run has a completed `by_class`.
- The decode chart shows the peak rate only when `rate_method` is `token_delta`. An older run counts stream events, not tokens, so its peak shows as "–".
- Charts for tool-calling scores, the tool-calling pass rate by category, and memory headroom.
- A chart for the decode speed at context depth, from the `decode_median_tok_s` fields in `deep_context`. Its table also gives the median gap between stream events. The chart appears when a shown run has these fields.
- Two charts for the sandbox step ([sandbox.md](sandbox.md)): the share of agent tasks passed and the share of hallucinations, for each task set, with the 95% interval as a whisker. The "Sandbox runs" table gives the tasks, the median minutes and tokens, the stops, the measured and the best prefix-cache hit rate, the agents and the agent-eval commit. The page reads `summary.json` and `sandbox.json`.
- Two tables: "All runs" with the era, the key numbers, and the server settings, and "Server-side TTFT split". The "Prefix cache" column shows the flag in the server command, or "default" when the command has no flag.
- A chart for the peak temperature of each run: the hottest thermal zone, with the GPU temperature in the table. It reads the temperature fields of `gpu` in `summary.json`, and it appears when a shown run has them.
- A Table toggle on each chart. The toggle shows the chart values as a table.
- A chart for the prefix cache speed-up, from `prefix_cache` in `summary.json`: the cold TTFT divided by the warm TTFT and by the edit TTFT, for each prompt length. Its table gives the three TTFT values and the status. The chart appears when a shown run has a speed-up.
- A chart for the mixed load step, from `mixed_load` in `summary.json`: the token rate of a decode stream while long prompts arrive, as a share of its rate before. The tooltip gives the two rates, the longest gap of the stream, and the TTFT of the long prompts. The table also gives the TTFT ratio.
- A chart for the answer quality step, from `quality` in `summary.json`: the share of correct answers of each set at the standard token cap. The table gives the passed count, the answers cut at the cap, and the retries that passed.
- The tooltip of the chart for the decode speed of each prompt class also gives the tokens per stream event and the gap between events. The table of the peak temperature chart also gives the mean number of busy CPU cores.
- Run filter chips above the charts. Each chip shows or hides one run.

The memory headroom chart needs `memory_samples.csv` from `memory_guard.py`. See [dgx-spark.md](dgx-spark.md).

The two tool-calling charts leave out runs with the `lite` task set. A lite composite is at most 3 of 6, so it is not comparable with a full run. See [tool-calling.md](tool-calling.md). The card and the "All runs" table mark a lite run. The page reads the task set from `config.task_set` in `tool_calling.json`. Without that file, the page treats the run as full.

A card can show these badges:

| Badge | Meaning |
|---|---|
| Completed, Failed | The `status` in `summary.json`. |
| MTP spec on, No spec decode | The vLLM command in `resolved_server.json` has a `--speculative-config` flag, or not. |
| Era E0 to Era EN | The harness era of the run. See the next section. |
| Older vLLM | The run used an older vLLM version than the newest shown run. Compare runs on different versions with care. |
| Pre-fix scoring | The run is from era E0, before the fixes of 2026-11-07. See the next section. |
| Shared concurrency prompt | The run sent one prompt to every concurrency request. Its concurrency numbers are not comparable with newer runs. See `prompt_mode` in [results-schema.md](results-schema.md). |
| Stopped for memory | `memory_guard.py` stopped the run because free memory was too low. |

## Task-level results

A run dir can hold an optional `task_eval.json`. It carries results that this harness does not measure, for example tests of a model in its worker role. The page then draws three charts: the side-by-side judge score, the decode speed in real sessions, and the memory at the peak. A run without the file adds nothing to these charts.

```json
{
  "tests": {"judge_score": 0.33, "decode_tok_s": 63.7, "peak_gib": 47.8},
  "reference": [
    {"label": "Other model", "judge_score": 0.49, "decode_tok_s": 91.7, "peak_gib": 28.1, "color": "#3b78e7"}
  ]
}
```

- `tests` holds the numbers of the run. Each key is optional. A chart appears when a run has its key.
- `reference` lists models that are not runs of this harness. Each one draws as a column next to the run. `color` is any CSS color.
- `title` and `note` are free text for the reader of the file. The page does not show them. Other keys of `tests` stay in the data and are not drawn.
- The file is not part of the harness schema. Write it by hand or from a test script.

## Pre-fix scoring and other eras

The badges and the note above the charts mark old runs. The page reads the era from `harness.schema_version` in `summary.json`, else from `provenance.json` in the run dir, else from the run dir date. [comparability.md](comparability.md#how-the-dashboard-marks-the-eras) gives the rule, the metrics of each era that you can compare, and the known limits of the badges.

## Page source

The page source is in `reports/dashboard/`: `page.html`, the CSS modules, and the JS modules. `dashboard.py` joins them in the order of `CSS_MODULES` and `JS_MODULES`, and it embeds the run data. The JS modules share one function scope. `core.js` defines `start()`, which runs after the last module.
