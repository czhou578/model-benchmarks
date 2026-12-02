# Results schema

One run writes one run dir: `<results-dir>/<name>/<YYYYMMDD_HHMMSS>/`. [model-config.md](model-config.md) tells how the runner names it. This page lists each file in the run dir and its fields. [methodology.md](methodology.md) tells how the runner takes each measurement.

## Files

| File | Written by | When |
|---|---|---|
| `model_config.yml` | `main`, a copy of the `--model` file | always |
| `environment.json` | `collect_environment`, `server_setup` | always |
| `resolved_server.json` | `VllmServer.save_metadata` | managed mode |
| `vllm.log` | `VllmServer.start`, stdout and stderr of vLLM | managed mode |
| `latency.json` | `run_latency_sweep` | without `--skip-latency` |
| `deep_context.json` | `run_deep_context` | when `context_lengths` is set |
| `ttft_breakdown.json` | `run_ttft_breakdown` | without `--skip-ttft` |
| `decode.json` | `run_decode_speed` | without `--skip-decode` |
| `decode_classes.json` | `run_decode_classes` | without `--skip-decode-classes` |
| `reasoning.json` | `run_reasoning_benchmark` | without `--skip-reasoning` |
| `concurrency.json` | `run_concurrency_test` | without `--skip-concurrency` |
| `mixed_load.json` | `run_mixed_load` | without `--skip-mixed-load` |
| `prefill_scaling.json` | `run_prefill_scaling` | without `--skip-prefill` |
| `prefix_cache.json` | `run_prefix_cache` | without `--skip-prefix-cache` |
| `flops_analysis.json` | `run_flops_analysis` | always |
| `tool_calling.json` | `run_tool_calling_benchmark` | when the benchmark ends without an error |
| `quality.json` | `run_quality` | without `--skip-quality`, when the step ends without an error |
| `spec_enabled.json`, `spec_disabled.json`, `spec_comparison.json` | `step_spec_comparison`, `compare_spec_decode_results` | with `--compare-spec` |
| `spec_enabled_classes.json`, `spec_disabled_classes.json` | `step_spec_comparison`, `run_decode_classes` | with `--compare-spec`, without `--skip-decode-classes`, if the class run of the variant succeeds |
| `resolved_server_spec_enabled.json`, `resolved_server_spec_disabled.json` | `VllmServer.save_metadata` | with `--compare-spec` |
| `vllm_spec_enabled.log`, `vllm_spec_disabled.log` | `VllmServer.start` | with `--compare-spec` |
| `gpu_samples.csv` | `GpuMonitor.stop` | when the monitor took at least one sample |
| `summary.json` | `main`, in its `finally` block | always, also after a failure |
| `memory_samples.csv`, `memory_guard.json` | `memory_guard.py` | only when `memory_guard.py` wraps the run |
| `provenance.json` | a person, by hand | only in the published E0 to E2 run dirs, which have no `harness` block |

`provenance.json` holds `schema_version` (N for era EN), `era` (for example `E2`), `note` (one line: why the run is in that era), and `added` (the date of the file). The dashboard reads the era from it. See [comparability.md](comparability.md#how-the-dashboard-marks-the-eras).

The published run dirs in `results/` do not include `gpu_samples.csv`, `vllm.log`, or `vllm_spec_*.log`. `.gitignore` keeps these files out of the repo.

## Units and known ambiguities

Read these points before you compare numbers.

- A field that ends in `_s` holds seconds. A field that ends in `_ms` holds milliseconds. The `ttft_*_s` fields are seconds.
- `tok_per_sec_*`, `*_tps*`, and `*_tok_s` fields are tokens per second. The fields in `reasoning.json` are token counts, not rates.
- Exception: in `prefill_scaling.json`, the `effective_prefill_tps` and `engine_prefill_tps` blocks hold tokens per second, but their keys end in `_s`. `prefill.py` calls `stat_summary` with the default suffix `s`.
- Client TTFT starts before the client sends the HTTP request (`start` in `stream_generation`, `harness/client.py`). In chat mode, it stops at the first stream event with text in `delta.reasoning` or `delta.content`. The `has_text` check in the same function sets this time. So the first reasoning token counts as the first token.
- Fallback: a stream can have no event with text. For example, a reasoning parser can hide a token that opens a thinking block, and a `max_tokens=1` request then shows no text. Then the client TTFT stops at the first chunk whose `usage.completion_tokens` is above zero. Without per-chunk usage, this is the final usage chunk, which vLLM sends just after the token. A stream with at least one text event does not use the fallback. A stream with no output token keeps `NaN`.
- `prefill_tps_avg` in `latency.json` and `deep_context.json` is the mean of `prompt_tokens / client TTFT`. It includes network time, queue time, and the first decode step. It is not an engine prefill rate.
- `prefill_scaling.json` is a curve of prefill time and prefill rate against prompt length. It is not a GPU power curve. Its `gpu` block holds the GPU data of each length window.
- In `decode.json`, `tok_per_sec_peak`, `tok_per_sec_min`, and `tok_per_sec_median` are rates over the gaps between two stream events with text (`event_rates` in `decode.py`). `rate_method` tells the formula:
  - `token_delta`: the tokens that arrived in the gap / the gap. The decode request asks vLLM for per-chunk usage (`continuous_usage_stats`). So an event with several tokens, for example with speculative decoding, counts all its tokens.
  - `event_gap`: `1 / gap`. The server sent no per-chunk usage. One event can carry more than one token, so these fields then count events per second. Use `tok_per_sec_avg` for the token rate.
  - Old runs have no `rate_method`. Read them as `event_gap`.
- Old runs write `output_truncated` in `decode.json`. It is `true` when `actual_output_tokens` differs from `requested_output_tokens`. Despite its name, a `true` value means that the model stopped before `max_tokens`. Newer runs write `stopped_early` and `finish_reason` instead.
- Old runs (eras E0 and E1 in [comparability.md](comparability.md)) have wrong energy values. An old run has no `duration_s` in its `gpu` block. The dashboard does not show the old per-token value.
  - `energy_per_token_wh` in `summary.json` is the GPU energy of the whole run divided by the decode output tokens only. In the 2026-11-07 Qwen3.8-27B run, it is 0.0158 Wh/token. An estimate of the decode window from the power trace gives 0.0009 Wh/token. So the old value is about 17 times too high. Newer runs write `decode_energy` instead.
  - Every `energy_wh` is mean power × number of samples × `monitor_interval_s`. The real sample period is about 1.07 s, so the value is about 6% too low.
  - In a GPU window block, `idle_base_power_w` comes from the window samples, not from the idle samples. It equals `gpu_power_avg_w`, and `energy_above_idle_wh` is near 0.
  - In a prefill window, `energy_per_input_token_wh` is the window energy divided by the tokens of one prompt. The window holds the warm-up request and all repetitions. Newer runs write `window_energy_per_input_token_wh` instead.
- Token counts come from the server `usage` block. Without it, the client estimates them with tiktoken `cl100k_base`, or with 0.75 tokens per word (`count_tokens`). An `*_exact` flag tells which source applies.
  - In chat mode, the request body has no `prompt` field. So without `usage`, the prompt token estimate is 0, or 1 without tiktoken.

## summary.json

| Field | Unit | Meaning |
|---|---|---|
| `model` | | `name` from the model config. |
| `run_dir` | | Path of the run dir. |
| `server_mode` | | `managed` or `external`. |
| `status` | | `running`, `completed`, or `failed`. |
| `harness` | | Provenance of the harness (`harness_provenance` in `harness/provenance.py`). See the next table. Runs before E3 do not have it. |
| `run_label` | | `run_label` from the model config, as text. It tells the purpose of the run. Present only when the config sets it. |
| `error` | | Exception type and message. Present only when `status` is `failed`. |
| `memory` | KiB | Host memory from `/proc/meminfo` (`memory_point` in `harness/run_setup.py`). `start` is before the server starts. `end` is after the last step, before the server stops. Each point holds `mem_available_kib`, `swap_total_kib`, and `swap_used_kib` (`SwapTotal` − `SwapFree`). A point is `null` without `/proc/meminfo`. `swap_used_delta_kib` is the end minus the start. |
| `latency`, `deep_context`, `ttft_breakdown`, `decode`, `reasoning`, `concurrency`, `spec_comparison` | | Full copy of the file with the same name. |
| `decode_classes` | | `decode_classes.json` without the `per_request` list of each class. |
| `prefill_scaling` | | `status` and `n_success` for each length. |
| `mixed_load` | | `mixed_load.json` without the `requests` list of each entry. |
| `prefix_cache` | | `status`, and for each length `status`, `n_success`, `cold_cache_hits`, and the median of each `aggregated` entry. |
| `flops_analysis` | | `status` (from `estimate_status`) and `model` (from `architecture.model`). |
| `tool_calling` | | `status` (`completed` or `failed`). When `completed`: `composite_score`, `composite_components`, `total_tasks`, `total_correct`, `categories` (names only), `failure_modes`, and `repeats` when `tool_calling_repeats` is above 1. When `failed`: `error` (exception type and message) only. Runs before this field have no `status`. |
| `quality` | | `status`, and for each set in `sets`: `status`, `passed`, `total`, `at_cap`, `retry_completed`, `retry_passed`, `errors`, or `error` for a failed set. A step error gives `status: failed` and `error` only. |
| `gpu` | | GPU data of the whole run. See the next table. |
| `decode_energy` | | GPU energy of the decode benchmark. See the next table. Present when the decode benchmark and the GPU monitor ran. |
| `energy_per_token_wh` | Wh/token | Old runs only. Whole-run energy / decode output tokens. Do not use it. |

`harness`:

| Field | Meaning |
|---|---|
| `schema_version` | `SCHEMA_VERSION` in `harness/provenance.py`. Version N is era EN in [comparability.md](comparability.md). E3 runs have 3, E4 runs have 4, and E5 runs have 5. |
| `git_commit` | `git rev-parse HEAD` of the harness checkout. `null` without git. |
| `git_dirty` | `true` when a tracked file differs from `git_commit`. Untracked files, for example new run dirs, do not count. `null` without git. |

`decode_energy` (`decode_energy_summary`):

| Field | Unit | Meaning |
|---|---|---|
| `window_start_unix`, `window_end_unix` | s, Unix time | Start of the first decode request and end of the last one. |
| `duration_s` | s | Length of the decode window. |
| `energy_wh` | Wh | GPU energy in the decode window. |
| `output_tokens` | tokens | Sum of `actual_output_tokens` in `decode`. |
| `energy_per_output_token_wh` | Wh/token | `energy_wh` / `output_tokens`. It includes the short prefill of each 128-token decode prompt. |

GPU data (`GpuMonitor.stop` for the whole run, `_window_summary` for one window):

| Field | Unit | Meaning |
|---|---|---|
| `samples_csv` | | Path of `gpu_samples.csv`. Whole run only. |
| `num_samples` | count | Number of samples. |
| `duration_s` | s | Whole run: first sample to last sample. Window: window start to window stop. |
| `gpu_util_avg_pct`, `gpu_util_peak_pct` | % | nvidia-smi `utilization.gpu`. |
| `gpu_mem_util_avg_pct`, `gpu_mem_util_peak_pct` | % | nvidia-smi `utilization.memory`. |
| `gpu_mem_used_avg_mib`, `gpu_mem_used_peak_mib` | MiB | nvidia-smi `memory.used`. `null` on the GB10, which reports `[N/A]`. |
| `gpu_power_avg_w`, `gpu_power_peak_w` | W | nvidia-smi `power.draw`. |
| `gpu_temp_avg_c`, `gpu_temp_peak_c` | °C | nvidia-smi `temperature.gpu`. |
| `sys_temp_avg_c`, `sys_temp_peak_c` | °C | Temperature of the hottest thermal zone in `/sys/class/thermal`. The monitor finds the hottest zone again in each sample. |
| `cpu_busy_cores_avg`, `cpu_busy_cores_peak` | cores | Mean number of busy CPU cores between two samples, from `/proc/stat`. It counts all processes of the system, not only the model server. Runs before this field do not have it. |
| `sys_temp_peak_zone` | | `type` of the hottest zone in the sample with `sys_temp_peak_c`. |
| `energy_wh` | Wh | Power integrated over the sample timestamps (`gpu_energy_wh`). See [methodology.md](methodology.md#gpu-samples). |
| `idle` | | Whole run only, after an idle baseline. The state of the loaded server with no request: `num_samples`, `duration_s`, `gpu_power_avg_w`, the temperature fields, and the two `cpu_busy_cores` fields, over the idle samples only. A `cpu_busy_cores_avg` near 1 or above shows a server that keeps CPU cores busy while it waits, when no other work runs on the machine. |
| `idle_base_power_w` | W | Window only, after an idle baseline. Mean power of the idle samples. |
| `energy_above_idle_wh` | Wh | Window only. `energy_wh` − `idle_base_power_w` × `duration_s`. It can be negative. |
| `window_input_tokens` | tokens | Prefill windows only. Input tokens of the warm-up request and of all successful repetitions. |
| `window_energy_per_input_token_wh` | Wh/token | Prefill windows only. `energy_wh` / `window_input_tokens`. The energy also includes the pauses between the requests. Runs before the `fix/ttft-prefill-prompts` change also include the prompt calibration (`/tokenize` requests). |
| `energy_per_input_token_wh` | Wh/token | Old runs only. See the ambiguities above. |

## environment.json

| Field | Meaning |
|---|---|
| `timestamp` | Start of the run, ISO 8601 in UTC. |
| `gpu_name`, `driver_version` | nvidia-smi `name` and `driver_version` of the first GPU. |
| `gpu_memory_total` | nvidia-smi `memory.total` as raw text. `[N/A]` on the GB10. |
| `cuda_version` | Last line of `nvcc --version`, the CUDA toolkit on `PATH`. |
| `torch_version`, `vllm_version` | `__version__` in the Python that runs core_runner.py. A managed server can use another Python. |
| `vllm_server_version` | The `version` from `GET <base_url>/version` of the server, after readiness. It is the version that served the requests. `null` when the request fails, or when the run stops before readiness. |

| `model` | The model that the server loaded (`server_setup` in `harness/run_setup.py`). See the next table. |
| `server_limits` | The limits of the server. See the next table. |
| `reasoning_setup` | The flags of the server command that set the thinking mode: `reasoning_parser`, `default_chat_template_kwargs`, `chat_template`, `generation_config`. A flag that the command does not have is `null`. The whole block is `null` in external mode. vLLM reports none of these values, so the block shows the setup, not the behavior. The `reasoning_share` fields and `reasoning.json` show the behavior. |

The runner writes the file before it starts the server. Then `vllm_server_version`, `model`, and `server_limits` are `null`. The runner writes the file again after readiness, with these fields.

`model`. The runner reads the entry of `GET /v1/models` whose `id` is the endpoint model name, else the first entry. It looks for the model in its own Hugging Face cache (`HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`). A container path of a snapshot gives the same snapshot in that cache.

| Field | Meaning |
|---|---|
| `id`, `root` | `id` and `root` of the entry. For a snapshot path, `root` is the repo id. For another local path, `root` is only the folder name, so the file holds no home directory path. |
| `source` | `hf_cache` when the runner finds the snapshot in its cache, `local_path` for another absolute path, else `null`. |
| `revision` | The snapshot commit: from the snapshot path, or from `refs/main` (`refs/<--revision>`) for a repo id. `null` for a local path or a model that is not in the cache. |
| `fingerprint` | SHA-256 of a list of `config.json` and the weight files (`.safetensors`, `.bin`, `.gguf`, `.pt`, `.pth`). A symlink gives its blob name, which is a content hash. A plain `config.json` gives the hash of its content, a plain weight file its size. The runner reads no weight data. `null` when the runner cannot see the folder. |

`server_limits` holds the value of each limit and `source`, a map from each field to `/v1/models`, `/metrics`, `command`, or `null`. A server value comes before a flag of `server.command`. In external mode, the flag fields are `null`.

| Field | Server source | Flag |
|---|---|---|
| `max_model_len` | `max_model_len` in `/v1/models` | `--max-model-len` |
| `kv_cache_memory_bytes`, `kv_cache_dtype`, `gpu_memory_utilization` | Labels `kv_cache_memory_bytes`, `cache_dtype`, `gpu_memory_utilization` of `vllm:cache_config_info` in `/metrics` | `--kv-cache-memory-bytes` (as text, for example `16G`), `--kv-cache-dtype`, `--gpu-memory-utilization` |
| `kv_cache_tokens` | Label `kv_cache_size_tokens` of `vllm:cache_config_info` | – |
| `max_num_seqs`, `dtype`, `quantization` | – | `--max-num-seqs`, `--dtype`, `--quantization` |

## resolved_server.json

The runner writes it after it starts a managed server, and again after it stops the server. In a `--compare-spec` run, the last write occurs before the variants start. `resolved_server_spec_*.json` has the same fields.

| Field | Unit | Meaning |
|---|---|---|
| `command`, `command_display` | | Server argument list, and the same list as one shell string. |
| `base_url`, `host`, `port` | | From `endpoint.base_url`. |
| `environment` | | `server.environment`. A secret-like name shows `<redacted>` (`is_secret_name` in `vllm_server.py`). See [model-config.md](model-config.md#keys). |
| `pid`, `return_code` | | Process ID and exit code. |
| `started_at_unix`, `stopped_at_unix` | s, Unix time | Start and stop of the server process. |
| `log_path` | | Path of the vLLM log, relative to the run dir, for example `vllm.log`. Runs before E3 hold the path that the runner got, relative to the current directory or absolute. |

## latency.json and deep_context.json

Each file maps the requested length, as a string, to one entry.

| Field | Unit | Meaning |
|---|---|---|
| `requested_prompt_tokens` (latency), `requested_context_tokens` (deep context) | tokens | Target length. The client builds the prompt with tiktoken, not with the model tokenizer. |
| `prompt_tokens_exact` | bool | The server reported `usage.prompt_tokens`. The files do not store that count. |
| `n` | count | Requests with a valid TTFT. |
| `ttft_avg_s`, `ttft_median_s`, `ttft_p95_s` | s | Client TTFT statistics. |
| `ttft_p99_s` | s | Latency only. |
| `prefill_tps_avg` | tokens/s | Mean of `prompt_tokens / client TTFT`. |
| `status` | | Deep context only. `success`, `oom`, or `request_error`. The code sets `oom` on a connection error, or on an HTTP error whose text contains `memory` or `oom`. It sets `request_error` on any other error. After an error, the benchmark stops the requests for that length and goes on to the next length. The statistics use only the requests before the error. |
| `max_tokens` | tokens | Deep context only. `max_tokens` of each request. Old runs have no field. They used 64 unless the config set `deep_context_output_tokens`. |
| `decode_n` | count | Deep context only. Requests with a decode rate: the request reached `max_tokens`, had two or more text events, and had per-chunk usage. Old runs have no decode fields. |
| `decode_stopped_early` | count | Deep context only. Requests that stopped before `max_tokens`. They have no decode rate. |
| `decode_avg_tok_s`, `decode_median_tok_s`, `decode_p95_tok_s`, `decode_min_tok_s`, `decode_max_tok_s` | tokens/s | Deep context only. `stat_summary` of the decode rate of each request: the tokens after the first text event / the time after the first text event. The tokens include reasoning tokens. See [methodology.md](methodology.md#decode-rate-at-depth). |
| `event_gap_avg_ms`, `event_gap_median_ms`, `event_gap_p95_ms`, `event_gap_min_ms`, `event_gap_max_ms` | ms | Deep context only. `stat_summary` of the median gap between two text events of each request. It estimates the time of one engine pass. It is not a pass count from vLLM. |
| `decode_reasoning_share` | ratio | Deep context only. Reasoning tokens / (reasoning tokens + answer tokens) over the requests with a rate. `count_tokens` estimates both counts. It reads only `delta.reasoning` as reasoning text. `null` when these requests have no text. |
| `error` | | Deep context only. Exception type and message. For an HTTP error, the message holds the status code and the server body. Present only when `status` is not `success`. |

## ttft_breakdown.json

`config`: `benchmark_version`, `definition`, `server_requirement`, `prompt_lengths`, `repetitions`, `cache_isolation_method` (`cache_salt` or `text_salt`), `max_tokens` (1), `temperature`, `prompt_workload`, `start_time`, `end_time`.

`per_length.<length>`:

| Field | Unit | Meaning |
|---|---|---|
| `status` | | `success`, `oom`, `request_error`, or `skipped_after_oom`. A `request_error` entry holds only `status` and `error`. The prompt calibration failed. |
| `requested_tokens`, `actual_tokens` | tokens | Target length, and the length after calibration with the server `/tokenize` endpoint, chat template included. Old runs used `"hello world "` × `length // 2` and wrote the `prompt_tokens` of the first successful request. |
| `prompt_length_tolerance` | tokens | `requested_tokens − actual_tokens`. |
| `n_requests`, `n_success`, `n_failed` | count | Request counts. |
| `per_request[].ttft_ms`, `per_request[].total_time_ms` | ms | Client TTFT and total request time. |
| `per_request[].server_ttft_s`, `per_request[].queue_time_s` | s | vLLM `time_to_first_token_ms` and `queue_time_ms`, in seconds. The server TTFT starts when the scheduler first schedules the request. It does not include the queue time. |
| `per_request[].scheduler_delay_ms` | ms | Server queue time. |
| `per_request[].post_queue_ms` | ms | Time from scheduling to the first token. It is equal to the server TTFT. It covers prefill and the first decode step. |
| `per_request[].prefill_time_s`, `prefill_ms`, `first_decode_ms` | s, ms | `null`. vLLM does not report a prefill time. |
| `per_request[]` other fields | | `index`, `success`, `prompt_tokens`, `output_tokens`, `error`. |
| `aggregated.<part>` | ms | `avg_ms`, `median_ms`, `p95_ms`, `min_ms`, `max_ms` for `ttft`, `scheduler_delay`, `post_queue`, `prefill_time`, `first_decode`. |
| `aggregated.gpu` | | GPU window data. `{}` when the window has no sample. |

The server fields are `null` when vLLM runs without `--enable-per-request-metrics`.

## decode.json

Each entry is keyed by the requested output length. `spec_enabled.json` and `spec_disabled.json` use the same schema.

| Field | Unit | Meaning |
|---|---|---|
| `requested_output_tokens` | tokens | `max_tokens` of the request. |
| `actual_output_tokens` | tokens | `usage.completion_tokens`. It includes reasoning tokens. |
| `output_tokens_exact` | bool | The server reported `usage.completion_tokens`. |
| `stopped_early` | bool | `actual_output_tokens` < `requested_output_tokens`: the model stopped before `max_tokens`. Old runs write `output_truncated` instead. See the ambiguities above. |
| `finish_reason` | | `finish_reason` of the last stream choice: `length` when `max_tokens` cut the output, `stop` when the model stopped. `null` when the server sent none. |
| `rate_method` | | `token_delta` or `event_gap`. The formula of `tok_per_sec_peak`, `tok_per_sec_min`, and `tok_per_sec_median`. See the ambiguities above. |
| `ttft_s` | s | Client TTFT. |
| `decode_time_s` | s | Total request time − TTFT. |
| `tok_per_sec_avg` | tokens/s | `actual_output_tokens / decode_time_s`. |
| `engine_tok_per_sec` | tokens/s | `(actual_output_tokens − 1) / generation time`. The generation time is the vLLM `generation_time_ms`: first output token to last output token, on the server clock. `null` when the server sends no `metrics` object (`--enable-per-request-metrics`) or no token usage. Runs before this field do not have it. |
| `tok_per_sec_peak`, `tok_per_sec_min`, `tok_per_sec_median` | tokens/s or events/s | Maximum, minimum, and median rate over the gaps between stream events. The unit depends on `rate_method`. |
| `output_text_preview` | | First 512 characters of the output. |
| `reasoning_tokens`, `answer_tokens` | tokens, estimated | `count_tokens` of the reasoning text and of the answer text. |
| `reasoning_ratio` | ratio | `reasoning_tokens / answer_tokens`. `null` when there is no answer text. |

## decode_classes.json

`run_decode_classes` in `benchmarks/decode_classes.py` writes this file. A successful request is a request with a `tok_per_sec` value. All rates cover the answer window only. [methodology.md](methodology.md#decode-per-prompt-class) defines the window.

| Field | Unit | Meaning |
|---|---|---|
| `config` | | `benchmark_version` (2), `answer_tokens`, `reasoning_max_tokens`, and `repeats` (the three `decode_class_*` keys), `temperature` (0.0), `classes` in run order, `prompts_per_class` (3), and `start_time`, `end_time` (ISO 8601, UTC). |
| `per_class.<class>.n_requests`, `n_success` | count | All requests of the class, and the successful requests. |
| `per_class.<class>.tok_per_sec_median`, `tok_per_sec_min`, `tok_per_sec_max` | tokens/s | Median, minimum, and maximum `tok_per_sec` of the successful requests. `null` when the class has no successful request. |
| `per_class.<class>.ttft_median_s`, `reasoning_share_median` | s, ratio | Median client TTFT and median `reasoning_share` of the successful requests. |
| `per_class.<class>.answer_window_tokens_median` | tokens | Median `answer_window_tokens` of the successful requests. |
| `per_class.<class>.event_gap_median_ms`, `tokens_per_event_median` | ms, tokens | Medians of the two request fields with the same names, over the successful requests. |
| `per_class.<class>.per_request[]` | | One entry per request, in the order prompt, then repeat. |
| `per_request[].prompt_index`, `repeat` | | Index of the prompt in the class (0 to 2), and index of the repeat. |
| `per_request[].output_tokens`, `finish_reason` | tokens | `usage.completion_tokens` with reasoning tokens, and the stream `finish_reason`. After a client stop, the count is the usage of the last chunk, and `finish_reason` is `client_stop`. |
| `per_request[].ttft_s`, `decode_time_s` | s | Client TTFT, and total request time − TTFT. |
| `per_request[].answer_start_s` | s | Time from the request start to the first event with answer text. `null` when the stream has no answer text. |
| `per_request[].answer_window_s` | s | Time from the first answer event to the last event with text. |
| `per_request[].answer_window_tokens` | tokens | Tokens that arrived after the first answer event. |
| `per_request[].answer_window_exact` | bool | `true`: the count comes from the per-chunk usage of the server. `false`: it is a `count_tokens` estimate of the answer text. |
| `per_request[].window_scope` | | `answer`, or `all_text` when the thinking text is in the answer text between think tags. |
| `per_request[].event_gap_median_ms` | ms | Median gap between two stream events in the answer window. One event is one engine step of vLLM, so the gap estimates the time of one decode pass. |
| `per_request[].tokens_per_event` | tokens | `answer_window_tokens` / number of gaps in the window. Without speculative decoding it is 1. With it, a higher value means more accepted draft tokens. `null` when the token count is an estimate. |
| `per_request[].tok_per_sec` | tokens/s | `answer_window_tokens / answer_window_s`. `null` when the request has no answer text or no token in the window. |
| `per_request[].reasoning_tokens`, `answer_tokens` | tokens, estimated | `count_tokens` of the reasoning text and of the answer text. `split_method` is `reasoning_parser`, `tags`, or `none`, as in `reasoning.json`. |
| `per_request[].reasoning_share` | ratio | `reasoning_tokens / (reasoning_tokens + answer_tokens)`. |
| `per_request[].output_text_preview` | | First 128 characters of the output. |
| `per_request[].error` | | Exception type and message. Present only for a failed request. The rate and time fields are then `null`. |
| `class_range.tok_per_sec_min`, `tok_per_sec_max` | tokens/s | Lowest and highest `tok_per_sec_median` of the classes. Classes without a median do not count. |
| `class_range.slowest_class`, `fastest_class` | | The classes of these two medians. `null` when no class has a median. |

## reasoning.json

Each request uses `max_tokens` from `reasoning_max_tokens` (default 4096). Old runs used 1024 and have no `max_tokens` field. All counts come from `count_tokens`, not from the model tokenizer. The text in `delta.reasoning` is the thinking text, and the text in `delta.content` is the answer text.

`decode.json` uses a fallback when the stream has no reasoning text: `analyze_reasoning_tokens` splits the output by tags or by marker phrases. `reasoning.json` uses the tags only: `<think>`, `<thinking>`, or `<antThinking>`. Old runs used the fallback only when the output was empty.

| Field | Unit | Meaning |
|---|---|---|
| `per_prompt[].thinking_tokens`, `per_prompt[].answer_tokens` | tokens | Counts of the reasoning text and of the answer text. |
| `per_prompt[].ratio_thinking_to_answer` | ratio | Thinking tokens / answer tokens. |
| `per_prompt[].split_method` | | `reasoning_parser` (`delta.reasoning`), `tags` (tags in the output text), or `none` (all text is the answer). |
| `per_prompt[].output_tokens` | tokens | `usage.completion_tokens`, or the client estimate. |
| `per_prompt[].finish_reason`, `per_prompt[].truncated` | | The stream `finish_reason`. `truncated` is `true` when it is `length`: `max_tokens` cut the output. `null` when the server sent no `finish_reason`. |
| `max_tokens`, `n_truncated` | tokens, count | `max_tokens` of each request, and the number of prompts with `truncated: true`. |
| `per_prompt[].reasoning_text_preview`, `answer_text_preview`, `prompt_preview` | | First 128, 128, and 80 characters. |
| `thinking_tokens_avg`, `thinking_tokens_median`, `thinking_tokens_max` | tokens | Statistics over all prompts. |
| `answer_tokens_avg`, `answer_tokens_median`, `answer_tokens_max` | tokens | Statistics over all prompts. |

## concurrency.json

`config`:

| Field | Unit | Meaning |
|---|---|---|
| `concurrency_levels`, `requests_per_level`, `max_tokens`, `temperature` | | The run settings. |
| `prompt_mode` | | `distinct`: each request sends its own prompt. Runs before this field sent one prompt to every request. Read a missing field as `shared`. |
| `n_distinct_prompts` | count | Number of prompts, one for each request of the run. |
| `prompt_tokens` | tokens | Target length of each prompt. In old runs, the client estimate of the one prompt. |
| `prompt_length_method` | | `server_tokenize` (server `/tokenize` count, chat template included) or `client_estimate` (`count_tokens`). |
| `prompt_tokens_exact` | | `true` when all prompts have exactly `prompt_tokens` tokens by `prompt_length_method`. |
| `prompt_tokens_min`, `prompt_tokens_max` | tokens | Range of the prompt lengths by `prompt_length_method`. |
| `cache_isolation_method` | | `cache_salt` (new salt per request) or `distinct_text` (no salt). |

`per_concurrency_level.<level>`:

| Field | Unit | Meaning |
|---|---|---|
| `wall_time_s` | s | Time from the first submit to the last completion. |
| `total_output_tokens` | tokens | Sum over successful requests. |
| `aggregate_throughput_tok_s` | tokens/s | `total_output_tokens / wall_time_s`. |
| `n_requests`, `n_success`, `n_failed` | count | Request counts. |
| `success_rate` | fraction | `n_success / n_requests`. |
| `ttft`, `total_time_s` | s | `avg_s`, `median_s`, `p95_s`, `min_s`, `max_s` of client TTFT and of request time. |
| `individual_requests[]` | | `index`, `prompt_index`, `success`, `prompt_tokens` (server count), `output_tokens`, `ttft_s`, `total_time_s`, `error`. A failed request has `null` counts and times. |

## mixed_load.json

`run_mixed_load` in `benchmarks/mixed_load.py` writes this file. [methodology.md](methodology.md#mixed-load) describes the method.

- `config`: `benchmark_version`, `definition`, `lengths`, `arrivals`, `max_decode_tokens`, `baseline_decode_tokens`, `lead_s`, `after_s`, `window_margin`, `temperature`, `cache_isolation_method`, `start_time`, `end_time`.
- `baseline_decode`: `ttft_s`, `output_tokens`, `tok_per_sec`, and `max_gap_s` of the decode stream alone, and `error`.
- `per_length.<length>`: `status` (`success`, `oom`, `server_unavailable`, `request_error`, or `skipped_after_oom`), `requested_tokens`, `gpu`, and `per_arrivals.<count>`:

| `per_arrivals.<count>` field | Unit | Meaning |
|---|---|---|
| `status` | | `ok`, `prefill_failed` (a long request failed), `decode_failed`, `stream_not_started`, `stream_ended_early`, `oom`, or `server_unavailable`. Only `ok` gives a valid decode rate during the window. |
| `baseline_ttft`, `mixed_ttft`, `ttft_ratio_median`, `ttft_ratio_max` | s, ratio | `stat_summary` of the client TTFT of the long requests, alone and beside the decode stream, and the ratio mixed / baseline. |
| `decode_max_tokens`, `decode_rate_ratio` | tokens, ratio | `max_tokens` of the decode stream, and `decode.during.tok_per_sec` / `baseline_decode.tok_per_sec`. |
| `decode.before`, `decode.during`, `decode.after`, `decode.window_s`, `decode.max_gap_during_s` | tokens, s, tokens/s | `tokens`, `duration_s`, and `tok_per_sec` of each part of the stream. The length of the prefill window, and the longest gap between two decode events that overlaps it. |
| `decode` other fields | | `output_tokens`, `finish_reason`, `rate_method` (`token_delta` or `event_count`), `started_before_window`, `covers_window`, `error`. |
| `requests[]` | | `phase` (`baseline` or `mixed`), `ttft_s`, `prompt_tokens`, `cached_tokens`, `error`. |

## prefill_scaling.json

`config`: `benchmark_version`, `definition`, `target_lengths`, `cache_isolation_method`, `cache_preflight_supported`, `repetitions`, `max_tokens` (1), `max_output_tokens` (1), `temperature`, `prompt_workload`, `server_cache_settings`, `start_time`, `end_time`.

- `server_cache_settings.prefix_caching` comes from the managed server command. It is `true` for `--enable-prefix-caching` and `false` for `--no-enable-prefix-caching`. It is `null` when the command has no flag (the server default applies) or in external mode.
- Old runs wrote the constant `true`, also for a server with `--no-enable-prefix-caching`.
- `start_time` and `end_time` are UTC with a `+00:00` offset. Old runs used a `Z` suffix.

`per_length.<length>`:

| Field | Unit | Meaning |
|---|---|---|
| `status` | | `success`, `oom`, `server_unavailable`, `request_error`, or `skipped_after_oom`. A `request_error` entry holds only `status` and `error`. |
| `requested_tokens`, `actual_tokens` | tokens | Target length, and the length after calibration with the server `/tokenize` endpoint. |
| `prompt_length_tolerance` | tokens | `requested_tokens − actual_tokens`. |
| `n_requests`, `n_success` | count | Measured requests. The warm-up request is not counted. |
| `per_request[].client_ttft_s`, `total_time_s` | s | Client TTFT and total request time. |
| `per_request[].effective_prefill_tps` | tokens/s | `prompt_tokens / client_ttft_s`. |
| `per_request[].engine_prefill_tps` | tokens/s | `prompt_tokens` / server prefill time. vLLM reports none, so the code uses the server TTFT. The server TTFT does not include the queue time. |
| `per_request[].server_ttft_s`, `queue_time_s`, `prefill_time_s` | s | Server timings. `prefill_time_s` is `null` with vLLM. |
| `per_request[].cached_tokens` | tokens | `usage.prompt_tokens_details.cached_tokens`. 0 means that the request missed the prefix cache. |
| `per_request[].start_time`, `end_time` | s | Monotonic clock values, not Unix time. |
| `per_request[]` other fields | | `index`, `success`, `prompt_tokens`, `prompt_tokens_exact`, `cache_isolation_method`, `error`. |
| `aggregated.ttft` | s | `avg_s`, `median_s`, `p95_s`, `min_s`, `max_s` of client TTFT. |
| `aggregated.effective_prefill_tps`, `aggregated.engine_prefill_tps` | tokens/s | The same five statistics. The keys end in `_s`, but the values are rates. |
| `aggregated.gpu` | | GPU window data with the idle and energy fields. |

## prefix_cache.json

`run_prefix_cache` in `benchmarks/prefix_cache.py` writes this file. [methodology.md](methodology.md#prefix-cache-probes) describes the method.

- `config`: `benchmark_version`, `definition`, `target_lengths`, `repetitions`, `edit_position`, `edit_method`, `max_tokens` (1), `temperature`, `cache_isolation_method`, `cache_preflight_supported`, `prefix_caching`, `block_size`, `server_requirement`, `start_time`, `end_time`.
- `config.prefix_caching` and `config.block_size` come from `/metrics`. Without `/metrics`, `prefix_caching` is the flag of the managed server command, or `null`.
- `status` is `completed`, or `prefix_cache_off`. With `prefix_cache_off`, `per_length` is empty.

| `per_length.<length>` field | Unit | Meaning |
|---|---|---|
| `status` | | `success`, `no_cached_tokens` (no warm request reported a cached token: the cache missed, or the server does not report cached tokens), `cold_cache_hit`, `oom`, `server_unavailable`, `request_error`, or `skipped_after_oom`. |
| `requested_tokens`, `n_repetitions`, `n_success`, `errors` | tokens, count | Length, repetitions, repetitions without an error, and the text of each error. |
| `cold_cache_hits` | count | Cold requests with `cached_tokens` above 0. |
| `per_request[].first_changed_token`, `edit_token_delta` | tokens | The first token that the edit changes, and the token count change. `first_changed_token` is `null` without a `/tokenize` token list. |
| `per_request[].cold`, `warm`, `edit` | s, tokens | `ttft_s` (client), `server_ttft_s`, `prompt_tokens`, `cached_tokens`, and `cached_share` (`cached_tokens / prompt_tokens`). |
| `per_request[].warm.expected_cached_share`, `edit.expected_cached_share` | | The share of the prompt in full blocks before the first changed token. vLLM computes the last token again. Without `block_size`, the value is an upper bound. |
| `aggregated` | s, ratio | `stat_summary` of `<phase>_ttft` (`_s`), `warm_speedup` and `edit_speedup` (cold TTFT / TTFT, `_x`), and the cached and expected shares (`_share`). |
| `gpu` | | GPU window data of the length. |

## flops_analysis.json

| Field | Unit | Meaning |
|---|---|---|
| `estimate_status` | | `exact_from_config`, `approximate`, or `unsupported`. |
| `architecture` | | `model` label, `layer_counts`, `ffn` (`moe` or `dense`), `token_mixers`, `is_hybrid`. `model` is the text `model_type` without `_text`, for example `qwen3_5_moe`. Old runs wrote `qwen3.5-35b-a3b` for every `qwen3_5*` model. |
| `flops.decode.<length>` | FLOPs | One decode step at this context length. |
| `flops.prefill.<length>` | FLOPs | One prefill request of this length. In old runs, the attention and linear-attention terms are too high by a factor of the length. See [methodology.md](methodology.md#flop-analysis). |
| `flops.*.<length>.total`, `matmul_flops`, `non_matmul_flops` | FLOPs | Totals. Other keys hold the FLOPs of each component: `moe_*` for a MoE FFN, `dense_ffn` for a dense FFN. |
| `flops.*.<length>.state_traffic_bytes` | bytes | Linear-attention state read and written. |
| `flops.*.<length>.omitted_non_matmul` | | Operations that the totals leave out. |
| `assumptions` | | Rules of the estimate. |
| `warnings` | | Present when `estimate_status` is `unsupported`. It tells why. |

## tool_calling.json

Top-level fields: `config`, `total_tasks`, `total_correct`, `composite_score` (0 to 6), `composite_components`, `category_scores`, `per_task`, `failure_modes`, and `repeats` when the run has more than 1 repeat. [tool-calling.md](tool-calling.md) describes the fields and the scoring.

## quality.json

`run_quality` in `benchmarks/quality.py` writes this file. [methodology.md](methodology.md#answer-quality) describes the method. Top-level fields: `status`, `config` (`benchmark_version`, `sets`, `concurrency`, `retry_max_tokens`, `temperature`, `limit`, `start_time`, `end_time`), and `sets`. Each entry of `sets`:

| Field | Meaning |
|---|---|
| `status`, `error`, `config` | `completed`, or `failed` with the error text, for example a checksum mismatch. `config`: `max_tokens` (the cap), for GSM8K the `source` URL and its `sha256`, and for extraction the `seed`, the `mode`, and `prompts_sha256`. |
| `total`, `passed`, `pass_rate`, `errors` | Items, passed items at the cap, `passed / total`, and items whose request failed. A failed request fails its item. |
| `at_cap`, `retry_completed`, `retry_passed` | Items whose first answer has `finish_reason` `length`, retries that end before the retry cap, and the passed ones of them. |
| `elapsed_s`, `gpu`, `per_item` | Time of the set, its GPU window (or `null`), and one record per item: `id`, `expected` and `got` (a number as text, or the JSON object), `passed`, `finish_reason`, `output_tokens`, `answer_tail` (the last 200 characters), and `error` or `retry` (the same fields for the retry). |

## sandbox.json

Written by the sandbox step ([sandbox.md](sandbox.md)), with its own `benchmark_version`.

| Field | Unit | Meaning |
|---|---|---|
| `config` | | The `sandbox` keys with their defaults, `commits` (the full agent-eval and held-out commits), `sets`, `label` and `served_name`. |
| `start_time`, `end_time` | s | Unix times of the agent-eval run. |
| `exit_code` | | Exit code of `agent_eval.py`. |
| `prefix_cache` | | `enabled`, `block_size`, the measured `hits`, `queries` and `hit_rate` (%), and `best_hits` and `best_rate` (%) for the block size. |
| `point_dir` | | The agent-eval point: `rows.jsonl`, `point.json` and a `transcript.json` for each task run. |
| `report` | | The output of `agent_report.py --json`: for each model, set and family, the rate of each result with `rate`, `lo` and `hi` (%), the events H1 to H4, the stops, `median_s` and `median_completion_tokens`. |

In `summary.json`, `sandbox` holds `status`, `exit_code`, the runs, tasks, pass rate and hallucination rate of each
set, `prefix_cache_hit_rate` and `prefix_cache_best_rate`.

## spec_comparison.json

| Field | Unit | Meaning |
|---|---|---|
| `config.output_lengths` | tokens | `decode_lengths` of the model config. |
| `config.removed_server_flags` | | Speculative decoding arguments that the runner removed from `server.command`. `[]` when there were none. Old runs have no field. |
| `spec_enabled`, `spec_disabled` | | Copies of `spec_enabled.json` and `spec_disabled.json`. |
| `delta.<length>.tok_s_improvement_pct` | % | (enabled − disabled) / disabled × 100 of `tok_per_sec_avg`. |
| `delta.<length>.ttft_change_pct` | % | The same formula for `ttft_s`. |
| `by_class.status` | | `completed`, or `failed` when the class run of a variant failed. No `by_class` key with `--skip-decode-classes` or in old runs. |
| `by_class.config` | | `answer_tokens`, `reasoning_max_tokens`, and `repeats` of the class runs. |
| `by_class.errors` | | Only when `failed`: the error text for each failed variant (`spec_enabled`, `spec_disabled`). |
| `by_class.per_class.<class>.spec_enabled_tok_per_sec_median`, `spec_disabled_tok_per_sec_median` | tokens/s | `tok_per_sec_median` of the class in each variant. `null` when the class has no successful request or no entry. |
| `by_class.per_class.<class>.speedup` | ratio | enabled / disabled of the two medians, 3 decimals. `null` when a median is `null`. |
| `by_class.per_class.<class>.tok_s_improvement_pct` | % | (enabled − disabled) / disabled × 100 of the two medians. |
| `by_class.speedup_range` | | `speedup_min`, `speedup_max`, and their classes `min_class`, `max_class`. All `null` when no class has a speed-up. |
| `by_class.transcripts` | | `compared` and `identical`: the requests with text in both variants, and those with identical text. `per_class.<class>` has the same two counts. `differences[]` names each request that differs: `class`, `prompt_index`, `repeat`, `common_chars`, and the two text lengths. Two texts are identical when the shorter text is the start of the longer text. `repeat_check.<variant>` counts the repeats of one variant that give the same text as repeat 0 of their prompt; it compares nothing with `decode_class_repeats` 1. Runs before this field do not have it. |

`by_class` holds only the comparison. The raw class results are in `spec_enabled_classes.json` and `spec_disabled_classes.json`.

## CSV files and logs

| File | Columns or content |
|---|---|
| `gpu_samples.csv` | `gpu_mem_total_mib`, `gpu_mem_used_mib`, `gpu_mem_util_pct`, `gpu_power_w`, `gpu_util_pct`, `t` (Unix time, s), then `gpu_temp_c` (°C), `sys_temp_c` (°C), `sys_temp_zone`, `cpu_busy_cores`. One row per sample. The memory columns are empty on the GB10. The temperature columns come last, so the older columns keep their positions. |
| `memory_samples.csv` | `elapsed_s`, `timestamp`, `mem_total_gib`, `mem_available_gib`, `mem_used_gib` (total − available), `swap_used_gib`. From `/proc/meminfo`. |
| `memory_guard.json` | `floor_gib`, `warn_gib`, `interval_s`, `start_available_gib`, `min_available_gib`, `stopped_for_memory`, `return_code`. |
| `vllm.log`, `vllm_spec_*.log` | stdout and stderr of the vLLM process. |
| `model_config.yml` | Exact copy of the model config file. |

## Fields in old runs

Old run dirs differ from this page. [comparability.md](comparability.md) names the eras E0 to E5 and tells which metrics you can compare.

- Runs before the temperature change have no `gpu_temp_*` and `sys_temp_*` fields, and no temperature columns in `gpu_samples.csv`.
- Runs before December 2026 have no `memory` block and no `gpu.idle` block in `summary.json`, and no `model`, `server_limits`, and `reasoning_setup` in `environment.json`.

E0 runs (July 2026):

- The server command has no `--enable-per-request-metrics`, so all server timing fields are `null`.
- `ttft_breakdown.json` has no `post_queue_ms` field.
- The run dir has no `tool_calling.json`. The `tool_calling` entry in `summary.json` has no `failure_modes`.

E0 runs and the E1 full run `20261107_094900`:

- `prefill_scaling.json` holds `status: request_error` for each length. The client then had no `tokenize_prompt` method.

E0 and E1 runs:

- The `gpu` block of `summary.json` has no `duration_s`. A run with the decode step has `energy_per_token_wh` and no `decode_energy`.
- A `concurrency.json` file has no `prompt_mode` and no `prompt_length_method`. Every request sent the same prompt.

E1 runs (old TTFT split): the client set `post_queue_ms` to server TTFT − queue time. The vLLM server TTFT does not include the queue time, so this value subtracts the queue time two times. The error is equal to the queue time. It is small at concurrency 1 and larger with queueing.

- `ttft_breakdown.json` holds `post_queue_ms` and `aggregated.post_queue` values that are too low.
- `prefill_scaling.json` holds `engine_prefill_tps` values that are too high.
- The dashboard does not read `post_queue_ms`. It computes the post-queue median from `per_request[].server_ttft_s`, so it shows the correct value for old and new runs.

E0 to E2 runs:

- `summary.json` has no `harness` block and no `run_label`. `environment.json` has no `vllm_server_version`.
- `log_path` in `resolved_server.json` is not relative to the run dir. The E2 run holds an absolute path on the test machine.
- The `tool_calling` entry in `summary.json` has no `status`.
- In E1 and E2, `tool_calling.json` has no `config.request_timeout_s` and no `failure_modes.request_timeout`. The read timeout was 120 s. A timeout counts in `request_failed`.
