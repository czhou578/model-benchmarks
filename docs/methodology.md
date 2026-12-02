# Methodology

This page tells how `core_runner.py` takes each measurement. [results-schema.md](results-schema.md) lists the output fields. [model-config.md](model-config.md) lists the keys.

## Run sequence

1. The runner copies the model config to the run dir and writes `environment.json`. It reads the start memory point from `/proc/meminfo`.
2. In managed mode, it starts the server and writes `resolved_server.json`.
3. It waits for readiness (`ModelClient.wait_until_ready`):
   - It polls `GET /v1/models` every `ready_poll_s` seconds until the server returns HTTP 200.
   - It then sends the request `"hi"` with `max_tokens` 1 until the server returns HTTP 200. In chat mode, the request goes to `/v1/chat/completions` with a `messages` body. With `endpoint.chat: false`, it goes to `/v1/completions` with a `prompt` body.
   - At the time limit, the `TimeoutError` holds the last error. For an HTTP error, this is the status and the server body.
   - After readiness, it sends `GET /version`, `GET /v1/models`, and `GET /metrics`. It writes the server vLLM version, the model identity, and the server limits to `environment.json`.
4. It starts the GPU monitor.
5. It runs the benchmarks in this order: latency, deep context, TTFT breakdown, decode, decode per prompt class, reasoning, concurrency, mixed load, prefill scaling, prefix cache probes, FLOP analysis, tool calling, answer quality, speculative decoding comparison.
6. It reads the end memory point. It stops the GPU monitor and the managed server, and writes `summary.json`.

The readiness request in step 3 is the only warm-up before the first benchmark. Only the prefill and prefix cache benchmarks send warm-up requests of their own. All benchmarks send one request at a time, except the concurrency, mixed load, and answer quality benchmarks.

## Client-side TTFT

- `stream_generation` in `harness/client.py` records `start = time.time()` before it sends the HTTP request.
- The first-token time is the arrival time of the first stream event with text. In chat mode, the text is in `delta.reasoning` or `delta.content`. In completions mode, the client reads `choices[0].text`.
- TTFT is the first-token time minus `start`. It includes the HTTP connection, the server queue, and the prefill. It also includes the first decode step and the return trip of the first event.
- A reasoning model streams its thinking text in `delta.reasoning`. The first thinking token stops the TTFT clock. TTFT does not wait for the answer text.
- When no event with text arrives, TTFT is NaN. The latency and deep context benchmarks leave out that request. The decode benchmark writes `null`. The other benchmarks keep the NaN value in their statistics.

## Fixed values of each benchmark

Most of these values have no model config key. The table names the key where one exists.

| Benchmark | Prompt | `max_tokens` | Requests per setting | Cache salt | Warm-up and pauses |
|---|---|---|---|---|---|
| Latency | `build_prompt_of_length(n)` | 8 | `latency_repeats` | new UUID per request | none |
| Deep context | `build_prompt_of_length(n)` | `deep_context_output_tokens` (default 256) | `context_repeats` | new UUID per request | none |
| TTFT breakdown | document text, calibrated to the exact length | 1 | `ttft_repetitions` | new UUID per request | 0.5 s pause between requests |
| Decode | `build_prompt_of_length(128)` | each `decode_lengths` value | 1 | new UUID per request | none |
| Decode per prompt class | three fixed prompts per class in `benchmarks/decode_classes.py` | `decode_class_reasoning_max_tokens` (4096) + `decode_class_answer_tokens` (256); the client stops after the answer tokens | `decode_class_repeats` (1) per prompt | new UUID per request | none |
| Reasoning | `reasoning_prompts` | `reasoning_max_tokens` (4096) | 1 | new UUID per request | none |
| Concurrency | `build_distinct_prompts`: a distinct prompt per request, calibrated to 256 tokens | `concurrency_max_tokens` | `concurrency_requests_per_level` | new UUID per request, when the server accepts `cache_salt` | none |
| Mixed load | document text with a new tag, calibrated to the exact length; a story prompt for the decode stream | 1; the decode stream gets 256, then a budget | 1 per length and arrival count | new UUID per request, when the server accepts `cache_salt` | none |
| Prefill scaling | document text, calibrated to the exact length | 1 | `prefill_repetitions` | new UUID per measured request, `warmup_<n>` for the warm-up | one warm-up request per length, then 0.5 s pauses |
| Prefix cache probes | document text with a new tag, calibrated to the exact length | 1 | `prefix_cache_repetitions` × 3 | new UUID per repetition, shared by its cold, warm, and edit requests | one warm-up request per length |
| Tool calling | the task prompts | `tool_calling_max_tokens` | `tool_calling_repeats` (default 1) | new UUID per request | 0.5 s pause between tasks |
| Answer quality | GSM8K problems, extraction records | `quality_max_tokens` (GSM8K 2048, extraction 512), one retry at `quality_retry_max_tokens` (8192) | 1 per item | none | none |

All requests use temperature 0, except the concurrency requests, which use `concurrency_temperature`.

`build_prompt_of_length` repeats creative-writing text and cuts it to `n` tokens of tiktoken `cl100k_base`. The server counts tokens with the model tokenizer and adds the chat template, so its count differs from `n`.

## Answer quality

The speed benchmarks do not check the answers, and a quantized model can be fast and wrong. `run_quality` checks the answers with the method of the DGPP reference engine.

- GSM8K: the first 300 problems of the test file of `openai/grade-school-math`. The runner downloads the file once into the data cache and checks its SHA-256. A failed download or another checksum gives the set `status: failed`, and the run continues.
- The prompt asks for the final answer on the last line as `Answer: <number>`. The check reads the answer text after the last `</think>`, not the reasoning text. It takes the last number. It removes `$` and thousands commas, and compares the value with the number after `####` of the reference. Thus `18.0` equals `18`.
- Schema extraction: 100 invented records from a fixed seed (`extraction_items`). Person, order, and event records alternate. The prompt gives a short text and a flat JSON schema. The answer must parse as one JSON object with exactly the schema keys, the right types, and the right values. A number field takes an integer, and an integer field takes no float. In the default mode `response_format`, the request also carries `response_format: {type: json_schema, json_schema: {name, schema}}`. vLLM 0.33.0 turns this field into a structured-output grammar. A thinking model can spend the 512-token cap on its reasoning. `at_cap` and the retry counts then show it.
- An answer cut at the cap (`finish_reason` `length`) fails, also when its last number matches. A thinking model that reasons to the cap has no answer text. The answer gets one retry with the cap `quality_retry_max_tokens`. The score keeps the verdict of the first cap. `retry_completed` and `retry_passed` count the retries.
- A thread pool sends `quality_concurrency` requests at the same time, at temperature 0 and with no salt. The default is the slot count of the server (`--max-num-seqs`), else 8, the smallest slot count of the configs. The vLLM queue holds more requests, so a larger pool adds no speed. Batched requests can give a different answer from run to run.

## Repeats and percentiles

- `percentile(data, pct)` in `harness/stats.py` sorts the values. It interpolates in a straight line between the two nearest ranks, at rank `(n − 1) × pct / 100`.
- `stat_summary` calls `percentile` for p95. It also gives the mean, the median, the minimum, and the maximum.
- With 10 requests, p95 lies between the 9th and the 10th sorted value, and p99 is near the maximum. With 5 requests, p95 lies between the 4th and the 5th value.
- The runner takes one sample set per setting in each run. It does not repeat a whole run, and it reports no confidence intervals.

## Decode rate at depth

The deep context benchmark also measures the decode speed after a long prompt. A long agent session decodes with a deep context, and each decode step reads the whole KV cache.

- Each deep context request asks vLLM for per-chunk usage (`continuous_usage=True`). The TTFT and prefill fields keep their method. TTFT does not depend on `max_tokens`.
- `decode_at_depth` in `benchmarks/latency.py` gives one rate for each request. The rate is the tokens that arrive after the first text event, divided by the time after the first text event.
- The token counts come from the per-chunk usage. So an event with several tokens, for example with speculative decoding, counts all its tokens.
- The rate counts all output tokens: reasoning text and answer text. A thinking model thus gives the rate of its reasoning text. `decode_reasoning_share` tells the share of reasoning text.
- The event gap is the median time between two text events of one request. vLLM sends one event for each engine step. vLLM reports no step count, so the event gap is an estimate of the time of one engine pass. Network delays and merged events also change it.
- A request gives no rate when it stops before `max_tokens`, when it has fewer than two text events, or when the server sends no per-chunk usage. Such a request still counts in the TTFT statistics.
- The decode fields are statistics over the requests with a rate. The median is the main value.

Compare the decode rate between the depths of one model. A thinking model and a model without thinking decode different text, so a comparison between them is less exact. The rate also comes from the client clock, so it includes the network time of each event.

## Cache isolation

- `ModelClient.generate(..., cache_salt=...)` puts `cache_salt` at the top level of the request body. vLLM then does not share prefix-cache blocks between requests with different salts.
- The client decides the salt mode once and keeps it in `ModelClient.cache_salt_supported`. The first salted request or `preflight_cache_salt()` sets it.
- The first salted request can get HTTP 400 with a body that contains `cache_salt`. Then the client sends the request again with ` salt=<value>` added to the prompt text. All later requests use this text salt. The text salt changes the prompt and its token count a little.
- Any other HTTP error raises `ServerHTTPError`, a subclass of `requests.HTTPError`. Its message holds the status code and the first 1000 characters of the server body. For example, a prompt above `--max-model-len` gives HTTP 400 with the vLLM error text.
- The deep context benchmark records a failed length and goes on to the next length. A connection error, or an HTTP error with `memory` or `oom` in its text, gives `status: oom`. Any other error gives `status: request_error`. The `error` field holds the exception type and message.
- The TTFT breakdown and prefill benchmarks call `preflight_cache_salt()` once. It sends one short request with a `cache_salt`. The result goes to `cache_isolation_method`: `cache_salt` when the server accepts the field, else `text_salt`.
- The prefill benchmark records `cached_tokens` for each request. A value of 0 shows that the request missed the prefix cache.
- The concurrency benchmark sends a salt only when `preflight_cache_salt()` returns `True`. Then `cache_isolation_method` is `cache_salt`. Else the benchmark sends no salt, and the distinct prompt text isolates the requests. `cache_isolation_method` then is `distinct_text`.

## TTFT breakdown

- The server must run with `--enable-per-request-metrics`. vLLM then adds a `metrics` object to the last stream chunk.
- Scheduler delay is the server queue time (`queue_time_ms`). vLLM measures it from the time the request enters the queue to the time the scheduler first schedules it.
- Post-queue time is the server TTFT (`time_to_first_token_ms`). vLLM measures it from the time the scheduler first schedules the request to the first token. It does not include the queue time, so the benchmark does not subtract the queue time from it. It covers the prefill and the first decode step.
- vLLM 0.25.1 and 0.33.0 use the same definitions for both fields.
- vLLM does not report a prefill time, so `prefill_ms` and `first_decode_ms` stay `null`.
- `prepare_exact_prompt` builds the prompt, as in the prefill benchmark. `actual_tokens` holds the server `/tokenize` count, chat template included.
- The calibration runs before the GPU window of the length opens. When the calibration fails, the length gets `status: request_error` and no window.
- Old runs used `"hello world "` × `n // 2`, so the length was approximate. In run 20261108_132808, the server count was 52 tokens above `n` at each length.
- After an error whose text contains `memory` or `oom`, the benchmark skips all later lengths in the list.

## Prefill scaling

- `prepare_exact_prompt` builds fixed document text. It counts tokens with the server `/tokenize` endpoint and the chat template. A binary search finds a text prefix with exactly the target token count.
- When no exact prefix exists, it uses the nearest prefix below the target. `prompt_length_tolerance` then is above 0.
- Effective prefill rate is `prompt_tokens / client TTFT`.
- Engine prefill rate uses the server prefill time when the server reports one. vLLM does not, so the rate is `prompt_tokens / server TTFT`. The vLLM server TTFT does not include the queue time. It includes the first decode step.
- After an out-of-memory error or a lost connection, the benchmark skips all later lengths in the list.
- Before this benchmark, the runner records an idle GPU baseline of `int(idle_baseline_s / monitor_interval_s)` samples. `idle_baseline_s` defaults to 5. Only the prefill windows use it.
- The whole-run GPU data gets an `idle` block from the same samples: the mean power, the temperatures, and the busy CPU cores of the loaded server with no request. The baseline comes directly after the step before it, so the system is still warm. Read the idle temperature as "after `idle_baseline_s` seconds without a request", not as a cold value. The two speed configs set `idle_baseline_s` to 30.
- `window_energy_per_input_token_wh` divides the window energy by the input tokens of the warm-up request and of all successful repetitions.
- The GPU window of a length opens after `prepare_exact_prompt`. So the window energy and `duration_s` do not include the `/tokenize` requests of the calibration. In old runs, the window opened before the calibration.
- `server_cache_settings.prefix_caching` records the prefix-caching flag of the managed server command. The value is `null` when the command has no flag or the server is external.

## Prefix cache probes

- An agent loop sends its full history again on each turn. The other benchmarks miss the prefix cache on purpose. This benchmark measures the cache hits.
- Each repetition gets a new text: a new tag (`Probe <hex>.`) and document text, calibrated to the exact length. The tag makes the first block unique, so a cold request hits no block of an earlier request. This also holds with a text salt, because the client appends the text salt at the end.
- Each repetition sends three requests with one new salt and `max_tokens` 1. The cold request sends the text. The warm request sends the same text. The edit request sends the text with the word order of one sentence reversed.
- The edited sentence is the first sentence after `edit_position` × the text length. The default 0.875 matches a reference case: a prompt of 8K tokens with one line changed at 7K.
- Two `/tokenize` requests give the first changed token and the token count change (`edit_token_delta`). vLLM can reuse the full blocks before the first changed token. `expected_cached_share` is that share.
- The benchmark reads `enable_prefix_caching` and `block_size` from `/metrics`. When the cache is off, it sends no probe and writes `status: prefix_cache_off`.
- vLLM reports `cached_tokens` only with `--enable-prompt-tokens-details`. Without it, every length gets `status: no_cached_tokens`, and the cached shares are 0. The TTFT values and the speed-ups stay valid, so read the cache effect from them.
- The speed configs in `models/` keep the prefix cache off. The configs in `models/prefix_cache/` are the same servers with the cache on and with `--enable-prompt-tokens-details`. Run them with `--only-prefix-cache`: the runner then runs only this step.
- A cold request with `cached_tokens` above 0 gives `status: cold_cache_hit`. Then the cold TTFT is not a cold value.
- After an out-of-memory error or a lost connection, the benchmark skips all later lengths in the list.

## Decode per prompt class

With speculative decoding, the decode rate depends on the output content. Code and math get more accepted draft tokens than chat. The decode benchmark uses one creative-writing prompt, so it shows only one point of this range.

- The benchmark has five classes: prose, code, JSON, math, and chat. Each class has three fixed, short prompts. Each prompt asks for at least 256 tokens of its class.
- The benchmark sends one request at a time, with temperature 0.
- The rate covers the answer text only. The answer window starts at the first stream event with answer text (`delta.content`). It ends at the last event with text. Reasoning text (`delta.reasoning`) comes before the window.
- The rate of a request is the tokens that arrive after the window start, divided by the length of the window. The token counts come from the per-chunk usage of the server (`continuous_usage_stats`). The tokens of the first answer event are not in the count, because their decode time is before the window.
- `event_gap_median_ms` is the median gap between two stream events in the window. `tokens_per_event` is the window tokens divided by the number of gaps. One event is one engine step of vLLM, so the two fields estimate the time of one decode pass and the tokens of one pass. With speculative decoding, `tokens_per_event` above 1 shows accepted draft tokens.
- The client closes the stream when `decode_class_answer_tokens` tokens arrived in the window. vLLM then stops the request. `finish_reason` is then `client_stop`. So a thinking model and a model without thinking give the same number of answer tokens.
- The request `max_tokens` is `decode_class_reasoning_max_tokens` + `decode_class_answer_tokens`. A model that uses all of these tokens for reasoning text gives no rate. Such a request is not a successful request.
- The class rate is the median rate of the successful requests of the class. The class range is the lowest and the highest class rate.
- A failed request gets an `error` entry, and the benchmark goes on to the next request. A class without a successful request has no median and is not part of the range.
- These fixed values (temperature 0, 256 tokens, three prompts per class, the median) follow the per-class decode report of the DGPP inference engine.

Limits:

- A server without per-chunk usage gives no exact token count and no client stop. The window tokens are then a `count_tokens` estimate of the answer text, and `answer_window_exact` is `false`. The stream then runs to its end.
- A server without a reasoning parser sends the thinking text as answer text, between think tags. The window then starts at the first thinking token, and `window_scope` is `all_text`. The rate then also covers reasoning text.
- An answer can stop before `decode_class_answer_tokens`. Read `answer_window_tokens` before you compare classes. A short window gives a less stable rate.
- A thinking model makes the step longer, because each request also decodes the reasoning text.

`reasoning_tokens`, `answer_tokens`, and `reasoning_share` are `count_tokens` estimates of the two texts. They show how much of the stream was reasoning text. The split reads `delta.reasoning`, else the think tags. It does not use the marker phrases of the decode benchmark, because math answers contain phrases such as "first,".

`benchmark_version` 1 measured all output tokens of a 256-token request. For a thinking model, that was the rate of reasoning text. Do not compare version 1 with version 2.

## Concurrency

The benchmark holds these values constant at each level: the prompt length, `max_tokens`, the temperature, and the total number of requests (`concurrency_requests_per_level`). Only the number of worker threads changes. It is equal to the level.

Each request sends its own prompt (`prompt_mode: "distinct"`):

- `build_source_text(k)` starts prompt `k` with a subject, a setting, and a style. The subject changes with each `k`. So the text differs from the first words, and the prefix cache cannot share blocks of the prompt text. Only the chat template prefix stays the same.
- A shuffle with the fixed seed `concurrency-prompt-<k>` orders the body sentences. So the prompts are the same in each run.
- Prompt `k` goes to request `k % concurrency_requests_per_level` of the level at position `k // concurrency_requests_per_level`. No level repeats a prompt of an earlier level. So speculative methods such as suffix decoding cannot learn from earlier outputs of the same prompt.
- The benchmark builds all prompts before the first level. The build time is not part of the wall time.
- When the server `/tokenize` endpoint works, `calibrate_prompt` cuts each prompt to exactly 256 server tokens, chat template included. `prompt_length_method` then is `server_tokenize`.
- When `/tokenize` fails, the client count (`count_tokens`) sets the length. `prompt_length_method` then is `client_estimate`. The server counts can then differ between requests. A check with the Qwen3.8-27B tokenizer gave server counts from 307 to 310 tokens for 80 prompts of 256 cl100k tokens. Read `individual_requests[].prompt_tokens` for the server counts.
- Runs before this change sent one prompt, `build_prompt_of_length(256)`, to every request. Their results have no `prompt_mode`. With prefix caching on, their throughput can be too high and their TTFT can be too low. Do not compare them with distinct-prompt runs.

- Wall time runs from the first submit to the last completion. Aggregate throughput is the output tokens of all successful requests divided by the wall time.
- A request can stop at the end-of-sequence token before `max_tokens`. So output lengths can differ.
- When `concurrency_requests_per_level` is below a level, fewer requests than workers run at that level. The runner prints a warning at the start.

## Mixed load

Several agents often share one server. One agent decodes a long answer, and another agent sends a long history. The concurrency benchmark sends equal short requests, so it does not show this case.

- A decode stream alone gives the baseline rate: a story prompt, 256 tokens, with per-chunk usage. The kind of decode text does not matter.
- For each length in `mixed_load_lengths` and each count in `mixed_load_arrivals`, that count of long prompts arrives together without a decode stream, with `max_tokens` 1. This gives the baseline TTFT.
- Then a new decode stream starts. After the baseline decode TTFT plus 2 s, the same count of new long prompts arrives together.
- Each long prompt starts with a new tag. Each request also gets a new salt when the server accepts `cache_salt`. So no long prompt hits the prefix cache. The prefill window starts when the first long request starts. It ends at the last first token of a long request. `cut_stream` cuts the decode stream into the parts before, during, and after the window. An event time is the request start plus the TTFT plus the sum of the earlier gaps.
- The decode budget is the baseline rate × (2 s + 2 × the longest baseline TTFT + 2 s), at most `mixed_load_max_decode_tokens`. A stream that ends before the window end gives `status: stream_ended_early` and no rate during the window.
- After an out-of-memory error or a lost connection, the benchmark skips all later lengths in the list.
- Limits: the client gives no event callback and no absolute event times. So the long prompts arrive after a fixed time, not after a token count. The request start is `time.time()` before the call, not the start time inside the client.

## Speculative decoding comparison (`--compare-spec`)

The comparison needs managed mode and `speculative_config`. It runs after all other benchmarks:

1. The runner stops the main server.
2. It removes the speculative decoding flags from `server.command` (`strip_spec_flags`). It starts the server with that command plus `--speculative-config <speculative_config>`. It waits for readiness, runs the decode benchmark over `decode_lengths`, and stops the server.
3. It starts the server with the command without speculative decoding flags, and runs the decode benchmark again.
4. It compares `tok_per_sec_avg` and `ttft_s` of the two variants for each length.

In steps 2 and 3, the runner also runs the per-class decode benchmark (`run_decode_classes`) on the same server start.
`compare_spec_class_results` then compares `tok_per_sec_median` of each prompt class:

- `speedup` is the enabled median divided by the disabled median.
- `transcripts` compares the output text of each request in the two variants. At temperature 0, speculative decoding must not change the text. The client stops each stream after a number of answer tokens, so the two texts can end at different places. Thus two texts are identical when the shorter text is the start of the longer text. A difference can come from the draft, or from numeric noise between two server starts.
- Read `transcripts.repeat_check` first. It needs `decode_class_repeats` 2 or more. It shows if one variant gives the same text two times for the same prompt. A server that does not, also gives different texts between the two variants, and the comparison then says nothing about speculative decoding. One live check found such a server: the same request at temperature 0 gave two texts that differed after 63 characters.
- The speed-up depends on the output content. So one prompt shows only one point of the range.
- The keys `decode_class_answer_tokens`, `decode_class_reasoning_max_tokens`, and `decode_class_repeats` apply. The medians are rates of the answer text.
- `--skip-decode-classes` removes the class part. `spec_comparison.json` then has no `by_class` key.
- If the class run of a variant fails, the runner records `by_class.status: failed` and the error. The length comparison continues.

- Each variant sends one request per length.
- The GPU monitor runs during both variants. Their samples are part of the run totals.
- The runner removes a `--speculative-config` flag that `server.command` already contains. So the disabled variant does not use speculative decoding. Runs before this change used speculative decoding in both variants when `server.command` had the flag.
- With speculative decoding, one stream event can carry several tokens. The decode benchmark asks vLLM for per-chunk usage, so `tok_per_sec_peak`, `tok_per_sec_min`, and `tok_per_sec_median` count all tokens of an event. Read `rate_method` before you compare these fields.
- `engine_tok_per_sec` in `decode.json` uses the server clock: `(output tokens − 1) / generation_time_ms`. vLLM 0.33.0 measures that time from the first output token to the last one. So the rate has no prefill time, no first token, and no client or network time.

## GPU samples

- `GpuMonitor` (in `harness/telemetry.py`) starts after the endpoint is ready, and stops at the end of the run. It does not cover the model load.
- A background thread calls `nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu`. It reads only the first GPU line. Then it waits `monitor_interval_s`.
- Each sample holds all six values. A missing column, or a value that is not a number, gives an empty cell in `gpu_samples.csv`. If the column count is not six, the monitor prints one warning and drops the extra columns.
- In the same sample, the monitor reads each `/sys/class/thermal/thermal_zone*/temp` file. It records the highest value as `sys_temp_c` and the `type` of that zone as `sys_temp_zone`. It finds the zones one time, when it starts. It skips a zone file that it cannot read. Without a readable zone, both cells are empty.
- The sysfs reads take about 0.1 ms for seven zones. The `nvidia-smi` call takes about 30 ms. Thus the temperature reads do not change the sample period.
- A high temperature can make the system throttle the GPU. Read `gpu_temp_peak_c` and `sys_temp_peak_c` before you call a slow run a slow model.
- In the same sample, the monitor reads the first line of `/proc/stat`. `cpu_busy_cores` is the share of busy CPU time since the last sample, multiplied by the number of cores. Idle time and I/O wait time are not busy time. The value counts all processes of the system. So it shows the CPU use of the model server only when no other work runs. A server that keeps a core busy while it waits shows as about 1 busy core in an idle window.
- The real sample period is longer than `monitor_interval_s`, because the `nvidia-smi` call also takes time.
- `gpu_energy_wh` in `harness/telemetry.py` integrates the power over the real sample timestamps with the trapezoid rule. It does not use `monitor_interval_s`.
- For a time window, `gpu_energy_wh` interpolates the power at the window start and at the window stop. Outside the sampled span, it holds the nearest power value.
- The whole-run `energy_wh` depends on the benchmarks that the run includes. Do not compare it between runs with different benchmark sets.
- The runner records the start and the end of the decode benchmark. `decode_energy.energy_per_output_token_wh` is the GPU energy in that window divided by the decode output tokens.
- The TTFT breakdown and prefill benchmarks open a named window for each length. A window collects the samples taken while it is open. A short window can have no sample, and then it has no summary.
- The window energy uses the window start and stop times, not the window samples only.
- Old runs have no `duration_s` in the `gpu` block of `summary.json`. They used mean power × number of samples × `monitor_interval_s`. Their energy values are about 6% too low. [results-schema.md](results-schema.md#units-and-known-ambiguities) lists the other old errors.
- On the DGX Spark, `nvidia-smi` reports `[N/A]` for `memory.used` and `memory.total`. `memory_guard.py` records host memory from `/proc/meminfo` instead. See [dgx-spark.md](dgx-spark.md).

## FLOP analysis

The FLOP analysis is an estimate from the model architecture. It sends no timed requests and measures nothing.

- It computes the FLOPs of one decode step at each context length in `flop_analysis_lengths`.
- It computes the FLOPs of one prefill request at each of these lengths.
- It counts 2 FLOPs per multiply-accumulate. The totals leave out the operations in `omitted_non_matmul`, for example norms and RoPE.
- Linear-attention prefill uses the 64-token chunked algorithm.

The code is in the package `benchmarks/architecture_flops/`. Run `python -m benchmarks.architecture_flops [config.yml]` to print the analysis of one model config. Without a path, the command reads `models/legacy/qwen3.6_35b_redhat_nvfp4.yml`. The `--help` option prints the usage.

| Module | Contents |
|---|---|
| `analysis.py` | `run_flops_analysis`: the entry point, the status, and the warnings. |
| `loader.py` | `load_architecture_config`: the model reference and the config sources. |
| `config.py` | `normalize_config`, `detect_features`, `missing_required_fields`, and the config records. |
| `model.py` | `ModelFlopsEstimator`: the decode and prefill totals of the model. |
| `attention.py`, `linear_attention.py`, `ffn.py`, `lm_head.py` | The estimator of each layer component. |
| `component.py` | `ComponentResult`: the FLOPs of one layer component, and the linear-attention state bytes. |

If the config itself sets the hidden size, the layer count, the vocabulary size, and the attention and KV head counts, `run_flops_analysis` uses it directly. Each of these fields can use any alias that `normalize_config` reads, for example `n_layer` or `d_model`. Otherwise `load_architecture_config` tries these config sources in order. The first complete config wins.

1. A local file: `architecture_config_path`, or a local path in the model reference.
2. Hugging Face `AutoConfig.from_pretrained`. It runs only when no complete local config exists. It needs the `transformers` package, which is not a dependency of this repo. Without the package, `warnings` tells you to install it or to set `architecture_config_path`.

Caution: `architecture_trust_remote_code: true` lets the Hugging Face lookup run Python code from the model repository. The default is `false`.

The estimator reads all dimensions from the config. It supports full attention, Gated DeltaNet linear attention, a MoE FFN, and a dense FFN. A config without these fields gets `estimate_status: unsupported` and a list of `warnings`. `estimate_status` is `exact_from_config` when the text `model_type` starts with `qwen3_5` or `qwen3_6`, else `approximate`.

- `architecture.model` is the text `model_type` without the `_text` suffix, for example `qwen3_5_moe` (Qwen3.6-35B-A3B) or `qwen3_5` (Qwen3.8-27B).
- The dense FFN has 3 matrices (gate, up, down) for a gated model, else 2. Its key is `dense_ffn`.
- Old runs labeled every `qwen3_5*` model `qwen3.5-35b-a3b`. They accepted only the Qwen3.6-35B-A3B dimensions, so Qwen3.8-27B got `unsupported`.
- Old runs counted the attention and linear-attention prefill terms one time per prompt token, but each term already covers all prompt tokens. So their prefill values were too high by a factor of the prompt length. Their MoE, lm_head, and decode values are correct.
- Old runs also tried the server `/v1/models` response as a third source. vLLM sends no config there, so that source never worked. Old runs passed `trust_remote_code=True` without an opt-in.

## Limits

- One machine: the results in this repo come from one DGX Spark. `environment.json` records no CPU, OS, or host memory data.
- Client-side timing: TTFT and the rates use the client wall clock. They include HTTP and network time.
- Small samples: the default repeats are 10 or 5. The decode and reasoning benchmarks send one request per setting. The runner has no seed option and no run-level repeats.
- Model revision: `model.revision` and `model.fingerprint` in `environment.json` come from the runner's own Hugging Face cache. A server in a container with another cache, or a model path that the runner cannot see, gives `null`. A local folder has no revision, and its fingerprint uses the file sizes, not the weight data.
- Version source: `environment.json` reads the torch and vLLM versions from the Python that runs `core_runner.py`. A managed server from another environment can use other versions. From era E3, `vllm_server_version` holds the version that the server reports. Use it for the server version.
- External mode: the runner writes no `resolved_server.json` and no `vllm.log`. Of the server settings, the run dir records only the `server_limits` that the server reports.
- Token estimates: reasoning token counts use tiktoken `cl100k_base`, not the model tokenizer.
- FLOP analysis: it supports Qwen3.5-family models only (Gated DeltaNet and full attention, with a MoE or a dense FFN).
