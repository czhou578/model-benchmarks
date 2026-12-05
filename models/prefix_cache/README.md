# Prefix cache configs

These configs serve a model with the prefix cache on, for the prefix cache step only
([docs/methodology.md](../../docs/methodology.md)). Run them with `--only-prefix-cache`. `batch_run.py` does not read
this folder.

They differ from the speed configs in `models/` in two server flags: `--enable-prefix-caching` replaces
`--no-enable-prefix-caching`, and `--enable-prompt-tokens-details` makes vLLM report `cached_tokens`. All other
server arguments are the same. `tests/test_model_configs.py` checks this.

| Config | Speed config | Status |
|---|---|---|
| `qwen3.8_27b_nvidia_nvfp4.yml` | `models/qwen3.8_27b_nvidia_nvfp4.yml` | Not run yet |
| `inkling2_mini_26b_a3b_thinkingmachines_nvfp4.yml` | `models/inkling2_mini_26b_a3b_thinkingmachines_nvfp4.yml` | Not run yet |
| `qwen4_35b_a3b_qwen_fp8.yml` | `models/qwen4_35b_a3b_qwen_fp8.yml` | Run on 2026-12-04 |

The run dir name ends in `-prefix-cache`, so the results stay apart from the speed runs.
