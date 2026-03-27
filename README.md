# H1 Experiment — EvalScope vs Harbor orchestration overhead

This directory contains a **controlled Terminal-Bench / Harbor harness** used to compare two ways of driving the same tasks: **Harbor-native batch runs** vs **EvalScope-style per-task loops** (one orchestrator and one `asyncio.run` per task). A companion **H2** script checks whether that difference affects **outcomes** (pass/fail agreement), not just wall time.

## Repository layout

| Path | Role |
|------|------|
| [`run.sh`](run.sh) | End-to-end H1: `setup.sh` → `serve_model.sh` → `run_experiment.py` → remove vLLM container. |
| [`run_h2.sh`](run_h2.sh) | Same idea for H2: setup → serve → `run_experiment_h2.py` → cleanup. |
| [`setup.sh`](setup.sh) | Creates Python 3.12 `.venv` via **uv**, installs **Harbor** (pinned), **pandas**, **tabulate**, upgrades **LiteLLM**, pulls `vllm/vllm-openai:latest`. |
| [`serve_model.sh`](serve_model.sh) | Starts **vLLM** in Docker (`CONTAINER_NAME` default `h1-vllm-qwen3`, port **8099**). Logs under `logs/` (see script header for `MODEL_NAME`, `MAX_MODEL_LEN`, `GPU_MEMORY_UTILIZATION`, `VLLM_EXTRA_ARGS`, `HF_TOKEN`, …). |
| [`run_experiment.py`](run_experiment.py) | **H1** timing experiment (conditions A / B / C, optional cProfile). |
| [`run_experiment_h2.py`](run_experiment_h2.py) | **H2** agreement / pass-rate experiment (A vs B, optional C). |
| [`terminal_bench_dataset.py`](terminal_bench_dataset.py) | Loads tasks to match **compactifai_eval_interface** / cai-eval: `hard` = 44-task AA subset (local registry); `v2` = 89 tasks (Harbor `terminal-bench` @ 2.0). **No cai_eval install required.** |
| `.dataset_cache/` | Default Harbor dataset download/cache (override with `--dataset-cache`). |
| `h1_results/` | Default H1 outputs (timestamped subfolders unless `--no-run-subdir`). |
| `h2_results/` | Default H2 outputs (`h2_results.json` plus per-repeat `trials_*` trees). |
| `logs/` | vLLM log files when `serve_model.sh` streams to disk (default). |

## What H1 tests

**Hypothesis H1:** Running Terminal-Bench through an EvalScope-like adapter is slower than Harbor’s native `Job`/orchestrator because the adapter-style path tends to:

1. Create a **new Harbor orchestrator per task** (vs one for the whole batch).
2. Call **`asyncio.run()` per task** (vs one event loop for the batch).
3. Run with **`n_concurrent_trials=1`** inside the orchestrator (vs native parallel **C**, which raises concurrency).

## H1 conditions

| Condition | Orchestrators | `n_concurrent_trials` | `asyncio.run` calls | Meaning |
|-----------|--------------|------------------------|----------------------|---------|
| **A** | 1 (all trials) | 1 | 1 | Harbor-native **serial** |
| **B** | N (one per trial) | 1 | N | EvalScope-style **per-task** loop |
| **C** | 1 (all trials) | 8 (configurable via `--n-concurrent`) | 1 | Harbor-native **parallel** (default matches YAML `eval_batch_size`) |

- **A vs B** isolates repeated orchestrator setup + event-loop overhead.
- **C vs B** shows the full practical gap (**overhead + lost parallelism**).

## Quick start (H1)

```bash
# One command: setup → serve model → run → cleanup
bash run.sh

# Forward any run_experiment.py flags
bash run.sh --n-tasks 10 --max-turns 20 --runs 1

# cProfile per phase (compare hot paths across A / B / C, not only wall time)
bash run.sh --profile --n-tasks 5
# Artifacts: h1_results/<run_id>/profiles/*.prof and *.txt
# Example: snakeviz h1_results/<run_id>/profiles/A__asyncio_run.prof
```

### Profiling (`run_experiment.py`)

| Flag | Default | Meaning |
|------|---------|--------|
| `--profile` | off | Enable cProfile for each condition |
| `--profile-dir` | `{run_dir}/profiles` | Where to write `.prof` / `.txt` |
| `--profile-top` | `60` | Rows in each `.txt` (cumulative time) |

**Profile filename prefix (`{tag}`):** With `--runs 1`, `tag` is just `A`, `B`, or `C`. With **`--runs` > 1**, each repetition gets a numeric suffix: **`A0`, `B0`, `C0`, `A1`, …** (same convention as `trials_A0/`, etc.). Profile stems look like `{tag}__create_orchestrator` and `{tag}__asyncio_run`.

**Condition B:** per-task phases `{tag}__taskNN_create_orchestrator` / `{tag}__taskNN_asyncio_run`, plus merged summaries `{tag}__MERGED_all_task_create_orchestrator.txt` and `{tag}__MERGED_all_task_asyncio_run.txt`.

**Execution order:** Outer loop is **run index**, inner loop is **condition**. For default `A,B,C` and `--runs 3`, order is `A0, B0, C0, A1, B1, C1, A2, B2, C2`. Within each block, **A runs before B before C** (useful for Docker cache: first condition in each block is serial native).

## `run.sh` vs `run_experiment.py`

- **`bash run.sh`** — Recommended default: full pipeline including vLLM lifecycle.
- **`.venv/bin/python run_experiment.py`** — Use when vLLM is **already** running or you are iterating on flags without restarting the container. Requires a prior `setup.sh` so `.venv` exists.

## Step-by-step (manual / debugging)

```bash
bash setup.sh
bash serve_model.sh

.venv/bin/python run_experiment.py \
    --n-tasks 5 \
    --max-turns 100 \
    --max-model-len 8192 \
    --conditions A,B,C \
    --runs 3

docker rm -f h1-vllm-qwen3
```

`--max-model-len` must match vLLM’s `--max-model-len` (defaults **8192** in both `run_experiment.py` and `serve_model.sh`). If you change one, change the other (or set `MAX_MODEL_LEN` when launching `serve_model.sh`).

## H1 experiment options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `openai/Qwen/Qwen3-0.6B` | LiteLLM model id |
| `--api-base` | `http://localhost:8099/v1` | OpenAI-compatible base (vLLM) |
| `--agent` | `terminus-2` | Harbor agent |
| `--dataset` | `hard` | `hard` = 44 AA tasks; `v2` = 89 tasks — **match** cai-eval `dataset:` |
| `--n-tasks` | `5` | First *N* tasks (max 44 / 89 by dataset) |
| `--max-turns` | `100` | Agent turn limit |
| `--max-model-len` | `8192` | Context / vLLM alignment |
| `--n-concurrent` | `8` | Condition **C** only (`n_concurrent_trials` / YAML `eval_batch_size`) |
| `--timeout-multiplier` | `96` | Trial timeout scale (YAML default) |
| `--temperature` | `0.0` | Sampling temperature |
| `--conditions` | `A,B,C` | Subset of `A`, `B`, `C` |
| `--runs` | `3` | Full repeats per condition (all selected tasks each time; see `ExperimentConfig` note vs YAML `repeats`) |
| `--output-dir` | `h1_results` | Base directory |
| `--run-id` | timestamp | Subfolder under `--output-dir` |
| `--no-run-subdir` | off | Write directly into `--output-dir` |
| `--dataset-cache` | `.dataset_cache` | Harbor download cache |
| `--skip-api-check` | off | Skip HTTP preflight to `--api-base` |

## H1 output

Each run (unless `--no-run-subdir`) uses **`h1_results/YYYYMMDD_HHMMSS/`** (or `--run-id`).

| Artifact | Contents |
|----------|----------|
| `results.json` | Per-condition results: wall time, optional `timing_breakdown`, rewards, … |
| `timing_comparison.json` | Timing slices only, for quick A/B/C diffs |
| `config.json` | Resolved run config (`run_directory`, `task_names`, `dataset_variant`, profiling metadata, …) |
| `trials_{tag}/` | Harbor trial trees per condition/repetition |
| `profiles/` | Present only with `--profile` |

Console **TIMING BREAKDOWN**: **Wall create / Wall run** follow `perf_counter` around the same boundaries as cProfile; **CPU** columns (if profiling) sum cProfile `tottime` (mostly Python CPU — waits on Docker/LLM skew **wall**). For **B**, wall “create” is the **sum** of per-task orchestrator construction; compare to **A**’s single create to see repeated-setup cost.

## H2 — outcomes / agreement (not timing)

**Hypothesis H2:** EvalScope-style orchestration (**B**) might change **verdicts** vs native **A** (ordering, concurrency, partial failures) even when model and tasks match.

| Item | Detail |
|------|--------|
| **Script** | `run_experiment_h2.py` (or `bash run_h2.sh …`) |
| **Main output** | `h2_results/h2_results.json` (config, summary, `per_repeat` blocks) |
| **Trials** | `h2_results/trials_{tag}/` with `tag` like `A_rep0`, `B_rep0`, … |
| **Default conditions** | `A,B` (add `C` via `--conditions A,B,C`) |
| **Defaults vs H1** | `--timeout-multiplier` default is **1.0** here (H1 uses **96** for YAML parity). Pass **`--timeout-multiplier 96`** if you want the same trial timeouts as terminal-bench.yaml. |
| **`--n-concurrent`** | Default **4** for condition **C** only (H1 default **8**). |

**Metrics:** pass rate per condition; **agreement rate** A vs B (same task order, binary reward); **Cohen’s kappa** on valid pairs; **`--outcome-repeats`** to see run-to-run spread (use **`--temperature 0`** to reduce sampling noise).

**Example (larger model; align `MODEL_NAME` with `--model`):**

```bash
cd ~/h1_experiment
export MODEL_NAME=Qwen/Qwen3-8B
export MAX_MODEL_LEN=8192
bash setup.sh
bash serve_model.sh
.venv/bin/python run_experiment_h2.py \
  --model openai/Qwen/Qwen3-8B \
  --n-tasks 10 \
  --max-turns 80 \
  --outcome-repeats 3 \
  --temperature 0
docker rm -f h1-vllm-qwen3
```

One-shot:

```bash
MODEL_NAME=Qwen/Qwen3-8B MAX_MODEL_LEN=8192 bash run_h2.sh \
  --model openai/Qwen/Qwen3-8B \
  --n-tasks 10 --max-turns 80 --outcome-repeats 3 --temperature 0
```

**Interpretation:** High agreement and similar pass rates → integration mostly affects **time** (H1). Low agreement → do not treat EvalScope-path and Harbor-native scores as interchangeable without a calibration run.

## Troubleshooting

- **`OpenAIException` / connection errors:** Harbor cannot reach `--api-base`. Start vLLM before `run_experiment.py`, or use `bash run.sh` / `run_h2.sh` so `serve_model.sh` runs first. Preflight runs unless you pass `--skip-api-check`.

## Notes

- **Qwen3-0.6B** will fail most tasks; for H1 that is acceptable if the goal is **wall-clock** and orchestration overhead. Shorter `--max-turns` keeps trials cheap.
- For stabler timing, use **`--runs 3`** and compare medians or distributions across the serialized tags (`A0`…`A2`, etc.).
