"""
H1 Experiment: EvalScope-style vs Harbor-native orchestration overhead.

Conditions (all use the SAME tasks, agent, model, environment):

  A  – "Harbor-native serial":   1 orchestrator, N trial_configs, n_concurrent=1, 1× asyncio.run
  B  – "EvalScope-style":        N × (1 orchestrator, 1 trial_config, n_concurrent=1, 1× asyncio.run)
  C  – "Harbor-native parallel":  1 orchestrator, N trial_configs, n_concurrent=8 (default), 1× asyncio.run

Comparing A vs B isolates the per-task orchestrator + event-loop overhead.
Comparing C vs B shows the full real-world gap (overhead + parallelism).
"""

import argparse
import asyncio
import cProfile
import io
import json
import pstats
import shutil
import sys
import time
from datetime import datetime
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

from harbor.models.trial.config import (
    AgentConfig,
    EnvironmentConfig,
    TaskConfig,
    TrialConfig,
    VerifierConfig,
)
from harbor.orchestrators.factory import OrchestratorFactory

import litellm


def lite_llm_model_info(max_context: int) -> dict:
    """LiteLLM/Harbor: register context window so get_model_info stops falling back to 1M tokens."""
    out = min(max_context // 2, 2048)
    return {
        "litellm_provider": "openai",
        "mode": "chat",
        "max_tokens": max_context,
        "max_input_tokens": max_context,
        "max_output_tokens": out,
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
    }


def register_litellm_model(model_name: str, max_context: int) -> None:
    litellm.register_model({model_name: lite_llm_model_info(max_context)})


def assert_openai_api_reachable(api_base: str, timeout_sec: float = 5.0) -> None:
    """
    Fail fast if vLLM (or other OpenAI-compatible server) is not accepting connections.
    api_base is typically .../v1 — we probe {origin}/health then {origin}/v1/models.
    """
    parsed = urlparse(api_base.rstrip("/"))
    if not parsed.scheme or not parsed.netloc:
        print(f"[preflight] Invalid --api-base URL: {api_base!r}", file=sys.stderr)
        sys.exit(2)

    origin = f"{parsed.scheme}://{parsed.netloc}"
    for path, label in (("/health", "GET /health"), ("/v1/models", "GET /v1/models")):
        url = f"{origin}{path}"
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                if 200 <= resp.status < 300:
                    print(f"[preflight] OK {label} ({url})")
                    return
        except urllib.error.HTTPError as e:
            # Some stacks use 404 on /health but /v1/models works
            if path == "/health" and e.code in (404, 405):
                continue
            print(
                f"[preflight] {label} failed: HTTP {e.code} — is the server {origin!r} correct?",
                file=sys.stderr,
            )
            sys.exit(2)
        except urllib.error.URLError as e:
            if path == "/v1/models":
                print(
                    f"[preflight] Cannot reach OpenAI-compatible API at {origin!r} ({label}: {e.reason}).\n"
                    f"  Start vLLM first, e.g.:  bash serve_model.sh\n"
                    f"  Or set --api-base to your server (must include /v1).",
                    file=sys.stderr,
                )
                sys.exit(2)
            continue

    print(
        f"[preflight] Could not verify server at {origin!r}; proceeding anyway.",
        file=sys.stderr,
    )


@dataclass
class ProfileBundle:
    """Writes matching `.prof` (binary) and `.txt` (sorted cumulative stats) per phase."""

    directory: Path
    top_n: int = 60

    def stem(self, condition_label: str, phase: str) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        # condition_label is e.g. "A" or "B_run2"; phase e.g. "create_orchestrator"
        return self.directory / f"{condition_label}__{phase}"


def _dump_cprofile(pr: cProfile.Profile, stem: Path, top_n: int) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    prof_path = stem.with_suffix(".prof")
    pr.dump_stats(str(prof_path))
    # Stats(...) binds self.stream once; redirect_stdout does not apply — pass stream= explicitly.
    buf = io.StringIO()
    stats = pstats.Stats(str(prof_path), stream=buf)
    stats.sort_stats(pstats.SortKey.CUMULATIVE)
    stats.print_stats(top_n)
    stem.with_suffix(".txt").write_text(buf.getvalue())


def _pct_of_total(part: float, whole: float) -> float | None:
    if whole <= 0:
        return None
    return round(100.0 * part / whole, 1)


TIMING_NOTE = (
    "wall_*: perf_counter on cProfile boundaries. "
    "profiler_cpu_*: cProfile tottime sums (Python CPU; I/O/GPU wait mostly in wall only)."
)


def _timing_payload_serial(
    label: str,
    wall_create: float,
    wall_run: float,
    elapsed_total: float,
    profile: ProfileBundle | None,
) -> dict:
    phases_sum = wall_create + wall_run
    out: dict = {
        "wall_seconds": {
            "create_orchestrator": round(wall_create, 3),
            "asyncio_run": round(wall_run, 3),
            "phases_sum": round(phases_sum, 3),
            "total_end_to_end": round(elapsed_total, 3),
            "overhead_untracked_ms": round(max(0.0, elapsed_total - phases_sum) * 1000, 2),
            "pct_create_of_total": _pct_of_total(wall_create, elapsed_total),
            "pct_run_of_total": _pct_of_total(wall_run, elapsed_total),
        },
        "note": TIMING_NOTE,
    }
    if profile:
        pc = profile.stem(label, "create_orchestrator").with_suffix(".prof")
        pr = profile.stem(label, "asyncio_run").with_suffix(".prof")
        tc, tr = _stats_total_tt_prof(pc), _stats_total_tt_prof(pr)
        out["profiler_cpu_seconds"] = {
            "create_orchestrator": tc,
            "asyncio_run": tr,
            "sum_phases": (
                round(float(tc) + float(tr), 4) if tc is not None and tr is not None else None
            ),
        }
    return out


def _timing_payload_b(
    label: str,
    elapsed_total: float,
    per_task_detail: list[dict],
    wall_create_sum: float,
    wall_run_sum: float,
    profile: ProfileBundle | None,
    create_profs: list[Path],
    run_profs: list[Path],
) -> dict:
    phases_sum = wall_create_sum + wall_run_sum
    out: dict = {
        "wall_seconds": {
            "create_orchestrator_total": round(wall_create_sum, 3),
            "asyncio_run_total": round(wall_run_sum, 3),
            "phases_sum": round(phases_sum, 3),
            "total_end_to_end": round(elapsed_total, 3),
            "overhead_untracked_ms": round(max(0.0, elapsed_total - phases_sum) * 1000, 2),
            "pct_create_of_total": _pct_of_total(wall_create_sum, elapsed_total),
            "pct_run_of_total": _pct_of_total(wall_run_sum, elapsed_total),
            "per_task": per_task_detail,
        },
        "note": "B sums create/run across tasks (EvalScope-style). " + TIMING_NOTE,
    }
    if profile and create_profs and run_profs:
        cpu_c = sum((_stats_total_tt_prof(p) or 0.0) for p in create_profs)
        cpu_r = sum((_stats_total_tt_prof(p) or 0.0) for p in run_profs)
        out["profiler_cpu_seconds"] = {
            "create_orchestrator_total": round(cpu_c, 4),
            "asyncio_run_total": round(cpu_r, 4),
            "sum_phases": round(cpu_c + cpu_r, 4),
        }
    return out


def _stats_total_tt_prof(prof_path: Path) -> float | None:
    """Sum of per-function 'tottime' in a cProfile dump (CPU in interpreter, not wall / not I/O wait)."""
    if not prof_path.is_file():
        return None
    try:
        stats = pstats.Stats(str(prof_path), stream=io.StringIO())
        return round(float(stats.total_tt), 4)
    except Exception:
        return None


def _merge_pstats_txt(prof_paths: list[Path], out_txt: Path, top_n: int) -> None:
    existing = [p for p in prof_paths if p.exists()]
    if not existing:
        return
    buf = io.StringIO()
    stats = pstats.Stats(*[str(p) for p in existing], stream=buf)
    stats.sort_stats(pstats.SortKey.CUMULATIVE)
    stats.print_stats(top_n)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(buf.getvalue())


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    """
    Defaults align with compactifai_eval_interface/configs/terminal-bench.yaml
    (agent/orchestration knobs: max_turns, timeout_multiplier, eval_batch_size →
    n_concurrent_harbor for C, repeats → runs_per_condition, generation temperature).
    Note: YAML ``repeats`` is per-task pass@k style in cai-eval; here ``runs_per_condition``
    repeats the whole condition (all selected tasks) that many times — closest knob without
    restructuring trials.
    """

    model_name: str = "openai/Qwen/Qwen3-0.6B"
    api_base: str = "http://localhost:8099/v1"
    agent_name: str = "terminus-2"
    environment_type: str = "docker"
    n_tasks: int = 5
    max_turns: int = 100
    max_model_len: int = 8192
    timeout_multiplier: float = 96.0
    n_concurrent_harbor: int = 8
    output_dir: str = "h1_results"
    runs_per_condition: int = 3
    temperature: float = 0.0
    proactive_summarization_threshold: int = 4000
    exclude_tasks: list[str] = field(default_factory=list)
    #: ``hard`` = 44-task AA subset (``terminal-bench.yaml`` default / cai-eval ``terminal_bench_hard``).
    #: ``v2`` = 89 tasks from Harbor registry (cai-eval ``dataset: v2`` / EvalScope ``terminal_bench_v2``).
    dataset_variant: str = "hard"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def download_dataset(cache_dir: Path, variant: str = "hard") -> list[TaskConfig]:
    """Load Terminal-Bench tasks; ``variant`` matches cai-eval ``dataset: hard|v2``."""
    from terminal_bench_dataset import load_terminal_bench_tasks

    v = (variant or "hard").strip().lower()
    label = (
        "terminal-bench hard AA-44 (44 tasks; cai-eval terminal_bench_hard)"
        if v == "hard"
        else "terminal-bench 2.0 (89 tasks; cai-eval terminal_bench_v2)"
    )
    print(f"[dataset] {label} …")
    task_configs = load_terminal_bench_tasks(cache_dir, v)
    print(f"[dataset] {len(task_configs)} tasks available.")
    return task_configs


def build_trial_configs(
    task_configs: list[TaskConfig],
    cfg: ExperimentConfig,
    trials_dir: Path,
) -> list[TrialConfig]:
    agent_config = AgentConfig(
        name=cfg.agent_name,
        model_name=cfg.model_name,
        kwargs={
            "parser_name": "json",
            "api_base": cfg.api_base,
            "max_turns": cfg.max_turns,
            "enable_summarize": True,
            "proactive_summarization_threshold": cfg.proactive_summarization_threshold,
            "temperature": cfg.temperature,
            "collect_rollout_details": False,
            # Harbor Terminus-2 → LiteLLM: registers model + sane context (matches vLLM --max-model-len).
            "model_info": lite_llm_model_info(cfg.max_model_len),
        },
    )
    env_config = EnvironmentConfig(type=cfg.environment_type)
    verifier_config = VerifierConfig()

    return [
        TrialConfig(
            task=tc,
            trials_dir=trials_dir,
            agent=agent_config,
            environment=env_config,
            verifier=verifier_config,
            timeout_multiplier=cfg.timeout_multiplier,
            job_id=uuid4(),
        )
        for tc in task_configs
    ]


# ---------------------------------------------------------------------------
# Condition runners
# ---------------------------------------------------------------------------

def run_condition_a(
    trial_configs: list[TrialConfig],
    label: str = "A",
    profile: ProfileBundle | None = None,
) -> dict:
    """Harbor-native serial: 1 orchestrator, n_concurrent=1, 1× asyncio.run."""
    trials_dir = trial_configs[0].trials_dir
    print(f"\n{'='*60}")
    print(f"  Condition {label}: Harbor-native SERIAL (n_concurrent=1)")
    print(f"  {len(trial_configs)} trials, 1 orchestrator, 1 asyncio.run")
    print(f"{'='*60}")

    t_all0 = time.perf_counter()
    pr_c = cProfile.Profile()
    if profile:
        pr_c.enable()
    t_c0 = time.perf_counter()
    orchestrator = OrchestratorFactory.create_orchestrator(
        orchestrator_type="local",
        trial_configs=trial_configs,
        n_concurrent_trials=1,
        metrics={},
        quiet=True,
    )
    wall_create = time.perf_counter() - t_c0
    if profile:
        pr_c.disable()
        _dump_cprofile(pr_c, profile.stem(label, "create_orchestrator"), profile.top_n)

    pr_r = cProfile.Profile()
    if profile:
        pr_r.enable()
    t_r0 = time.perf_counter()
    results = asyncio.run(orchestrator.run())
    wall_run = time.perf_counter() - t_r0
    if profile:
        pr_r.disable()
        _dump_cprofile(pr_r, profile.stem(label, "asyncio_run"), profile.top_n)

    elapsed_total = time.perf_counter() - t_all0
    timing = _timing_payload_serial(
        label,
        wall_create,
        wall_run,
        elapsed_total,
        profile,
    )

    rewards = []
    for r in results:
        try:
            rewards.append(r.verifier_result.rewards["reward"])
        except Exception:
            rewards.append(None)

    return {
        "condition": label,
        "description": "harbor-native serial (n_concurrent=1)",
        "n_trials": len(trial_configs),
        "wall_seconds": round(elapsed_total, 3),
        "timing_breakdown": timing,
        "rewards": rewards,
    }


def run_condition_b(
    trial_configs: list[TrialConfig],
    label: str = "B",
    profile: ProfileBundle | None = None,
) -> dict:
    """EvalScope-style: 1 orchestrator PER trial, n_concurrent=1, asyncio.run PER trial."""
    print(f"\n{'='*60}")
    print(f"  Condition {label}: EvalScope-style (1 orch per task)")
    print(f"  {len(trial_configs)} trials, {len(trial_configs)} orchestrators, {len(trial_configs)} asyncio.run")
    print(f"{'='*60}")

    rewards = []
    per_task_times = []
    per_task_detail: list[dict] = []
    run_profs: list[Path] = []
    create_profs: list[Path] = []
    wall_create_sum = 0.0
    wall_run_sum = 0.0

    t0_total = time.perf_counter()
    for i, tc in enumerate(trial_configs):
        print(f"  [{i+1}/{len(trial_configs)}] {tc.task.path.name}")

        pr_c = cProfile.Profile()
        if profile:
            pr_c.enable()
        t_wc0 = time.perf_counter()
        orchestrator = OrchestratorFactory.create_orchestrator(
            orchestrator_type="local",
            trial_configs=[tc],
            n_concurrent_trials=1,
            metrics=None,
            quiet=True,
        )
        wall_c = time.perf_counter() - t_wc0
        wall_create_sum += wall_c
        if profile:
            pr_c.disable()
            stem_c = profile.stem(label, f"task{i:02d}_create_orchestrator")
            _dump_cprofile(pr_c, stem_c, profile.top_n)
            create_profs.append(stem_c.with_suffix(".prof"))

        pr_r = cProfile.Profile()
        if profile:
            pr_r.enable()
        t_wr0 = time.perf_counter()
        result = asyncio.run(orchestrator.run())
        wall_r = time.perf_counter() - t_wr0
        wall_run_sum += wall_r
        per_task_times.append(round(wall_r, 3))
        per_task_detail.append(
            {
                "index": i,
                "task": tc.task.path.name,
                "wall_create_orchestrator_sec": round(wall_c, 3),
                "wall_asyncio_run_sec": round(wall_r, 3),
            }
        )
        if profile:
            pr_r.disable()
            stem_r = profile.stem(label, f"task{i:02d}_asyncio_run")
            _dump_cprofile(pr_r, stem_r, profile.top_n)
            run_profs.append(stem_r.with_suffix(".prof"))

        try:
            rewards.append(result[0].verifier_result.rewards["reward"])
        except Exception:
            rewards.append(None)

    elapsed_total = time.perf_counter() - t0_total

    if profile and run_profs:
        _merge_pstats_txt(
            run_profs,
            profile.stem(label, "MERGED_all_task_asyncio_run").with_suffix(".txt"),
            profile.top_n,
        )
    if profile and create_profs:
        _merge_pstats_txt(
            create_profs,
            profile.stem(label, "MERGED_all_task_create_orchestrator").with_suffix(".txt"),
            profile.top_n,
        )

    timing = _timing_payload_b(
        label,
        elapsed_total,
        per_task_detail,
        wall_create_sum,
        wall_run_sum,
        profile,
        create_profs,
        run_profs,
    )

    return {
        "condition": label,
        "description": "evalscope-style (1 orch per task, serial asyncio.run)",
        "n_trials": len(trial_configs),
        "wall_seconds": round(elapsed_total, 3),
        "per_task_seconds": per_task_times,
        "timing_breakdown": timing,
        "rewards": rewards,
    }


def run_condition_c(
    trial_configs: list[TrialConfig],
    n_concurrent: int,
    label: str = "C",
    profile: ProfileBundle | None = None,
) -> dict:
    """Harbor-native parallel: 1 orchestrator, n_concurrent>1, 1× asyncio.run."""
    print(f"\n{'='*60}")
    print(f"  Condition {label}: Harbor-native PARALLEL (n_concurrent={n_concurrent})")
    print(f"  {len(trial_configs)} trials, 1 orchestrator, 1 asyncio.run")
    print(f"{'='*60}")

    t_all0 = time.perf_counter()
    pr_c = cProfile.Profile()
    if profile:
        pr_c.enable()
    t_c0 = time.perf_counter()
    orchestrator = OrchestratorFactory.create_orchestrator(
        orchestrator_type="local",
        trial_configs=trial_configs,
        n_concurrent_trials=n_concurrent,
        metrics={},
        quiet=True,
    )
    wall_create = time.perf_counter() - t_c0
    if profile:
        pr_c.disable()
        _dump_cprofile(pr_c, profile.stem(label, "create_orchestrator"), profile.top_n)

    pr_r = cProfile.Profile()
    if profile:
        pr_r.enable()
    t_r0 = time.perf_counter()
    results = asyncio.run(orchestrator.run())
    wall_run = time.perf_counter() - t_r0
    if profile:
        pr_r.disable()
        _dump_cprofile(pr_r, profile.stem(label, "asyncio_run"), profile.top_n)

    elapsed_total = time.perf_counter() - t_all0
    timing = _timing_payload_serial(label, wall_create, wall_run, elapsed_total, profile)

    rewards = []
    for r in results:
        try:
            rewards.append(r.verifier_result.rewards["reward"])
        except Exception:
            rewards.append(None)

    return {
        "condition": label,
        "description": f"harbor-native parallel (n_concurrent={n_concurrent})",
        "n_trials": len(trial_configs),
        "wall_seconds": round(elapsed_total, 3),
        "timing_breakdown": timing,
        "rewards": rewards,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_summary(all_results: list[dict]):
    try:
        import pandas as pd

        rows = []
        for r in all_results:
            rows.append({
                "Condition": r["condition"],
                "Description": r["description"],
                "Trials": r["n_trials"],
                "Wall-clock (s)": r["wall_seconds"],
                "Avg/task (s)": round(r["wall_seconds"] / r["n_trials"], 2),
            })
        df = pd.DataFrame(rows)
        print("\n" + "=" * 70)
        print("  SUMMARY")
        print("=" * 70)
        print(df.to_string(index=False))
        print()
    except ImportError:
        for r in all_results:
            avg = round(r["wall_seconds"] / r["n_trials"], 2)
            print(f"  {r['condition']}: {r['wall_seconds']}s total, {avg}s/task  — {r['description']}")

    base_b = next((r for r in all_results if r["condition"].startswith("B")), None)
    base_a = next((r for r in all_results if r["condition"].startswith("A")), None)
    base_c = next((r for r in all_results if r["condition"].startswith("C")), None)

    if base_b and base_a:
        overhead = base_b["wall_seconds"] - base_a["wall_seconds"]
        pct = (overhead / base_a["wall_seconds"]) * 100 if base_a["wall_seconds"] > 0 else 0
        print(f"  B vs A overhead (pure orch+asyncio.run cost): {overhead:+.1f}s ({pct:+.1f}%)")
    if base_b and base_c:
        gap = base_b["wall_seconds"] - base_c["wall_seconds"]
        pct = (gap / base_c["wall_seconds"]) * 100 if base_c["wall_seconds"] > 0 else 0
        print(f"  B vs C gap (overhead + lost parallelism):     {gap:+.1f}s ({pct:+.1f}%)")
    print()


def _flat_wall_timing(r: dict) -> dict:
    """Normalize A/C vs B wall keys for tabular comparison."""
    w = r.get("timing_breakdown", {}).get("wall_seconds", {})
    if "create_orchestrator_total" in w:
        return {
            "wall_create_s": w.get("create_orchestrator_total"),
            "wall_run_s": w.get("asyncio_run_total"),
        }
    return {
        "wall_create_s": w.get("create_orchestrator"),
        "wall_run_s": w.get("asyncio_run"),
    }


def _flat_profiler_cpu(r: dict) -> dict:
    p = r.get("timing_breakdown", {}).get("profiler_cpu_seconds") or {}
    if "create_orchestrator_total" in p:
        return {
            "cpu_create_s": p.get("create_orchestrator_total"),
            "cpu_run_s": p.get("asyncio_run_total"),
        }
    return {
        "cpu_create_s": p.get("create_orchestrator"),
        "cpu_run_s": p.get("asyncio_run"),
    }


def print_timing_breakdown(all_results: list[dict]) -> None:
    """Wall-clock decomposition (matches cProfile phase boundaries) + optional profiler CPU sums."""
    print("\n" + "=" * 70)
    print("  TIMING BREAKDOWN (wall clock by phase; use with --profile for profiler_cpu)")
    print("=" * 70)
    rows = []
    for r in all_results:
        cond = r.get("condition", "?")
        tw = _flat_wall_timing(r)
        cpu = _flat_profiler_cpu(r)
        rows.append({
            "Cond": cond,
            "Total s": r.get("wall_seconds"),
            "Wall create s": tw["wall_create_s"],
            "Wall run s": tw["wall_run_s"],
            "% create": r.get("timing_breakdown", {})
            .get("wall_seconds", {})
            .get("pct_create_of_total"),
            "% run": r.get("timing_breakdown", {})
            .get("wall_seconds", {})
            .get("pct_run_of_total"),
            "CPU create s": cpu["cpu_create_s"],
            "CPU run s": cpu["cpu_run_s"],
        })
    try:
        import pandas as pd

        df = pd.DataFrame(rows)
        print(df.to_string(index=False))
    except ImportError:
        for row in rows:
            print(
                f"  {row['Cond']}: total={row['Total s']}s  "
                f"wall(create={row['Wall create s']}, run={row['Wall run s']})  "
                f"cpu(create={row['CPU create s']}, run={row['CPU run s']})"
            )
    note = all_results[0].get("timing_breakdown", {}).get("note") if all_results else None
    if note:
        print(f"\n  ({note})")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="H1 Experiment: EvalScope vs Harbor orchestration overhead")
    parser.add_argument("--model", default="openai/Qwen/Qwen3-0.6B", help="LiteLLM model name")
    parser.add_argument("--api-base", default="http://localhost:8099/v1", help="vLLM API base URL")
    parser.add_argument("--agent", default="terminus-2", help="Harbor agent name")
    parser.add_argument("--n-tasks", type=int, default=5, help="Number of tasks to use")
    parser.add_argument(
        "--max-turns",
        type=int,
        default=100,
        help="Max agent turns per task (terminal-bench.yaml default: 100).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=8192,
        help="Must match vLLM --max-model-len (LiteLLM / Harbor context registration).",
    )
    parser.add_argument(
        "--n-concurrent",
        type=int,
        default=8,
        help="n_concurrent_trials for condition C (terminal-bench.yaml eval_batch_size default: 8).",
    )
    parser.add_argument(
        "--timeout-multiplier",
        type=float,
        default=96.0,
        help="Trial timeout scale (terminal-bench.yaml default: 96).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="LiteLLM sampling temperature for the agent (terminal-bench generation_config default: 0.0).",
    )
    parser.add_argument(
        "--output-dir",
        default="h1_results",
        help="Base directory. By default each run uses a new subfolder here (see --run-id / --no-run-subdir).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Subfolder name under --output-dir. Default: timestamp %%Y%%m%%d_%%H%%M%%S.",
    )
    parser.add_argument(
        "--no-run-subdir",
        action="store_true",
        help="Put results directly in --output-dir (no timestamp subfolder; same as legacy behavior).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Repetitions per condition (terminal-bench.yaml repeats=3; see ExperimentConfig docstring).",
    )
    parser.add_argument("--conditions", default="A,B,C", help="Comma-separated conditions to run")
    parser.add_argument(
        "--dataset",
        choices=("hard", "v2"),
        default="hard",
        help="Task set: hard=44 AA tasks (terminal-bench.yaml default); v2=89 Harbor 2.0 tasks. "
        "Use the same value as cai-eval terminal-bench ``dataset:``.",
    )
    parser.add_argument("--dataset-cache", default=".dataset_cache", help="Where to cache the dataset")
    parser.add_argument(
        "--skip-api-check",
        action="store_true",
        help="Do not probe --api-base before running (not recommended).",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Write cProfile .prof + top-N .txt per phase under --profile-dir (see README).",
    )
    parser.add_argument(
        "--profile-top",
        type=int,
        default=60,
        help="Number of rows in each human-readable profile .txt (cumulative time sort).",
    )
    parser.add_argument(
        "--profile-dir",
        default=None,
        help="Profile output directory (default: {output_dir}/profiles).",
    )
    args = parser.parse_args()

    output_base = Path(args.output_dir)
    if args.no_run_subdir:
        output_path = output_base.resolve()
        run_id_used: str | None = None
    else:
        run_id_used = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = (output_base / run_id_used).resolve()

    output_path.mkdir(parents=True, exist_ok=True)
    print(f"[experiment] Run directory: {output_path}")

    cfg = ExperimentConfig(
        model_name=args.model,
        api_base=args.api_base,
        agent_name=args.agent,
        n_tasks=args.n_tasks,
        max_turns=args.max_turns,
        max_model_len=args.max_model_len,
        n_concurrent_harbor=args.n_concurrent,
        timeout_multiplier=args.timeout_multiplier,
        output_dir=str(output_path),
        runs_per_condition=args.runs,
        temperature=args.temperature,
        dataset_variant=args.dataset,
    )

    if not args.skip_api_check:
        assert_openai_api_reachable(cfg.api_base)

    register_litellm_model(cfg.model_name, cfg.max_model_len)
    print(f"[litellm] Registered {cfg.model_name!r} with max_input_tokens={cfg.max_model_len}")

    profile_bundle: ProfileBundle | None = None
    if args.profile:
        pdir = Path(args.profile_dir) if args.profile_dir else output_path / "profiles"
        profile_bundle = ProfileBundle(directory=pdir, top_n=args.profile_top)
        print(f"[profile] Writing per-phase cProfile data to {pdir}")

    conditions = [c.strip().upper() for c in args.conditions.split(",")]

    # ---- Download dataset ----
    cache_dir = Path(args.dataset_cache)
    all_task_configs = download_dataset(cache_dir, cfg.dataset_variant)

    # Select subset
    selected = all_task_configs[: cfg.n_tasks]
    task_names = [tc.path.name for tc in selected]
    print(f"[experiment] Selected {len(selected)} tasks: {task_names}")

    all_results = []

    for run_idx in range(cfg.runs_per_condition):
        run_label = f"run{run_idx}" if cfg.runs_per_condition > 1 else ""

        for cond in conditions:
            tag = f"{cond}{run_idx}" if cfg.runs_per_condition > 1 else cond
            trials_dir = output_path / f"trials_{tag}"
            if trials_dir.exists():
                shutil.rmtree(trials_dir)
            trials_dir.mkdir(parents=True)

            trial_configs = build_trial_configs(selected, cfg, trials_dir)

            if cond == "A":
                result = run_condition_a(trial_configs, label=tag, profile=profile_bundle)
            elif cond == "B":
                result = run_condition_b(trial_configs, label=tag, profile=profile_bundle)
            elif cond == "C":
                result = run_condition_c(
                    trial_configs, cfg.n_concurrent_harbor, label=tag, profile=profile_bundle
                )
            else:
                print(f"Unknown condition: {cond}, skipping.")
                continue

            all_results.append(result)

    # ---- Report ----
    print_summary(all_results)
    print_timing_breakdown(all_results)

    results_file = output_path / "results.json"
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"[experiment] Raw results saved to {results_file}")

    timing_report_path = output_path / "timing_comparison.json"
    with open(timing_report_path, "w") as f:
        json.dump(
            {
                "conditions": [
                    {
                        "condition": r.get("condition"),
                        "wall_seconds": r.get("wall_seconds"),
                        "timing_breakdown": r.get("timing_breakdown"),
                    }
                    for r in all_results
                ],
                "note": TIMING_NOTE,
            },
            f,
            indent=2,
            default=str,
        )
    print(f"[experiment] Timing comparison saved to {timing_report_path}")

    config_file = output_path / "config.json"
    with open(config_file, "w") as f:
        json.dump({
            "run_directory": str(output_path),
            "output_base": str(output_base.resolve()),
            "run_id": run_id_used,
            "no_run_subdir": args.no_run_subdir,
            "model": cfg.model_name,
            "api_base": cfg.api_base,
            "agent": cfg.agent_name,
            "n_tasks": cfg.n_tasks,
            "max_turns": cfg.max_turns,
            "max_model_len": cfg.max_model_len,
            "n_concurrent_harbor": cfg.n_concurrent_harbor,
            "timeout_multiplier": cfg.timeout_multiplier,
            "temperature": cfg.temperature,
            "task_names": task_names,
            "conditions": conditions,
            "runs_per_condition": cfg.runs_per_condition,
            "dataset_variant": cfg.dataset_variant,
            "hyperparam_note": (
                "Defaults match compactifai_eval_interface/configs/terminal-bench.yaml "
                "(dataset, max_turns, timeout_multiplier, eval_batch_size→n_concurrent for C, repeats→runs, temperature)."
            ),
            "profile": {
                "enabled": bool(profile_bundle),
                "directory": str(profile_bundle.directory) if profile_bundle else None,
                "top_n": profile_bundle.top_n if profile_bundle else None,
                "phases": {
                    "A_C": ["__create_orchestrator", "__asyncio_run"],
                    "B": [
                        "__taskNN_create_orchestrator",
                        "__taskNN_asyncio_run",
                        "__MERGED_all_task_create_orchestrator.txt",
                        "__MERGED_all_task_asyncio_run.txt",
                    ],
                },
            },
        }, f, indent=2)
    print(f"[experiment] Config saved to {config_file}")

    if profile_bundle:
        print(
            f"[profile] Inspect text summaries under {profile_bundle.directory} "
            f"(e.g. diff A__asyncio_run.txt vs B__MERGED_all_task_asyncio_run.txt). "
            f"Interactive: python -m pstats {profile_bundle.directory}/A__asyncio_run.prof"
        )


if __name__ == "__main__":
    main()
