"""
H2 experiment — outcomes / agreement (not wall-clock).

Runs the same Terminal-Bench subset under conditions A and B (optionally C),
then reports:
  - pass rate per condition
  - per-repeat agreement A vs B (same task gets same binary reward?)
  - Cohen's kappa (chance-corrected agreement on valid trials)
  - across repeats: mean ± stdev of agreement and pass rates

Use a model strong enough for non-trivial pass rates; raise --max-turns vs H1.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import sys
from pathlib import Path
from typing import Any

from run_experiment import (
    ExperimentConfig,
    assert_openai_api_reachable,
    build_trial_configs,
    download_dataset,
    register_litellm_model,
    run_condition_a,
    run_condition_b,
    run_condition_c,
)


def _norm_reward(r: Any) -> int | None:
    if r is None:
        return None
    try:
        return 1 if float(r) >= 0.5 else 0
    except (TypeError, ValueError):
        return None


def agreement_and_kappa(
    rewards_a: list[Any],
    rewards_b: list[Any],
) -> dict[str, Any]:
    """Binary agreement between parallel reward lists (same task order)."""
    if len(rewards_a) != len(rewards_b):
        return {"error": "length_mismatch", "n": 0}

    pairs: list[tuple[int, int]] = []
    n_none = 0
    for x, y in zip(rewards_a, rewards_b):
        xa, xb = _norm_reward(x), _norm_reward(y)
        if xa is None or xb is None:
            n_none += 1
            continue
        pairs.append((xa, xb))

    n = len(pairs)
    if n == 0:
        return {
            "n_pairs_valid": 0,
            "n_pairs_skipped_missing_reward_gated": n_none,
            "agreement_rate": None,
            "cohens_kappa": None,
        }

    agree = sum(1 for a, b in pairs if a == b)
    p_o = agree / n

    p_yes_a = sum(1 for a, _ in pairs if a == 1) / n
    p_yes_b = sum(1 for _, b in pairs if b == 1) / n
    p_e = p_yes_a * p_yes_b + (1 - p_yes_a) * (1 - p_yes_b)
    if math.isclose(1.0 - p_e, 0.0):
        kappa = 1.0 if math.isclose(p_o, 1.0) else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)

    disagreements = [
        i
        for i, (x, y) in enumerate(zip(rewards_a, rewards_b))
        if _norm_reward(x) is not None
        and _norm_reward(y) is not None
        and _norm_reward(x) != _norm_reward(y)
    ]

    return {
        "n_pairs_valid": n,
        "n_pairs_skipped_missing_reward": n_none,
        "agreement_rate": round(p_o, 4),
        "cohens_kappa": round(kappa, 4),
        "disagreement_task_indices": disagreements,
    }


def pass_rate(rewards: list[Any]) -> float | None:
    vals = [_norm_reward(r) for r in rewards]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="H2: agreement / outcomes A vs B (EvalScope-style)")
    parser.add_argument("--model", required=True, help="LiteLLM id, e.g. openai/Qwen/Qwen3-8B")
    parser.add_argument("--api-base", default="http://localhost:8099/v1")
    parser.add_argument("--agent", default="terminus-2")
    parser.add_argument("--n-tasks", type=int, default=10)
    parser.add_argument("--max-turns", type=int, default=80, help="Higher than H1 so scores are informative")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy; reduces run-to-run noise")
    parser.add_argument("--n-concurrent", type=int, default=4, help="For condition C only")
    parser.add_argument("--outcome-repeats", type=int, default=3, help="Full A,B[,C] passes for variance")
    parser.add_argument(
        "--conditions",
        default="A,B",
        help="Comma-separated: A,B and/or C (default A,B focusses on EvalScope vs serial native)",
    )
    parser.add_argument("--output-dir", default="h2_results")
    parser.add_argument("--dataset-cache", default=".dataset_cache")
    parser.add_argument(
        "--dataset",
        choices=("hard", "v2"),
        default="hard",
        help="Same as run_experiment.py: hard (44 AA tasks) vs v2 (89 tasks). Match cai-eval terminal-bench dataset.",
    )
    parser.add_argument("--timeout-multiplier", type=float, default=1.0)
    parser.add_argument("--skip-api-check", action="store_true")
    args = parser.parse_args()

    conditions = [c.strip().upper() for c in args.conditions.split(",")]
    for c in conditions:
        if c not in {"A", "B", "C"}:
            print(f"Unknown condition {c}", file=sys.stderr)
            sys.exit(2)

    cfg = ExperimentConfig(
        model_name=args.model,
        api_base=args.api_base,
        agent_name=args.agent,
        n_tasks=args.n_tasks,
        max_turns=args.max_turns,
        max_model_len=args.max_model_len,
        n_concurrent_harbor=args.n_concurrent,
        timeout_multiplier=args.timeout_multiplier,
        output_dir=args.output_dir,
        runs_per_condition=1,
        temperature=args.temperature,
        dataset_variant=args.dataset,
    )

    if not args.skip_api_check:
        assert_openai_api_reachable(cfg.api_base)

    register_litellm_model(cfg.model_name, cfg.max_model_len)
    print(f"[h2] Model {cfg.model_name!r}, max_input_tokens={cfg.max_model_len}, temp={cfg.temperature}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(args.dataset_cache)
    all_tasks = download_dataset(cache_dir, args.dataset)
    selected = all_tasks[: cfg.n_tasks]
    task_names = [tc.path.name for tc in selected]
    print(f"[h2] Tasks ({len(task_names)}): {task_names}")
    print(f"[h2] Outcome repeats: {args.outcome_repeats}")

    per_repeat: list[dict[str, Any]] = []

    for rep in range(args.outcome_repeats):
        print(f"\n{'#'*60}\n  OUTCOME REPEAT {rep + 1}/{args.outcome_repeats}\n{'#'*60}")
        block: dict[str, Any] = {"repeat": rep, "task_names": task_names, "conditions": {}}

        for cond in conditions:
            tag = f"{cond}_rep{rep}"
            trials_dir = out / f"trials_{tag}"
            if trials_dir.exists():
                shutil.rmtree(trials_dir)
            trials_dir.mkdir(parents=True)

            trial_configs = build_trial_configs(selected, cfg, trials_dir)
            if cond == "A":
                res = run_condition_a(trial_configs, label=tag)
            elif cond == "B":
                res = run_condition_b(trial_configs, label=tag)
            else:
                res = run_condition_c(trial_configs, cfg.n_concurrent_harbor, label=tag)

            res_out = {
                "rewards": res["rewards"],
                "pass_rate": pass_rate(res["rewards"]),
                "wall_seconds": res.get("wall_seconds"),
            }
            block["conditions"][cond] = res_out

        if "A" in block["conditions"] and "B" in block["conditions"]:
            block["ab"] = agreement_and_kappa(
                block["conditions"]["A"]["rewards"],
                block["conditions"]["B"]["rewards"],
            )
        per_repeat.append(block)

    # Aggregate across repeats (A vs B)
    agree_rates = [
        p["ab"]["agreement_rate"]
        for p in per_repeat
        if p.get("ab") and p["ab"].get("agreement_rate") is not None
    ]
    kappas = [
        p["ab"]["cohens_kappa"]
        for p in per_repeat
        if p.get("ab") and p["ab"].get("cohens_kappa") is not None
    ]
    pass_a = [
        p["conditions"]["A"]["pass_rate"]
        for p in per_repeat
        if "A" in p["conditions"] and p["conditions"]["A"]["pass_rate"] is not None
    ]
    pass_b = [
        p["conditions"]["B"]["pass_rate"]
        for p in per_repeat
        if "B" in p["conditions"] and p["conditions"]["B"]["pass_rate"] is not None
    ]

    summary = {
        "outcome_repeats": args.outcome_repeats,
        "n_tasks": len(task_names),
        "agreement_rate_mean": round(statistics.mean(agree_rates), 4) if agree_rates else None,
        "agreement_rate_stdev": round(statistics.stdev(agree_rates), 4) if len(agree_rates) > 1 else 0.0,
        "cohens_kappa_mean": round(statistics.mean(kappas), 4) if kappas else None,
        "cohens_kappa_stdev": round(statistics.stdev(kappas), 4) if len(kappas) > 1 else 0.0,
        "pass_rate_A_mean": round(statistics.mean(pass_a), 4) if pass_a else None,
        "pass_rate_B_mean": round(statistics.mean(pass_b), 4) if pass_b else None,
        "interpretation": (
            "High agreement + similar pass_rate_A/B suggests orchestration does not change verdicts; "
            "low agreement suggests path-dependent agent behavior or infra differences between A and B."
        ),
    }

    payload = {
        "hypothesis": "H2",
        "config": {
            "model": args.model,
            "api_base": args.api_base,
            "agent": args.agent,
            "n_tasks": args.n_tasks,
            "max_turns": args.max_turns,
            "max_model_len": args.max_model_len,
            "temperature": args.temperature,
            "conditions": conditions,
            "timeout_multiplier": args.timeout_multiplier,
        },
        "summary": summary,
        "per_repeat": per_repeat,
    }

    results_path = out / "h2_results.json"
    with open(results_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print("  H2 SUMMARY (outcomes)")
    print("=" * 70)
    print(json.dumps(summary, indent=2))
    print(f"\n[h2] Full JSON: {results_path}")


if __name__ == "__main__":
    main()
