"""
Terminal-Bench task loading for H1: keep parity with compactifai_eval_interface EvalScope.

- ``v2``: Harbor remote registry ``terminal-bench`` @ ``2.0`` (89 tasks) — same as
  EvalScope ``terminal_bench_v2`` / cai-eval ``dataset: v2``.
- ``hard``: Local registry AA-44 subset (44 tasks) — same as cai-eval
  ``dataset: hard`` → ``terminal_bench_hard`` (see
  ``compactifai_eval_interface/src/cai_eval/patches/terminal_bench_hard_patch.py``).

Task names and git pin for ``hard`` are duplicated here so ``run_experiment.py`` does not
depend on the cai_eval package being installed.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from harbor.dataset.client import DatasetClient
from harbor.mappers.terminal_bench import TerminalBenchMapper
from harbor.models.job.config import RegistryDatasetConfig
from harbor.models.registry import LocalRegistryInfo, RemoteRegistryInfo
from harbor.models.task.paths import TaskPaths
from harbor.models.trial.config import TaskConfig

GIT_URL = "https://github.com/laude-institute/terminal-bench.git"
GIT_COMMIT_ID = "74221fb0b6b5a7f88e53bed5726edaaf236348c9"

# AA methodology hard subset — keep in sync with terminal_bench_hard_patch.HARD_TASKS
HARD_TASK_NAMES: tuple[str, ...] = (
    "aimo-airline-departures",
    "blind-maze-explorer-5x5",
    "cartpole-rl-training",
    "chem-property-targeting",
    "chem-rf",
    "circuit-fibsqrt",
    "cobol-modernization",
    "configure-git-webserver",
    "cross-entropy-method",
    "extract-moves-from-video",
    "feal-differential-cryptanalysis",
    "feal-linear-cryptanalysis",
    "form-filling",
    "git-multibranch",
    "gpt2-codegolf",
    "install-windows-xp",
    "make-doom-for-mips",
    "make-mips-interpreter",
    "model-extraction-relu-logits",
    "movie-helper",
    "neuron-to-jaxley-conversion",
    "oom",
    "organization-json-generator",
    "parallel-particle-simulator",
    "parallelize-graph",
    "password-recovery",
    "path-tracing",
    "path-tracing-reverse",
    "play-zork",
    "play-zork-easy",
    "polyglot-rust-c",
    "prove-plus-comm",
    "pytorch-model-cli",
    "rare-mineral-allocation",
    "recover-obfuscated-files",
    "reverse-engineering",
    "run-pdp11-code",
    "stable-parallel-kmeans",
    "super-benchmark-upet",
    "swe-bench-astropy-1",
    "swe-bench-astropy-2",
    "train-fasttext",
    "word2vec-from-scratch",
    "write-compressor",
)


def _write_hard_registry(download_dir: Path) -> Path:
    registry_data = [
        {
            "name": "terminal-bench-hard",
            "version": "aa-44",
            "description": "Terminal-Bench hard subset matching Artificial Analysis methodology.",
            "tasks": [
                {
                    "name": task,
                    "git_url": GIT_URL,
                    "git_commit_id": GIT_COMMIT_ID,
                    "path": f"tasks/{task}",
                }
                for task in HARD_TASK_NAMES
            ],
        }
    ]
    registry_path = download_dir / "registry.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry_data, indent=2))
    return registry_path


def _map_hard_tasks(
    downloaded: list,
    download_dir: Path,
    *,
    force_remap: bool,
) -> list[TaskConfig]:
    mapper = TerminalBenchMapper()
    mapped_dir = download_dir / "_mapped"
    mapped: list[TaskConfig] = []

    for dl_task in downloaded:
        source_dir = dl_task.local_path
        task_name = source_dir.name
        target_dir = mapped_dir / task_name
        task_paths = TaskPaths(target_dir)

        if not task_paths.instruction_path.exists() or force_remap:
            if target_dir.exists():
                shutil.rmtree(target_dir)
            try:
                mapper._map_task(source_dir, target_dir)
            except Exception:
                continue

        if task_paths.instruction_path.exists():
            mapped.append(TaskConfig(path=target_dir, source="terminal-bench-hard"))

    return mapped


def load_terminal_bench_v2_tasks(
    cache_dir: Path,
    *,
    overwrite: bool = False,
) -> list[TaskConfig]:
    """Remote Harbor registry: terminal-bench 2.0 (89 tasks)."""
    config = RegistryDatasetConfig(
        registry=RemoteRegistryInfo(),
        name="terminal-bench",
        version="2.0",
        overwrite=overwrite,
        download_dir=cache_dir,
    )
    client = DatasetClient()
    _ = client.download_dataset_from_config(config)
    tasks = config.get_task_configs()
    if not tasks:
        raise RuntimeError(
            "Harbor returned no task configs for terminal-bench 2.0 — check network/registry."
        )
    return tasks


def load_terminal_bench_hard_tasks(
    cache_dir: Path,
    *,
    overwrite: bool = False,
) -> list[TaskConfig]:
    """
    AA-44 hard subset (44 tasks) from terminal-bench.git @ pinned commit.
    Matches cai-eval ``terminal_bench_hard`` after mapping.
    """
    download_dir = cache_dir / "terminal-bench-hard-aa-44"
    registry_path = _write_hard_registry(download_dir)
    reg_cfg = RegistryDatasetConfig(
        registry=LocalRegistryInfo(path=registry_path),
        name="terminal-bench-hard",
        version="aa-44",
        overwrite=overwrite,
        download_dir=download_dir,
    )
    client = DatasetClient()
    downloaded = client.download_dataset_from_config(reg_cfg)
    mapped = _map_hard_tasks(downloaded, download_dir, force_remap=overwrite)
    if not mapped:
        raise RuntimeError(
            "No tasks mapped for terminal-bench hard subset — check Harbor download and TerminalBenchMapper."
        )
    return mapped


def load_terminal_bench_tasks(
    cache_dir: Path,
    variant: str,
    *,
    overwrite: bool = False,
) -> list[TaskConfig]:
    v = variant.strip().lower()
    if v == "v2":
        return load_terminal_bench_v2_tasks(cache_dir, overwrite=overwrite)
    if v == "hard":
        return load_terminal_bench_hard_tasks(cache_dir, overwrite=overwrite)
    raise ValueError(f"Unknown terminal-bench dataset variant {variant!r}; use 'v2' or 'hard'.")
