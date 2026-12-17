"""Typer CLI entry point for the Dual-Model Frontier Orchestrator.

Subcommands:
  - preflight     : Verify live connectivity, streaming, and parameter schemas.
  - evo-search    : Mode 1 - 4-Island Evolutionary Code Superoptimizer.
  - repo-migrate  : Mode 2 - Multi-Repo / Monolith Migration Swarm.
  - formal-proof  : Mode 3 - Z3 / Lean 4 / Rust Formal Verification Factory.
  - rl-foundry    : Mode 4 - Synthetic RL / SFT Trajectory Generator & Distiller.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from cartridges.evo_search import EvoSearchConfig, run_evo_search
from cartridges.formal_proof import FormalProofConfig, run_formal_proof
from cartridges.repo_migrate import RepoMigrateConfig, run_repo_migrate
from cartridges.rl_foundry import RLFoundryConfig, run_rl_foundry
from core.clients import DualFrontierClients, DualFrontierConfig, configure_utf8_stdio
from preflight_check import run_preflight

app = typer.Typer(
    name="dual-frontier",
    help="Dual-Model Frontier Orchestrator (SubQ Savant 1.4 + Meta Muse Ember 1.1).",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def _cli_init() -> None:
    configure_utf8_stdio()


def _require_api_keys(cfg: DualFrontierConfig) -> None:
    missing: list[str] = []
    if not cfg.meta_api_key:
        missing.append("META_API_KEY")
    if not cfg.subq_api_key:
        missing.append("SUBQ_API_KEY")
    if missing:
        console.print(f"[bold red]Missing required API key(s): {', '.join(missing)}[/bold red]")
        raise typer.Exit(code=1)


def _validate_choice(value: str, allowed: tuple[str, ...]) -> str:
    lowered = value.strip().lower()
    if lowered not in allowed:
        raise typer.BadParameter(f"Must be one of: {', '.join(allowed)}.")
    return lowered


@app.command("preflight")
def cmd_preflight(
    save_report: Path = typer.Option(
        Path("artifacts/preflight_report.json"),
        "--save-report",
        help="Path to write JSON preflight diagnostics.",
    ),
) -> None:
    """Run live connectivity & guardrail compatibility checks against Savant 1.4 and Ember 1.1."""
    report = asyncio.run(run_preflight(save_report=save_report))
    if not (report["savant"]["ok"] and report["ember"]["ok"]):
        raise typer.Exit(code=1)


@app.command("evo-search")
def cmd_evo_search(
    benchmark: str = typer.Option(
        "log-compress",
        "--benchmark",
        callback=lambda v: _validate_choice(v, ("log-compress", "binpack")),
        help="Built-in benchmark target: 'log-compress' or 'binpack'.",
    ),
    generations: int = typer.Option(4, "--generations", min=1, help="Number of evolutionary generations."),
    workers: int = typer.Option(16, "--workers", min=4, help="Parallel Ember workers per generation."),
    islands: int = typer.Option(4, "--islands", min=1, help="Number of evolutionary islands."),
    savant_cadence: int = typer.Option(
        3, "--savant-cadence", min=1, help="Invoke Savant 1.4 every N generations (or on plateau)."
    ),
    timeout_sec: float = typer.Option(
        5.0, "--timeout", min=0.1, help="Per-candidate sandbox timeout (seconds)."
    ),
    use_docker: bool = typer.Option(
        False, "--docker", help="Run sandbox evaluations inside Docker if available."
    ),
    artifacts_dir: Path = typer.Option(
        Path("artifacts"), "--artifacts-dir", help="Output directory for artifacts."
    ),
) -> None:
    """Mode 1: 4-Island Evolutionary Code Superoptimizer with 4M-token fossil record."""
    cfg = DualFrontierConfig.from_env()
    _require_api_keys(cfg)
    cfg.ember_concurrency = max(cfg.ember_concurrency, workers)

    async def _run() -> dict[str, object]:
        async with DualFrontierClients(cfg) as clients:
            return await run_evo_search(
                clients,
                EvoSearchConfig(
                    benchmark=benchmark.lower(),
                    generations=generations,
                    workers=workers,
                    islands=islands,
                    artifacts_dir=artifacts_dir,
                    savant_cadence=savant_cadence,
                    timeout_sec=timeout_sec,
                    use_docker=use_docker,
                ),
            )

    report = asyncio.run(_run())
    if not report.get("winner_passed"):
        raise typer.Exit(code=1)


@app.command("repo-migrate")
def cmd_repo_migrate(
    source_dir: Path = typer.Option(
        ..., "--source-dir", exists=True, file_okay=False, help="Source repository."
    ),
    target_dir: Path = typer.Option(..., "--target-dir", help="Output directory for migrated repository."),
    goal: str = typer.Option(..., "--goal", help="Migration objective."),
    workers: int = typer.Option(16, "--workers", min=1, help="Parallel Ember workers."),
    max_fix_rounds: int = typer.Option(
        3, "--max-fix-rounds", min=1, help="Max compile/test repair rounds per file."
    ),
    savant_effort: str = typer.Option(
        "high",
        "--savant-effort",
        callback=lambda v: _validate_choice(v, ("low", "high", "max")),
        help="Savant reasoning_effort (low|high|max).",
    ),
    artifacts_dir: Path = typer.Option(
        Path("artifacts"), "--artifacts-dir", help="Output directory for reports."
    ),
) -> None:
    """Mode 2: Multi-Repo / Monolith Migration Swarm with black-box characterization tests."""
    cfg = DualFrontierConfig.from_env()
    _require_api_keys(cfg)
    cfg.ember_concurrency = max(cfg.ember_concurrency, workers)

    async def _run() -> dict[str, object]:
        async with DualFrontierClients(cfg) as clients:
            return await run_repo_migrate(
                clients,
                RepoMigrateConfig(
                    source_dir=source_dir,
                    target_dir=target_dir,
                    goal=goal,
                    workers=workers,
                    max_fix_rounds=max_fix_rounds,
                    savant_effort=savant_effort.lower(),
                    artifacts_dir=artifacts_dir,
                ),
            )

    report = asyncio.run(_run())
    gatekeeper = report.get("gatekeeper") if isinstance(report.get("gatekeeper"), dict) else {}
    if not report.get("pytest_passed") or not gatekeeper.get("approved", False):
        raise typer.Exit(code=1)


@app.command("formal-proof")
def cmd_formal_proof(
    spec: str = typer.Option(
        "ring-buffer",
        "--spec",
        help="Built-in spec name ('ring-buffer', 'token-bucket') or inline specification.",
    ),
    spec_file: Optional[Path] = typer.Option(
        None, "--spec-file", exists=True, help="Path to custom spec file."
    ),
    backend: str = typer.Option(
        "z3",
        "--backend",
        callback=lambda v: _validate_choice(v, ("z3", "lean", "rust")),
        help="Verifier backend: 'z3', 'lean', or 'rust'.",
    ),
    rounds: int = typer.Option(3, "--rounds", min=1, help="Max tactic/lemma rounds."),
    workers: int = typer.Option(16, "--workers", min=1, help="Parallel Ember proof workers per round."),
    artifacts_dir: Path = typer.Option(
        Path("artifacts"), "--artifacts-dir", help="Output directory for proofs."
    ),
) -> None:
    """Mode 3: Formal Verification & Invariant Proof Factory (Z3 / Lean 4 / Rust)."""
    cfg = DualFrontierConfig.from_env()
    _require_api_keys(cfg)
    cfg.ember_concurrency = max(cfg.ember_concurrency, workers)

    async def _run() -> dict[str, object]:
        async with DualFrontierClients(cfg) as clients:
            return await run_formal_proof(
                clients,
                FormalProofConfig(
                    spec=spec,
                    spec_file=spec_file,
                    backend=backend.lower(),
                    rounds=rounds,
                    workers=workers,
                    artifacts_dir=artifacts_dir,
                ),
            )

    report = asyncio.run(_run())
    if not report.get("verified"):
        raise typer.Exit(code=1)


@app.command("rl-foundry")
def cmd_rl_foundry(
    tasks_file: Optional[Path] = typer.Option(
        None, "--tasks-file", exists=True, help="Optional JSONL file of {task_id, prompt, test_code}."
    ),
    rollouts_per_task: int = typer.Option(
        2, "--rollouts-per-task", min=1, help="Raw Ember rollouts per task."
    ),
    max_turns: int = typer.Option(4, "--max-turns", min=1, help="Max debug turns per rollout."),
    batch_size: int = typer.Option(
        50, "--batch-size", min=1, help="Trajectories per Savant hindsight batch."
    ),
    workers: int = typer.Option(16, "--workers", min=1, help="Parallel Ember rollout workers."),
    artifacts_dir: Path = typer.Option(
        Path("artifacts"), "--artifacts-dir", help="Output directory for JSONL."
    ),
) -> None:
    """Mode 4: Synthetic RL / SFT Trajectory Generator + Hindsight Distiller."""
    cfg = DualFrontierConfig.from_env()
    _require_api_keys(cfg)
    cfg.ember_concurrency = max(cfg.ember_concurrency, workers)

    async def _run() -> dict[str, object]:
        async with DualFrontierClients(cfg) as clients:
            return await run_rl_foundry(
                clients,
                RLFoundryConfig(
                    tasks_file=tasks_file,
                    rollouts_per_task=rollouts_per_task,
                    max_turns=max_turns,
                    batch_size=batch_size,
                    workers=workers,
                    artifacts_dir=artifacts_dir,
                ),
            )

    report = asyncio.run(_run())
    if int(report.get("distilled_verified_trajectories", 0)) == 0:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
