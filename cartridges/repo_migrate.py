"""Cartridge 2: Multi-Repo / Monolith Migration Swarm (repo-migrate).

4-Phase Asymmetric Architecture:
  Phase 1 (Savant 4M Blueprint): Concatenates the entire source repository into
    Savant 1.4, producing a strict JSON Dependency DAG, SPEC.md interface
    contracts, and topological migration waves.
  Phase 2 (Ember Characterization Tests): Parallel Ember workers generate
    black-box pytest characterization tests against the legacy codebase.
  Phase 3 (Ember Full-File Rewrite Swarm): Parallel Ember workers rewrite
    assigned modules in full (never brittle line-diffs) and iterate against
    pytest/syntax errors inside SandboxEvaluator, escalating stuck cycles via
    CycleDetector to Savant 1.4.
  Phase 4 (Savant Global Gatekeeper): Audits the combined unified diff across
    all migrated files against the full repo context to catch cross-file
    contract mismatches.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import os
import shutil
import stat
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape as escape_markup

from core.clients import VALID_SAVANT_EFFORTS, DualFrontierClients, extract_json_block, extract_python_code
from core.cycle_detector import CycleDetector
from core.ledger import FossilLedger, LedgerEntry
from core.sandbox import SandboxEvaluator

console = Console()

SOURCE_EXTENSIONS = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".go",
    ".rs",
    ".java",
    ".toml",
    ".json",
    ".yaml",
    ".yml",
}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv", "dist", "build"}


@dataclass
class RepoMigrateConfig:
    source_dir: Path
    target_dir: Path
    goal: str
    workers: int = 16
    max_fix_rounds: int = 3
    artifacts_dir: Path = field(default_factory=lambda: Path("artifacts"))
    timeout_sec: float = 15.0
    savant_effort: str = "high"


def _collect_repo_files(root: Path, max_file_bytes: int = 250_000) -> dict[str, str]:
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() not in SOURCE_EXTENSIONS:
            continue
        if path.stat().st_size > max_file_bytes:
            continue
        rel = path.relative_to(root).as_posix()
        try:
            files[rel] = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return files


def _serialize_repo_tree(files: dict[str, str]) -> str:
    parts = ["=== FULL SOURCE REPOSITORY SNAPSHOT ==="]
    for rel, content in files.items():
        parts.append(f"\n--- FILE: {rel} ---\n{content}\n")
    return "".join(parts)


def _compute_unified_diff(orig_files: dict[str, str], target_dir: Path) -> str:
    diffs: list[str] = []
    new_files = _collect_repo_files(target_dir)
    all_paths = sorted(set(orig_files) | set(new_files))
    for rel in all_paths:
        old_lines = orig_files.get(rel, "").splitlines(keepends=True)
        new_lines = new_files.get(rel, "").splitlines(keepends=True)
        diff = "".join(difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}"))
        if diff:
            diffs.append(diff)
    return "\n".join(diffs)


def _handle_readonly_remove(func: Any, path: str, exc_info: Any) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _rmtree_force(path: Path) -> None:
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_handle_readonly_remove)
    else:
        shutil.rmtree(path, onerror=_handle_readonly_remove)


def _validate_migration_dirs(source_dir: Path, target_dir: Path) -> None:
    src = source_dir.resolve()
    dst = target_dir.resolve()
    if dst == src or src in dst.parents or dst in src.parents:
        raise ValueError(f"target_dir ({dst}) must not equal, contain, or be inside source_dir ({src}).")


def _normalize_waves(raw_waves: Any, source_files: dict[str, str]) -> list[list[str]]:
    py_files = [f for f in source_files if f.endswith(".py")]
    seen: set[str] = set()
    waves: list[list[str]] = []
    if isinstance(raw_waves, list):
        for wave in raw_waves:
            if not isinstance(wave, list):
                continue
            clean_wave: list[str] = []
            for item in wave:
                if isinstance(item, str) and item in source_files and item not in seen:
                    clean_wave.append(item)
                    seen.add(item)
            if clean_wave:
                waves.append(clean_wave)
    remaining = [f for f in py_files if f not in seen]
    if remaining:
        waves.append(remaining)
    return waves


async def run_repo_migrate(
    clients: DualFrontierClients,
    cfg: RepoMigrateConfig,
) -> dict[str, Any]:
    """Execute the 4-phase dual-model repository migration pipeline."""
    if cfg.savant_effort not in VALID_SAVANT_EFFORTS:
        raise ValueError(
            f"savant_effort must be one of {sorted(VALID_SAVANT_EFFORTS)}, got {cfg.savant_effort!r}."
        )
    _validate_migration_dirs(cfg.source_dir, cfg.target_dir)

    run_id = f"migrate_{uuid.uuid4().hex[:8]}"
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    ledger = FossilLedger(cfg.artifacts_dir)
    sandbox = SandboxEvaluator(timeout_sec=cfg.timeout_sec, memory_mb=1024, max_concurrent=8)
    detector = CycleDetector(error_repeat_threshold=2, scheduled_cadence=0)

    source_files = _collect_repo_files(cfg.source_dir)
    if not source_files:
        raise FileNotFoundError(f"No supported source files found under {cfg.source_dir}")
    repo_blob = _serialize_repo_tree(source_files)
    console.print(
        f"[bold cyan]Repo-Migrate[/bold cyan] run_id={run_id} | files={len(source_files)} | "
        f"chars={len(repo_blob):,} | goal={escape_markup(cfg.goal)}"
    )

    # Prepare target directory by copying source tree first
    if cfg.target_dir.exists():
        _rmtree_force(cfg.target_dir)
    shutil.copytree(
        cfg.source_dir,
        cfg.target_dir,
        ignore=shutil.ignore_patterns(*SKIP_DIRS),
    )

    # ------------------------------------------------------------------
    # Phase 1: Savant 4M Blueprint (Dependency DAG + SPEC.md + Order)
    # ------------------------------------------------------------------
    console.print("[magenta]Phase 1/4:[/magenta] SubQ Savant 1.4 generating Dependency DAG & SPEC.md...")
    p1_messages = [
        {
            "role": "system",
            "content": (
                "You are SubQ Savant 1.4, Principal Systems Architect. Analyze the complete "
                "repository and produce a strict JSON migration blueprint."
            ),
        },
        {
            "role": "user",
            "content": (
                f"MIGRATION GOAL:\n{cfg.goal}\n\n"
                "Output STRICT JSON with schema:\n"
                "{\n"
                '  "spec_md": "Full interface contracts and invariants in Markdown",\n'
                '  "dependency_dag": {"path/to/file.py": ["dep1.py"]},\n'
                '  "migration_waves": [["leaf1.py", "leaf2.py"], ["mid.py"], ["entry.py"]],\n'
                '  "file_instructions": {"path/to/file.py": "precise migration instructions"}\n'
                "}\n"
                "Only include files that exist in the repository."
            ),
        },
    ]
    p1_resp = await clients.savant.complete(
        p1_messages,
        reasoning_effort=cfg.savant_effort,
        static_prefix=repo_blob,
        response_format={"type": "json_object"},
    )
    blueprint = extract_json_block(p1_resp.text)
    if not isinstance(blueprint, dict):
        raise ValueError("Phase 1 blueprint JSON must be an object.")
    spec_md = str(blueprint.get("spec_md", "# Migration Specification\n"))
    waves = _normalize_waves(blueprint.get("migration_waves"), source_files)
    raw_instr = blueprint.get("file_instructions")
    file_instructions: dict[str, str] = raw_instr if isinstance(raw_instr, dict) else {}

    (cfg.target_dir / "SPEC.md").write_text(spec_md, encoding="utf-8")
    (cfg.artifacts_dir / f"{run_id}_blueprint.json").write_text(
        json.dumps(blueprint, indent=2, allow_nan=False), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Phase 2: Ember Black-Box Characterization Tests
    # ------------------------------------------------------------------
    console.print("[cyan]Phase 2/4:[/cyan] Ember generating black-box characterization tests...")
    py_files = [f for f in source_files if f.endswith(".py") and not Path(f).name.startswith("test_")]
    tests_dir = cfg.target_dir / "tests_characterization"
    tests_dir.mkdir(exist_ok=True)

    async def _gen_char_test(rel: str) -> tuple[str, bool]:
        msgs = [
            {
                "role": "system",
                "content": (
                    "Generate self-contained pytest black-box characterization tests for the given "
                    "Python module. Output ONLY a single ```python``` block."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"MODULE PATH: {rel}\n"
                    f"SPEC CONTRACTS:\n{spec_md[:4000]}\n\n"
                    f"LEGACY CODE:\n```python\n{source_files[rel]}\n```\n\n"
                    "Write clean pytest tests verifying externally observable behavior."
                ),
            },
        ]
        try:
            resp = await clients.ember.generate(msgs, max_tokens=16384, reasoning_effort="low")
        except Exception:
            return rel, False
        if resp.finish_reason == "repetition_abort":
            return rel, False
        code = extract_python_code(resp.text)
        if not code:
            return rel, False
        test_name = "test_" + rel.replace("\\", "/").replace("/", "_").replace(".py", "") + ".py"
        (tests_dir / test_name).write_text(code, encoding="utf-8")
        return rel, True

    char_results = await asyncio.gather(*[_gen_char_test(f) for f in py_files])
    char_created = sum(1 for _, ok in char_results if ok)
    console.print(f"  Generated {char_created} characterization test modules.")

    # ------------------------------------------------------------------
    # Phase 3: Ember Full-File Rewrite Swarm (wave by wave)
    # ------------------------------------------------------------------
    console.print("[cyan]Phase 3/4:[/cyan] Ember full-file rewrite swarm across DAG waves...")
    migrated_files: list[str] = []
    savant_escalations = 0

    async def _rewrite_file(rel: str, wave_idx: int) -> tuple[str, bool, str]:
        nonlocal savant_escalations
        if rel not in source_files:
            return rel, False, "not_in_source"
        target_path = cfg.target_dir / rel
        instr = file_instructions.get(rel, cfg.goal)
        last_error = ""

        for attempt in range(1, cfg.max_fix_rounds + 1):
            msgs = [
                {
                    "role": "system",
                    "content": (
                        "You are an expert code migration engineer. Rewrite the ENTIRE file in full "
                        "(never emit diffs or ellipses). Output ONLY a single ```python``` block."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"MIGRATION GOAL: {cfg.goal}\n"
                        f"TARGET FILE: {rel}\n"
                        f"FILE-SPECIFIC INSTRUCTIONS: {instr}\n\n"
                        f"INTERFACE CONTRACTS (SPEC.md):\n{spec_md[:6000]}\n\n"
                        f"ORIGINAL FILE:\n```python\n{source_files[rel]}\n```\n"
                        + (f"\nPREVIOUS ERROR TO FIX:\n{last_error}\n" if last_error else "")
                    ),
                },
            ]
            try:
                resp = await clients.ember.generate(msgs, max_tokens=131072, reasoning_effort="low")
            except Exception as exc:
                last_error = f"Ember API error: {exc}"
                continue
            if resp.finish_reason == "repetition_abort":
                last_error = "Ember output aborted due to repetition loop"
                continue
            new_code = extract_python_code(resp.text)
            if not new_code:
                last_error = "No code block returned by Ember"
                continue

            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(new_code, encoding="utf-8")

            # Syntax / import compile check in sandbox
            check = await sandbox.run_command(
                [sys.executable, "-m", "py_compile", str(target_path.resolve())],
                cwd=cfg.target_dir,
            )
            ledger.append(
                LedgerEntry(
                    run_id=run_id,
                    cartridge="repo-migrate",
                    generation=wave_idx,
                    island=0,
                    worker_id=f"ember_{rel}_a{attempt}",
                    mutation_type="full_file_rewrite",
                    code=new_code,
                    score=1.0 if check.passed else 0.0,
                    passed=check.passed,
                    error=check.error,
                    metadata={"file": rel},
                )
            )
            if check.passed:
                return rel, True, ""

            last_error = check.error or check.stderr
            detector.record_attempt(rel, new_code, last_error)
            sig = detector.check_intervention(attempt, scope=rel)
            if sig.should_intervene:
                savant_escalations += 1
                try:
                    sav_resp = await clients.savant.complete(
                        [
                            {
                                "role": "system",
                                "content": "Fix the syntax/contract migration failure. Emit ONLY a ```python``` block.",
                            },
                            {
                                "role": "user",
                                "content": f"FILE: {rel}\nGOAL: {cfg.goal}\nERROR:\n{last_error}\nCODE:\n```python\n{new_code}\n```",
                            },
                        ],
                        reasoning_effort=cfg.savant_effort,
                        static_prefix=repo_blob,
                    )
                    fixed = extract_python_code(sav_resp.text)
                except Exception as exc:
                    last_error = f"Savant escalation failed: {exc}"
                    fixed = None
                if fixed:
                    target_path.write_text(fixed, encoding="utf-8")
                    recheck = await sandbox.run_command(
                        [sys.executable, "-m", "py_compile", str(target_path.resolve())],
                        cwd=cfg.target_dir,
                    )
                    ledger.append(
                        LedgerEntry(
                            run_id=run_id,
                            cartridge="repo-migrate",
                            generation=wave_idx,
                            island=0,
                            worker_id=f"savant_{rel}_a{attempt}",
                            mutation_type="savant_fix",
                            code=fixed,
                            score=1.0 if recheck.passed else 0.0,
                            passed=recheck.passed,
                            error=recheck.error,
                            metadata={"file": rel},
                        )
                    )
                    if recheck.passed:
                        return rel, True, ""
                    last_error = recheck.error or recheck.stderr or last_error
        return rel, False, last_error

    for w_idx, wave in enumerate(waves):
        valid_wave = [f for f in wave if f in source_files and f.endswith(".py")]
        if not valid_wave:
            continue
        results = await asyncio.gather(*[_rewrite_file(f, w_idx) for f in valid_wave])
        for rel, ok, _ in results:
            if ok:
                migrated_files.append(rel)

    # Run pytest on target_dir inside sandbox
    pytest_res = await sandbox.run_command(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=cfg.target_dir,
        timeout_sec=max(cfg.timeout_sec, 20.0),
    )

    # ------------------------------------------------------------------
    # Phase 4: Savant Global Gatekeeper Audit of Combined Diff
    # ------------------------------------------------------------------
    console.print("[magenta]Phase 4/4:[/magenta] SubQ Savant 1.4 auditing combined git diff...")
    combined_diff = _compute_unified_diff(source_files, cfg.target_dir)
    gate_resp = await clients.savant.complete(
        [
            {
                "role": "system",
                "content": (
                    "You are SubQ Savant 1.4, Global Migration Gatekeeper. Audit the combined diff "
                    "against the full original repository and pytest output to identify any cross-file "
                    "contract mismatches, broken imports, or regressions."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"MIGRATION GOAL: {cfg.goal}\n"
                    f"PYTEST PASSED: {pytest_res.passed}\n"
                    f"PYTEST OUTPUT:\n{(pytest_res.stdout + pytest_res.stderr)[:4000]}\n\n"
                    f"COMBINED UNIFIED DIFF:\n```diff\n{combined_diff[:120000]}\n```\n\n"
                    'Return STRICT JSON: {"approved": bool, "issues": [{"file": "...", "issue": "..."}], "summary": "..."}'
                ),
            },
        ],
        reasoning_effort=cfg.savant_effort,
        static_prefix=repo_blob,
        response_format={"type": "json_object"},
    )
    try:
        parsed_gate = extract_json_block(gate_resp.text)
        gatekeeper = (
            parsed_gate if isinstance(parsed_gate, dict) else {"approved": False, "summary": str(parsed_gate)}
        )
    except Exception as exc:
        gatekeeper = {
            "approved": False,
            "issues": [{"file": "*", "issue": f"Malformed gatekeeper JSON: {exc}"}],
            "summary": gate_resp.text[:500],
        }

    report = {
        "run_id": run_id,
        "source_dir": str(cfg.source_dir),
        "target_dir": str(cfg.target_dir),
        "goal": cfg.goal,
        "total_source_files": len(source_files),
        "migrated_files": migrated_files,
        "characterization_tests_created": char_created,
        "savant_escalations": savant_escalations,
        "pytest_passed": pytest_res.passed,
        "gatekeeper": gatekeeper,
        "telemetry": clients.get_telemetry(),
    }
    (cfg.artifacts_dir / "repo_migrate_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report
