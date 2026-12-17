"""Cartridge 3: Formal Verification & Invariant Proof Factory (formal-proof).

Supports:
  - `z3` (Python z3-solver, zero external binary setup required)
  - `lean` (external Lean 4 binary if installed on host)
  - `rust` (external `cargo` / Verus toolchain if installed on host)

Ember 1.1 runs parallel proof/invariant tactic rollouts per round; SandboxEvaluator
runs the verifier. When CycleDetector detects repeated AST/verifier-error cycles,
SubQ Savant 1.4 ingests the full proof tree and counterexamples, invents helper
lemmas/invariants, and dispatches fresh subgoals.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape as escape_markup

from core.clients import DualFrontierClients, extract_code_block, extract_json_block
from core.cycle_detector import CycleDetector
from core.ledger import FossilLedger, LedgerEntry
from core.sandbox import SandboxEvaluator

console = Console()

BACKEND_LANGUAGES: dict[str, tuple[str, ...]] = {
    "z3": ("python", "py"),
    "lean": ("lean", "lean4"),
    "rust": ("rust", "rs"),
}

BUILTIN_Z3_SPECS: dict[str, str] = {
    "ring-buffer": (
        "Prove using Python `z3` that a power-of-two capacity (N = 2^k, k >= 1) lock-free "
        "single-producer/single-consumer ring buffer using unsigned wrapping 32-bit head/tail "
        "indices satisfies:\n"
        "1. `0 <= (tail - head) <= N` implies index `(tail & (N - 1))` never overwrites unread slot "
        "when `(tail - head) < N`.\n"
        "2. After pushing 1 element when `count < N`, the new count equals `count + 1` and remains <= N.\n"
        "3. After popping 1 element when `count > 0`, the new count equals `count - 1` and remains >= 0.\n"
        "Your script MUST construct negated safety properties in Z3, assert `solver.check() == unsat` "
        "for every property, and print `PROOF_VERIFIED` on stdout with exit code 0."
    ),
    "token-bucket": (
        "Prove using Python `z3` that a discrete-time token-bucket rate limiter with capacity `C > 0`, "
        "refill rate `R >= 0`, and initial tokens `0 <= t <= C` preserves the invariant `0 <= t' <= C` "
        "across arbitrary refill (`min(C, t + R * dt)` for `dt >= 0`) and guarded consume (`t >= cost`, "
        "`cost >= 0`) transitions, AND never allows total consumed tokens over any window of length `dt` "
        "to exceed `C + R * dt`. Assert `unsat` for every negated property and print `PROOF_VERIFIED`."
    ),
}


@dataclass
class FormalProofConfig:
    spec: str = "ring-buffer"
    spec_file: Path | None = None
    backend: str = "z3"
    rounds: int = 3
    workers: int = 16
    artifacts_dir: Path = field(default_factory=lambda: Path("artifacts"))
    timeout_sec: float = 10.0


def _detect_backends() -> dict[str, bool]:
    z3_ok = True
    try:
        import z3  # noqa: F401
    except ImportError:
        z3_ok = False
    return {
        "z3": z3_ok,
        "lean": shutil.which("lean") is not None,
        "rust": shutil.which("rustc") is not None,
    }


async def _verify_proof_candidate(
    sandbox: SandboxEvaluator,
    backend: str,
    code: str,
) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="dfe_proof_", ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        if backend == "z3":
            script = tmp_path / "proof.py"
            script.write_text(code, encoding="utf-8")
            res = await sandbox.run_command([sys.executable, str(script)], cwd=tmp_path)
            ok = res.passed and "PROOF_VERIFIED" in res.stdout
            err = "" if ok else (res.error or res.stderr or res.stdout or "Missing PROOF_VERIFIED marker")
            return ok, err[:2000]
        if backend == "lean":
            if re.search(r"\b(?:sorry|admit)\b", code):
                return False, "Lean proof contains forbidden `sorry` or `admit`."
            lean_file = tmp_path / "Proof.lean"
            lean_file.write_text(code, encoding="utf-8")
            res = await sandbox.run_command(["lean", str(lean_file)], cwd=tmp_path)
            return res.passed, (res.error or res.stderr or res.stdout)[:2000]
        if backend == "rust":
            rs_file = tmp_path / "proof.rs"
            rs_file.write_text(code, encoding="utf-8")
            bin_name = "proof_bin.exe" if os.name == "nt" else "proof_bin"
            bin_path = tmp_path / bin_name
            cmd = ["rustc", "--test", str(rs_file), "-o", str(bin_path)]
            res = await sandbox.run_command(cmd, cwd=tmp_path)
            if not res.passed:
                return False, (res.error or res.stderr)[:2000]
            run_res = await sandbox.run_command([str(bin_path)], cwd=tmp_path)
            if not run_res.passed:
                return False, (run_res.error or run_res.stderr or run_res.stdout)[:2000]
            if "running 0 tests" in run_res.stdout and "PROOF_VERIFIED" not in run_res.stdout:
                return False, "Rust test binary ran 0 tests and did not emit PROOF_VERIFIED."
            return True, ""
        raise ValueError(f"Unsupported formal-proof backend: {backend}")


async def run_formal_proof(
    clients: DualFrontierClients,
    cfg: FormalProofConfig,
) -> dict[str, Any]:
    """Run the dual-model Formal Verification & Invariant Proof Factory."""
    if cfg.backend not in BACKEND_LANGUAGES:
        raise ValueError(f"Unsupported formal-proof backend: {cfg.backend!r}")
    target_langs = BACKEND_LANGUAGES[cfg.backend]
    run_id = f"proof_{cfg.backend}_{uuid.uuid4().hex[:8]}"
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    backends = _detect_backends()
    if not backends.get(cfg.backend):
        raise RuntimeError(
            f"Requested backend '{cfg.backend}' is not available on this host. Detected: {backends}"
        )

    spec_text = (
        cfg.spec_file.read_text(encoding="utf-8")
        if cfg.spec_file is not None
        else BUILTIN_Z3_SPECS.get(cfg.spec, cfg.spec)
    )
    ledger = FossilLedger(cfg.artifacts_dir)
    sandbox = SandboxEvaluator(timeout_sec=cfg.timeout_sec, memory_mb=1024, max_concurrent=8)
    detector = CycleDetector(ast_repeat_threshold=3, error_repeat_threshold=3, scheduled_cadence=2)

    console.print(
        f"[bold cyan]Formal-Proof[/bold cyan] run_id={run_id} | backend={cfg.backend} | "
        f"rounds={cfg.rounds} | workers={cfg.workers}"
    )

    helper_lemmas = ""
    verified_code: str | None = None
    verified_worker: str | None = None
    savant_interventions = 0

    for rnd in range(1, cfg.rounds + 1):

        async def _tactic_rollout(w: int) -> tuple[str | None, str]:
            msgs = [
                {
                    "role": "system",
                    "content": (
                        f"You are a formal verification specialist using {cfg.backend}. "
                        "Emit ONLY a complete, self-contained runnable proof inside a single code block."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"SPECIFICATION:\n{spec_text}\n\n"
                        + (
                            f"HELPER LEMMAS / SUBGOALS FROM ARCHITECT:\n{helper_lemmas}\n\n"
                            if helper_lemmas
                            else ""
                        )
                        + f"Tactic Rollout Worker #{w}, Round #{rnd}. "
                        "Verify every safety invariant with zero `sorry`/stubs and print PROOF_VERIFIED."
                    ),
                },
            ]
            try:
                resp = await clients.ember.generate(
                    msgs, max_tokens=16384, reasoning_effort="low", temperature=0.5 + 0.02 * (w % 10)
                )
            except Exception as exc:
                return None, f"Ember API error: {exc}"
            if resp.finish_reason == "repetition_abort":
                return None, "Ember output aborted due to repetition loop"
            return extract_code_block(resp.text, target_langs), ""

        rollouts = await asyncio.gather(*[_tactic_rollout(w) for w in range(cfg.workers)])
        verify_coros = []
        idx_map: list[int] = []
        for idx, (code, _) in enumerate(rollouts):
            if code:
                idx_map.append(idx)
                verify_coros.append(_verify_proof_candidate(sandbox, cfg.backend, code))
        results = await asyncio.gather(*verify_coros) if verify_coros else []
        res_map = dict(zip(idx_map, results))

        for idx, (code, _) in enumerate(rollouts):
            if not code:
                continue
            ok, err = res_map[idx]
            ledger.append(
                LedgerEntry(
                    run_id=run_id,
                    cartridge="formal-proof",
                    generation=rnd,
                    island=0,
                    worker_id=f"ember_r{rnd}_w{idx}",
                    mutation_type="tactic_rollout",
                    code=code,
                    score=1.0 if ok else 0.0,
                    passed=ok,
                    error=err,
                    metadata={"language": cfg.backend},
                )
            )
            detector.record_attempt("proof", code, err)
            if ok and verified_code is None:
                verified_code = code
                verified_worker = f"ember_r{rnd}_w{idx}"

        if verified_code is not None:
            console.print(f"[bold green]PROOF VERIFIED[/bold green] in round {rnd} by {verified_worker}!")
            break

        sig = detector.check_intervention(rnd, scope="proof")
        if sig.should_intervene or rnd < cfg.rounds:
            savant_interventions += 1
            console.print(
                f"[magenta]Round {rnd} failed; invoking Savant 1.4 for helper lemmas ({escape_markup(sig.reason)})...[/magenta]"
            )
            fossil = ledger.serialize_fossil_record(run_id)
            try:
                sav_resp = await clients.savant.complete(
                    [
                        {
                            "role": "system",
                            "content": (
                                "You are SubQ Savant 1.4, Formal Methods Architect. Analyze all failed "
                                "proof attempts and counterexamples, invent concrete helper lemmas/invariants, "
                                "and optionally emit a complete verified proof."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"BACKEND: {cfg.backend}\nSPECIFICATION:\n{spec_text}\n\n"
                                'Return STRICT JSON: {"helper_lemmas": "clear invariants/subgoals", "proof_code": "optional complete code"}'
                            ),
                        },
                    ],
                    reasoning_effort="max",
                    static_prefix=fossil,
                    response_format={"type": "json_object"},
                )
                parsed = extract_json_block(sav_resp.text)
                if not isinstance(parsed, dict):
                    raise ValueError("Savant lemma response JSON must be an object.")
            except Exception as exc:
                console.print(f"[yellow]Savant helper lemma call failed: {escape_markup(str(exc))}[/yellow]")
                detector.reset_scope_errors("proof")
                detector.mark_intervention()
                continue
            helper_lemmas = str(parsed.get("helper_lemmas", ""))
            raw_sav_code = str(parsed.get("proof_code", "")).strip()
            sav_code = (
                (extract_code_block(raw_sav_code, target_langs) or raw_sav_code) if raw_sav_code else ""
            )
            if sav_code:
                ok, err = await _verify_proof_candidate(sandbox, cfg.backend, sav_code)
                ledger.append(
                    LedgerEntry(
                        run_id=run_id,
                        cartridge="formal-proof",
                        generation=rnd,
                        island=0,
                        worker_id=f"savant_r{rnd}",
                        mutation_type="savant_lemma_proof",
                        code=sav_code,
                        score=1.0 if ok else 0.0,
                        passed=ok,
                        error=err,
                        metadata={"language": cfg.backend},
                    )
                )
                if ok:
                    verified_code = sav_code
                    verified_worker = f"savant_r{rnd}"
                    console.print(
                        f"[bold green]PROOF VERIFIED directly by Savant 1.4 in round {rnd}![/bold green]"
                    )
                    break
            detector.reset_scope_errors("proof")
            detector.mark_intervention()

    ext = {"z3": "py", "lean": "lean", "rust": "rs"}[cfg.backend]
    artifact_path = cfg.artifacts_dir / f"verified_proof_{run_id}.{ext}"
    if verified_code:
        artifact_path.write_text(verified_code, encoding="utf-8")

    report = {
        "run_id": run_id,
        "backend": cfg.backend,
        "verified": verified_code is not None,
        "verified_by": verified_worker,
        "savant_interventions": savant_interventions,
        "artifact": str(artifact_path) if verified_code else None,
        "telemetry": clients.get_telemetry(),
    }
    (cfg.artifacts_dir / "formal_proof_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report
