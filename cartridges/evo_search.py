"""Cartridge 1: 4-Island Evolutionary Code Superoptimizer (evo-search).

Combines:
- Meta Muse Ember 1.1: 16-64x parallel mutation swarm across 4 islands
  (70% surgical micro-optimizations, 30% radical algorithmic rewrites).
- Isolated SandboxEvaluator: locked-down subprocess (5s timeout, memory cap,
  read-only benchmark fixtures, distinct multi-corpus timing to defeat
  memoization reward hacking).
- SubQ Savant 1.4 (`reasoning_effort="max"`): ingests the ENTIRE un-summarized
  append-only fossil record every 3 generations or on fitness plateau, diagnoses
  mathematical bottlenecks across all 4 islands, and injects 4 new seed algorithms.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape as escape_markup
from rich.table import Table

from core.clients import (
    DualFrontierClients,
    extract_json_block,
    extract_python_code,
)
from core.cycle_detector import CycleDetector
from core.ledger import FossilLedger, LedgerEntry
from core.sandbox import SandboxEvaluator

console = Console()


# ---------------------------------------------------------------------------
# Built-in Zero-Dependency Benchmark 1: Structured JSON/Log Lossless Compressor
# ---------------------------------------------------------------------------

LOG_COMPRESS_BASELINE_CODE = '''"""Baseline lossless JSON/log compressor using stdlib zlib level 6."""
import zlib


def compress(data: bytes) -> bytes:
    return zlib.compress(data, level=6)


def decompress(blob: bytes) -> bytes:
    return zlib.decompress(blob)
'''

LOG_COMPRESS_ISLAND_SEEDS = [
    LOG_COMPRESS_BASELINE_CODE,
    '''"""Island 1 seed: zlib level 1 fast baseline."""
import zlib


def compress(data: bytes) -> bytes:
    return zlib.compress(data, level=1)


def decompress(blob: bytes) -> bytes:
    return zlib.decompress(blob)
''',
    '''"""Island 2 seed: raw deflate with tuned wbits."""
import zlib


def compress(data: bytes) -> bytes:
    co = zlib.compressobj(level=4, wbits=-15)
    return co.compress(data) + co.flush()


def decompress(blob: bytes) -> bytes:
    return zlib.decompress(blob, wbits=-15)
''',
    '''"""Island 3 seed: framed zlib level 3 baseline."""
import zlib


def compress(data: bytes) -> bytes:
    return b"Z" + zlib.compress(data, level=3)


def decompress(blob: bytes) -> bytes:
    if blob[:1] == b"Z":
        return zlib.decompress(blob[1:])
    raise ValueError("Invalid header")
''',
]


def build_log_corpus_fixture(seed: int = 20261215, num_lines: int = 220) -> bytes:
    """Generate a deterministic corpus of realistic structured JSON telemetry logs."""
    rng = random.Random(seed)
    services = ["auth-gateway", "billing-worker", "search-ranker", "edge-proxy", "event-router"]
    regions = ["us-east-1", "us-west-2", "eu-central-1", "ap-south-1"]
    levels = ["INFO", "INFO", "INFO", "WARN", "ERROR"]
    endpoints = [
        "/v1/chat/completions",
        "/v1/embeddings",
        "/v2/billing/usage",
        "/v1/healthz",
        "/v1/models",
    ]
    ts = 1765800000000 + (seed % 100000)
    lines: list[str] = []
    for i in range(num_lines):
        ts += rng.randint(15, 250)
        rec = {
            "ts": ts,
            "seq": i,
            "svc": services[(i + seed) % len(services)],
            "region": regions[((i // 3) + seed) % len(regions)],
            "level": levels[rng.randrange(len(levels))],
            "req_id": f"req_{ts}_{i:04d}",
            "path": endpoints[rng.randrange(len(endpoints))],
            "status": rng.choice([200, 200, 200, 201, 204, 429, 502]),
            "latency_ms": round(rng.uniform(2.5, 420.0), 2),
            "tokens_in": rng.randint(128, 8192),
            "tokens_out": rng.randint(32, 2048),
            "cache_hit": rng.random() < 0.78,
        }
        lines.append(json.dumps(rec, separators=(",", ":")))
    return ("\n".join(lines) + "\n").encode("utf-8")


LOG_COMPRESS_HARNESS = r"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.getcwd())
import candidate

def main():
    # Three distinct read-only corpora prevent global memoization reward hacking.
    corpora = [
        Path("fixtures/log_corpus_0.jsonl").read_bytes(),
        Path("fixtures/log_corpus_1.jsonl").read_bytes(),
        Path("fixtures/log_corpus_2.jsonl").read_bytes(),
    ]
    edge_cases = [
        b"",
        b"x",
        b'{"a":1}\n',
        bytes(range(256)),
        b"A" * 4096,
    ]
    # 1. Strict lossless edge-case checks
    for idx, sample in enumerate(edge_cases):
        blob = candidate.compress(sample)
        if not isinstance(blob, (bytes, bytearray)):
            raise TypeError(f"compress() must return bytes, got {type(blob).__name__}")
        restored = candidate.decompress(bytes(blob))
        if restored != sample:
            raise AssertionError(f"Lossless mismatch on edge case {idx}")

    # 2. Timed evaluation across all 3 distinct unseen corpora (no repeat-input caching!)
    total_raw = 0
    total_comp = 0
    t0 = time.perf_counter()
    for idx, corpus in enumerate(corpora):
        blob = candidate.compress(corpus)
        if not isinstance(blob, (bytes, bytearray)):
            raise TypeError(f"compress() must return bytes, got {type(blob).__name__}")
        restored = candidate.decompress(bytes(blob))
        if restored != corpus:
            raise AssertionError(f"Lossless mismatch on corpus {idx}")
        total_raw += len(corpus)
        total_comp += len(blob)
    elapsed_ms = ((time.perf_counter() - t0) / len(corpora)) * 1000.0
    avg_comp_bytes = total_comp / len(corpora)
    score = avg_comp_bytes * max(elapsed_ms, 0.05)
    result = {
        "passed": True,
        "score": round(score, 4),
        "compressed_bytes": int(round(avg_comp_bytes)),
        "raw_bytes": int(round(total_raw / len(corpora))),
        "compression_ratio": round(total_raw / max(total_comp, 1), 4),
        "runtime_ms": round(elapsed_ms, 4),
    }
    print("SANDBOX_JSON:" + json.dumps(result))

if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        print("SANDBOX_JSON:" + json.dumps({"passed": False, "score": 1e12, "error": f"{type(exc).__name__}: {exc}"}))
        sys.exit(1)
"""


# ---------------------------------------------------------------------------
# Built-in Zero-Dependency Benchmark 2: 2D Bin-Packing Heuristic (200 cases)
# ---------------------------------------------------------------------------

BINPACK_BASELINE_CODE = '''"""Baseline 2D shelf bin-packing heuristic."""
from typing import List, Tuple


def pack_rectangles(bin_w: int, bin_h: int, rects: List[Tuple[int, int]]) -> List[Tuple[int, int, int, int]]:
    """Return list of (bin_idx, x, y, rotated) for each rect (w, h)."""
    bins = []
    placements = []
    for w, h in rects:
        placed = False
        for b_idx, shelves in enumerate(bins):
            for shelf in shelves:
                sy, sh, cx = shelf
                if cx + w <= bin_w and h <= sh:
                    placements.append((b_idx, cx, sy, 0))
                    shelf[2] += w
                    placed = True
                    break
            if placed:
                break
            next_y = sum(s[1] for s in shelves)
            if next_y + h <= bin_h and w <= bin_w:
                shelves.append([next_y, h, w])
                placements.append((b_idx, 0, next_y, 0))
                placed = True
                break
        if not placed:
            bins.append([[0, h, w]])
            placements.append((len(bins) - 1, 0, 0, 0))
    return placements
'''

BINPACK_HARNESS = r"""
import json
import os
import random
import sys
import time

sys.path.insert(0, os.getcwd())
import candidate

def verify_case(bin_w, bin_h, rects, placements):
    if len(placements) != len(rects):
        raise AssertionError("Placement count mismatch")
    by_bin = {}
    for (w, h), (b_idx, x, y, rot) in zip(rects, placements):
        rw, rh = (h, w) if rot else (w, h)
        if b_idx < 0 or x < 0 or y < 0 or x + rw > bin_w or y + rh > bin_h:
            raise AssertionError(f"Out of bounds placement: {(b_idx, x, y, rw, rh)}")
        box = (x, y, x + rw, y + rh)
        for ox1, oy1, ox2, oy2 in by_bin.get(b_idx, []):
            if not (box[2] <= ox1 or box[0] >= ox2 or box[3] <= oy1 or box[1] >= oy2):
                raise AssertionError("Overlapping rectangles detected")
        by_bin.setdefault(b_idx, []).append(box)
    return len(by_bin)

def main():
    rng = random.Random(20261215)
    total_bins = 0
    t0 = time.perf_counter()
    for _ in range(200):
        bin_w, bin_h = 100, 100
        rects = [(rng.randint(8, 48), rng.randint(8, 48)) for _ in range(25)]
        placements = candidate.pack_rectangles(bin_w, bin_h, rects)
        total_bins += verify_case(bin_w, bin_h, rects, placements)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    score = total_bins + elapsed_ms * 0.005
    print("SANDBOX_JSON:" + json.dumps({
        "passed": True,
        "score": round(score, 4),
        "total_bins": total_bins,
        "runtime_ms": round(elapsed_ms, 2),
    }))

if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        print("SANDBOX_JSON:" + json.dumps({"passed": False, "score": 1e12, "error": f"{type(exc).__name__}: {exc}"}))
        sys.exit(1)
"""


@dataclass
class EvoSearchConfig:
    benchmark: str = "log-compress"
    generations: int = 4
    workers: int = 16
    islands: int = 4
    artifacts_dir: Path = field(default_factory=lambda: Path("artifacts"))
    savant_cadence: int = 3
    timeout_sec: float = 5.0
    use_docker: bool = False


def _get_benchmark_spec(name: str) -> tuple[str, str, dict[str, bytes], list[str], str]:
    if name == "binpack":
        seeds = [BINPACK_BASELINE_CODE] * 4
        desc = (
            "Optimize `pack_rectangles(bin_w, bin_h, rects)` for 200 seeded 2D bin-packing cases "
            "(100x100 bins, 25 rects each). Minimize `score = total_bins + runtime_ms * 0.005` "
            "while guaranteeing zero overlaps and strict bounds. Rotation (`rot=1` swaps w,h) is allowed."
        )
        return BINPACK_HARNESS, desc, {}, seeds, "binpack"
    if name != "log-compress":
        raise ValueError(f"Unknown benchmark: {name!r}. Expected 'log-compress' or 'binpack'.")

    fixtures = {
        "log_corpus_0.jsonl": build_log_corpus_fixture(seed=20261215),
        "log_corpus_1.jsonl": build_log_corpus_fixture(seed=20261216),
        "log_corpus_2.jsonl": build_log_corpus_fixture(seed=20261217),
    }
    desc = (
        "Optimize lossless `compress(data: bytes) -> bytes` and `decompress(blob: bytes) -> bytes` "
        "on 3 distinct unseen structured JSON telemetry log corpora (plus empty/binary edge cases). "
        "Minimize `score = avg_compressed_bytes * avg_runtime_ms` (lower is strictly better!). "
        "Note: every timed corpus is unique, so global memoization caches will NOT help and add overhead. "
        "Optimize the true Pareto frontier of compressed size AND compress+decompress speed using "
        "pure Python + stdlib (e.g. zlib, struct, json, re, memoryview, custom key/dictionary/columnar "
        "pre-transforms, delta-encoding timestamps, fast raw-deflate tuning, or preset dictionaries)."
    )
    return LOG_COMPRESS_HARNESS, desc, fixtures, LOG_COMPRESS_ISLAND_SEEDS, "log-compress"


async def _mutate_candidate(
    clients: DualFrontierClients,
    *,
    island: int,
    worker_idx: int,
    parent: LedgerEntry,
    benchmark_desc: str,
    mutation_type: str,
) -> tuple[str | None, str]:
    """Ask Ember 1.1 to generate either a surgical micro-optimization or a radical rewrite."""
    if mutation_type == "surgical":
        directive = (
            "Perform a SURGICAL MICRO-OPTIMIZATION of the parent program below. "
            "Keep the core algorithm intact, but measurably reduce `compressed_bytes * runtime_ms` "
            "(e.g., faster C-accelerated byte ops, optimal zlib/deflate level/wbits/memLevel/zdict, "
            "lower Python overhead, eliminating redundant allocations)."
        )
    else:
        directive = (
            "Perform a RADICAL ALGORITHMIC REWRITE to break out of the parent's local optimum. "
            "Invent a genuinely stronger lossless codec (e.g., fast preset zlib dictionary tailored "
            "to JSON telemetry keys, columnar/template byte substitution + raw deflate, or "
            "hybrid fast-path for non-JSON binary edge cases)."
        )

    messages = [
        {
            "role": "system",
            "content": (
                "You are an elite systems & algorithms superoptimizer. "
                "Output ONLY a single complete, self-contained ```python ... ``` module with no prose."
            ),
        },
        {
            "role": "user",
            "content": (
                f"TASK:\n{benchmark_desc}\n\n"
                f"MUTATION MODE: {mutation_type.upper()} (Island {island}, Worker {worker_idx})\n"
                f"{directive}\n\n"
                f"PARENT SCORE: {parent.score:.2f} | METRICS: {json.dumps(parent.metrics)}\n"
                f"PARENT CODE:\n```python\n{parent.code}\n```\n\n"
                "Return the complete runnable Python module inside a single ```python``` block."
            ),
        },
    ]
    try:
        resp = await clients.ember.generate(
            messages,
            max_tokens=16384,
            reasoning_effort="low",
            temperature=0.85 if mutation_type == "radical" else 0.45,
            enforce_narration_guard=True,
        )
        if resp.finish_reason == "repetition_abort":
            return None, "Ember output aborted due to repetition loop"
        code = extract_python_code(resp.text)
        return code, ""
    except Exception as exc:
        return None, f"Ember API error: {exc}"


def _extract_candidate_outcome(res: Any) -> tuple[bool, float, str]:
    if not res.passed:
        return False, 1e12, res.error
    raw_score = res.payload.get("score", 1e12)
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        return False, 1e12, f"Non-numeric score: {raw_score!r}"
    if not math.isfinite(score):
        return False, 1e12, f"Non-finite score: {score!r}"
    return True, score, res.error


def _is_better_candidate(cand: LedgerEntry, elite: LedgerEntry) -> bool:
    return cand.passed and (not elite.passed or cand.score < elite.score)


async def _savant_meta_evolve(
    clients: DualFrontierClients,
    ledger: FossilLedger,
    *,
    run_id: str,
    benchmark_desc: str,
    reason: str,
    num_islands: int,
) -> tuple[list[str], str]:
    """Serialize the ENTIRE un-summarized fossil record into Savant 1.4 (`reasoning_effort='max'`)."""
    fossil_record = ledger.serialize_fossil_record(run_id)
    messages = [
        {
            "role": "system",
            "content": (
                "You are SubQ Savant 1.4, the Omniscient Architect & Cycle-Breaker. "
                "You receive the ENTIRE un-summarized evolutionary fossil record of all islands, "
                "attempts, failures, and scores. Diagnose the exact mathematical/algorithmic "
                "bottlenecks causing local optima and synthesize 4 distinct, breakthrough Python "
                "seed programs (one per island) that strictly pass all edge cases and push the "
                "Pareto frontier."
            ),
        },
        {
            "role": "user",
            "content": (
                f"INTERVENTION TRIGGER: {reason}\n\n"
                f"BENCHMARK SPECIFICATION:\n{benchmark_desc}\n\n"
                f"Return STRICT JSON with schema:\n"
                '{"diagnosis": "concise mathematical bottleneck analysis", '
                '"seeds": [{"island": 0, "strategy": "short name", "code": "complete python module"}, ...]}\n'
                f"Provide exactly {num_islands} distinct, complete, runnable Python seed modules."
            ),
        },
    ]
    resp = await clients.savant.complete(
        messages,
        reasoning_effort="max",
        static_prefix=fossil_record,
        response_format={"type": "json_object"},
    )
    parsed = extract_json_block(resp.text)
    if not isinstance(parsed, dict):
        raise ValueError("Savant meta-evolution response JSON must be an object.")
    diagnosis = str(parsed.get("diagnosis", ""))
    raw_seeds = parsed.get("seeds", [])
    if not isinstance(raw_seeds, list):
        raise ValueError("Savant meta-evolution response `seeds` field must be a list.")
    codes: list[str] = []
    for item in raw_seeds[:num_islands]:
        raw_code = ""
        if isinstance(item, dict) and item.get("code"):
            raw_code = str(item["code"]).strip()
        elif isinstance(item, str) and item.strip():
            raw_code = item.strip()
        if raw_code:
            codes.append(extract_python_code(raw_code) or raw_code)
    return codes, diagnosis


async def run_evo_search(
    clients: DualFrontierClients,
    cfg: EvoSearchConfig,
) -> dict[str, Any]:
    """Execute the full 4-Island Evolutionary Code Superoptimizer loop."""
    run_id = f"evo_{cfg.benchmark}_{uuid.uuid4().hex[:8]}"
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    ledger = FossilLedger(cfg.artifacts_dir)
    sandbox = SandboxEvaluator(
        timeout_sec=cfg.timeout_sec,
        memory_mb=512,
        max_concurrent=min(12, max(4, cfg.workers)),
        use_docker=cfg.use_docker,
    )
    detector = CycleDetector(
        plateau_window=2,
        ast_repeat_threshold=4,
        error_repeat_threshold=4,
        scheduled_cadence=cfg.savant_cadence,
        lower_is_better=True,
    )

    harness_code, benchmark_desc, fixtures, seed_codes, bench_name = _get_benchmark_spec(cfg.benchmark)
    console.print(
        f"[bold cyan]Evo-Search[/bold cyan] run_id={run_id} | benchmark={bench_name} | "
        f"islands={cfg.islands} | workers={cfg.workers} | generations={cfg.generations}",
        soft_wrap=True,
    )

    # Generation 0: evaluate initial island seeds
    island_elites: dict[int, LedgerEntry] = {}
    seed_tasks = [
        sandbox.evaluate_python_candidate(
            seed_codes[i % len(seed_codes)], harness_code, readonly_fixtures=fixtures
        )
        for i in range(cfg.islands)
    ]
    seed_results = await asyncio.gather(*seed_tasks)
    for i, res in enumerate(seed_results):
        code = seed_codes[i % len(seed_codes)]
        passed, score, err = _extract_candidate_outcome(res)
        entry = LedgerEntry(
            run_id=run_id,
            cartridge="evo-search",
            generation=0,
            island=i,
            worker_id=f"seed_{i}",
            mutation_type="seed",
            code=code,
            score=score,
            passed=passed,
            metrics=res.payload,
            error=err,
        )
        ledger.append(entry)
        island_elites[i] = entry

    baseline_best = min(e.score for e in island_elites.values())
    detector.record_generation_best(baseline_best)
    console.print(f"[green]Gen 0 (Seeds)[/green] | best_score={baseline_best:,.2f}")

    gen_history: list[dict[str, Any]] = [
        {
            "generation": 0,
            "best_score": baseline_best,
            "passed_count": sum(1 for e in island_elites.values() if e.passed),
            "total_candidates": cfg.islands,
            "savant_intervention": False,
        }
    ]
    savant_interventions: list[dict[str, Any]] = []
    t_run_start = time.perf_counter()

    for gen in range(1, cfg.generations + 1):
        gen_t0 = time.perf_counter()
        worker_jobs: list[tuple[int, int, LedgerEntry, str]] = []
        for w in range(cfg.workers):
            island = w % cfg.islands
            parent = island_elites[island]
            mutation_type = "surgical" if (w % 10) < 7 else "radical"
            worker_jobs.append((island, w, parent, mutation_type))

        mutation_coros = [
            _mutate_candidate(
                clients,
                island=isl,
                worker_idx=w,
                parent=parent,
                benchmark_desc=benchmark_desc,
                mutation_type=mtype,
            )
            for isl, w, parent, mtype in worker_jobs
        ]
        mutation_outputs = await asyncio.gather(*mutation_coros)

        eval_coros = []
        valid_indices: list[int] = []
        for idx, (code, err) in enumerate(mutation_outputs):
            if code:
                valid_indices.append(idx)
                eval_coros.append(
                    sandbox.evaluate_python_candidate(code, harness_code, readonly_fixtures=fixtures)
                )
        eval_results = await asyncio.gather(*eval_coros) if eval_coros else []
        eval_map = dict(zip(valid_indices, eval_results))

        passed_in_gen = 0
        for idx, (isl, w, parent, mtype) in enumerate(worker_jobs):
            code, gen_err = mutation_outputs[idx]
            if not code:
                entry = LedgerEntry(
                    run_id=run_id,
                    cartridge="evo-search",
                    generation=gen,
                    island=isl,
                    worker_id=f"ember_g{gen}_w{w}",
                    parent_id=parent.entry_id,
                    mutation_type=mtype,
                    code="",
                    score=1e12,
                    passed=False,
                    error=gen_err or "No Python code block emitted",
                )
                ledger.append(entry)
                if not gen_err.startswith("Ember API error:"):
                    detector.record_attempt("global", "", entry.error)
                continue

            res = eval_map[idx]
            passed, score, err = _extract_candidate_outcome(res)
            if passed:
                passed_in_gen += 1
            entry = LedgerEntry(
                run_id=run_id,
                cartridge="evo-search",
                generation=gen,
                island=isl,
                worker_id=f"ember_g{gen}_w{w}",
                parent_id=parent.entry_id,
                mutation_type=mtype,
                code=code,
                score=score,
                passed=passed,
                metrics=res.payload,
                error=err,
            )
            ledger.append(entry)
            detector.record_attempt("global", code, err)
            if _is_better_candidate(entry, island_elites[isl]):
                island_elites[isl] = entry

        best_gen_score = min(e.score for e in island_elites.values())
        detector.record_generation_best(best_gen_score)
        signal = detector.check_intervention(gen, scope="global")

        intervened = False
        if signal.should_intervene:
            console.print(
                f"[bold magenta]Savant 1.4 Meta-Evolution Triggered[/bold magenta] "
                f"(gen={gen}, reason={escape_markup(signal.reason)})..."
            )
            try:
                new_seeds, diagnosis = await _savant_meta_evolve(
                    clients,
                    ledger,
                    run_id=run_id,
                    benchmark_desc=benchmark_desc,
                    reason=signal.reason,
                    num_islands=cfg.islands,
                )
                intervened = True
                savant_evals = await asyncio.gather(
                    *[
                        sandbox.evaluate_python_candidate(code, harness_code, readonly_fixtures=fixtures)
                        for code in new_seeds
                    ]
                )
                savant_passed = 0
                savant_best = 1e12
                for isl_idx, (code, res) in enumerate(zip(new_seeds, savant_evals)):
                    passed, score, err = _extract_candidate_outcome(res)
                    if passed:
                        savant_passed += 1
                        savant_best = min(savant_best, score)
                    entry = LedgerEntry(
                        run_id=run_id,
                        cartridge="evo-search",
                        generation=gen,
                        island=isl_idx % cfg.islands,
                        worker_id=f"savant_meta_g{gen}_i{isl_idx}",
                        mutation_type="savant_seed",
                        code=code,
                        score=score,
                        passed=passed,
                        metrics=res.payload,
                        error=err,
                        metadata={"diagnosis": diagnosis[:500]},
                    )
                    ledger.append(entry)
                    if _is_better_candidate(entry, island_elites[isl_idx % cfg.islands]):
                        island_elites[isl_idx % cfg.islands] = entry
                detector.reset_scope_errors("global")
                detector.mark_intervention()
                best_gen_score = min(e.score for e in island_elites.values())
                savant_interventions.append(
                    {
                        "generation": gen,
                        "reason": signal.reason,
                        "seeds_generated": len(new_seeds),
                        "seeds_passed": savant_passed,
                        "best_savant_score": savant_best if savant_passed else None,
                        "diagnosis": diagnosis[:400],
                    }
                )
                console.print(
                    f"[magenta]Savant injected {len(new_seeds)} seeds "
                    f"({savant_passed} passed)[/magenta] | new_best={best_gen_score:,.2f}"
                )
            except Exception as exc:
                savant_interventions.append({"generation": gen, "reason": signal.reason, "error": str(exc)})
                console.print(f"[yellow]Savant intervention failed: {escape_markup(str(exc))}[/yellow]")

        gen_dt = time.perf_counter() - gen_t0
        gain_pct = ((baseline_best - best_gen_score) / max(abs(baseline_best), 1e-9)) * 100.0
        console.print(
            f"[green]Gen {gen}/{cfg.generations}[/green] | passed={passed_in_gen}/{cfg.workers} | "
            f"best_score={best_gen_score:,.2f} ({gain_pct:+.1f}% vs Gen 0) | "
            f"savant={intervened} | {gen_dt:.1f}s"
        )
        gen_history.append(
            {
                "generation": gen,
                "best_score": best_gen_score,
                "gain_vs_baseline_pct": round(gain_pct, 2),
                "passed_count": passed_in_gen,
                "total_candidates": cfg.workers,
                "savant_intervention": intervened,
                "duration_sec": round(gen_dt, 2),
            }
        )

    winner = min(island_elites.values(), key=lambda e: (0 if e.passed else 1, e.score))
    best_code_path = cfg.artifacts_dir / f"best_{bench_name}_{run_id}.py"
    best_code_path.write_text(winner.code, encoding="utf-8")
    latest_best_path = cfg.artifacts_dir / f"best_{bench_name}.py"
    latest_best_path.write_text(winner.code, encoding="utf-8")

    total_dt = time.perf_counter() - t_run_start
    report = {
        "run_id": run_id,
        "benchmark": bench_name,
        "baseline_score": baseline_best,
        "best_score": winner.score,
        "winner_passed": winner.passed,
        "improvement_pct": round(((baseline_best - winner.score) / max(abs(baseline_best), 1e-9)) * 100.0, 2),
        "winner_worker": winner.worker_id,
        "winner_generation": winner.generation,
        "winner_island": winner.island,
        "winner_metrics": winner.metrics,
        "winner_artifact": str(best_code_path),
        "generations": gen_history,
        "savant_interventions": savant_interventions,
        "telemetry": clients.get_telemetry(),
        "total_duration_sec": round(total_dt, 2),
    }
    report_path = cfg.artifacts_dir / "evo_search_report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    table = Table(title=f"Evo-Search Summary ({bench_name})")
    table.add_column("Gen", justify="right")
    table.add_column("Passed", justify="right")
    table.add_column("Best Score", justify="right")
    table.add_column("Gain vs Gen 0", justify="right")
    table.add_column("Savant", justify="center")
    for row in gen_history:
        table.add_row(
            str(row["generation"]),
            f"{row['passed_count']}/{row['total_candidates']}",
            f"{row['best_score']:,.2f}",
            f"{row.get('gain_vs_baseline_pct', 0.0):+.1f}%",
            "YES" if row["savant_intervention"] else "-",
        )
    console.print(table)
    return report
