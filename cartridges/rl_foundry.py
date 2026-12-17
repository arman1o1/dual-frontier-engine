"""Cartridge 4: Synthetic RL / SFT Trajectory Generator + Hindsight Distiller (rl-foundry).

Pipeline:
  1. Feeds verifiable coding/debugging tasks into parallel Ember 1.1 workers,
     recording full multi-turn solve -> verify -> traceback -> repair trajectories
     inside SandboxEvaluator.
  2. Batches raw verified trajectories (up to 50-200 at once) into SubQ Savant 1.4
     (`reasoning_effort="high"`). Savant performs Hindsight Trajectory Surgery:
     stripping dead-end loops and rewriting messy rollouts into clean, optimal
     `<think>...</think>` + final code trajectories in ShareGPT + GRPO `.jsonl`
     format saved to `artifacts/distilled_trajectories.jsonl`.
"""

from __future__ import annotations

import asyncio
import json
import textwrap
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape as escape_markup

from core.clients import DualFrontierClients, extract_json_block, extract_python_code
from core.ledger import FossilLedger, LedgerEntry
from core.sandbox import SandboxEvaluator

console = Console()

BUILTIN_RL_TASKS: list[dict[str, str]] = [
    {
        "task_id": "lru_ttl_cache",
        "prompt": (
            "Implement `class TTLLRUCache` with `__init__(self, capacity: int)`, "
            "`get(self, key, now: float)`, and `put(self, key, value, ttl: float, now: float)`. "
            "Expired entries must not be returned and must be evicted before LRU eviction. "
            "Updating an existing key refreshes its recency and expiration."
        ),
        "test_code": (
            "import candidate\n"
            "c = candidate.TTLLRUCache(2)\n"
            "c.put('a', 1, 10.0, 0.0)\n"
            "c.put('b', 2, 5.0, 1.0)\n"
            "assert c.get('a', 2.0) == 1\n"
            "assert c.get('b', 7.0) is None\n"
            "c.put('c', 3, 10.0, 7.0)\n"
            "assert c.get('a', 8.0) == 1\n"
            "assert c.get('c', 8.0) == 3\n"
            "c.put('d', 4, 10.0, 8.5)\n"
            "assert c.get('a', 9.0) is None\n"
            'print(\'SANDBOX_JSON:{"passed": true, "score": 1.0}\')\n'
        ),
    },
    {
        "task_id": "interval_merger",
        "prompt": (
            "Implement `merge_and_subtract(includes: list[tuple[int, int]], excludes: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "over half-open intervals `[start, end)`. Merge overlapping/adjacent `includes`, subtract all `excludes`, "
            "and return sorted disjoint non-empty intervals."
        ),
        "test_code": (
            "import candidate\n"
            "res = candidate.merge_and_subtract([(0, 10), (10, 20), (25, 30)], [(5, 12), (28, 35)])\n"
            "assert res == [(0, 5), (12, 20), (25, 28)], res\n"
            "assert candidate.merge_and_subtract([(1, 5)], [(0, 10)]) == []\n"
            'print(\'SANDBOX_JSON:{"passed": true, "score": 1.0}\')\n'
        ),
    },
    {
        "task_id": "toposort_lex",
        "prompt": (
            "Implement `lex_toposort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]` "
            "returning the lexicographically smallest topological ordering, raising `ValueError` on cycles."
        ),
        "test_code": (
            "import candidate\n"
            "assert candidate.lex_toposort(['c','a','b','d'], [('c','d'),('a','d')]) == ['a','b','c','d']\n"
            "try:\n"
            "    candidate.lex_toposort(['a','b'], [('a','b'),('b','a')])\n"
            "    raise AssertionError('Expected ValueError')\n"
            "except ValueError:\n"
            "    pass\n"
            'print(\'SANDBOX_JSON:{"passed": true, "score": 1.0}\')\n'
        ),
    },
    {
        "task_id": "consistent_hash_ring",
        "prompt": (
            "Implement `class HashRing` with `__init__(self, replicas: int = 32)`, `add_node(self, node: str)`, "
            "`remove_node(self, node: str)`, and `get_node(self, key: str) -> str | None` using deterministic "
            "SHA-256 hashing and `bisect`."
        ),
        "test_code": (
            "import candidate\n"
            "r = candidate.HashRing(replicas=16)\n"
            "assert r.get_node('k1') is None\n"
            "for n in ['n1', 'n2', 'n3']: r.add_node(n)\n"
            "first = {f'k{i}': r.get_node(f'k{i}') for i in range(100)}\n"
            "assert set(first.values()) == {'n1', 'n2', 'n3'}\n"
            "r.remove_node('n2')\n"
            "after = {f'k{i}': r.get_node(f'k{i}') for i in range(100)}\n"
            "assert all(v in {'n1', 'n3'} for v in after.values())\n"
            "moved_non_n2 = sum(1 for k, v in first.items() if v != 'n2' and after[k] != v)\n"
            "assert moved_non_n2 == 0, moved_non_n2\n"
            'print(\'SANDBOX_JSON:{"passed": true, "score": 1.0}\')\n'
        ),
    },
]


@dataclass
class RLFoundryConfig:
    tasks_file: Path | None = None
    rollouts_per_task: int = 2
    max_turns: int = 4
    batch_size: int = 50
    workers: int = 16
    artifacts_dir: Path = field(default_factory=lambda: Path("artifacts"))
    timeout_sec: float = 5.0


def _load_tasks(tasks_file: Path | None) -> list[dict[str, str]]:
    if tasks_file is None:
        return BUILTIN_RL_TASKS
    tasks: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for line_no, line in enumerate(tasks_file.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"Task at line {line_no} in {tasks_file} must be a JSON object.")
        for key in ("task_id", "prompt", "test_code"):
            if not isinstance(obj.get(key), str) or not obj[key].strip():
                raise ValueError(f"Task at line {line_no} in {tasks_file} missing non-empty `{key}`.")
        tid = obj["task_id"].strip()
        if tid in seen_ids:
            raise ValueError(f"Duplicate task_id {tid!r} at line {line_no} in {tasks_file}.")
        seen_ids.add(tid)
        tasks.append({"task_id": tid, "prompt": obj["prompt"], "test_code": obj["test_code"]})
    return tasks


def _build_rl_harness(test_code: str) -> str:
    return (
        "import json, os, sys\n"
        "sys.path.insert(0, os.getcwd())\n"
        "try:\n" + textwrap.indent(test_code, "    ") + "\nexcept BaseException as exc:\n"
        "    print('SANDBOX_JSON:' + json.dumps({'passed': False, 'score': 0.0, 'error': f'{type(exc).__name__}: {exc}'}))\n"
        "    sys.exit(1)\n"
        "print('SANDBOX_JSON:' + json.dumps({'passed': True, 'score': 1.0}))\n"
    )


async def _run_single_rollout(
    clients: DualFrontierClients,
    sandbox: SandboxEvaluator,
    task: dict[str, str],
    rollout_idx: int,
    max_turns: int,
) -> dict[str, Any]:
    """Execute a multi-turn solve-verify-debug rollout with Ember 1.1."""
    convo: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a Python software engineer. Solve the task cleanly and emit your complete "
                "solution inside a single ```python``` code block."
            ),
        },
        {"role": "user", "content": task["prompt"]},
    ]
    steps: list[dict[str, Any]] = []
    passed = False
    final_code = ""

    for turn in range(1, max_turns + 1):
        try:
            resp = await clients.ember.generate(
                convo,
                max_tokens=16384,
                reasoning_effort="low",
                temperature=0.6 + 0.1 * (rollout_idx % 3),
            )
        except Exception as exc:
            err_msg = f"Ember API error: {exc}"
            steps.append(
                {
                    "turn": turn,
                    "assistant_response": "",
                    "code": "",
                    "passed": False,
                    "error": err_msg[:1500],
                }
            )
            break

        if resp.finish_reason == "repetition_abort":
            err_msg = "Ember output aborted due to repetition loop"
            steps.append(
                {
                    "turn": turn,
                    "assistant_response": resp.text,
                    "code": "",
                    "passed": False,
                    "error": err_msg,
                }
            )
            convo.append({"role": "assistant", "content": resp.text})
            convo.append(
                {
                    "role": "user",
                    "content": "Previous output hit a repetition loop. Emit a clean, concise ```python``` module.",
                }
            )
            continue

        code = extract_python_code(resp.text) or ""
        harness = _build_rl_harness(task["test_code"])
        eval_res = await sandbox.evaluate_python_candidate(code, harness) if code else None
        step_passed = bool(eval_res and eval_res.passed)
        err = (
            ""
            if step_passed
            else (eval_res.error or eval_res.stderr if eval_res else "No code block emitted")
        )
        steps.append(
            {
                "turn": turn,
                "assistant_response": resp.text,
                "code": code,
                "passed": step_passed,
                "error": err[:1500],
            }
        )
        if step_passed:
            passed = True
            final_code = code
            break
        convo.append({"role": "assistant", "content": resp.text})
        convo.append(
            {
                "role": "user",
                "content": f"Tests failed with error:\n{err[:1500]}\nFix the bug and emit the full ```python``` module.",
            }
        )

    return {
        "task_id": task["task_id"],
        "prompt": task["prompt"],
        "test_code": task["test_code"],
        "rollout_idx": rollout_idx,
        "passed": passed,
        "num_turns": len(steps),
        "final_code": final_code,
        "steps": steps,
    }


async def run_rl_foundry(
    clients: DualFrontierClients,
    cfg: RLFoundryConfig,
) -> dict[str, Any]:
    """Generate raw Ember trajectories and distill gold-standard ShareGPT/GRPO JSONL via Savant 1.4."""
    run_id = f"rl_{uuid.uuid4().hex[:8]}"
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    ledger = FossilLedger(cfg.artifacts_dir)
    sandbox = SandboxEvaluator(timeout_sec=cfg.timeout_sec, memory_mb=512, max_concurrent=8)

    tasks = _load_tasks(cfg.tasks_file)
    jobs = [(t, r) for t in tasks for r in range(cfg.rollouts_per_task)]
    console.print(
        f"[bold cyan]RL-Foundry[/bold cyan] run_id={run_id} | tasks={len(tasks)} | "
        f"total_rollouts={len(jobs)} | batch_size={cfg.batch_size}"
    )

    raw_trajectories = await asyncio.gather(
        *[_run_single_rollout(clients, sandbox, t, r, cfg.max_turns) for t, r in jobs]
    )
    verified_raw = [tr for tr in raw_trajectories if tr["passed"]]
    for tr in raw_trajectories:
        ledger.append(
            LedgerEntry(
                run_id=run_id,
                cartridge="rl-foundry",
                generation=0,
                island=0,
                worker_id=f"{tr['task_id']}_r{tr['rollout_idx']}",
                mutation_type="raw_rollout",
                code=tr["final_code"],
                score=1.0 if tr["passed"] else 0.0,
                passed=tr["passed"],
                metadata={"num_turns": tr["num_turns"]},
            )
        )

    raw_path = cfg.artifacts_dir / "raw_trajectories.jsonl"
    with raw_path.open("w", encoding="utf-8") as fh:
        for tr in raw_trajectories:
            fh.write(json.dumps(tr, allow_nan=False) + "\n")

    console.print(
        f"  Ember rollouts complete: {len(verified_raw)}/{len(raw_trajectories)} verified. "
        "Running SubQ Savant 1.4 Hindsight Trajectory Surgery..."
    )

    # Phase 2: Batch verified trajectories into Savant 1.4 (`reasoning_effort="high"`)
    distilled_records: list[dict[str, Any]] = []
    batch_errors: list[str] = []
    distilled_path = cfg.artifacts_dir / "distilled_trajectories.jsonl"
    task_lookup = {t["task_id"]: t for t in tasks}

    with distilled_path.open("w", encoding="utf-8") as dist_fh:
        for start in range(0, len(verified_raw), max(1, cfg.batch_size)):
            batch = verified_raw[start : start + cfg.batch_size]
            batch_payload = [
                {
                    "task_id": b["task_id"],
                    "prompt": b["prompt"],
                    "num_turns": b["num_turns"],
                    "steps": b["steps"],
                }
                for b in batch
            ]
            try:
                sav_resp = await clients.savant.complete(
                    [
                        {
                            "role": "system",
                            "content": (
                                "You are SubQ Savant 1.4, Hindsight Credit Assignment Distiller. "
                                "Given raw multi-turn coding trajectories (including mistakes and fixes), "
                                "strip all dead-end loops and rewrite each into a crisp, optimal, single-shot "
                                "gold-standard `<think>...</think>` reasoning trace followed by the clean, "
                                "verified Python solution."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"RAW TRAJECTORIES BATCH:\n{json.dumps(batch_payload, indent=2, allow_nan=False)}\n\n"
                                "Return STRICT JSON with schema:\n"
                                '{"distilled": [{"task_id": "...", "think": "concise optimal reasoning", '
                                '"code": "clean verified python module", "credit_notes": "what dead-ends were stripped"}]}'
                            ),
                        },
                    ],
                    reasoning_effort="high",
                    response_format={"type": "json_object"},
                )
                parsed = extract_json_block(sav_resp.text)
                if not isinstance(parsed, dict) or not isinstance(parsed.get("distilled", []), list):
                    raise ValueError("Savant distillation response JSON must contain a `distilled` list.")
            except Exception as exc:
                err_str = f"Batch {start}: {exc}"
                batch_errors.append(err_str)
                console.print(f"[yellow]Savant distillation batch failed: {escape_markup(err_str)}[/yellow]")
                continue

            for item in parsed.get("distilled", []):
                if not isinstance(item, dict):
                    continue
                tid = str(item.get("task_id", ""))
                task_obj = task_lookup.get(tid)
                if not task_obj:
                    continue
                think = str(item.get("think", "")).strip()
                raw_code = str(item.get("code", "")).strip()
                code = extract_python_code(raw_code) or raw_code
                if not code:
                    continue
                # Re-verify distilled code in sandbox to guarantee 100% gold-standard validity!
                harness = _build_rl_harness(task_obj["test_code"])
                recheck = await sandbox.evaluate_python_candidate(code, harness)
                if not recheck.passed:
                    continue
                assistant_turn = f"<think>\n{think}\n</think>\n\n```python\n{code}\n```"
                rec = {
                    "task_id": tid,
                    "format": "sharegpt_grpo",
                    "conversations": [
                        {"from": "human", "value": task_obj["prompt"]},
                        {"from": "gpt", "value": assistant_turn},
                    ],
                    "grpo": {
                        "prompt": task_obj["prompt"],
                        "completion": assistant_turn,
                        "reward": 1.0,
                        "verified": True,
                    },
                    "credit_notes": str(item.get("credit_notes", "")),
                }
                distilled_records.append(rec)
                dist_fh.write(json.dumps(rec, allow_nan=False) + "\n")
            dist_fh.flush()

    report = {
        "run_id": run_id,
        "total_rollouts": len(raw_trajectories),
        "verified_raw_rollouts": len(verified_raw),
        "distilled_verified_trajectories": len(distilled_records),
        "batch_errors": batch_errors,
        "raw_artifact": str(raw_path),
        "distilled_artifact": str(distilled_path),
        "telemetry": clients.get_telemetry(),
    }
    (cfg.artifacts_dir / "rl_foundry_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    console.print(
        f"[bold green]RL-Foundry Complete[/bold green] | saved {len(distilled_records)} verified "
        f"ShareGPT/GRPO trajectories to {distilled_path}"
    )
    return report
