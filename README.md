# Dual-Model Frontier Orchestrator (`dual_frontier_engine`)

A production-grade, fault-tolerant Python orchestration engine that pairs two asymmetric frontier models into a single closed-loop system:

- **SubQ Savant 1.4 (The Omniscient Architect & Cycle-Breaker)** – 4M-token context window, deep multi-hop reasoning, global dependency synthesis, and un-summarized fossil-record meta-evolution.
- **Meta Muse Ember 1.1 (The High-Velocity Parallel Muscle)** – 1M-token context window, 524K output cap, high-throughput streaming (~160 tok/s per stream, ~950+ tok/s aggregate), and 32–64x concurrent worker execution.

## Architecture

```text
dual_frontier_engine/
├── .env.example
├── .gitignore
├── .github/workflows/ci.yml
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── cli.py                      # Typer CLI (`dual-frontier`) for all 4 modes + preflight
├── preflight_check.py          # Live endpoint, streaming & guardrail verifier
├── core/
│   ├── clients.py              # Guardrailed AsyncOpenAI wrappers (Savant & Ember)
│   ├── ledger.py               # Append-only SQLite + JSONL 4M-token Fossil Record
│   ├── sandbox.py              # Isolated subprocess / Docker evaluator with rlimits
│   └── cycle_detector.py       # AST & error-signature cycle / plateau detector
├── cartridges/
│   ├── evo_search.py           # Mode 1: 4-Island Evolutionary Code Superoptimizer
│   ├── repo_migrate.py         # Mode 2: Multi-Repo / Monolith Migration Swarm
│   ├── formal_proof.py         # Mode 3: Z3 / Lean 4 / Rust Proof Factory
│   └── rl_foundry.py           # Mode 4: Synthetic RL Trajectory Generator & Distiller
├── benchmarks/                 # Verified highlight reports, codecs, proofs & trajectories
├── examples/
│   └── legacy_inventory_svc/   # Sample legacy Python app for repo-migrate
└── tests/
    └── test_guardrails_and_core.py
```

## Non-Negotiable API Guardrails (`core/clients.py`)

| Model | Guardrail | Enforcement |
|---|---|---|
| `subq-savant-1.4` | Never pass `temperature` | Explicitly forbidden (`ValueError` if passed) |
| `subq-savant-1.4` | Valid `reasoning_effort` | Strictly `"low"`, `"high"`, or `"max"` (never `"none"`) |
| `subq-savant-1.4` | Uncapped / high `max_tokens` | Left unset or strictly `>= 65536` |
| `subq-savant-1.4` | Never mix `tools` + `response_format` | `tools` rejected on Savant (pure synthesis/planning only) |
| `subq-savant-1.4` | No external image URLs | External `http(s)` rejected; local files auto-encoded to base64 data URIs |
| `subq-savant-1.4` | Concurrency & prefix caching | `asyncio.Semaphore(3)` + static append-only prefix ordering |
| `muse-ember-1.1` | Prevent 64K Thinking Trap | Low reasoning effort + high `max_tokens` (`16384` / `131072`) with schema fallback |
| `muse-ember-1.1` | Mid-Loop Narration Guard | Auto-nudges up to 3x if output lacks code/JSON/`<TASK_COMPLETE>` |
| `muse-ember-1.1` | Repetition Circuit-Breaker | Streams with sliding-window detector aborting if any 60-char block repeats >5x |
| `muse-ember-1.1` | High Concurrency | `asyncio.Semaphore(32)` + exponential backoff with jitter on 429/5xx |

## Quick Start

```bash
cd dual_frontier_engine
uv venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
cp .env.example .env
# Add META_API_KEY and SUBQ_API_KEY to .env (or export in shell)

# 1. Verify connectivity & guardrail schemas
python preflight_check.py

# 2. Run offline unit tests
pytest -q

# 3. Launch any of the 4 frontier workloads (via `dual-frontier` or `python cli.py`)
dual-frontier evo-search --benchmark log-compress --generations 4 --workers 16
dual-frontier repo-migrate --source-dir examples/legacy_inventory_svc --target-dir artifacts/migrated_inventory_svc --goal "Migrate untyped dict models to Pydantic v2 BaseModel with full type annotations"
dual-frontier formal-proof --spec ring-buffer --backend z3 --rounds 3 --workers 16
dual-frontier rl-foundry --rollouts-per-task 4 --workers 32 --batch-size 50
```
