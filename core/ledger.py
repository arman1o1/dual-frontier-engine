"""Append-only SQLite + JSONL 4M-token Fossil Record manager.

Maintains an immutable chronological log of all attempts, scores, errors, and
interventions. Serializes the entire un-summarized fossil record in stable
append-only order so SubQ Savant 1.4 prefix caching hits across interventions.
"""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class LedgerEntry:
    run_id: str
    cartridge: str
    generation: int
    island: int
    worker_id: str
    mutation_type: str
    code: str
    score: float
    passed: bool
    parent_id: int | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    entry_id: int | None = None


class FossilLedger:
    """Dual-persisted append-only ledger (SQLite + JSONL)."""

    def __init__(self, artifacts_dir: str | Path = "artifacts", db_name: str = "ledger.db") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.artifacts_dir / db_name
        self.jsonl_path = self.artifacts_dir / "ledger.jsonl"
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fossil_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    run_id TEXT NOT NULL,
                    cartridge TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    island INTEGER NOT NULL,
                    worker_id TEXT NOT NULL,
                    parent_id INTEGER,
                    mutation_type TEXT NOT NULL,
                    code TEXT NOT NULL,
                    score REAL NOT NULL,
                    passed INTEGER NOT NULL,
                    metrics_json TEXT NOT NULL,
                    error TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_fossil_run_gen ON fossil_ledger (run_id, generation, island)"
            )

    def append(self, entry: LedgerEntry) -> int:
        """Append a single immutable record to both SQLite and JSONL."""
        if not math.isfinite(entry.score):
            raise ValueError(f"LedgerEntry.score must be finite, got {entry.score!r}")
        metrics_json = json.dumps(entry.metrics, sort_keys=True, allow_nan=False)
        metadata_json = json.dumps(entry.metadata, sort_keys=True, allow_nan=False)
        with self._lock:
            with contextlib.closing(self._connect()) as conn, conn:
                cur = conn.execute(
                    """
                    INSERT INTO fossil_ledger (
                        timestamp, run_id, cartridge, generation, island, worker_id,
                        parent_id, mutation_type, code, score, passed,
                        metrics_json, error, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.timestamp,
                        entry.run_id,
                        entry.cartridge,
                        entry.generation,
                        entry.island,
                        entry.worker_id,
                        entry.parent_id,
                        entry.mutation_type,
                        entry.code,
                        entry.score,
                        1 if entry.passed else 0,
                        metrics_json,
                        entry.error,
                        metadata_json,
                    ),
                )
                row_id = int(cur.lastrowid)
            entry.entry_id = row_id

            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(entry), sort_keys=True, allow_nan=False) + "\n")
        return row_id

    def get_entries(
        self,
        run_id: str,
        *,
        island: int | None = None,
        passed_only: bool = False,
    ) -> list[LedgerEntry]:
        """Return entries in strict append-only chronological order (id ASC)."""
        clauses = ["run_id = ?"]
        params: list[Any] = [run_id]
        if island is not None:
            clauses.append("island = ?")
            params.append(island)
        if passed_only:
            clauses.append("passed = 1")
        sql = f"SELECT * FROM fossil_ledger WHERE {' AND '.join(clauses)} ORDER BY id ASC"
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def get_top_entries(
        self,
        run_id: str,
        *,
        island: int | None = None,
        limit: int = 5,
        lower_is_better: bool = True,
    ) -> list[LedgerEntry]:
        clauses = ["run_id = ?", "passed = 1"]
        params: list[Any] = [run_id]
        if island is not None:
            clauses.append("island = ?")
            params.append(island)
        order = "ASC" if lower_is_better else "DESC"
        sql = (
            f"SELECT * FROM fossil_ledger WHERE {' AND '.join(clauses)} "
            f"ORDER BY score {order}, id ASC LIMIT ?"
        )
        params.append(limit)
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def serialize_fossil_record(self, run_id: str, max_chars: int = 12_000_000) -> str:
        """Serialize the entire un-summarized fossil record in stable append-only order.

        Keeping earlier entries byte-for-byte identical at the top of the prompt ensures
        SubQ Savant 1.4 achieves high prefix-cache hit rates across interventions.
        """
        blocks: list[str] = [f"=== FOSSIL RECORD (run_id={run_id}) ==="]
        total_len = len(blocks[0])
        with contextlib.closing(self._connect()) as conn:
            cur = conn.execute(
                "SELECT * FROM fossil_ledger WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            )
            for row in cur:
                e = self._row_to_entry(row)
                status = "PASS" if e.passed else "FAIL"
                header = (
                    f"\n--- ENTRY #{e.entry_id} | gen={e.generation} | island={e.island} | "
                    f"worker={e.worker_id} | parent={e.parent_id} | type={e.mutation_type} | "
                    f"status={status} | score={e.score:.4f} | metrics={json.dumps(e.metrics, sort_keys=True)} ---\n"
                )
                err_block = f"ERROR: {e.error}\n" if e.error else ""
                lang = str(e.metadata.get("language", "python"))
                fence = "````" if "```" in e.code else "```"
                code_block = f"{fence}{lang}\n{e.code}\n{fence}\n"
                piece = header + err_block + code_block
                if total_len + len(piece) > max_chars:
                    blocks.append("\n[FOSSIL RECORD TRUNCATED AT MAX_CHARS BUDGET]\n")
                    break
                blocks.append(piece)
                total_len += len(piece)
        return "".join(blocks)

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> LedgerEntry:
        return LedgerEntry(
            entry_id=int(row["id"]),
            timestamp=float(row["timestamp"]),
            run_id=str(row["run_id"]),
            cartridge=str(row["cartridge"]),
            generation=int(row["generation"]),
            island=int(row["island"]),
            worker_id=str(row["worker_id"]),
            parent_id=int(row["parent_id"]) if row["parent_id"] is not None else None,
            mutation_type=str(row["mutation_type"]),
            code=str(row["code"]),
            score=float(row["score"]),
            passed=bool(row["passed"]),
            metrics=json.loads(row["metrics_json"]),
            error=str(row["error"]),
            metadata=json.loads(row["metadata_json"]),
        )
