"""AST structural hash and error-state cycle detector.

Detects when Ember workers get trapped in local optima, emit structurally
identical ASTs, or repeat the same verifier/compiler error signatures,
triggering a SubQ Savant 1.4 cycle-breaking intervention.
"""

from __future__ import annotations

import ast
import hashlib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass


def canonical_ast_hash(code: str) -> str:
    """Compute a whitespace/comment/docstring-insensitive AST hash of Python code."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        normalized = re.sub(r"\s+", " ", code).strip()
        return hashlib.sha256(f"RAW:{normalized}".encode("utf-8")).hexdigest()[:16]

    # Strip docstrings so cosmetic edits don't bypass cycle detection.
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
    dumped = ast.dump(tree, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:16]


def error_signature_hash(error_text: str) -> str:
    """Normalize line numbers, hex addresses, and sandbox temp dirs to hash repeating errors."""
    cleaned = error_text.strip()
    cleaned = re.sub(r"dfe_(?:sandbox|proof)_[A-Za-z0-9_]+", "dfe_tmp", cleaned)
    cleaned = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", cleaned)
    cleaned = re.sub(r"line \d+", "line N", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]


@dataclass
class InterventionSignal:
    should_intervene: bool
    reason: str
    repeated_ast_count: int = 0
    repeated_error_count: int = 0
    plateau_generations: int = 0


class CycleDetector:
    """Tracks AST hashes, error hashes, and fitness plateaus across islands/tasks."""

    def __init__(
        self,
        *,
        plateau_window: int = 2,
        ast_repeat_threshold: int = 3,
        error_repeat_threshold: int = 3,
        scheduled_cadence: int = 3,
        lower_is_better: bool = True,
    ) -> None:
        self.plateau_window = plateau_window
        self.ast_repeat_threshold = ast_repeat_threshold
        self.error_repeat_threshold = error_repeat_threshold
        self.scheduled_cadence = scheduled_cadence
        self.lower_is_better = lower_is_better

        self._ast_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._error_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self._best_history: list[float] = []
        self._plateau_anchor: int = 0

    def record_attempt(self, scope: str, code: str, error: str = "") -> tuple[str, str]:
        """Record a candidate AST and optional error under a scope (e.g., island or file)."""
        ast_h = canonical_ast_hash(code)
        self._ast_counts[scope][ast_h] += 1
        err_h = ""
        if error.strip():
            err_h = error_signature_hash(error)
            self._error_counts[scope][err_h] += 1
        return ast_h, err_h

    def record_generation_best(self, best_score: float) -> None:
        if not math.isfinite(best_score):
            raise ValueError(f"best_score must be finite, got {best_score!r}")
        self._best_history.append(best_score)

    def plateau_length(self) -> int:
        window = self._best_history[self._plateau_anchor :]
        if len(window) < 2:
            return 0
        streak = 0
        latest = window[-1]
        for prev in reversed(window[:-1]):
            improved = (
                (latest < prev - abs(prev) * 0.001)
                if self.lower_is_better
                else (latest > prev + abs(prev) * 0.001)
            )
            if not improved:
                streak += 1
            else:
                break
        return streak

    def mark_intervention(self) -> None:
        """Reset plateau streak baseline after a Savant intervention."""
        self._plateau_anchor = max(0, len(self._best_history) - 1)

    def check_intervention(self, generation: int, scope: str = "global") -> InterventionSignal:
        """Decide whether to trigger a SubQ Savant 1.4 cycle-breaking intervention."""
        max_ast = max(self._ast_counts[scope].values(), default=0)
        max_err = max(self._error_counts[scope].values(), default=0)
        plateau = self.plateau_length()

        if self.scheduled_cadence > 0 and generation > 0 and generation % self.scheduled_cadence == 0:
            return InterventionSignal(
                should_intervene=True,
                reason=f"scheduled_meta_evolution (gen {generation})",
                repeated_ast_count=max_ast,
                repeated_error_count=max_err,
                plateau_generations=plateau,
            )
        if plateau >= self.plateau_window:
            return InterventionSignal(
                should_intervene=True,
                reason=f"fitness_plateau ({plateau} gens without >0.1% gain)",
                repeated_ast_count=max_ast,
                repeated_error_count=max_err,
                plateau_generations=plateau,
            )
        if max_err >= self.error_repeat_threshold:
            return InterventionSignal(
                should_intervene=True,
                reason=f"repeated_error_cycle ({max_err} identical error signatures)",
                repeated_ast_count=max_ast,
                repeated_error_count=max_err,
                plateau_generations=plateau,
            )
        if max_ast >= self.ast_repeat_threshold:
            return InterventionSignal(
                should_intervene=True,
                reason=f"repeated_ast_cycle ({max_ast} identical AST structures)",
                repeated_ast_count=max_ast,
                repeated_error_count=max_err,
                plateau_generations=plateau,
            )
        return InterventionSignal(
            should_intervene=False,
            reason="progressing",
            repeated_ast_count=max_ast,
            repeated_error_count=max_err,
            plateau_generations=plateau,
        )

    def reset_scope_errors(self, scope: str) -> None:
        self._error_counts[scope].clear()
        self._ast_counts[scope].clear()
