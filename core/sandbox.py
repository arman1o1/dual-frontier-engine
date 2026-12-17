"""Isolated subprocess / optional Docker evaluator with hard timeouts and memory caps.

Prevents reward hacking by executing candidate code in a fresh isolated working
directory with read-only test fixtures, resource limits (RLIMIT_AS / RLIMIT_CPU),
and hard wall-clock timeouts.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]


@dataclass
class SandboxResult:
    passed: bool
    returncode: int
    stdout: str = ""
    stderr: str = ""
    duration_sec: float = 0.0
    timed_out: bool = False
    payload: dict[str, Any] = field(default_factory=dict)
    error: str = ""


def _make_preexec_limiter(memory_mb: int, cpu_sec: int):
    """Create a POSIX preexec_fn setting hard memory and CPU limits."""
    if resource is None:
        return None

    def _limit() -> None:
        try:
            mem_bytes = memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except (ValueError, OSError):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec + 1))
        except (ValueError, OSError):
            pass

    return _limit


def _decode_pipe(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def _reject_non_finite(const: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {const}")


class SandboxEvaluator:
    """Executes untrusted candidate code or verifier commands with hard isolation."""

    def __init__(
        self,
        *,
        timeout_sec: float = 5.0,
        memory_mb: int = 512,
        max_concurrent: int = 8,
        use_docker: bool = False,
        docker_image: str = "python:3.11-slim",
    ) -> None:
        self.timeout_sec = timeout_sec
        self.memory_mb = memory_mb
        self.semaphore = asyncio.Semaphore(max(1, max_concurrent))
        self.use_docker = use_docker and shutil.which("docker") is not None
        self.docker_image = docker_image

    def _minimal_env(self, extra_env: dict[str, str] | None = None) -> dict[str, str]:
        tmp_dir = tempfile.gettempdir() if os.name == "nt" else "/tmp"
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "HOME": os.environ.get("USERPROFILE", tmp_dir) if os.name == "nt" else tmp_dir,
            "TMPDIR": tmp_dir,
        }
        if os.name == "nt":
            for key in (
                "SYSTEMROOT",
                "WINDIR",
                "COMSPEC",
                "PATHEXT",
                "TEMP",
                "TMP",
                "USERPROFILE",
                "LOCALAPPDATA",
                "APPDATA",
            ):
                if key in os.environ:
                    env[key] = os.environ[key]
        if self.use_docker:
            for key in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG"):
                if key in os.environ:
                    env[key] = os.environ[key]
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        if extra_env:
            env.update(extra_env)
        return env

    async def run_command(
        self,
        cmd: list[str],
        *,
        cwd: str | Path,
        timeout_sec: float | None = None,
        extra_env: dict[str, str] | None = None,
        apply_rlimits: bool = True,
    ) -> SandboxResult:
        """Run an arbitrary command asynchronously inside the sandbox semaphore."""
        timeout = timeout_sec if timeout_sec is not None else self.timeout_sec
        async with self.semaphore:
            return await asyncio.to_thread(
                self._run_sync,
                cmd,
                Path(cwd),
                timeout,
                extra_env,
                apply_rlimits,
            )

    def _run_sync(
        self,
        cmd: list[str],
        cwd: Path,
        timeout_sec: float,
        extra_env: dict[str, str] | None,
        apply_rlimits: bool,
    ) -> SandboxResult:
        t0 = time.perf_counter()
        preexec = (
            _make_preexec_limiter(self.memory_mb, max(2, int(timeout_sec) + 1))
            if apply_rlimits and os.name == "posix"
            else None
        )
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                env=self._minimal_env(extra_env),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                preexec_fn=preexec,
            )
            dt = time.perf_counter() - t0
            return SandboxResult(
                passed=proc.returncode == 0,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                duration_sec=dt,
                error=proc.stderr.strip() if proc.returncode != 0 else "",
            )
        except subprocess.TimeoutExpired as exc:
            dt = time.perf_counter() - t0
            return SandboxResult(
                passed=False,
                returncode=-1,
                stdout=_decode_pipe(exc.stdout),
                stderr=_decode_pipe(exc.stderr),
                duration_sec=dt,
                timed_out=True,
                error=f"Sandbox timeout after {timeout_sec:.1f}s",
            )
        except Exception as exc:
            dt = time.perf_counter() - t0
            return SandboxResult(
                passed=False,
                returncode=-1,
                duration_sec=dt,
                error=f"Sandbox execution error: {exc}",
            )

    async def evaluate_python_candidate(
        self,
        candidate_code: str,
        harness_code: str,
        *,
        readonly_fixtures: dict[str, bytes] | None = None,
        timeout_sec: float | None = None,
    ) -> SandboxResult:
        """Evaluate a candidate Python module against a read-only harness & fixtures.

        The harness is expected to print a single JSON object prefixed with `SANDBOX_JSON:`
        on stdout so metrics can be parsed reliably even if candidate code prints noise.
        """
        timeout = timeout_sec if timeout_sec is not None else self.timeout_sec
        async with self.semaphore:
            return await asyncio.to_thread(
                self._evaluate_python_sync,
                candidate_code,
                harness_code,
                readonly_fixtures or {},
                timeout,
            )

    def _evaluate_python_sync(
        self,
        candidate_code: str,
        harness_code: str,
        readonly_fixtures: dict[str, bytes],
        timeout_sec: float,
    ) -> SandboxResult:
        with tempfile.TemporaryDirectory(prefix="dfe_sandbox_", ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            cand_path = tmp_path / "candidate.py"
            harness_path = tmp_path / "harness.py"
            fixtures_dir = tmp_path / "fixtures"
            fixtures_dir.mkdir(exist_ok=True)

            expects_marker = "SANDBOX_JSON:" in harness_code
            marker = f"SANDBOX_JSON_{uuid.uuid4().hex}:" if expects_marker else "SANDBOX_JSON:"
            rendered_harness = (
                harness_code.replace("SANDBOX_JSON:", marker) if expects_marker else harness_code
            )

            cand_path.write_text(candidate_code, encoding="utf-8")
            harness_path.write_text(rendered_harness, encoding="utf-8")

            # Write read-only fixtures to prevent candidate reward hacking.
            fixture_paths: list[Path] = []
            for fname, data in readonly_fixtures.items():
                fpath = fixtures_dir / fname
                fpath.write_bytes(data)
                os.chmod(fpath, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
                fixture_paths.append(fpath)

            try:
                os.chmod(harness_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
                if self.use_docker:
                    container_name = f"dfe_sbx_{uuid.uuid4().hex[:12]}"
                    cmd = [
                        "docker",
                        "run",
                        "--rm",
                        "--name",
                        container_name,
                        "--network=none",
                        f"--memory={self.memory_mb}m",
                        "--cpus=1",
                        "-v",
                        f"{tmp_path.resolve().as_posix()}:/work:ro",
                        "-w",
                        "/work",
                        self.docker_image,
                        "python3",
                        "/work/harness.py",
                    ]
                    res = self._run_sync(cmd, tmp_path, timeout_sec, None, apply_rlimits=False)
                    if res.timed_out:
                        try:
                            subprocess.run(
                                ["docker", "rm", "-f", container_name],
                                capture_output=True,
                                timeout=5,
                            )
                        except Exception:
                            pass
                else:
                    cmd = [sys.executable, "-I", str(harness_path)]
                    res = self._run_sync(cmd, tmp_path, timeout_sec, None, apply_rlimits=True)

                # Parse structured JSON marker from stdout (rejecting NaN/Infinity).
                for line in reversed(res.stdout.splitlines()):
                    if line.startswith(marker):
                        try:
                            parsed = json.loads(
                                line[len(marker) :],
                                parse_constant=_reject_non_finite,
                            )
                            if isinstance(parsed, dict):
                                res.payload = parsed
                                break
                        except (json.JSONDecodeError, ValueError):
                            pass
                if res.payload and "passed" in res.payload:
                    res.passed = bool(res.payload["passed"]) and res.returncode == 0
                    if not res.passed and res.payload.get("error"):
                        res.error = str(res.payload["error"])
                elif expects_marker:
                    res.passed = False
                    if not res.error:
                        res.error = "Harness exited without emitting sandbox result"
                return res
            finally:
                # Restore write permissions so TemporaryDirectory cleanup succeeds cleanly.
                for p in [harness_path, *fixture_paths]:
                    try:
                        os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
                    except OSError:
                        pass
