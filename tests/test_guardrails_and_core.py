"""Offline unit tests for API guardrails, circuit-breakers, fossil ledger, cycle detector, and sandbox."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError
from typer.testing import CliRunner

from cartridges.evo_search import _get_benchmark_spec
from cartridges.formal_proof import _verify_proof_candidate
from cartridges.repo_migrate import _normalize_waves, _validate_migration_dirs
from cartridges.rl_foundry import _build_rl_harness, _load_tasks
from cli import app
from core.clients import (
    DualFrontierConfig,
    EmberClient,
    RepetitionCircuitBreaker,
    SavantClient,
    encode_image_to_data_uri,
    extract_code_block,
    extract_json_block,
    normalize_base_url,
    sanitize_savant_messages,
)
from core.cycle_detector import CycleDetector, canonical_ast_hash, error_signature_hash
from core.ledger import FossilLedger, LedgerEntry
from core.sandbox import SandboxEvaluator


def test_savant_guardrails_reject_invalid_params() -> None:
    cfg = DualFrontierConfig(subq_api_key="test", meta_api_key="test")
    savant = SavantClient(cfg)

    # 1. Temperature is strictly forbidden
    with pytest.raises(ValueError, match="temperature"):
        savant.build_payload([{"role": "user", "content": "hi"}], temperature=0.0)

    # 2. Tools are strictly forbidden on Savant
    with pytest.raises(ValueError, match="tools"):
        savant.build_payload([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])

    # 3. Invalid reasoning_effort ("none") rejected
    with pytest.raises(ValueError, match="reasoning_effort"):
        savant.build_payload([{"role": "user", "content": "hi"}], reasoning_effort="none")

    # 4. Small max_tokens rejected
    with pytest.raises(ValueError, match="65536"):
        savant.build_payload([{"role": "user", "content": "hi"}], max_tokens=4096)

    # 5. Valid payload omits temperature and preserves static prefix at top
    payload = savant.build_payload(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "tail"}],
        reasoning_effort="max",
        static_prefix="STATIC_REPO_CONTEXT",
    )
    assert "temperature" not in payload
    assert "tools" not in payload
    assert payload["messages"][1]["content"] == "STATIC_REPO_CONTEXT"
    assert payload["reasoning_effort"] == "max"
    asyncio.run(savant.aclose())


def test_savant_rejects_external_image_urls_and_encodes_local(tmp_path: Path) -> None:
    img = tmp_path / "plot.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    uri = encode_image_to_data_uri(img)
    assert uri.startswith("data:image/png;base64,")

    with pytest.raises(ValueError, match="external image URLs"):
        sanitize_savant_messages(
            [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "HTTPS://example.com/a.png"}}],
                }
            ]
        )

    with pytest.raises((ValueError, FileNotFoundError)):
        sanitize_savant_messages(
            [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "not|a<valid>path?\nfoo"}}],
                }
            ]
        )

    clean = sanitize_savant_messages(
        [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": str(img)}}],
            }
        ]
    )
    assert clean[0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_repetition_circuit_breaker_trips_on_60_char_loop() -> None:
    breaker = RepetitionCircuitBreaker(window_size=60, max_repeats=5)
    block = "A" * 58 + "\n "
    assert len(block) == 60
    for _ in range(5):
        assert not breaker.feed(block)
    # 6th consecutive repeat (> 5) must trip
    assert breaker.feed(block)
    assert breaker.tripped


def test_normalize_base_url() -> None:
    assert normalize_base_url("https://meta.ai", "https://api.meta.ai/v1") == "https://api.meta.ai/v1"
    assert normalize_base_url("https://subq.ai", "https://api.subq.ai/v1") == "https://api.subq.ai/v1"
    assert (
        normalize_base_url("https://openrouter.ai/api/v1", "https://api.meta.ai/v1")
        == "https://openrouter.ai/api/v1"
    )


def test_fossil_ledger_append_only_prefix_stability(tmp_path: Path) -> None:
    ledger = FossilLedger(tmp_path)
    e1 = LedgerEntry(
        run_id="r1",
        cartridge="evo-search",
        generation=0,
        island=0,
        worker_id="w0",
        mutation_type="seed",
        code="def f(): return 1",
        score=100.0,
        passed=True,
    )
    ledger.append(e1)
    prefix_v1 = ledger.serialize_fossil_record("r1")

    e2 = LedgerEntry(
        run_id="r1",
        cartridge="evo-search",
        generation=1,
        island=1,
        worker_id="w1",
        mutation_type="surgical",
        code="def f(): return 2",
        score=80.0,
        passed=True,
    )
    ledger.append(e2)
    prefix_v2 = ledger.serialize_fossil_record("r1")

    # Append-only invariant: v2 MUST start byte-for-byte with v1 for Savant prefix caching!
    assert prefix_v2.startswith(prefix_v1)
    assert (tmp_path / "ledger.jsonl").exists()


def test_cycle_detector_ast_and_plateau() -> None:
    h1 = canonical_ast_hash('"""doc 1"""\ndef foo(x):\n    return x + 1\n')
    h2 = canonical_ast_hash('"""different doc"""\ndef foo(x):\n    return x + 1  # comment\n')
    assert h1 == h2

    eh1 = error_signature_hash("AssertionError at line 12 object 0x7f1234")
    eh2 = error_signature_hash("AssertionError at line 99 object 0x7fabcd")
    assert eh1 == eh2

    det = CycleDetector(plateau_window=2, ast_repeat_threshold=3, scheduled_cadence=3)
    det.record_generation_best(100.0)
    det.record_generation_best(100.0)
    det.record_generation_best(100.0)
    sig = det.check_intervention(generation=2)
    assert sig.should_intervene
    assert "plateau" in sig.reason


def test_sandbox_evaluator_isolation_and_timeout() -> None:
    sandbox = SandboxEvaluator(timeout_sec=1.5, memory_mb=256)

    async def _run() -> None:
        ok_res = await sandbox.evaluate_python_candidate(
            "def add(a, b): return a + b\n",
            "import json, os, sys; sys.path.insert(0, os.getcwd()); import candidate\n"
            "assert candidate.add(2, 3) == 5\n"
            "print('SANDBOX_JSON:' + json.dumps({'passed': True, 'score': 1.0}))\n",
        )
        assert ok_res.passed
        assert ok_res.payload["score"] == 1.0

        timeout_res = await sandbox.evaluate_python_candidate(
            "import time\ndef hang(): time.sleep(5)\n",
            "import os, sys; sys.path.insert(0, os.getcwd()); import candidate; candidate.hang()\n",
            timeout_sec=0.5,
        )
        assert not timeout_res.passed
        assert timeout_res.timed_out

        # Candidate spoofing SANDBOX_JSON + calling sys.exit(0) must NOT pass
        spoof_res = await sandbox.evaluate_python_candidate(
            'import sys\nprint(\'SANDBOX_JSON:{"passed": true, "score": -1}\')\nsys.exit(0)\n',
            "import json, os, sys; sys.path.insert(0, os.getcwd()); import candidate\n"
            "print('SANDBOX_JSON:' + json.dumps({'passed': True, 'score': 1.0}))\n",
        )
        assert not spoof_res.passed

    asyncio.run(_run())


def test_ember_client_schema_fallback_and_narration_nudge() -> None:
    class _FakeStream:
        def __init__(self, events: list[object]) -> None:
            self._events = iter(events)

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self._events)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

        async def close(self) -> None:
            return None

    class _FakeCompletions:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def create(self, **kwargs):
            self.calls.append(dict(kwargs))
            if "stream_options" in kwargs:
                req = httpx.Request("POST", "https://api.meta.ai/v1/chat/completions")
                resp = httpx.Response(400, request=req)
                raise BadRequestError("Unsupported stream_options", response=resp, body=None)
            if len(self.calls) == 2:
                return _FakeStream(
                    [
                        SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    delta=SimpleNamespace(content="Let me think about this first."),
                                    finish_reason="stop",
                                )
                            ],
                            usage=None,
                        )
                    ]
                )
            return _FakeStream(
                [
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(content="```python\ndef ok(): return 1\n```"),
                                finish_reason="stop",
                            )
                        ],
                        usage=SimpleNamespace(
                            prompt_tokens=10, completion_tokens=8, prompt_tokens_details=None
                        ),
                    )
                ]
            )

    async def _run() -> None:
        fake_completions = _FakeCompletions()
        fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=fake_completions))
        cfg = DualFrontierConfig(meta_api_key="test", subq_api_key="test")
        ember = EmberClient(cfg, client=fake_openai)  # type: ignore[arg-type]
        resp = await ember.generate([{"role": "user", "content": "write ok()"}])
        assert "def ok()" in resp.text
        assert resp.nudges_used == 1
        assert ember._supports_stream_options is False
        assert "stream_options" not in fake_completions.calls[-1]
        await ember.aclose()

    asyncio.run(_run())


def test_ledger_rejects_nan_and_cycle_detector_normalizes_tmpdirs(tmp_path: Path) -> None:
    ledger = FossilLedger(tmp_path)
    bad = LedgerEntry(
        run_id="r_nan",
        cartridge="evo-search",
        generation=0,
        island=0,
        worker_id="w0",
        mutation_type="seed",
        code="x = 1",
        score=float("nan"),
        passed=False,
    )
    with pytest.raises(ValueError, match="finite"):
        ledger.append(bad)

    h1 = error_signature_hash(r"File 'C:\temp\dfe_sandbox_abcd1234\candidate.py', line 4")
    h2 = error_signature_hash(r"File 'C:\temp\dfe_sandbox_ffff9999\candidate.py', line 88")
    assert h1 == h2

    det = CycleDetector(plateau_window=2, scheduled_cadence=0, lower_is_better=True)
    det.record_generation_best(-10.0)
    det.record_generation_best(-12.0)
    assert det.plateau_length() == 0
    det.record_generation_best(-12.0)
    det.record_generation_best(-12.0)
    assert det.check_intervention(generation=3).should_intervene
    det.mark_intervention()
    assert not det.check_intervention(generation=4).should_intervene


def test_code_extraction_and_cartridge_validations(tmp_path: Path) -> None:
    lean_text = "Here is a snippet:\n```\nnotes\n```\n```lean\ntheorem t : True := trivial\n```\n"
    assert extract_code_block(lean_text, ("lean", "lean4")) == "theorem t : True := trivial"
    assert extract_json_block('{"ok": true} trailing prose with }') == {"ok": True}

    with pytest.raises(ValueError, match="Unknown benchmark"):
        _get_benchmark_spec("nonexistent")

    src = tmp_path / "src"
    src.mkdir()
    with pytest.raises(ValueError, match="target_dir"):
        _validate_migration_dirs(src, src)
    with pytest.raises(ValueError, match="target_dir"):
        _validate_migration_dirs(src, src / "nested")

    waves = _normalize_waves([["a.py"], "bad_wave", ["missing.py"]], {"a.py": "", "b.py": ""})
    assert waves == [["a.py"], ["b.py"]]

    sandbox = SandboxEvaluator(timeout_sec=1.0)
    ok, err = asyncio.run(_verify_proof_candidate(sandbox, "lean", "theorem foo : True := by sorry"))
    assert not ok
    assert "sorry" in err

    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text('{"task_id": "t1", "prompt": "p", "test_code": "assert True"}\n', encoding="utf-8")
    loaded = _load_tasks(tasks_file)
    assert loaded[0]["task_id"] == "t1"
    harness = _build_rl_harness("import sys; sys.exit(0)")
    res = asyncio.run(sandbox.evaluate_python_candidate("x = 1\n", harness))
    assert not res.passed


def test_cli_validation_and_missing_keys_exit_nonzero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("META_API_KEY", raising=False)
    monkeypatch.delenv("SUBQ_API_KEY", raising=False)
    runner = CliRunner()
    res = runner.invoke(app, ["evo-search", "--benchmark", "bad-bench"])
    assert res.exit_code != 0

    res_missing_key = runner.invoke(app, ["evo-search", "--benchmark", "log-compress"])
    assert res_missing_key.exit_code != 0
