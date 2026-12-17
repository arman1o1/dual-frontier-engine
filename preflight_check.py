"""Connectivity & Guardrail Preflight Check for SubQ Savant 1.4 and Meta Muse Ember 1.1.

Verifies:
  1. Environment credentials & normalized OpenAI-compatible base URLs.
  2. Live ping to `subq-savant-1.4` (no temperature, valid reasoning_effort, uncapped max_tokens).
  3. Live streaming ping to `muse-ember-1.1` (low reasoning effort, repetition circuit-breaker,
     narration guard, throughput measurement).
  4. Automatic schema adaptation (`reasoning_effort` vs `extra_body`) if required by gateway.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape as escape_markup
from rich.table import Table

from core.clients import DualFrontierClients, DualFrontierConfig, configure_utf8_stdio

console = Console()


async def run_preflight(save_report: Path | None = Path("artifacts/preflight_report.json")) -> dict[str, Any]:
    cfg = DualFrontierConfig.from_env()
    clients = DualFrontierClients(cfg)
    report: dict[str, Any] = {
        "savant": {
            "base_url": cfg.subq_base_url,
            "model": cfg.subq_model,
            "key_present": bool(cfg.subq_api_key),
            "ok": False,
        },
        "ember": {
            "base_url": cfg.meta_base_url,
            "model": cfg.meta_model,
            "key_present": bool(cfg.meta_api_key),
            "ok": False,
        },
    }

    try:
        # 1. Ping SubQ Savant 1.4
        if cfg.subq_api_key:
            try:
                sav_resp = await clients.savant.complete(
                    [
                        {
                            "role": "user",
                            "content": 'Respond with strict JSON only: {"status": "ok", "engine": "savant"}',
                        }
                    ],
                    reasoning_effort="low",
                    response_format={"type": "json_object"},
                )
                report["savant"].update(
                    {
                        "ok": bool(sav_resp.text.strip()),
                        "latency_sec": round(sav_resp.latency_sec, 3),
                        "reasoning_param_mode": clients.savant.reasoning_param_mode,
                        "prompt_tokens": sav_resp.prompt_tokens,
                        "completion_tokens": sav_resp.completion_tokens,
                        "sample": sav_resp.text.strip()[:120],
                    }
                )
            except Exception as exc:
                report["savant"]["error"] = f"{type(exc).__name__}: {exc}"
        else:
            report["savant"]["error"] = "SUBQ_API_KEY not set"

        # 2. Ping Meta Muse Ember 1.1 (streaming + narration guard)
        if cfg.meta_api_key:
            try:
                emb_resp = await clients.ember.generate(
                    [
                        {
                            "role": "user",
                            "content": "Return a 1-line Python function `def ping(): return 'ok'` inside a ```python``` block.",
                        }
                    ],
                    max_tokens=16384,
                    reasoning_effort="low",
                    enforce_narration_guard=True,
                )
                tok_s = (
                    round(emb_resp.completion_tokens / emb_resp.latency_sec, 2)
                    if emb_resp.latency_sec > 0
                    else 0.0
                )
                report["ember"].update(
                    {
                        "ok": bool(emb_resp.text.strip()),
                        "latency_sec": round(emb_resp.latency_sec, 3),
                        "reasoning_param_mode": clients.ember.reasoning_param_mode,
                        "prompt_tokens": emb_resp.prompt_tokens,
                        "completion_tokens": emb_resp.completion_tokens,
                        "tok_per_sec": tok_s,
                        "nudges_used": emb_resp.nudges_used,
                        "sample": emb_resp.text.strip()[:120],
                    }
                )
            except Exception as exc:
                report["ember"]["error"] = f"{type(exc).__name__}: {exc}"
        else:
            report["ember"]["error"] = "META_API_KEY not set"
    finally:
        await clients.aclose()

    table = Table(title="Dual-Model Frontier Preflight Check")
    table.add_column("Endpoint")
    table.add_column("Model")
    table.add_column("Status")
    table.add_column("Latency")
    table.add_column("Reasoning Schema")
    table.add_column("Details")

    for name in ("savant", "ember"):
        info = report[name]
        status = "[bold green]PASS[/bold green]" if info["ok"] else "[bold red]FAIL[/bold red]"
        lat = f"{info.get('latency_sec', 0):.2f}s" if info["ok"] else "-"
        schema = str(info.get("reasoning_param_mode", "-"))
        detail = escape_markup(str(info.get("sample", info.get("error", "")))[:60])
        table.add_row(f"{name} ({info['base_url']})", info["model"], status, lat, schema, detail)
    console.print(table)

    if save_report is not None:
        save_report.parent.mkdir(parents=True, exist_ok=True)
        save_report.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    configure_utf8_stdio()
    res = asyncio.run(run_preflight())
    sys.exit(0 if (res["savant"]["ok"] and res["ember"]["ok"]) else 1)
