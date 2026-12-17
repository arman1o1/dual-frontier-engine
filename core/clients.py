"""Guardrailed AsyncOpenAI wrappers for SubQ Savant 1.4 and Meta Muse Ember 1.1.

Enforces all non-negotiable API guardrails:
  Savant 1.4:
    1. Never passes `temperature` (omitted completely; passing raises HTTP 400).
    2. `reasoning_effort` strictly in {"low", "high", "max"} (never "none").
    3. `max_tokens` left unset or >= 65536 so internal reasoning never truncates output.
    4. Never mixes `tools` + `response_format` (tools are disallowed on Savant).
    5. No external image URLs (strictly base64 data URIs).
    6. `asyncio.Semaphore(3)` concurrency gatekeeper + static prefix caching discipline.

  Ember 1.1:
    1. Prevents the "64K Thinking Trap": low/minimal reasoning effort + high max_tokens
       (131072 full-file dumps, 16384 quick steps) with race-free gateway schema fallback.
    2. Mid-Loop Narration Guard: verifies artifact/code/<TASK_COMPLETE> presence and
       nudges up to 3 times if Ember only narrates its plan.
    3. Streaming Repetition Circuit-Breaker: streams with `stream=True` and aborts
       immediately if any 60-character substring repeats > 5 times consecutively.
    4. Configurable `asyncio.Semaphore(32)` + exponential backoff with jitter on 429/5xx.
"""

from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    RateLimitError,
)

VALID_SAVANT_EFFORTS = frozenset({"low", "high", "max"})
VALID_EMBER_EFFORTS = frozenset({"minimal", "low", "medium", "high"})
NARRATION_NUDGE_TEXT = "Do not narrate. Emit the exact code/tool execution immediately."
DEFAULT_USER_AGENT = "dual-frontier-engine/0.1.0"
_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]{1,}://")


def configure_utf8_stdio() -> None:
    """Ensure stdout/stderr never crash with UnicodeEncodeError under Windows cp1252."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def normalize_base_url(url: str, default_api_host: str) -> str:
    """Normalize base URL to an OpenAI-compatible /v1 root without clobbering custom paths."""
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        return default_api_host
    if cleaned in {"https://meta.ai", "http://meta.ai"}:
        return "https://api.meta.ai/v1"
    if cleaned in {"https://subq.ai", "http://subq.ai"}:
        return "https://api.subq.ai/v1"
    if cleaned.endswith("/v1") or "/v1/" in cleaned:
        return cleaned
    return f"{cleaned}/v1"


def encode_image_to_data_uri(image_source: str | Path | bytes, mime_type: str = "image/png") -> str:
    """Encode local image bytes or file path into a base64 data URI for Savant."""
    if isinstance(image_source, (str, Path)):
        raw_str = str(image_source)
        if not raw_str.strip() or any(ch in raw_str for ch in ("\x00", "\n", "\r")):
            raise ValueError(f"Invalid image file path: {image_source!r}")
        path = Path(image_source)
        try:
            is_file = path.is_file()
        except OSError as exc:
            raise ValueError(f"Invalid image file path: {image_source!r}") from exc
        if not is_file:
            raise FileNotFoundError(f"Image file not found: {path}")
        guessed, _ = mimetypes.guess_type(str(path))
        if guessed:
            mime_type = guessed
        raw = path.read_bytes()
    else:
        raw = image_source
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


def sanitize_savant_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enforce Savant's no-external-image-URL rule across all multimodal message blocks."""
    sanitized: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            new_parts: list[dict[str, Any]] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    img_obj = part.get("image_url") or {}
                    url = img_obj.get("url", "")
                    if not isinstance(url, str):
                        raise ValueError("Savant guardrail violation: image_url.url must be a string.")
                    stripped = url.strip()
                    if _URI_SCHEME_RE.match(stripped):
                        raise ValueError(
                            "Savant guardrail violation: external image URLs are forbidden. "
                            "Convert images with encode_image_to_data_uri() first."
                        )
                    if stripped.lower().startswith("data:"):
                        url = stripped
                    else:
                        url = encode_image_to_data_uri(stripped)
                    new_parts.append({"type": "image_url", "image_url": {"url": url}})
                else:
                    new_parts.append(part)
            sanitized.append({**msg, "content": new_parts})
        else:
            sanitized.append(msg)
    return sanitized


class RepetitionCircuitBreaker:
    """Sliding-window n-gram detector that trips when any window_size substring repeats > max_repeats consecutively."""

    def __init__(self, window_size: int = 60, max_repeats: int = 5) -> None:
        self.window_size = window_size
        self.max_repeats = max_repeats
        self._buffer = ""
        self.tripped = False
        self.tripped_sample = ""

    def feed(self, chunk: str) -> bool:
        """Feed a streaming text delta. Returns True if repetition loop is detected."""
        if not chunk:
            return False
        self._buffer += chunk
        needed = self.window_size * (self.max_repeats + 1)
        if len(self._buffer) > needed * 4:
            self._buffer = self._buffer[-(needed * 2) :]
        if len(self._buffer) < needed:
            return False

        tail = self._buffer[-needed:]
        unit = tail[-self.window_size :]
        if tail == unit * (self.max_repeats + 1):
            self.tripped = True
            self.tripped_sample = unit
            return True

        scan_start = max(0, len(self._buffer) - needed - len(chunk))
        window_slice = self._buffer[scan_start:]
        max_offset = len(window_slice) - needed
        for offset in range(0, max_offset + 1):
            cand = window_slice[offset : offset + self.window_size]
            if window_slice[offset : offset + needed] == cand * (self.max_repeats + 1):
                self.tripped = True
                self.tripped_sample = cand
                return True
        return False


@dataclass
class ModelTelemetry:
    """Live call, token, cache, latency, and guardrail telemetry."""

    calls: int = 0
    errors: int = 0
    retries: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    total_latency_sec: float = 0.0
    narration_nudges: int = 0
    repetition_aborts: int = 0

    @property
    def completion_tok_per_sec(self) -> float:
        if self.total_latency_sec <= 0:
            return 0.0
        return self.completion_tokens / self.total_latency_sec

    @property
    def cache_hit_rate(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return self.cached_tokens / self.prompt_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "errors": self.errors,
            "retries": self.retries,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "completion_tokens": self.completion_tokens,
            "total_latency_sec": round(self.total_latency_sec, 3),
            "completion_tok_per_sec": round(self.completion_tok_per_sec, 2),
            "narration_nudges": self.narration_nudges,
            "repetition_aborts": self.repetition_aborts,
        }


@dataclass
class LLMResponse:
    """Normalized response returned by SavantClient and EmberClient."""

    text: str
    model: str
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    latency_sec: float = 0.0
    nudges_used: int = 0
    resamples_used: int = 0
    finish_reason: str | None = None
    raw_reasoning: str | None = None


@dataclass
class DualFrontierConfig:
    """Configuration loaded from process environment first, then .env."""

    meta_api_key: str = ""
    meta_base_url: str = "https://api.meta.ai/v1"
    meta_model: str = "muse-ember-1.1"
    subq_api_key: str = ""
    subq_base_url: str = "https://api.subq.ai/v1"
    subq_model: str = "subq-savant-1.4"
    ember_concurrency: int = 32
    savant_concurrency: int = 3
    ember_timeout_sec: float = 90.0
    savant_timeout_sec: float = 240.0
    max_retries: int = 4

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "DualFrontierConfig":
        if env_file is not None:
            load_dotenv(dotenv_path=env_file, override=False)
        else:
            load_dotenv(override=False)

        meta_base = normalize_base_url(
            os.environ.get("META_BASE_URL", "https://api.meta.ai/v1"),
            "https://api.meta.ai/v1",
        )
        subq_base = normalize_base_url(
            os.environ.get("SUBQ_BASE_URL", "https://api.subq.ai/v1"),
            "https://api.subq.ai/v1",
        )
        return cls(
            meta_api_key=os.environ.get("META_API_KEY", "").strip(),
            meta_base_url=meta_base,
            meta_model=os.environ.get("META_MODEL", "muse-ember-1.1").strip() or "muse-ember-1.1",
            subq_api_key=os.environ.get("SUBQ_API_KEY", "").strip(),
            subq_base_url=subq_base,
            subq_model=os.environ.get("SUBQ_MODEL", "subq-savant-1.4").strip() or "subq-savant-1.4",
            ember_concurrency=max(1, int((os.environ.get("EMBER_CONCURRENCY") or "32").strip())),
            savant_concurrency=max(1, int((os.environ.get("SAVANT_CONCURRENCY") or "3").strip())),
            ember_timeout_sec=max(1.0, float((os.environ.get("EMBER_TIMEOUT_SEC") or "90").strip())),
            savant_timeout_sec=max(1.0, float((os.environ.get("SAVANT_TIMEOUT_SEC") or "240").strip())),
            max_retries=max(1, int((os.environ.get("MAX_RETRIES") or "4").strip())),
        )


def _extract_usage_tokens(usage: Any) -> tuple[int, int, int]:
    """Extract (prompt_tokens, cached_tokens, completion_tokens) across OpenAI-compatible gateways."""
    if usage is None:
        return 0, 0, 0
    prompt = getattr(usage, "prompt_tokens", None) or 0
    completion = getattr(usage, "completion_tokens", None) or 0
    cached = 0
    details = getattr(usage, "prompt_tokens_details", None)
    if details is not None:
        cached = getattr(details, "cached_tokens", None) or 0
    elif isinstance(usage, dict):
        prompt = usage.get("prompt_tokens", 0) or 0
        completion = usage.get("completion_tokens", 0) or 0
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return int(prompt), int(cached), int(completion)


def _is_retryable_status(exc: Exception) -> bool:
    if isinstance(
        exc,
        (
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            httpx.TimeoutException,
            httpx.TransportError,
        ),
    ):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in {408, 409, 429} or exc.status_code >= 500
    return False


async def _sleep_backoff(attempt: int, base: float = 1.0, cap: float = 20.0) -> None:
    delay = min(cap, base * (2**attempt)) + random.uniform(0.05, 0.75)
    await asyncio.sleep(delay)


class SavantClient:
    """Guardrailed AsyncOpenAI wrapper for SubQ Savant 1.4 (4M-token architect)."""

    def __init__(self, config: DualFrontierConfig, client: AsyncOpenAI | None = None) -> None:
        self.config = config
        self.model = config.subq_model
        self.semaphore = asyncio.Semaphore(max(1, min(config.savant_concurrency, 3)))
        self.telemetry = ModelTelemetry()
        self.reasoning_param_mode: str = "top_level"
        self._owns_client = client is None
        self._http_client: httpx.AsyncClient | None = None
        if client is None:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(config.savant_timeout_sec, connect=20.0),
                headers={"User-Agent": DEFAULT_USER_AGENT},
            )
            self._client = AsyncOpenAI(
                api_key=config.subq_api_key or "MISSING_SUBQ_API_KEY",
                base_url=config.subq_base_url,
                http_client=self._http_client,
                max_retries=0,
            )
        else:
            self._client = client

    def build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str = "high",
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        static_prefix: str | None = None,
        **forbidden_kwargs: Any,
    ) -> dict[str, Any]:
        """Validate and construct a guardrail-compliant Savant chat.completions payload."""
        if "temperature" in forbidden_kwargs and forbidden_kwargs["temperature"] is not None:
            raise ValueError(
                "Savant guardrail violation: NEVER pass `temperature` to subq-savant-1.4 "
                "(temperature is fixed at 1; passing it throws HTTP 400)."
            )
        if "tools" in forbidden_kwargs and forbidden_kwargs["tools"] is not None:
            raise ValueError(
                "Savant guardrail violation: NEVER pass `tools` to subq-savant-1.4 "
                "(Savant is strictly pure text/JSON synthesis & planning; never mix tools + response_format)."
            )
        if reasoning_effort not in VALID_SAVANT_EFFORTS:
            raise ValueError(
                f"Savant guardrail violation: reasoning_effort must be one of {sorted(VALID_SAVANT_EFFORTS)}, "
                f"got {reasoning_effort!r}."
            )
        if max_tokens is not None and max_tokens < 65536:
            raise ValueError(
                f"Savant guardrail violation: max_tokens must be unset or >= 65536, got {max_tokens}."
            )

        ordered_messages = list(messages)
        if static_prefix:
            if ordered_messages and ordered_messages[0].get("role") == "system":
                ordered_messages.insert(1, {"role": "user", "content": static_prefix})
            else:
                ordered_messages.insert(0, {"role": "user", "content": static_prefix})

        clean_messages = sanitize_savant_messages(ordered_messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": clean_messages,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if response_format is not None:
            payload["response_format"] = response_format

        if self.reasoning_param_mode == "top_level":
            payload["reasoning_effort"] = reasoning_effort
        elif self.reasoning_param_mode == "extra_body":
            payload["extra_body"] = {"reasoning": {"effort": reasoning_effort}}

        return payload

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: str = "high",
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        static_prefix: str | None = None,
        **forbidden_kwargs: Any,
    ) -> LLMResponse:
        """Execute a guardrailed, semaphore-gated call to SubQ Savant 1.4."""
        payload = self.build_payload(
            messages,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            response_format=response_format,
            static_prefix=static_prefix,
            **forbidden_kwargs,
        )

        async with self.semaphore:
            max_attempts = max(1, self.config.max_retries)
            last_exc: Exception | None = None
            for attempt in range(max_attempts):
                for _schema_hop in range(4):
                    t0 = time.perf_counter()
                    try:
                        resp = await asyncio.wait_for(
                            self._client.chat.completions.create(**payload),
                            timeout=self.config.savant_timeout_sec,
                        )
                        dt = time.perf_counter() - t0
                        choices = getattr(resp, "choices", None) or []
                        if not choices:
                            raise RuntimeError("Savant returned empty choices list")
                        choice = choices[0]
                        content = choice.message.content or ""
                        reasoning = getattr(choice.message, "reasoning_content", None) or getattr(
                            choice.message, "reasoning", None
                        )
                        pt, ct, cpt = _extract_usage_tokens(resp.usage)
                        self.telemetry.calls += 1
                        self.telemetry.prompt_tokens += pt
                        self.telemetry.cached_tokens += ct
                        self.telemetry.completion_tokens += cpt
                        self.telemetry.total_latency_sec += dt
                        return LLMResponse(
                            text=content,
                            model=self.model,
                            prompt_tokens=pt,
                            cached_tokens=ct,
                            completion_tokens=cpt,
                            latency_sec=dt,
                            finish_reason=choice.finish_reason,
                            raw_reasoning=reasoning,
                        )
                    except BadRequestError as exc:
                        last_exc = exc
                        # Inspect local payload (race-free under concurrency) and advance monotonically.
                        err_text = str(exc).lower()
                        if "reasoning" in err_text and "reasoning_effort" in payload:
                            payload.pop("reasoning_effort", None)
                            payload["extra_body"] = {"reasoning": {"effort": reasoning_effort}}
                            if self.reasoning_param_mode == "top_level":
                                self.reasoning_param_mode = "extra_body"
                            continue
                        if "reasoning" in err_text and "extra_body" in payload:
                            payload.pop("extra_body", None)
                            self.reasoning_param_mode = "omit"
                            continue
                        if "response_format" in err_text and "response_format" in payload:
                            payload.pop("response_format", None)
                            continue
                        self.telemetry.errors += 1
                        raise
                    except Exception as exc:
                        last_exc = exc
                        if (_is_retryable_status(exc) or isinstance(exc, asyncio.TimeoutError)) and (
                            attempt + 1 < max_attempts
                        ):
                            self.telemetry.retries += 1
                            await _sleep_backoff(attempt)
                            break
                        self.telemetry.errors += 1
                        raise
                else:
                    # Exhausted schema adaptation hops on BadRequestError
                    self.telemetry.errors += 1
                    assert last_exc is not None
                    raise last_exc
            assert last_exc is not None
            raise last_exc

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.close()
        if self._http_client is not None:
            await self._http_client.aclose()


def default_code_or_complete_validator(text: str) -> bool:
    """Default narration guard validator: requires a fenced code block, JSON object, or <TASK_COMPLETE>."""
    if "<TASK_COMPLETE>" in text:
        return True
    if re.search(r"```[a-zA-Z0-9_+-]*\s*\n[\s\S]+?```", text):
        return True
    stripped = text.strip()
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            json.loads(stripped)
            return True
        except json.JSONDecodeError:
            return False
    return False


class EmberClient:
    """Guardrailed AsyncOpenAI wrapper for Meta Muse Ember 1.1 (high-velocity worker)."""

    def __init__(self, config: DualFrontierConfig, client: AsyncOpenAI | None = None) -> None:
        self.config = config
        self.model = config.meta_model
        self.semaphore = asyncio.Semaphore(max(1, config.ember_concurrency))
        self.telemetry = ModelTelemetry()
        # Direct Meta API uses top-level `reasoning_effort`; OpenRouter/custom gateways may use `extra_body`.
        self.reasoning_param_mode: str = (
            "top_level" if "api.meta.ai" in config.meta_base_url else "extra_body"
        )
        self._supports_stream_options: bool = True
        self._owns_client = client is None
        self._http_client: httpx.AsyncClient | None = None
        if client is None:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(config.ember_timeout_sec, connect=20.0),
                headers={"User-Agent": DEFAULT_USER_AGENT},
            )
            self._client = AsyncOpenAI(
                api_key=config.meta_api_key or "MISSING_META_API_KEY",
                base_url=config.meta_base_url,
                http_client=self._http_client,
                max_retries=0,
            )
        else:
            self._client = client

    def build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 16384,
        reasoning_effort: str = "low",
        temperature: float | None = None,
        stream: bool = True,
    ) -> dict[str, Any]:
        """Construct a guardrail-compliant Ember chat.completions payload."""
        if reasoning_effort not in VALID_EMBER_EFFORTS:
            raise ValueError(
                f"Ember reasoning_effort must be one of {sorted(VALID_EMBER_EFFORTS)}, got {reasoning_effort!r}."
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(m) for m in messages],
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if stream and self._supports_stream_options:
            payload["stream_options"] = {"include_usage": True}
        if temperature is not None:
            payload["temperature"] = temperature
        if self.reasoning_param_mode == "extra_body":
            payload["extra_body"] = {"reasoning": {"effort": reasoning_effort}}
        elif self.reasoning_param_mode == "top_level":
            payload["reasoning_effort"] = reasoning_effort
        return payload

    async def _stream_once(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        reasoning_effort: str,
        temperature: float | None,
    ) -> tuple[LLMResponse, bool]:
        """Stream one response with the 60-char consecutive repetition circuit-breaker."""
        payload = self.build_payload(
            messages,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            stream=True,
        )

        max_attempts = max(1, self.config.max_retries)
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            for _schema_hop in range(5):
                t0 = time.perf_counter()
                deadline = t0 + self.config.ember_timeout_sec
                breaker = RepetitionCircuitBreaker(window_size=60, max_repeats=5)
                chunks: list[str] = []
                prompt_tokens = 0
                cached_tokens = 0
                completion_tokens = 0
                finish_reason: str | None = None
                stream = None
                try:
                    stream = await asyncio.wait_for(
                        self._client.chat.completions.create(**payload),
                        timeout=self.config.ember_timeout_sec,
                    )
                    ait = stream.__aiter__()
                    while True:
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0:
                            raise asyncio.TimeoutError(
                                f"Ember stream exceeded {self.config.ember_timeout_sec}s"
                            )
                        try:
                            event = await asyncio.wait_for(ait.__anext__(), timeout=remaining)
                        except StopAsyncIteration:
                            break
                        usage = getattr(event, "usage", None)
                        if usage is not None:
                            prompt_tokens, cached_tokens, completion_tokens = _extract_usage_tokens(usage)
                        choices = getattr(event, "choices", None) or []
                        if not choices:
                            continue
                        choice = choices[0]
                        if getattr(choice, "finish_reason", None):
                            finish_reason = choice.finish_reason
                        delta = getattr(choice, "delta", None)
                        text_delta = getattr(delta, "content", None) if delta is not None else None
                        if text_delta:
                            chunks.append(text_delta)
                            if breaker.feed(text_delta):
                                self.telemetry.repetition_aborts += 1
                                try:
                                    await stream.close()
                                except Exception:
                                    pass
                                dt = time.perf_counter() - t0
                                text = "".join(chunks)
                                est_cpt = completion_tokens or max(1, len(text) // 4)
                                self.telemetry.calls += 1
                                self.telemetry.prompt_tokens += prompt_tokens
                                self.telemetry.cached_tokens += cached_tokens
                                self.telemetry.completion_tokens += est_cpt
                                self.telemetry.total_latency_sec += dt
                                return (
                                    LLMResponse(
                                        text=text,
                                        model=self.model,
                                        prompt_tokens=prompt_tokens,
                                        cached_tokens=cached_tokens,
                                        completion_tokens=est_cpt,
                                        latency_sec=dt,
                                        finish_reason="repetition_abort",
                                    ),
                                    True,
                                )

                    dt = time.perf_counter() - t0
                    text = "".join(chunks)
                    est_cpt = completion_tokens or max(1, len(text) // 4)
                    self.telemetry.calls += 1
                    self.telemetry.prompt_tokens += prompt_tokens
                    self.telemetry.cached_tokens += cached_tokens
                    self.telemetry.completion_tokens += est_cpt
                    self.telemetry.total_latency_sec += dt
                    return (
                        LLMResponse(
                            text=text,
                            model=self.model,
                            prompt_tokens=prompt_tokens,
                            cached_tokens=cached_tokens,
                            completion_tokens=est_cpt,
                            latency_sec=dt,
                            finish_reason=finish_reason,
                        ),
                        False,
                    )
                except BadRequestError as exc:
                    last_exc = exc
                    # Race-free fallback based on what THIS payload actually sent.
                    err_text = str(exc).lower()
                    if "stream_options" in err_text and "stream_options" in payload:
                        payload.pop("stream_options", None)
                        self._supports_stream_options = False
                        continue
                    if "reasoning" in err_text and "extra_body" in payload:
                        payload.pop("extra_body", None)
                        if self.reasoning_param_mode != "omit":
                            payload["reasoning_effort"] = reasoning_effort
                            self.reasoning_param_mode = "top_level"
                        continue
                    if "reasoning" in err_text and "reasoning_effort" in payload:
                        payload.pop("reasoning_effort", None)
                        self.reasoning_param_mode = "omit"
                        continue
                    self.telemetry.errors += 1
                    raise
                except Exception as exc:
                    last_exc = exc
                    if stream is not None:
                        try:
                            await stream.close()
                        except Exception:
                            pass
                    if (_is_retryable_status(exc) or isinstance(exc, asyncio.TimeoutError)) and (
                        attempt + 1 < max_attempts
                    ):
                        self.telemetry.retries += 1
                        await _sleep_backoff(attempt)
                        break
                    self.telemetry.errors += 1
                    raise
            else:
                self.telemetry.errors += 1
                assert last_exc is not None
                raise last_exc
        assert last_exc is not None
        raise last_exc

    async def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 16384,
        reasoning_effort: str = "low",
        temperature: float | None = None,
        enforce_narration_guard: bool = True,
        artifact_validator: Callable[[str], bool] | None = None,
        max_nudges: int = 3,
        max_resamples: int = 2,
    ) -> LLMResponse:
        """Run an Ember completion with semaphore gating, repetition circuit-breaker, and narration guard."""
        validator = artifact_validator or default_code_or_complete_validator
        convo = [dict(m) for m in messages]
        nudges_used = 0
        resamples_used = 0

        async with self.semaphore:
            while True:
                resp: LLMResponse | None = None
                for resample_idx in range(max_resamples + 1):
                    resp, tripped = await self._stream_once(
                        convo,
                        max_tokens=max_tokens,
                        reasoning_effort=reasoning_effort,
                        temperature=temperature,
                    )
                    if not tripped:
                        break
                    resamples_used += 1
                    if resample_idx >= max_resamples:
                        break

                assert resp is not None
                resp.nudges_used = nudges_used
                resp.resamples_used = resamples_used

                if resp.finish_reason == "repetition_abort":
                    return resp

                if not enforce_narration_guard or validator(resp.text):
                    return resp

                if nudges_used >= max_nudges:
                    return resp

                nudges_used += 1
                self.telemetry.narration_nudges += 1
                convo.append({"role": "assistant", "content": resp.text})
                convo.append({"role": "user", "content": NARRATION_NUDGE_TEXT})

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.close()
        if self._http_client is not None:
            await self._http_client.aclose()


class DualFrontierClients:
    """Unified facade managing both SavantClient and EmberClient."""

    def __init__(self, config: DualFrontierConfig | None = None) -> None:
        self.config = config or DualFrontierConfig.from_env()
        self.savant = SavantClient(self.config)
        self.ember = EmberClient(self.config)

    async def __aenter__(self) -> "DualFrontierClients":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    def get_telemetry(self) -> dict[str, Any]:
        return {
            "savant": self.savant.telemetry.to_dict(),
            "ember": self.ember.telemetry.to_dict(),
        }

    async def aclose(self) -> None:
        await asyncio.gather(self.savant.aclose(), self.ember.aclose(), return_exceptions=True)


def extract_code_block(text: str, languages: tuple[str, ...] = ("python", "py")) -> str | None:
    """Extract the largest fenced code block matching target languages, or fallback untagged block."""
    if languages:
        lang_pattern = "|".join(re.escape(lang) for lang in languages)
        tagged = re.findall(rf"```(?:{lang_pattern})[ \t]*\r?\n([\s\S]*?)```", text, flags=re.IGNORECASE)
        if tagged:
            return max(tagged, key=len).strip()
    generic = re.findall(r"```[ \t]*\r?\n([\s\S]*?)```", text)
    if generic:
        return max(generic, key=len).strip()
    return None


def extract_python_code(text: str) -> str | None:
    """Extract the largest fenced Python (or generic) code block from model output."""
    return extract_code_block(text, ("python", "py"))


def extract_json_block(text: str) -> Any:
    """Parse JSON from raw text or fenced ```json``` block."""
    cleaned = text.strip()
    fenced = re.findall(r"```(?:json)?[ \t]*\r?\n([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    candidates = fenced + [cleaned]
    decoder = json.JSONDecoder()
    for cand in candidates:
        cand = cand.strip()
        if not cand:
            continue
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            for idx, ch in enumerate(cand):
                if ch in "{[":
                    try:
                        obj, _ = decoder.raw_decode(cand, idx)
                        return obj
                    except json.JSONDecodeError:
                        continue
    raise ValueError("Could not parse valid JSON from model response.")
