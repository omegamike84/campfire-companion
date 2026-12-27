"""Three thin async HTTP provider dialects covering all 7 Campfire AI providers.

Zero heavy vendor SDKs: uses ``httpx`` directly with:
- Strict SSRF validation before every single request.
- ``follow_redirects=False`` and explicit rejection of 3xx redirects.
- Complete API-key scrubbing from all error strings.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import quote, quote_plus, urlsplit

import httpcore
import httpx
from httpcore._backends.auto import AutoBackend

from campfire_companion.ssrf import (
    DnsResolver,
    SsrfValidationError,
    async_validate_and_resolve_endpoint,
)

ProviderKind = Literal[
    "gemini",
    "anthropic",
    "xai",
    "openai",
    "ollama",
    "openrouter",
    "openai_compat",
]
ProviderType = Literal["cloud", "local"]

OPENAI_COMPAT_PROVIDERS: frozenset[str] = frozenset(
    {"openai", "xai", "openrouter", "ollama", "openai_compat"}
)
ALL_PROVIDER_KINDS: frozenset[str] = OPENAI_COMPAT_PROVIDERS | {"anthropic", "gemini"}

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "xai": "https://api.x.ai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}

_ANTHROPIC_VERSION = "2023-06-01"
_DEFAULT_TIMEOUT = 30.0
_HANDSHAKE_TIMEOUT = 8.0
_MAX_REPLY_CHARS = 16_000
MAX_RESPONSE_BYTES = 1_048_576  # 1 MiB hard cap on LLM HTTP responses

_BEARER_RE = re.compile(r"(Bearer(?:\s+|%20|\+))[A-Za-z0-9._\-+/=%~]+", re.IGNORECASE)
_HEADER_OR_PARAM_KEY_RE = re.compile(
    r"(?:(?<=%3[fF])|(?<=%26)|(?<![A-Za-z0-9_]))"
    r"(x-(?:goog-)?api-key|api[_-]?key)"
    r"([\"']?(?:(?:\s|%20|\+)*[:=]|%(?:3a|3d))(?:\s|%20|\+)*[\"']?)"
    r"(?!\[REDACTED)(?:(?!%26)[^\s\"',;&])+",
    re.IGNORECASE,
)


class ProviderError(RuntimeError):
    """Raised when an AI provider call fails (API keys are always scrubbed)."""


@dataclass(frozen=True, slots=True)
class ProviderConfig:
    provider_kind: ProviderKind
    model_name: str
    provider_type: ProviderType | None = None
    endpoint_url: str | None = None
    allow_local_endpoint: bool = False
    api_key: str | None = None
    ollama_allowlist: tuple[str, ...] = ()
    timeout_seconds: float = _DEFAULT_TIMEOUT

    @property
    def effective_provider_type(self) -> ProviderType:
        if self.provider_type is not None:
            return self.provider_type
        return "local" if self.provider_kind == "ollama" else "cloud"


@dataclass(frozen=True, slots=True)
class ProviderReply:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model_name: str
    finish_reason: str | None = None


@dataclass(frozen=True, slots=True)
class HandshakeResult:
    ok: bool
    provider_kind: ProviderKind
    provider_type: ProviderType
    model_name: str
    latency_ms: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "provider_kind": self.provider_kind,
            "provider_type": self.provider_type,
            "model_name": self.model_name,
            "latency_ms": self.latency_ms,
            "error": self.error,
        }


def scrub_api_key(text: str, api_key: str | None) -> str:
    """Scrub explicit keys, URL-encoded api_key params, Bearer tokens, and API-key headers."""
    scrubbed = text
    if api_key and len(api_key) >= 4:
        scrubbed = scrubbed.replace(api_key, "[REDACTED]")
        encoded = quote(api_key, safe="")
        scrubbed = scrubbed.replace(encoded, "[REDACTED]")
        scrubbed = scrubbed.replace(quote_plus(api_key), "[REDACTED]")
        scrubbed = scrubbed.replace(quote(encoded, safe=""), "[REDACTED]")
    scrubbed = _BEARER_RE.sub(r"\1[REDACTED]", scrubbed)
    scrubbed = _HEADER_OR_PARAM_KEY_RE.sub(r"\1\2[REDACTED]", scrubbed)
    return scrubbed


def _resolve_base_url(cfg: ProviderConfig) -> str:
    if cfg.provider_kind not in ALL_PROVIDER_KINDS:
        raise ProviderError(f"Unsupported provider_kind: {cfg.provider_kind!r}")
    base = (cfg.endpoint_url or "").strip()
    if not base:
        default = DEFAULT_BASE_URLS.get(cfg.provider_kind)
        if not default:
            raise ProviderError(f"endpoint_url is required for provider_kind={cfg.provider_kind!r}")
        base = default
    return base.rstrip("/")


def _normalize_openai_chat_url(base_url: str, provider_kind: str) -> str:
    if base_url.endswith("/chat/completions"):
        return base_url
    if provider_kind == "ollama":
        if base_url.endswith("/v1"):
            return f"{base_url}/chat/completions"
        if base_url.endswith("/api/tags"):
            return base_url[: -len("/api/tags")] + "/v1/chat/completions"
        return f"{base_url}/v1/chat/completions"
    if base_url.endswith("/models"):
        return base_url[: -len("/models")] + "/chat/completions"
    return f"{base_url}/chat/completions"


def _normalize_openai_probe_url(base_url: str, provider_kind: str) -> str:
    if provider_kind == "ollama":
        if base_url.endswith("/api/tags"):
            return base_url
        trimmed = base_url
        for suffix in ("/v1/chat/completions", "/v1/models", "/v1"):
            if trimmed.endswith(suffix):
                trimmed = trimmed[: -len(suffix)]
                break
        return f"{trimmed}/api/tags"
    if base_url.endswith("/models"):
        return base_url
    if base_url.endswith("/chat/completions"):
        return base_url[: -len("/chat/completions")] + "/models"
    return f"{base_url}/models"


def _normalize_anthropic_messages_url(base_url: str) -> str:
    if base_url.endswith("/messages"):
        return base_url
    if base_url.endswith("/models"):
        return base_url[: -len("/models")] + "/messages"
    if base_url.endswith("/v1"):
        return f"{base_url}/messages"
    return f"{base_url}/v1/messages"


def _normalize_anthropic_probe_url(base_url: str) -> str:
    if base_url.endswith("/models"):
        return base_url
    if base_url.endswith("/messages"):
        return base_url[: -len("/messages")] + "/models"
    if base_url.endswith("/v1"):
        return f"{base_url}/models"
    return f"{base_url}/v1/models"


def _normalize_gemini_generate_url(base_url: str, model_name: str) -> str:
    safe_model = quote(model_name, safe="-_.")
    if ":generateContent" in base_url:
        return base_url
    if base_url.endswith("/models"):
        return f"{base_url}/{safe_model}:generateContent"
    if base_url.endswith("/v1beta") or base_url.endswith("/v1"):
        return f"{base_url}/models/{safe_model}:generateContent"
    return f"{base_url}/v1beta/models/{safe_model}:generateContent"


def _normalize_gemini_probe_url(base_url: str) -> str:
    if base_url.endswith("/models"):
        return base_url
    if base_url.endswith("/v1beta") or base_url.endswith("/v1"):
        return f"{base_url}/models"
    return f"{base_url}/v1beta/models"


def _build_headers(cfg: ProviderConfig) -> dict[str, str]:
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if cfg.provider_kind == "anthropic":
        headers["anthropic-version"] = _ANTHROPIC_VERSION
        if cfg.api_key:
            headers["x-api-key"] = cfg.api_key
    elif cfg.provider_kind == "gemini":
        if cfg.api_key:
            headers["x-goog-api-key"] = cfg.api_key
    elif cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    return headers


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


class _PinnedDnsBackend(httpcore.AsyncNetworkBackend):
    """Connects strictly to pre-validated IP addresses to defend against DNS rebinding."""

    def __init__(self, expected_host: str, pinned_ips: tuple[str, ...]) -> None:
        self._expected_host = expected_host.strip().lower().strip("[]").rstrip(".")
        self._pinned_ips = pinned_ips
        self._inner = AutoBackend()

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        norm_host = host.strip().lower().strip("[]").rstrip(".")
        if norm_host != self._expected_host:
            raise httpcore.ConnectError(f"Unexpected host mismatch for {host!r}")
        last_exc: Exception | None = None
        for ip in self._pinned_ips:
            try:
                return await self._inner.connect_tcp(
                    ip,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout, OSError) as exc:
                last_exc = exc
        if last_exc is not None:
            raise last_exc
        raise httpcore.ConnectError(f"No validated IP addresses available for {host!r}")

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        raise httpcore.ConnectError("Unix sockets are forbidden for provider connections")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class _PinnedDnsTransport(httpx.AsyncHTTPTransport):
    """httpx transport pinning TCP connect to validated IPs while preserving Host/SNI/TLS."""

    def __init__(self, expected_host: str, pinned_ips: tuple[str, ...]) -> None:
        ssl_context = httpx.create_ssl_context(verify=True, trust_env=False)
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl_context,
            network_backend=_PinnedDnsBackend(expected_host, pinned_ips),
        )


@dataclass(frozen=True, slots=True)
class _CappedResponse:
    status_code: int
    content: bytes
    encoding: str = "utf-8"

    @property
    def text(self) -> str:
        return self.content.decode(self.encoding or "utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.content.decode(self.encoding or "utf-8"))


async def _check_ssrf(
    url: str,
    cfg: ProviderConfig,
    *,
    resolve_dns: bool,
    dns_resolver: DnsResolver | None,
) -> tuple[str, tuple[str, ...]]:
    try:
        return await async_validate_and_resolve_endpoint(
            url,
            provider_kind=cfg.provider_kind,
            allow_local_endpoint=cfg.allow_local_endpoint,
            ollama_allowlist=cfg.ollama_allowlist,
            resolve_dns=resolve_dns,
            dns_resolver=dns_resolver,
        )
    except SsrfValidationError as exc:
        raise ProviderError(
            scrub_api_key(f"SSRF guard blocked request: {exc}", cfg.api_key)
        ) from exc


async def _read_stream_capped(resp: httpx.Response, *, max_bytes: int) -> bytes:
    """Read an httpx streaming response up to ``max_bytes``, aborting early if exceeded."""
    content_length = resp.headers.get("content-length")
    if content_length is not None:
        try:
            declared = int(content_length.strip())
        except ValueError:
            declared = -1
        if declared > max_bytes:
            raise ProviderError(
                f"Provider response exceeded maximum allowed size ({max_bytes} bytes)"
            )

    buf = bytearray()
    async for chunk in resp.aiter_bytes():
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise ProviderError(
                f"Provider response exceeded maximum allowed size ({max_bytes} bytes)"
            )
    return bytes(buf)


async def _send_validated_request(
    *,
    method: str,
    url: str,
    cfg: ProviderConfig,
    headers: dict[str, str],
    json_body: dict[str, Any] | None = None,
    timeout: float,
    transport: httpx.AsyncBaseTransport | None = None,
    resolve_dns: bool = True,
    dns_resolver: DnsResolver | None = None,
    read_body: bool = True,
    max_response_bytes: int = MAX_RESPONSE_BYTES,
) -> _CappedResponse:
    safe_url, resolved_ips = await _check_ssrf(
        url, cfg, resolve_dns=resolve_dns, dns_resolver=dns_resolver
    )
    active_transport = transport
    owns_transport = False
    if active_transport is None and resolved_ips:
        hostname = urlsplit(safe_url).hostname or ""
        active_transport = _PinnedDnsTransport(hostname, resolved_ips)
        owns_transport = True
    try:
        async with (
            httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=False,
                transport=active_transport,
                trust_env=False,
            ) as client,
            client.stream(method, safe_url, headers=headers, json=json_body) as resp,
        ):
            if 300 <= resp.status_code < 400:
                raise ProviderError(
                    f"Provider redirected (HTTP {resp.status_code}); "
                    "redirects are disabled for SSRF safety"
                )
            content = (
                await _read_stream_capped(resp, max_bytes=max_response_bytes) if read_body else b""
            )
            return _CappedResponse(
                status_code=resp.status_code,
                content=content,
                encoding=resp.encoding or "utf-8",
            )
    finally:
        if owns_transport and active_transport is not None:
            await active_transport.aclose()


def _safe_int(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return 0


def _parse_openai_response(
    data: dict[str, Any], cfg: ProviderConfig, prompt_hint: str
) -> ProviderReply:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderError("Provider returned empty choices list")
    first = choices[0]
    if not isinstance(first, dict):
        raise ProviderError("Provider returned malformed choice entry")
    message = first.get("message")
    content = message.get("content", "") if isinstance(message, dict) else ""
    if isinstance(content, list):
        parts = [str(p.get("text", "")) for p in content if isinstance(p, dict)]
        text = "".join(parts)
    else:
        text = str(content or "")
    text = text[:_MAX_REPLY_CHARS]

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    prompt_tokens = _safe_int(usage.get("prompt_tokens")) or _estimate_tokens(prompt_hint)
    completion_tokens = _safe_int(usage.get("completion_tokens")) or _estimate_tokens(text)
    total_tokens = _safe_int(usage.get("total_tokens")) or (prompt_tokens + completion_tokens)
    finish_reason = first.get("finish_reason")
    return ProviderReply(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        model_name=str(data.get("model") or cfg.model_name),
        finish_reason=str(finish_reason) if finish_reason is not None else None,
    )


def _parse_anthropic_response(
    data: dict[str, Any], cfg: ProviderConfig, prompt_hint: str
) -> ProviderReply:
    content = data.get("content")
    if not isinstance(content, list) or not content:
        raise ProviderError("Anthropic returned empty content list")
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    text = "".join(parts)[:_MAX_REPLY_CHARS]
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    prompt_tokens = _safe_int(usage.get("input_tokens")) or _estimate_tokens(prompt_hint)
    completion_tokens = _safe_int(usage.get("output_tokens")) or _estimate_tokens(text)
    stop_reason = data.get("stop_reason")
    return ProviderReply(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        model_name=str(data.get("model") or cfg.model_name),
        finish_reason=str(stop_reason) if stop_reason is not None else None,
    )


def _parse_gemini_response(
    data: dict[str, Any], cfg: ProviderConfig, prompt_hint: str
) -> ProviderReply:
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ProviderError("Gemini returned empty candidates list")
    first = candidates[0]
    if not isinstance(first, dict):
        raise ProviderError("Gemini returned malformed candidate entry")
    content = first.get("content") if isinstance(first.get("content"), dict) else {}
    raw_parts = content.get("parts") if isinstance(content.get("parts"), list) else []
    text = "".join(str(part.get("text", "")) for part in raw_parts if isinstance(part, dict))[
        :_MAX_REPLY_CHARS
    ]
    usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
    prompt_tokens = _safe_int(usage.get("promptTokenCount")) or _estimate_tokens(prompt_hint)
    completion_tokens = _safe_int(usage.get("candidatesTokenCount")) or _estimate_tokens(text)
    total_tokens = _safe_int(usage.get("totalTokenCount")) or (prompt_tokens + completion_tokens)
    finish_reason = first.get("finishReason")
    return ProviderReply(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        model_name=str(data.get("modelVersion") or cfg.model_name),
        finish_reason=str(finish_reason) if finish_reason is not None else None,
    )


async def generate_reply(
    cfg: ProviderConfig,
    *,
    system_prompt: str,
    messages: list[dict[str, str]],
    max_output_tokens: int = 512,
    temperature: float = 0.4,
    transport: httpx.AsyncBaseTransport | None = None,
    resolve_dns: bool = True,
    dns_resolver: DnsResolver | None = None,
) -> ProviderReply:
    """Send a completion request using the matching thin dialect (SSRF-guarded)."""
    base_url = _resolve_base_url(cfg)
    headers = _build_headers(cfg)
    bounded_max_tokens = max(16, min(int(max_output_tokens), 4096))
    bounded_temp = max(0.0, min(float(temperature), 2.0))
    prompt_hint = system_prompt + "\n" + "\n".join(m.get("content", "") for m in messages)

    if cfg.provider_kind in OPENAI_COMPAT_PROVIDERS:
        url = _normalize_openai_chat_url(base_url, cfg.provider_kind)
        body: dict[str, Any] = {
            "model": cfg.model_name,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            "max_tokens": bounded_max_tokens,
            "temperature": bounded_temp,
        }
        parser = _parse_openai_response
    elif cfg.provider_kind == "anthropic":
        url = _normalize_anthropic_messages_url(base_url)
        anth_messages = [
            {
                "role": "assistant" if m.get("role") == "assistant" else "user",
                "content": m.get("content", ""),
            }
            for m in messages
        ]
        body = {
            "model": cfg.model_name,
            "system": system_prompt,
            "messages": anth_messages,
            "max_tokens": bounded_max_tokens,
            "temperature": bounded_temp,
        }
        parser = _parse_anthropic_response
    elif cfg.provider_kind == "gemini":
        url = _normalize_gemini_generate_url(base_url, cfg.model_name)
        contents = [
            {
                "role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": m.get("content", "")}],
            }
            for m in messages
        ]
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": bounded_max_tokens,
                "temperature": bounded_temp,
            },
        }
        parser = _parse_gemini_response
    else:
        raise ProviderError(f"Unsupported provider_kind: {cfg.provider_kind!r}")

    try:
        resp = await _send_validated_request(
            method="POST",
            url=url,
            cfg=cfg,
            headers=headers,
            json_body=body,
            timeout=cfg.timeout_seconds,
            transport=transport,
            resolve_dns=resolve_dns,
            dns_resolver=dns_resolver,
        )
    except ProviderError:
        raise
    except httpx.HTTPError as exc:
        raise ProviderError(
            scrub_api_key(f"Provider transport error ({type(exc).__name__}): {exc}", cfg.api_key)
        ) from exc

    if not (200 <= resp.status_code < 300):
        snippet = scrub_api_key(resp.text[:300], cfg.api_key)
        raise ProviderError(f"Provider returned HTTP {resp.status_code}: {snippet}")

    try:
        data = resp.json()
    except (ValueError, UnicodeDecodeError) as exc:
        raise ProviderError("Provider returned invalid JSON") from exc
    if not isinstance(data, dict):
        raise ProviderError("Provider returned non-object JSON payload")

    return parser(data, cfg, prompt_hint)


async def test_handshake(
    cfg: ProviderConfig,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    resolve_dns: bool = True,
    dns_resolver: DnsResolver | None = None,
) -> HandshakeResult:
    """Perform an SSRF-validated handshake probe returning the Wave 1 schema dict."""
    started = time.monotonic()
    provider_type = cfg.effective_provider_type
    try:
        base_url = _resolve_base_url(cfg)
        if cfg.provider_kind in OPENAI_COMPAT_PROVIDERS:
            probe_url = _normalize_openai_probe_url(base_url, cfg.provider_kind)
        elif cfg.provider_kind == "anthropic":
            probe_url = _normalize_anthropic_probe_url(base_url)
        else:
            probe_url = _normalize_gemini_probe_url(base_url)

        headers = _build_headers(cfg)
        headers.pop("Content-Type", None)
        resp = await _send_validated_request(
            method="GET",
            url=probe_url,
            cfg=cfg,
            headers=headers,
            timeout=_HANDSHAKE_TIMEOUT,
            transport=transport,
            resolve_dns=resolve_dns,
            dns_resolver=dns_resolver,
            read_body=False,
        )
        elapsed_ms = round((time.monotonic() - started) * 1000.0, 2)
        if 200 <= resp.status_code < 300:
            return HandshakeResult(
                ok=True,
                provider_kind=cfg.provider_kind,
                provider_type=provider_type,
                model_name=cfg.model_name,
                latency_ms=elapsed_ms,
                error=None,
            )
        return HandshakeResult(
            ok=False,
            provider_kind=cfg.provider_kind,
            provider_type=provider_type,
            model_name=cfg.model_name,
            latency_ms=elapsed_ms,
            error=scrub_api_key(f"Provider returned HTTP {resp.status_code}", cfg.api_key),
        )
    except ProviderError as exc:
        elapsed_ms = round((time.monotonic() - started) * 1000.0, 2)
        return HandshakeResult(
            ok=False,
            provider_kind=cfg.provider_kind,
            provider_type=provider_type,
            model_name=cfg.model_name,
            latency_ms=elapsed_ms,
            error=scrub_api_key(str(exc), cfg.api_key),
        )
    except httpx.HTTPError as exc:
        elapsed_ms = round((time.monotonic() - started) * 1000.0, 2)
        return HandshakeResult(
            ok=False,
            provider_kind=cfg.provider_kind,
            provider_type=provider_type,
            model_name=cfg.model_name,
            latency_ms=elapsed_ms,
            error=scrub_api_key(f"Handshake failed: {type(exc).__name__}", cfg.api_key),
        )
