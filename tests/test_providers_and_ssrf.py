"""Tests for SSRF guard and all 3 thin HTTP provider dialects (7 providers)."""

from __future__ import annotations

import json

import httpx
import pytest

from campfire_companion.providers import (
    ProviderConfig,
    ProviderError,
    _PinnedDnsBackend,
    generate_reply,
    scrub_api_key,
)
from campfire_companion.providers import (
    test_handshake as probe_handshake,
)
from campfire_companion.ssrf import (
    SsrfValidationError,
    parse_ollama_allowlist,
    validate_and_resolve_endpoint,
    validate_provider_endpoint_url,
)

PUBLIC_DNS = lambda _host, _port: ["93.184.216.34"]  # noqa: E731


def _make_mock_transport(handler):
    return httpx.MockTransport(handler)


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://api.openai.com/v1",
        "ftp://api.openai.com/v1",
        "file:///etc/passwd",
        "https://user:pass@api.openai.com/v1",
        "https://api.openai.com/v1#frag",
        "https://api.openai.com/v1\r\nX-Injected: 1",
        "https://api.openai.com/v1 bad",
        "https://localhost/v1",
        "https://sub.localhost/v1",
        "https://127.0.0.1/v1",
        "https://10.0.0.5/v1",
        "https://172.16.0.10/v1",
        "https://192.168.1.25/v1",
        "https://100.64.0.1/v1",
        "https://169.254.169.254/latest/meta-data",
        "https://[fd00:ec2::254]/latest/meta-data",
        "https://[::ffff:169.254.169.254]/latest/meta-data",
        "https://[::ffff:127.0.0.1]/v1",
        "https://0.0.0.0/v1",
        "https://224.0.0.1/v1",
        "",
        "   ",
    ],
)
def test_ssrf_blocks_disallowed_urls(bad_url: str) -> None:
    with pytest.raises(SsrfValidationError):
        validate_provider_endpoint_url(
            bad_url,
            provider_kind="openai",
            allow_local_endpoint=False,
            dns_resolver=PUBLIC_DNS,
        )


def test_ssrf_blocks_private_and_metadata_dns_answers() -> None:
    for ip in ("127.0.0.1", "10.1.2.3", "100.64.10.1", "169.254.169.254", "::ffff:10.0.0.1"):
        with pytest.raises(SsrfValidationError):
            validate_provider_endpoint_url(
                "https://evil.example.com/v1",
                provider_kind="openai",
                dns_resolver=lambda _h, _p, _ip=ip: [_ip],
            )


def test_ssrf_ollama_allowlist_rules() -> None:
    allowlist = parse_ollama_allowlist("Ollama, 192.168.1.50 , ")
    assert allowlist == ("ollama", "192.168.1.50")

    # Allowed when provider_kind == ollama + allow_local_endpoint=True + allowlisted host
    assert (
        validate_provider_endpoint_url(
            "http://ollama:11434",
            provider_kind="ollama",
            allow_local_endpoint=True,
            ollama_allowlist=allowlist,
            dns_resolver=lambda _h, _p: ["172.28.0.50"],
        )
        == "http://ollama:11434"
    )
    assert (
        validate_provider_endpoint_url(
            "http://192.168.1.50:11434",
            provider_kind="ollama",
            allow_local_endpoint=True,
            ollama_allowlist=allowlist,
        )
        == "http://192.168.1.50:11434"
    )

    # Blocked if allow_local_endpoint is False
    with pytest.raises(SsrfValidationError):
        validate_provider_endpoint_url(
            "http://ollama:11434",
            provider_kind="ollama",
            allow_local_endpoint=False,
            ollama_allowlist=allowlist,
            dns_resolver=lambda _h, _p: ["172.28.0.50"],
        )

    # Blocked if provider_kind != ollama
    with pytest.raises(SsrfValidationError):
        validate_provider_endpoint_url(
            "http://ollama:11434",
            provider_kind="openai_compat",
            allow_local_endpoint=True,
            ollama_allowlist=allowlist,
            dns_resolver=lambda _h, _p: ["172.28.0.50"],
        )

    # Blocked if host is NOT in allowlist
    with pytest.raises(SsrfValidationError):
        validate_provider_endpoint_url(
            "http://other-host:11434",
            provider_kind="ollama",
            allow_local_endpoint=True,
            ollama_allowlist=allowlist,
            dns_resolver=lambda _h, _p: ["172.28.0.99"],
        )

    # Cloud metadata remains blocked even if explicitly allowlisted!
    with pytest.raises(SsrfValidationError):
        validate_provider_endpoint_url(
            "http://169.254.169.254",
            provider_kind="ollama",
            allow_local_endpoint=True,
            ollama_allowlist=("169.254.169.254",),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "endpoint", "expected_auth_header", "allow_local", "allowlist", "dns"),
    [
        ("openai", None, "authorization", False, (), PUBLIC_DNS),
        ("xai", None, "authorization", False, (), PUBLIC_DNS),
        ("openrouter", None, "authorization", False, (), PUBLIC_DNS),
        (
            "openai_compat",
            "https://compat.example.org/v1",
            "authorization",
            False,
            (),
            PUBLIC_DNS,
        ),
        (
            "ollama",
            "http://ollama:11434",
            "authorization",
            True,
            ("ollama",),
            lambda _h, _p: ["172.28.0.50"],
        ),
    ],
)
async def test_openai_compatible_dialect_providers(
    kind, endpoint, expected_auth_header, allow_local, allowlist, dns
) -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": f"hi from {kind}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            },
        )

    cfg = ProviderConfig(
        provider_kind=kind,
        model_name="test-model",
        endpoint_url=endpoint,
        allow_local_endpoint=allow_local,
        api_key="sk-test-secret-123456",
        ollama_allowlist=allowlist,
    )
    reply = await generate_reply(
        cfg,
        system_prompt="SYS",
        messages=[{"role": "user", "content": "hello"}],
        transport=_make_mock_transport(handler),
        dns_resolver=dns,
    )
    assert reply.text == f"hi from {kind}"
    assert reply.total_tokens == 18
    assert seen[0].url.path.endswith("/chat/completions")
    assert seen[0].headers[expected_auth_header] == "Bearer sk-test-secret-123456"
    body = json.loads(seen[0].content.decode("utf-8"))
    assert body["messages"][0]["role"] == "system"


@pytest.mark.asyncio
async def test_anthropic_dialect() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(
            200,
            json={
                "model": "claude-test",
                "content": [{"type": "text", "text": "hello from claude"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 20, "output_tokens": 10},
            },
        )

    cfg = ProviderConfig(
        provider_kind="anthropic",
        model_name="claude-test",
        api_key="sk-ant-secret-key-9999",
    )
    reply = await generate_reply(
        cfg,
        system_prompt="GATE_SYS",
        messages=[{"role": "user", "content": "ping"}],
        transport=_make_mock_transport(handler),
        dns_resolver=PUBLIC_DNS,
    )
    assert reply.text == "hello from claude"
    assert reply.total_tokens == 30
    assert seen[0].url.path.endswith("/v1/messages")
    assert seen[0].headers["x-api-key"] == "sk-ant-secret-key-9999"
    assert seen[0].headers["anthropic-version"] == "2023-06-01"
    body = json.loads(seen[0].content.decode("utf-8"))
    assert body["system"] == "GATE_SYS"


@pytest.mark.asyncio
async def test_gemini_dialect_uses_header_not_query() -> None:
    seen: list[httpx.Request] = []
    secret = "AIzaTestSecretKey000000000"

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-2.5-flash",
                "candidates": [
                    {
                        "content": {"parts": [{"text": "hello from gemini"}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 12,
                    "candidatesTokenCount": 8,
                    "totalTokenCount": 20,
                },
            },
        )

    cfg = ProviderConfig(
        provider_kind="gemini",
        model_name="gemini-2.5-flash",
        api_key=secret,
    )
    reply = await generate_reply(
        cfg,
        system_prompt="GEM_SYS",
        messages=[{"role": "user", "content": "hi"}],
        transport=_make_mock_transport(handler),
        dns_resolver=PUBLIC_DNS,
    )
    assert reply.text == "hello from gemini"
    assert reply.total_tokens == 20
    assert secret not in str(seen[0].url)
    assert seen[0].headers["x-goog-api-key"] == secret
    assert seen[0].url.path.endswith("/models/gemini-2.5-flash:generateContent")


@pytest.mark.asyncio
async def test_redirect_defense_and_api_key_scrubbing() -> None:
    secret = "sk-super-secret-value-xyz"

    def redirect_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data"})

    cfg = ProviderConfig(provider_kind="openai", model_name="gpt-4o-mini", api_key=secret)
    with pytest.raises(ProviderError, match="redirects are disabled"):
        await generate_reply(
            cfg,
            system_prompt="SYS",
            messages=[{"role": "user", "content": "hi"}],
            transport=_make_mock_transport(redirect_handler),
            dns_resolver=PUBLIC_DNS,
        )

    def error_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"bad key {secret} with Bearer abc123SECRETtoken")

    with pytest.raises(ProviderError) as exc_info:
        await generate_reply(
            cfg,
            system_prompt="SYS",
            messages=[{"role": "user", "content": "hi"}],
            transport=_make_mock_transport(error_handler),
            dns_resolver=PUBLIC_DNS,
        )
    assert secret not in str(exc_info.value)
    assert "abc123SECRETtoken" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    assert secret not in scrub_api_key(f"url?key={secret}", secret)


@pytest.mark.asyncio
async def test_handshake_schema_ok_and_failure() -> None:
    secret = "sk-handshake-secret-9999"
    ok_cfg = ProviderConfig(provider_kind="openai", model_name="gpt-4o-mini", api_key=secret)
    res_ok = await probe_handshake(
        ok_cfg,
        transport=_make_mock_transport(lambda _r: httpx.Response(200, json={"data": []})),
        dns_resolver=PUBLIC_DNS,
    )
    payload = res_ok.to_dict()
    assert set(payload.keys()) == {
        "ok",
        "provider_kind",
        "provider_type",
        "model_name",
        "latency_ms",
        "error",
    }
    assert payload["ok"] is True
    assert payload["provider_type"] == "cloud"
    assert payload["error"] is None

    # Local Ollama probe hits /api/tags
    seen_paths: list[str] = []

    def ollama_handler(req: httpx.Request) -> httpx.Response:
        seen_paths.append(req.url.path)
        return httpx.Response(200, json={"models": []})

    ollama_cfg = ProviderConfig(
        provider_kind="ollama",
        model_name="llama3.2",
        endpoint_url="http://ollama:11434",
        allow_local_endpoint=True,
        ollama_allowlist=("ollama",),
    )
    res_ollama = await probe_handshake(
        ollama_cfg,
        transport=_make_mock_transport(ollama_handler),
        dns_resolver=lambda _h, _p: ["172.28.0.50"],
    )
    assert res_ollama.ok is True
    assert res_ollama.provider_type == "local"
    assert seen_paths == ["/api/tags"]

    # SSRF failure returns structured error dict without raising
    ssrf_cfg = ProviderConfig(
        provider_kind="openai",
        model_name="gpt-4o-mini",
        endpoint_url="http://169.254.169.254/latest",
        api_key=secret,
    )
    res_ssrf = await probe_handshake(ssrf_cfg, dns_resolver=PUBLIC_DNS)
    assert res_ssrf.ok is False
    assert secret not in (res_ssrf.error or "")
    assert "SSRF" in (res_ssrf.error or "")


@pytest.mark.parametrize(
    "obfuscated_url",
    [
        "https://2130706433/v1",
        "https://0x7f000001/v1",
        "https://0x7f.0x0.0x0.0x1/v1",
        "https://0177.0.0.1/v1",
        "https://017700000001/v1",
        "https://127.1/v1",
        "https://127.0.1/v1",
        "https://2852039166/latest/meta-data",
        "https://0xa9fea9fe/latest/meta-data",
        "https://169.254.43518/latest/meta-data",
        "https://0x0a000001/v1",
    ],
)
def test_ssrf_blocks_obfuscated_ipv4_without_dns(obfuscated_url: str) -> None:
    with pytest.raises(SsrfValidationError):
        validate_and_resolve_endpoint(
            obfuscated_url,
            provider_kind="openai",
            allow_local_endpoint=False,
            resolve_dns=False,
        )


def test_validate_and_resolve_endpoint_returns_deduped_ips() -> None:
    url, ips = validate_and_resolve_endpoint(
        "https://api.openai.com/v1",
        provider_kind="openai",
        resolve_dns=True,
        dns_resolver=lambda _h, _p: ["93.184.216.34", "93.184.216.34", "93.184.216.35"],
    )
    assert url == "https://api.openai.com/v1"
    assert ips == ("93.184.216.34", "93.184.216.35")


@pytest.mark.asyncio
async def test_pinned_dns_backend_uses_validated_ip_and_rejects_mismatch() -> None:
    import httpcore

    calls: list[tuple[str, int]] = []

    class FakeInner:
        async def connect_tcp(self, host, port, **_kwargs):
            calls.append((host, port))
            return object()

        async def sleep(self, _seconds):
            return None

    backend = _PinnedDnsBackend("api.openai.com", ("93.184.216.34",))
    backend._inner = FakeInner()  # type: ignore[assignment]
    await backend.connect_tcp("api.openai.com", 443)
    assert calls == [("93.184.216.34", 443)]

    with pytest.raises(httpcore.ConnectError, match="Unexpected host mismatch"):
        await backend.connect_tcp("evil.example.com", 443)


def test_provider_scrub_api_key_handles_encoded_and_headers() -> None:
    secret = "sk+test/secret=12345"
    from urllib.parse import quote

    encoded = quote(secret, safe="")
    raw_msg = (
        f"GET https://example.org/v1?api_key={encoded}&model=foo "
        f"url2%3Fapi_key%3Dother_secret_val%26bar%3D1 "
        f"Authorization=Bearer%20tok_encoded_999 "
        f"x-api-key: ant_header_secret "
        f"x-goog-api-key=gem_header_secret"
    )
    cleaned = scrub_api_key(raw_msg, secret)
    assert secret not in cleaned
    assert encoded not in cleaned
    assert "other_secret_val" not in cleaned
    assert "tok_encoded_999" not in cleaned
    assert "ant_header_secret" not in cleaned
    assert "gem_header_secret" not in cleaned
    assert "model=foo" in cleaned
    assert "%26bar%3D1" in cleaned
