"""Strict SSRF validation for AI provider endpoint URLs."""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from collections.abc import Callable, Iterable
from urllib.parse import urlsplit, urlunsplit

_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_NAT64_NETWORK = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL_NETWORK = ipaddress.ip_network("64:ff9b:1::/48")
_TEREDO_NETWORK = ipaddress.ip_network("2001:0000::/32")
_SIXTOFOUR_NETWORK = ipaddress.ip_network("2002::/16")
_CLOUD_METADATA_IPS = frozenset(
    {
        ipaddress.ip_address("169.254.169.254"),
        ipaddress.ip_address("fd00:ec2::254"),
    }
)
_OBFUSCATED_IPV4_PART_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)$")

DnsResolver = Callable[[str, int], Iterable[str]]


class SsrfValidationError(ValueError):
    """Raised when an AI provider endpoint URL violates SSRF policy."""


def _normalize_hostname(host: str) -> str:
    cleaned = host.strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    return cleaned.rstrip(".")


def parse_ollama_allowlist(raw: str | Iterable[str]) -> tuple[str, ...]:
    """Parse a comma-separated string or iterable of hostnames into normalized entries."""
    items = raw.split(",") if isinstance(raw, str) else raw
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        norm = _normalize_hostname(str(item))
        if norm and norm not in seen:
            seen.add(norm)
            result.append(norm)
    return tuple(result)


def _has_control_or_whitespace(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in value)


def _unwrap_ip(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Unwrap IPv4-mapped, 6to4, Teredo, and RFC 6052 well-known NAT64 IPv6 addresses."""
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return addr.ipv4_mapped
        if addr.sixtofour is not None:
            return addr.sixtofour
        if addr.teredo is not None:
            return addr.teredo[1]
        if addr in _NAT64_NETWORK:
            return ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
    return addr


def _check_ip_allowed(
    raw_addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    allow_private: bool,
) -> None:
    if isinstance(raw_addr, ipaddress.IPv6Address):
        if raw_addr in _NAT64_NETWORK or raw_addr in _NAT64_LOCAL_NETWORK:
            raise SsrfValidationError(f"Endpoint IP {raw_addr} is blocked (NAT64)")
        if raw_addr in _TEREDO_NETWORK:
            raise SsrfValidationError(f"Endpoint IP {raw_addr} is blocked (Teredo)")
        if raw_addr in _SIXTOFOUR_NETWORK:
            raise SsrfValidationError(f"Endpoint IP {raw_addr} is blocked (6to4)")
    addr = _unwrap_ip(raw_addr)
    if addr in _CLOUD_METADATA_IPS:
        raise SsrfValidationError(f"Endpoint IP {addr} is blocked (cloud metadata)")
    if addr.is_link_local:
        raise SsrfValidationError(f"Endpoint IP {addr} is blocked (link-local)")
    if addr.is_multicast:
        raise SsrfValidationError(f"Endpoint IP {addr} is blocked (multicast)")
    if addr.is_unspecified:
        raise SsrfValidationError(f"Endpoint IP {addr} is blocked (unspecified)")
    if addr.is_reserved:
        raise SsrfValidationError(f"Endpoint IP {addr} is blocked (reserved)")

    if not allow_private:
        if addr.is_loopback:
            raise SsrfValidationError(f"Endpoint IP {addr} is blocked (loopback)")
        if isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_NETWORK:
            raise SsrfValidationError(f"Endpoint IP {addr} is blocked (CGNAT)")
        if addr.is_private:
            raise SsrfValidationError(f"Endpoint IP {addr} is blocked (private network)")


def _parse_obfuscated_ipv4(host: str) -> ipaddress.IPv4Address | None:
    """Parse POSIX inet_aton-style obfuscated IPv4 literals (decimal, octal, hex, short)."""
    parts = host.split(".")
    if not (1 <= len(parts) <= 4):
        return None
    if not all(_OBFUSCATED_IPV4_PART_RE.fullmatch(part) for part in parts):
        return None

    values: list[int] = []
    for part in parts:
        if part.startswith(("0x", "0X")):
            values.append(int(part, 16))
        elif len(part) > 1 and part.startswith("0"):
            values.append(int(part, 8))
        else:
            values.append(int(part, 10))

    if len(values) == 1:
        if not (0 <= values[0] <= 0xFFFFFFFF):
            return None
        packed = values[0]
    elif len(values) == 2:
        if not (0 <= values[0] <= 0xFF and 0 <= values[1] <= 0xFFFFFF):
            return None
        packed = (values[0] << 24) | values[1]
    elif len(values) == 3:
        if not (0 <= values[0] <= 0xFF and 0 <= values[1] <= 0xFF and 0 <= values[2] <= 0xFFFF):
            return None
        packed = (values[0] << 24) | (values[1] << 16) | values[2]
    else:
        if not all(0 <= val <= 0xFF for val in values):
            return None
        packed = (values[0] << 24) | (values[1] << 16) | (values[2] << 8) | values[3]

    return ipaddress.IPv4Address(packed)


def _parse_literal_ip(
    host: str,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if "%" in host:
        raise SsrfValidationError("Endpoint IP zone identifiers (%) are blocked")
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return _parse_obfuscated_ipv4(host)


def _default_dns_resolver(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    results: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr:
            results.append(str(sockaddr[0]))
    return results


def _prepare_endpoint(
    url: str,
    *,
    provider_kind: str,
    allow_local_endpoint: bool,
    ollama_allowlist: tuple[str, ...] | set[str] | frozenset[str],
) -> tuple[str, str, int | None, str, str, bool, tuple[str, ...] | None]:
    """Validate URL syntax, scheme, host, and literal IPs.

    Returns ``(scheme, norm_host, port, path, query, is_allowlisted_ollama, literal_ips)``.
    If ``literal_ips`` is ``None``, the caller must resolve DNS for ``norm_host``.
    """
    if not isinstance(url, str):
        raise SsrfValidationError("Endpoint URL must be a string")
    raw = url.strip()
    if not raw:
        raise SsrfValidationError("Endpoint URL cannot be empty")
    if _has_control_or_whitespace(raw):
        raise SsrfValidationError("Endpoint URL must not contain control characters or whitespace")
    if "#" in raw:
        raise SsrfValidationError("Endpoint URL must not contain fragments (#)")

    try:
        parsed = urlsplit(raw)
    except ValueError as exc:
        raise SsrfValidationError("Endpoint URL is malformed") from exc

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise SsrfValidationError("Endpoint URL must use http:// or https://")
    if parsed.fragment:
        raise SsrfValidationError("Endpoint URL must not contain fragments (#)")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise SsrfValidationError("Endpoint URL must not contain userinfo credentials")

    raw_host = parsed.hostname
    if not raw_host:
        raise SsrfValidationError("Endpoint URL must specify a hostname")

    try:
        port = parsed.port
    except ValueError as exc:
        raise SsrfValidationError("Endpoint URL contains an invalid port") from exc
    if port is not None and not (1 <= port <= 65535):
        raise SsrfValidationError("Endpoint URL port must be between 1 and 65535")

    if "%" in raw_host:
        raise SsrfValidationError("Endpoint URL must not contain zone identifiers (%)")
    norm_host = _normalize_hostname(raw_host)
    if not norm_host:
        raise SsrfValidationError("Endpoint URL must specify a valid hostname")
    if "%" in norm_host:
        raise SsrfValidationError("Endpoint URL must not contain zone identifiers (%)")

    norm_allowlist = {_normalize_hostname(h) for h in ollama_allowlist if _normalize_hostname(h)}
    is_allowlisted_ollama = (
        provider_kind == "ollama" and allow_local_endpoint is True and norm_host in norm_allowlist
    )

    if scheme == "http" and not is_allowlisted_ollama:
        raise SsrfValidationError(
            "Plaintext http:// endpoints are forbidden except for allowlisted local Ollama hosts"
        )

    literal_ip = _parse_literal_ip(norm_host)
    if literal_ip is not None:
        unwrapped = _unwrap_ip(literal_ip)
        if unwrapped in _CLOUD_METADATA_IPS:
            raise SsrfValidationError(f"Endpoint IP {unwrapped} is blocked (cloud metadata)")
        _check_ip_allowed(literal_ip, allow_private=is_allowlisted_ollama)
        formatted_host = (
            f"[{literal_ip}]" if isinstance(literal_ip, ipaddress.IPv6Address) else str(literal_ip)
        )
        return (
            scheme,
            formatted_host,
            port,
            parsed.path,
            parsed.query,
            is_allowlisted_ollama,
            (str(unwrapped),),
        )

    is_localhost = norm_host == "localhost" or norm_host.endswith(".localhost")
    if is_localhost and not is_allowlisted_ollama:
        raise SsrfValidationError("Endpoint hostname 'localhost' is blocked")
    return (scheme, norm_host, port, parsed.path, parsed.query, is_allowlisted_ollama, None)


def _validate_dns_answers(
    norm_host: str,
    ip_entries: Iterable[str],
    *,
    allow_private: bool,
) -> tuple[str, ...]:
    entries = list(ip_entries)
    if not entries:
        raise SsrfValidationError(f"Endpoint hostname '{norm_host}' resolved to no addresses")
    resolved_ips: list[str] = []
    seen_ips: set[str] = set()
    for raw_ip_text in entries:
        ip_text = str(raw_ip_text)
        if "%" in ip_text:
            raise SsrfValidationError("Endpoint DNS response contained a zone identifier (%)")
        resolved_ip = _parse_literal_ip(ip_text)
        if resolved_ip is None:
            raise SsrfValidationError(
                f"Endpoint hostname '{norm_host}' resolved to an invalid IP"
            )
        _check_ip_allowed(resolved_ip, allow_private=allow_private)
        ip_str = str(_unwrap_ip(resolved_ip))
        if ip_str not in seen_ips:
            seen_ips.add(ip_str)
            resolved_ips.append(ip_str)
    if not resolved_ips:
        raise SsrfValidationError(
            f"Endpoint hostname '{norm_host}' resolved to no valid addresses"
        )
    return tuple(resolved_ips)


def _format_url(scheme: str, host: str, port: int | None, path: str, query: str) -> str:
    netloc = f"{host}:{port}" if port is not None else host
    return urlunsplit((scheme, netloc, path, query, ""))


def validate_and_resolve_endpoint(
    url: str,
    *,
    provider_kind: str,
    allow_local_endpoint: bool = False,
    ollama_allowlist: tuple[str, ...] | set[str] | frozenset[str] = (),
    resolve_dns: bool = True,
    dns_resolver: DnsResolver | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Validate and normalize an AI provider endpoint URL, returning ``(url, resolved_ips)``.

    - Requires ``https://`` by default.
    - Blocks userinfo (``user:pass@``), fragments (``#``), control chars, zone IDs (``%``),
      and non-HTTP(S) schemes.
    - Parses obfuscated IPv4 literals (decimal, octal, hex, short forms like ``127.1``)
      even when ``resolve_dns=False``.
    - Blocks private, loopback, link-local, multicast, reserved, unspecified, CGNAT
      (``100.64.0.0/10``), NAT64 (``64:ff9b::/96`` and ``64:ff9b:1::/48``), Teredo
      (``2001:0000::/32``), 6to4 (``2002::/16``), IPv4-mapped IPv6 variants, and cloud
      metadata (``169.254.169.254``, ``fd00:ec2::254``) on both literal IPs and DNS answers.
    - Allows ``http://`` and private/Docker/LAN hosts ONLY when
      ``provider_kind == "ollama"`` AND ``allow_local_endpoint is True`` AND the normalized
      hostname is explicitly in ``ollama_allowlist``. Cloud metadata, link-local, NAT64,
      Teredo, and 6to4 remain blocked even when allowlisted.
    """
    scheme, host, port, path, query, is_allowlisted_ollama, literal_ips = _prepare_endpoint(
        url,
        provider_kind=provider_kind,
        allow_local_endpoint=allow_local_endpoint,
        ollama_allowlist=ollama_allowlist,
    )
    if literal_ips is not None:
        return _format_url(scheme, host, port, path, query), literal_ips

    resolved_ips: tuple[str, ...] = ()
    if resolve_dns:
        lookup_port = port if port is not None else (443 if scheme == "https" else 80)
        resolver = dns_resolver or _default_dns_resolver
        try:
            ip_entries = list(resolver(host, lookup_port))
        except (socket.gaierror, OSError) as exc:
            raise SsrfValidationError(f"Could not resolve endpoint hostname '{host}'") from exc
        resolved_ips = _validate_dns_answers(
            host, ip_entries, allow_private=is_allowlisted_ollama
        )

    return _format_url(scheme, host, port, path, query), resolved_ips


async def async_validate_and_resolve_endpoint(
    url: str,
    *,
    provider_kind: str,
    allow_local_endpoint: bool = False,
    ollama_allowlist: tuple[str, ...] | set[str] | frozenset[str] = (),
    resolve_dns: bool = True,
    dns_resolver: DnsResolver | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Async counterpart to :func:`validate_and_resolve_endpoint` using ``asyncio.to_thread``."""
    scheme, host, port, path, query, is_allowlisted_ollama, literal_ips = _prepare_endpoint(
        url,
        provider_kind=provider_kind,
        allow_local_endpoint=allow_local_endpoint,
        ollama_allowlist=ollama_allowlist,
    )
    if literal_ips is not None:
        return _format_url(scheme, host, port, path, query), literal_ips

    resolved_ips: tuple[str, ...] = ()
    if resolve_dns:
        lookup_port = port if port is not None else (443 if scheme == "https" else 80)
        resolver = dns_resolver or _default_dns_resolver
        try:
            ip_entries = list(await asyncio.to_thread(resolver, host, lookup_port))
        except (socket.gaierror, OSError) as exc:
            raise SsrfValidationError(f"Could not resolve endpoint hostname '{host}'") from exc
        resolved_ips = _validate_dns_answers(
            host, ip_entries, allow_private=is_allowlisted_ollama
        )

    return _format_url(scheme, host, port, path, query), resolved_ips


def validate_provider_endpoint_url(
    url: str,
    *,
    provider_kind: str,
    allow_local_endpoint: bool = False,
    ollama_allowlist: tuple[str, ...] | set[str] | frozenset[str] = (),
    resolve_dns: bool = True,
    dns_resolver: DnsResolver | None = None,
) -> str:
    """Validate and normalize an AI provider endpoint URL against SSRF policy."""
    normalized_url, _resolved_ips = validate_and_resolve_endpoint(
        url,
        provider_kind=provider_kind,
        allow_local_endpoint=allow_local_endpoint,
        ollama_allowlist=ollama_allowlist,
        resolve_dns=resolve_dns,
        dns_resolver=dns_resolver,
    )
    return normalized_url


async def async_validate_provider_endpoint_url(
    url: str,
    *,
    provider_kind: str,
    allow_local_endpoint: bool = False,
    ollama_allowlist: tuple[str, ...] | set[str] | frozenset[str] = (),
    resolve_dns: bool = True,
    dns_resolver: DnsResolver | None = None,
) -> str:
    """Async counterpart to :func:`validate_provider_endpoint_url`."""
    normalized_url, _resolved_ips = await async_validate_and_resolve_endpoint(
        url,
        provider_kind=provider_kind,
        allow_local_endpoint=allow_local_endpoint,
        ollama_allowlist=ollama_allowlist,
        resolve_dns=resolve_dns,
        dns_resolver=dns_resolver,
    )
    return normalized_url
