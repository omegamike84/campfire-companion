"""Strict SSRF validation for AI provider endpoint URLs."""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable, Iterable
from urllib.parse import urlsplit, urlunsplit

_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_CLOUD_METADATA_IPS = frozenset(
    {
        ipaddress.ip_address("169.254.169.254"),
        ipaddress.ip_address("fd00:ec2::254"),
    }
)
_OBFUSCATED_IPV4_RE = re.compile(
    r"^(?:0x[0-9a-f]+|0[0-7]+|\d+)(?:\.(?:0x[0-9a-f]+|0[0-7]+|\d+)){0,3}$",
    re.IGNORECASE,
)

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
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def _check_ip_allowed(
    raw_addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    allow_private: bool,
) -> None:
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


def _parse_ipv4_part(part: str) -> int:
    lower = part.lower()
    if lower.startswith("0x"):
        return int(lower, 16)
    if len(lower) > 1 and lower.startswith("0") and all(ch in "01234567" for ch in lower):
        return int(lower, 8)
    return int(lower, 10)


def _parse_obfuscated_ipv4(host: str) -> ipaddress.IPv4Address | None:
    """Parse decimal, octal, hex, or shortened IPv4 forms (e.g. ``127.1``, ``0x7f000001``)."""
    if not _OBFUSCATED_IPV4_RE.fullmatch(host):
        return None
    parts = host.split(".")
    try:
        vals = [_parse_ipv4_part(p) for p in parts]
    except ValueError:
        return None
    if len(vals) == 1:
        num = vals[0]
        if 0 <= num <= 0xFFFFFFFF:
            return ipaddress.IPv4Address(num)
        return None
    if len(vals) == 4 and all(0 <= v <= 255 for v in vals):
        return ipaddress.IPv4Address(bytes(vals))
    if len(vals) in (2, 3) and all(v >= 0 for v in vals):
        shift = 8 * (4 - len(vals) + 1)
        if vals[-1] >= (1 << shift) or any(v > 255 for v in vals[:-1]):
            return None
        num = 0
        for idx, val in enumerate(vals[:-1]):
            num |= val << (8 * (3 - idx))
        num |= vals[-1]
        return ipaddress.IPv4Address(num)
    return None


def _parse_literal_ip(
    host: str,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    candidate = host.split("%", 1)[0]
    try:
        return ipaddress.ip_address(candidate)
    except ValueError:
        return None


def _default_dns_resolver(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    results: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr:
            results.append(str(sockaddr[0]))
    return results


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
    - Blocks userinfo (``user:pass@``), fragments (``#``), control chars, non-HTTP(S) schemes.
    - Parses obfuscated IPv4 literals (decimal, octal, hex, short forms like ``127.1``)
      even when ``resolve_dns=False``.
    - Blocks private, loopback, link-local, multicast, reserved, unspecified, CGNAT
      (``100.64.0.0/10``), IPv4-mapped IPv6 variants, and cloud metadata
      (``169.254.169.254``, ``fd00:ec2::254``) on both literal IPs and DNS answers.
    - Allows ``http://`` and private/Docker/LAN hosts ONLY when
      ``provider_kind == "ollama"`` AND ``allow_local_endpoint is True`` AND the normalized
      hostname is explicitly in ``ollama_allowlist``. Cloud metadata and link-local
      remain blocked even when allowlisted.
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

    norm_host = _normalize_hostname(raw_host)
    if not norm_host:
        raise SsrfValidationError("Endpoint URL must specify a valid hostname")

    norm_allowlist = {_normalize_hostname(h) for h in ollama_allowlist if _normalize_hostname(h)}
    is_allowlisted_ollama = (
        provider_kind == "ollama" and allow_local_endpoint is True and norm_host in norm_allowlist
    )

    if scheme == "http" and not is_allowlisted_ollama:
        raise SsrfValidationError(
            "Plaintext http:// endpoints are forbidden except for allowlisted local Ollama hosts"
        )

    resolved_ips: list[str] = []
    literal_ip = _parse_literal_ip(norm_host) or _parse_obfuscated_ipv4(norm_host)
    if literal_ip is not None:
        unwrapped = _unwrap_ip(literal_ip)
        if unwrapped in _CLOUD_METADATA_IPS:
            raise SsrfValidationError(f"Endpoint IP {unwrapped} is blocked (cloud metadata)")
        _check_ip_allowed(literal_ip, allow_private=is_allowlisted_ollama)
        formatted_host = (
            f"[{literal_ip}]" if isinstance(literal_ip, ipaddress.IPv6Address) else str(literal_ip)
        )
        resolved_ips.append(str(unwrapped))
    else:
        is_localhost = norm_host == "localhost" or norm_host.endswith(".localhost")
        if is_localhost and not is_allowlisted_ollama:
            raise SsrfValidationError("Endpoint hostname 'localhost' is blocked")
        if resolve_dns:
            lookup_port = port if port is not None else (443 if scheme == "https" else 80)
            resolver = dns_resolver or _default_dns_resolver
            try:
                ip_entries = list(resolver(norm_host, lookup_port))
            except (socket.gaierror, OSError) as exc:
                raise SsrfValidationError(
                    f"Could not resolve endpoint hostname '{norm_host}'"
                ) from exc
            if not ip_entries:
                raise SsrfValidationError(
                    f"Endpoint hostname '{norm_host}' resolved to no addresses"
                )
            seen_ips: set[str] = set()
            for raw_ip_text in ip_entries:
                ip_text = str(raw_ip_text).split("%", 1)[0]
                resolved_ip = _parse_literal_ip(ip_text) or _parse_obfuscated_ipv4(ip_text)
                if resolved_ip is None:
                    raise SsrfValidationError(
                        f"Endpoint hostname '{norm_host}' resolved to an invalid IP"
                    )
                _check_ip_allowed(resolved_ip, allow_private=is_allowlisted_ollama)
                ip_str = str(_unwrap_ip(resolved_ip))
                if ip_str not in seen_ips:
                    seen_ips.add(ip_str)
                    resolved_ips.append(ip_str)
        formatted_host = norm_host

    netloc = f"{formatted_host}:{port}" if port is not None else formatted_host
    return urlunsplit((scheme, netloc, parsed.path, parsed.query, "")), tuple(resolved_ips)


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
