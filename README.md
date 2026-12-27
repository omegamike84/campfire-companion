# campfire-companion

Opt-in BYOK (Bring Your Own Key) AI agent sidecar engine for **Campfire** (`Apache-2.0`).

`campfire-companion` runs as a separate, strictly scoped E2EE bot process alongside `campfire-server`. It communicates with Campfire exclusively over PQ-hybrid TLS 1.3 and end-to-end encrypted (`AES-256-GCM` + `Ed25519 + ML-DSA-65`) message envelopes using `campfire-sdk`.

## Security & Privacy Model

- **Disabled by default:** AI agents are strictly opt-in (`server_settings.ai_agents_enabled = false`). The sidecar never runs unless explicitly enabled via `--profile companion`.
- **Zero plaintext on the server:** Messages remain E2EE on `campfire-server`. The sidecar decrypts only messages in granted text channels and drops any message whose hybrid PQ signature fails verification (`signature_valid is not True`).
- **3 Thin HTTP Dialects (Zero Vendor SDKs):** Supports `openai`, `xai`, `openrouter`, `ollama`, `openai_compat` (OpenAI-compatible dialect), `anthropic`, and `gemini` via `httpx` with strict SSRF validation before every request, redirects disabled, a hard **`1 MiB` (`1,048,576` B) streaming response cap**, and guaranteed per-request `_PinnedDnsTransport.aclose()` cleanup in `finally:`.
- **Strict SSRF Guard:** Requires `https://` by default; resolves DNS off the event loop (`asyncio.to_thread`); blocks userinfo, fragments, control chars, `%zone_id` scopes, obfuscated POSIX IPv4, private/loopback/link-local/CGNAT (`100.64.0.0/10`), IPv4-mapped IPv6, IPv6 transition prefixes (`NAT64` `64:ff9b::/96` & `64:ff9b:1::/48`, `Teredo` `2001:0000::/32`, `6to4` `2002::/16`), and cloud metadata (`169.254.169.254`, `fd00:ec2::254`) on both literal IPs and DNS answers. Plaintext `http://` and private/LAN hosts are allowed **only** when `provider_kind="ollama"`, `allow_local_endpoint=true`, and the normalized hostname appears in `CAMPFIRE_OLLAMA_ALLOWLIST`.
- **Non-Blocking WebSocket Task Pool:** Incoming LLM prompts are dispatched onto bounded background tasks (`asyncio.Semaphore(4)`) with per-channel FIFO locks (`channel_lock -> semaphore`), so slow 30s LLM calls never block `listen_ws()` heartbeats or trigger `1008 Slow consumer` disconnects, and pending tasks cancel cleanly on shutdown.
- **3-Gate Prompt Architecture:**
  1. **Gate 1 (Immutable):** Safety rules, anti-injection framing, zero arbitrary code execution, output/token bounds.
  2. **Gate 2 (Deterministic):** Channel context and allowlisted declarative action JSON schemas (`remind`, `create_poll`, `summarize_thread`, `toy_event`).
  3. **Gate 3 (Editable):** `SOUL.md` persona capped at 8 KiB, cleanly delimited so it cannot override Gate 1.
- **Encrypted Memory Store (`.mem.enc`):** SQLite FTS5 runs strictly in-memory (`sqlite3.Connection.serialize()`/`deserialize()`), is capped at **`MAX_TOTAL_MEMORIES = 10,000`** (deterministic oldest-first eviction), encrypted at rest with `AES-256-GCM`, locked via POSIX `fcntl.flock` (`0o600` `.mem.enc.lock` sidecar), and persisted with debounced `asyncio.to_thread` atomic writes (`0o600`, temp + `fsync` + `os.replace`) plus a final flush on graceful shutdown. Zero plaintext SQLite files touch disk. Secret patterns (`sk-*`, `AIza*`, `cfb_*`, `ghp_*`, `AKIA*`, Bearer tokens, long hex keys, PEM blocks, 43-char base64url reset tokens, and 24-word / labeled 12-word BIP-39 recovery mnemonics) are scrubbed before storage and before view export. Memories are strictly isolated by `(channel_id)` and `(channel_id, user_id)`.
- **User Privacy Controls:** Supports `/memory`, `/forget`, `GET/DELETE /api/v1/ai-agents/{bot_id}/memories/me`, and automatic WS `ai_memory_request`, `ai_memory_forget`, and `ai_memory_purge` (on ban) handling.
- **Declarative Actions Only:** Only `remind`, `create_poll`, `summarize_thread`, and `toy_event` (reusing `campfire_sdk.models.ToyEvent` validation) are permitted. Zero `eval`, `exec`, shell, or arbitrary HTTP calls.

## Docker Compose (`--profile companion`)

In `campfire-server/.env`:

```env
CAMPFIRE_COMPANION_SERVER_URL=https://campfire.example.org
CAMPFIRE_COMPANION_BOT_TOKEN=cfb_...
# Optional: allow a specific local Ollama hostname
CAMPFIRE_OLLAMA_ALLOWLIST=ollama
```

Start the optional sidecar (requires a published `CAMPFIRE_COMPANION_IMAGE` or pre-built image with `campfire-sdk` installed):

```bash
docker compose --profile companion up -d companion
```

## CLI Usage & Localhost Development

Secrets and tokens are read from environment variables or files (never printed to stdout/stderr). When running directly from a workspace checkout against a local `docker-compose.dev.yml` server (`tls internal`), pass `PYTHONPATH` (to pick up local `campfire-sdk`) and Caddy's extracted internal root CA via `SSL_CERT_FILE`:

```bash
# Run locally from source against a dev campfire-server
SSL_CERT_FILE=/tmp/campfire-caddy-root.crt \
PYTHONPATH=src:../campfire-sdk/python/src \
CAMPFIRE_SERVER_URL=https://localhost \
CAMPFIRE_BOT_TOKEN=cfb_... \
CAMPFIRE_COMPANION_DATA_DIR=./data \
  python -m campfire_companion run

# Or with campfire-companion installed into your environment:
CAMPFIRE_SERVER_URL=https://campfire.example.org \
CAMPFIRE_BOT_TOKEN=cfb_... \
CAMPFIRE_COMPANION_DATA_DIR=./data \
campfire-companion run

# Test provider handshake from the server's bot AI config
campfire-companion test-handshake

# Inspect encrypted memory counts/entries for a user (redacted)
campfire-companion memory-inspect --user-id <uuid> [--channel-id <uuid>]

# Run idle sleep consolidation (merge near-dupes, decay, prune)
campfire-companion sleep-consolidate
```

## Development

```bash
ruff check src tests
PYTHONPATH=src:../campfire-sdk/python/src pytest -v tests
```
