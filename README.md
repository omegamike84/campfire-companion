# campfire-companion

Opt-in BYOK (Bring Your Own Key) AI agent sidecar engine for **Campfire** (`Apache-2.0`).

`campfire-companion` runs as a separate, strictly scoped E2EE bot process alongside `campfire-server`. It communicates with Campfire exclusively over PQ-hybrid TLS 1.3 and end-to-end encrypted (`AES-256-GCM` + `Ed25519 + ML-DSA-65`) message envelopes using `campfire-sdk`.

## Security & Privacy Model

- **Disabled by default:** AI agents are strictly opt-in (`server_settings.ai_agents_enabled = false`). The sidecar never runs unless explicitly enabled via `--profile companion`.
- **Zero plaintext on the server:** Messages remain E2EE on `campfire-server`. The sidecar decrypts only messages in granted text channels and drops any message whose hybrid PQ signature fails verification (`signature_valid is not True`).
- **3 Thin HTTP Dialects (Zero Vendor SDKs):** Supports `openai`, `xai`, `openrouter`, `ollama`, `openai_compat` (OpenAI-compatible dialect), `anthropic`, and `gemini` via `httpx` with strict SSRF validation before every request and redirects disabled.
- **Strict SSRF Guard:** Requires `https://` by default; blocks userinfo, fragments, control chars, private/loopback/link-local/CGNAT (`100.64.0.0/10`), IPv4-mapped IPv6, and cloud metadata (`169.254.169.254`, `fd00:ec2::254`) on both literal IPs and DNS answers. Plaintext `http://` and private/LAN hosts are allowed **only** when `provider_kind="ollama"`, `allow_local_endpoint=true`, and the normalized hostname appears in `CAMPFIRE_OLLAMA_ALLOWLIST`.
- **3-Gate Prompt Architecture:**
  1. **Gate 1 (Immutable):** Safety rules, anti-injection framing, zero arbitrary code execution, output/token bounds.
  2. **Gate 2 (Deterministic):** Channel context and allowlisted declarative action JSON schemas (`remind`, `create_poll`, `summarize_thread`, `toy_event`).
  3. **Gate 3 (Editable):** `SOUL.md` persona capped at 8 KiB, cleanly delimited so it cannot override Gate 1.
- **Encrypted Memory Store (`.mem.enc`):** SQLite FTS5 runs strictly in-memory (`sqlite3.Connection.serialize()`/`deserialize()`), is encrypted at rest with `AES-256-GCM`, and written atomically (`0o600`, temp + `fsync` + `os.replace`). Zero plaintext SQLite files touch disk. Secret patterns (`sk-*`, `AIza*`, `cfb_*`, `ghp_*`, `AKIA*`, Bearer tokens, long hex keys, PEM blocks) are scrubbed before storage and before view export. Memories are strictly isolated by `(channel_id)` and `(channel_id, user_id)`.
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

Start the optional sidecar:

```bash
docker compose --profile companion up -d companion
```

## CLI Usage

Secrets and tokens are read from environment variables or files (never printed to stdout/stderr):

```bash
# Run the sidecar daemon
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
