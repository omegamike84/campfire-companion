# campfire-companion

Opt-in BYOK (Bring Your Own Key) AI agent sidecar for **Campfire** (`Apache-2.0`).

- **Protocol:** `campfire-server/PROTOCOL.md` v0.25
- **PQC Suite:** `mlkem768-mldsa65-aes256gcm-v1`

`campfire-companion` runs as a separate, scoped E2EE bot process next to `campfire-server`. It connects through `campfire-sdk` over PQ-hybrid TLS 1.3 and E2EE (`AES-256-GCM` + `Ed25519 + ML-DSA-65`) message envelopes.

---

## Security and Privacy Model

- **Off by Default:** AI agents are strictly opt-in (`server_settings.ai_agents_enabled = false`). The sidecar runs only when you pass `--profile companion`.
- **Zero Plaintext on the Server:** Messages stay E2EE on `campfire-server`. The sidecar decrypts messages only in granted text channels. It drops any message where `signature_valid is not True`.
- **Three HTTP Dialects (No Vendor SDKs):** Supports `openai`, `xai`, `openrouter`, `ollama`, `openai_compat`, `anthropic`, and `gemini` with `httpx`. Checks SSRF rules before every request, turns off redirects, caps streaming responses at **`1 MiB` (`1,048,576` B)**, and closes `_PinnedDnsTransport` in `finally:`.
- **Strict SSRF Guard:** Requires `https://` by default and resolves DNS off the event loop (`asyncio.to_thread`). Blocks userinfo, fragments, control chars, `%zone_id`, obfuscated IPv4, private/loopback/link-local/CGNAT (`100.64.0.0/10`), IPv4-mapped IPv6, IPv6 transition prefixes (`NAT64`, `Teredo`, `6to4`), and cloud metadata (`169.254.169.254`, `fd00:ec2::254`). Allows `http://` and LAN hosts only when `provider_kind="ollama"`, `allow_local_endpoint=true`, and the host is in `CAMPFIRE_OLLAMA_ALLOWLIST`.
- **Non-Blocking WebSocket Task Pool:** Runs LLM calls in background tasks (`asyncio.Semaphore(4)`) with per-channel FIFO locks. Slow LLM calls do not block `listen_ws()` heartbeats or cause `1008 Slow consumer` disconnects. Pending tasks cancel on shutdown.
- **3-Gate Prompt Design:**
  1. **Gate 1 (Immutable):** Safety rules, anti-injection framing, no code execution, and output bounds.
  2. **Gate 2 (Deterministic):** Channel context and allowlisted action schemas (`remind`, `create_poll`, `summarize_thread`, `toy_event`).
  3. **Gate 3 (Editable):** `SOUL.md` persona capped at `8 KiB`. It cannot override Gate 1.
- **Encrypted Memory Store (`.mem.enc` + WAL Deltas):** Runs external-content SQLite FTS5 in memory (`serialize()` / `deserialize()`) with append-only `AES-256-GCM` WAL delta segments compacted during `sleep-consolidate`. Caps entries at **`MAX_TOTAL_MEMORIES = 10,000`** with oldest-first eviction. Locks with POSIX `fcntl.flock` (`0o600` `.mem.enc.lock`) and writes atomically (`0o600`, temp + `fsync` + `os.replace`). Scrubs secrets (`sk-*`, `AIza*`, `cfb_*`, `ghp_*`, `AKIA*`, Bearer tokens, long hex keys, PEM blocks, 43-char reset tokens, and BIP-39 mnemonics) before save and export. Isolates memories by `(channel_id)` and `(channel_id, user_id)`.
- **Community Migration Auto-Follow (Phase 16.6):** Verifies PQ-signed `DomainMigrationCertificate` notices and follows migrated communities without losing local memory state.
- **User Privacy Controls:** Supports `/memory`, `/forget`, `GET/DELETE /api/v1/ai-agents/{bot_id}/memories/me`, and WebSocket `ai_memory_request`, `ai_memory_forget`, and `ai_memory_purge` (on ban).
- **Declarative Actions Only:** Allows only `remind`, `create_poll`, `summarize_thread`, and `toy_event` (validated by `campfire_sdk.models.ToyEvent`). Zero `eval`, `exec`, shell, or arbitrary HTTP calls.

---

## Requirements

- **Source install:** Python `3.12+` and OpenSSL `3.5+` (with `ML-KEM-768` and `ML-DSA-65`).
- **Docker Compose install:** Docker Engine, Docker Compose v2, and a running `campfire-server` stack.

---

## Clone the Repository

Clone `campfire-companion` (`main` for releases, or `dev` for active development):

```bash
git clone --branch main https://github.com/omegamike84/campfire-companion.git
```

For a local source install, clone `campfire-sdk` next to it:

```bash
git clone --branch main https://github.com/omegamike84/campfire-sdk.git
cd campfire-companion
```

To use a specific release tag instead of `main`, run `git checkout <release-tag>` in both repositories.

---

## Install and Compile

### Option A: Python Virtual Environment (From Source)

1. Inside `campfire-companion/`, create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install the local `campfire-sdk` package first:

```bash
pip install -e ../campfire-sdk/python
```

3. Install `campfire-companion`:

```bash
pip install -e ".[dev]"
```

For a non-editable install without dev tools, run `pip install ../campfire-sdk/python .`.

### Option B: Docker and `campfire-server` Compose (`--profile companion`)

1. Build the container image (when `campfire-sdk` is available from your configured package index), or pull a published image:

```bash
docker build -t campfire-companion:local .
```

2. Set these values in `campfire-server/.env`:

```env
CAMPFIRE_COMPANION_SERVER_URL=https://campfire.example.org
CAMPFIRE_COMPANION_BOT_TOKEN=cfb_...
# Optional: set a custom or local image tag
# CAMPFIRE_COMPANION_IMAGE=campfire-companion:local
# Optional: allow a specific local Ollama hostname
CAMPFIRE_OLLAMA_ALLOWLIST=ollama
```

3. Start the sidecar from the `campfire-server/` directory:

```bash
docker compose --profile companion up -d companion
```

---

## Upgrade After a Release

### Docker Compose Upgrade

1. Pull the updated image (or pull `main` in `campfire-companion/` and rebuild `campfire-companion:local`).
2. From `campfire-server/`, restart the companion service:

```bash
docker compose --profile companion up -d companion
```

Encrypted `.mem.enc` files and WAL delta segments stay intact in the `campfire_companion_data` volume (`/data`).

### Python Source Upgrade

1. Stop the running `campfire-companion` process so it writes pending `.mem.enc` updates to disk.
2. Pull the latest `main` branch in both `campfire-sdk` and `campfire-companion`:

```bash
git -C ../campfire-sdk fetch origin && git -C ../campfire-sdk checkout main && git -C ../campfire-sdk pull --ff-only origin main
git fetch origin && git checkout main && git pull --ff-only origin main
```

To upgrade to a tagged release instead, run `git checkout <release-tag>` in each repository.

3. Activate your virtual environment and upgrade both packages:

```bash
source .venv/bin/activate
pip install --upgrade ../campfire-sdk/python .
```

4. Run the test suite:

```bash
PYTHONPATH=src:../campfire-sdk/python/src pytest -v tests
```

5. Start `campfire-companion run` again. Keep `CAMPFIRE_COMPANION_DATA_DIR` unchanged so encrypted memories stay intact.

---

## CLI Usage

Secrets and tokens come from environment variables or files. The CLI never prints them to stdout or stderr.

```bash
# Run from source against a local docker-compose.dev.yml server (tls internal)
SSL_CERT_FILE=/tmp/campfire-caddy-root.crt \
PYTHONPATH=src:../campfire-sdk/python/src \
CAMPFIRE_SERVER_URL=https://localhost \
CAMPFIRE_BOT_TOKEN=cfb_... \
CAMPFIRE_COMPANION_DATA_DIR=./data \
  python -m campfire_companion run

# Run after installing into your environment
CAMPFIRE_SERVER_URL=https://campfire.example.org \
CAMPFIRE_BOT_TOKEN=cfb_... \
CAMPFIRE_COMPANION_DATA_DIR=./data \
  campfire-companion run

# Test the provider handshake from the server's bot AI config
campfire-companion test-handshake

# Show redacted memory counts and entries for one user
campfire-companion memory-inspect --user-id <uuid> [--channel-id <uuid>]

# Run idle sleep consolidation (compact WAL deltas, merge duplicates, decay, prune)
campfire-companion sleep-consolidate
```

---

## Development and Testing

```bash
ruff check src tests
PYTHONPATH=src:../campfire-sdk/python/src pytest -v tests
```

---

## License

Apache License 2.0 — see [`LICENSE`](./LICENSE).
