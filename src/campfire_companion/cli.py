"""CLI for campfire-companion: run | test-handshake | memory-inspect | sleep-consolidate.

Reads tokens/keys strictly from environment variables or files. Never prints secrets.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import logging
import os
import signal
import sys
from pathlib import Path

from campfire_sdk import crypto as sdk_crypto
from campfire_sdk.client import (
    BotKeyBundle,
    CampfireClient,
    TofuPinStore,
    load_or_generate_bot_keys,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from campfire_companion.memory import (
    EncryptedMemoryStore,
    _atomic_write_private,
    load_or_create_memory_key,
)
from campfire_companion.providers import ProviderConfig, test_handshake
from campfire_companion.runner import CompanionRunner, CompanionRuntimeConfig
from campfire_companion.ssrf import parse_ollama_allowlist

_DEFAULT_DATA_DIR = "/data"


def _read_secret_env_or_file(env_name: str, file_path: str | None = None) -> str:
    if file_path:
        return Path(file_path).read_text(encoding="utf-8").strip()
    env_file = os.environ.get(f"{env_name}_FILE")
    if env_file:
        return Path(env_file).read_text(encoding="utf-8").strip()
    return os.environ.get(env_name, "").strip()


def _configure_logging() -> None:
    level_name = os.environ.get("CAMPFIRE_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stderr,
    )


def _data_dir(args: argparse.Namespace) -> Path:
    return Path(
        getattr(args, "data_dir", None)
        or os.environ.get("CAMPFIRE_COMPANION_DATA_DIR")
        or _DEFAULT_DATA_DIR
    )


_BOT_KEYS_MAGIC = b"CFBK1\x00\x00\x00"


def _derive_bot_keys_aes_key(memory_key: bytes) -> bytes:
    return hashlib.sha384(b"campfire-companion-bot-keys-v1|" + memory_key).digest()[:32]


def _load_or_generate_encrypted_bot_keys(base: Path, memory_key: bytes) -> BotKeyBundle:
    """Persist bot PQ private keys strictly AES-256-GCM encrypted in ``bot_keys.json.enc``."""
    enc_path = base / "bot_keys.json.enc"
    legacy_path = base / "bot_keys.json"
    aesgcm = AESGCM(_derive_bot_keys_aes_key(memory_key))

    if enc_path.exists():
        blob = enc_path.read_bytes()
        if len(blob) < len(_BOT_KEYS_MAGIC) + 12 + 16 or not blob.startswith(_BOT_KEYS_MAGIC):
            raise RuntimeError("Encrypted bot_keys.json.enc header is invalid")
        nonce = blob[len(_BOT_KEYS_MAGIC) : len(_BOT_KEYS_MAGIC) + 12]
        ct = blob[len(_BOT_KEYS_MAGIC) + 12 :]
        data = json.loads(aesgcm.decrypt(nonce, ct, _BOT_KEYS_MAGIC).decode("utf-8"))
        return BotKeyBundle(
            device_id=str(data["device_id"]),
            sig_keypair=sdk_crypto.SigKeypair(
                public_key=sdk_crypto.b64_decode(str(data["ik_sig_pub"])),
                private_key=sdk_crypto.b64_decode(str(data["ik_sig_priv"])),
            ),
            kem_keypair=sdk_crypto.KemKeypair(
                public_key=sdk_crypto.b64_decode(str(data["dk_kem_pub"])),
                private_key=sdk_crypto.b64_decode(str(data["dk_kem_priv"])),
            ),
        )

    if legacy_path.exists():
        keys = load_or_generate_bot_keys(legacy_path)
    else:
        from uuid import uuid4

        keys = BotKeyBundle(
            device_id=str(uuid4()),
            sig_keypair=sdk_crypto.sig_keygen(),
            kem_keypair=sdk_crypto.kem_keygen(),
        )
    payload = json.dumps(
        {
            "device_id": keys.device_id,
            "ik_sig_pub": sdk_crypto.b64_encode(keys.sig_keypair.public_key),
            "ik_sig_priv": sdk_crypto.b64_encode(keys.sig_keypair.private_key),
            "dk_kem_pub": sdk_crypto.b64_encode(keys.kem_keypair.public_key),
            "dk_kem_priv": sdk_crypto.b64_encode(keys.kem_keypair.private_key),
        },
        separators=(",", ":"),
    ).encode("utf-8")
    nonce = os.urandom(12)
    ct = aesgcm.encrypt(nonce, payload, _BOT_KEYS_MAGIC)
    _atomic_write_private(enc_path, _BOT_KEYS_MAGIC + nonce + ct)
    legacy_path.unlink(missing_ok=True)
    return keys


def _is_dev_mode() -> bool:
    return os.environ.get("CAMPFIRE_DEV_MODE", "").strip().lower() in ("1", "true", "yes")


def _open_memory(args: argparse.Namespace) -> EncryptedMemoryStore:
    base = _data_dir(args)
    mem_path = base / "companion.mem.enc"
    key_path = base / "memory.key"
    env_val = (
        _read_secret_env_or_file("CAMPFIRE_COMPANION_MEMORY_KEY")
        or _read_secret_env_or_file("CAMPFIRE_COMPANION_MEMORY_KEY_B64")
        or None
    )
    key = load_or_create_memory_key(
        key_path,
        env_value=env_val,
        allow_local_keyfile=_is_dev_mode(),
    )
    return EncryptedMemoryStore(mem_path, key)


async def _cmd_run(args: argparse.Namespace) -> int:
    server_url = (args.server_url or os.environ.get("CAMPFIRE_SERVER_URL", "")).strip()
    bot_token = _read_secret_env_or_file("CAMPFIRE_BOT_TOKEN", args.token_file)
    if not server_url or not bot_token:
        print(
            "Error: CAMPFIRE_SERVER_URL and CAMPFIRE_BOT_TOKEN (or --token-file) are required",
            file=sys.stderr,
        )
        return 2

    base = _data_dir(args)
    base.mkdir(parents=True, exist_ok=True)
    memory = _open_memory(args)
    keys = _load_or_generate_encrypted_bot_keys(base, memory._key)
    tofu = TofuPinStore(base / "tofu_pins.json")
    ollama_allowlist = parse_ollama_allowlist(os.environ.get("CAMPFIRE_OLLAMA_ALLOWLIST", ""))

    client = CampfireClient(
        server_url,
        bot_token=bot_token,
        device_id=keys.device_id,
        sig_keypair=keys.sig_keypair,
        kem_keypair=keys.kem_keypair,
        tofu_store=tofu,
    )
    runner = CompanionRunner(
        client,
        memory,
        ollama_allowlist=ollama_allowlist,
    )

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, runner.stop)

    try:
        await runner.run()
    finally:
        await client.close()
        memory.close()
    return 0


async def _cmd_test_handshake(args: argparse.Namespace) -> int:
    ollama_allowlist = parse_ollama_allowlist(os.environ.get("CAMPFIRE_OLLAMA_ALLOWLIST", ""))
    if args.provider_kind and args.model_name:
        api_key = _read_secret_env_or_file("CAMPFIRE_PROVIDER_API_KEY", args.api_key_file) or None
        cfg = ProviderConfig(
            provider_kind=args.provider_kind,
            model_name=args.model_name,
            endpoint_url=args.endpoint_url,
            allow_local_endpoint=bool(args.allow_local_endpoint),
            api_key=api_key,
            ollama_allowlist=ollama_allowlist,
        )
    else:
        server_url = (args.server_url or os.environ.get("CAMPFIRE_SERVER_URL", "")).strip()
        bot_token = _read_secret_env_or_file("CAMPFIRE_BOT_TOKEN", args.token_file)
        if not server_url or not bot_token:
            print(
                "Error: provide --provider-kind/--model-name or CAMPFIRE_SERVER_URL + "
                "CAMPFIRE_BOT_TOKEN",
                file=sys.stderr,
            )
            return 2
        base = _data_dir(args)
        base.mkdir(parents=True, exist_ok=True)
        tofu = TofuPinStore(base / "tofu_pins.json")
        async with CampfireClient(server_url, bot_token=bot_token, tofu_store=tofu) as client:
            resp = await client._request("GET", "/api/v1/bots/me/ai-config")
            runtime = CompanionRuntimeConfig.from_api_dict(resp.json())
        cfg = runtime.to_provider_config(ollama_allowlist=ollama_allowlist)

    result = await test_handshake(cfg)
    print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.ok else 1


def _cmd_memory_inspect(args: argparse.Namespace) -> int:
    with _open_memory(args) as memory:
        if args.user_id:
            payload = memory.view_user_memories(args.user_id, channel_id=args.channel_id)
        else:
            payload = {"total_memories": memory.count()}
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_sleep_consolidate(args: argparse.Namespace) -> int:
    with _open_memory(args) as memory:
        stats = memory.sleep()
        result = {"stats": stats, "remaining_memories": memory.count()}
    print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="campfire-companion",
        description="Campfire opt-in BYOK AI agent sidecar engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run the companion sidecar daemon")
    p_run.add_argument("--server-url", default=None)
    p_run.add_argument("--token-file", default=None)
    p_run.add_argument("--data-dir", default=None)

    p_probe = sub.add_parser("test-handshake", help="Test AI provider connectivity (SSRF-guarded)")
    p_probe.add_argument("--server-url", default=None)
    p_probe.add_argument("--token-file", default=None)
    p_probe.add_argument("--provider-kind", default=None)
    p_probe.add_argument("--model-name", default=None)
    p_probe.add_argument("--endpoint-url", default=None)
    p_probe.add_argument("--allow-local-endpoint", action="store_true")
    p_probe.add_argument("--api-key-file", default=None)
    p_probe.add_argument("--data-dir", default=None)

    p_mem = sub.add_parser("memory-inspect", help="Inspect redacted encrypted memory entries")
    p_mem.add_argument("--data-dir", default=None)
    p_mem.add_argument("--user-id", default=None)
    p_mem.add_argument("--channel-id", default=None)

    p_sleep = sub.add_parser("sleep-consolidate", help="Run idle memory consolidation")
    p_sleep.add_argument("--data-dir", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return asyncio.run(_cmd_run(args))
    if args.command == "test-handshake":
        return asyncio.run(_cmd_test_handshake(args))
    if args.command == "memory-inspect":
        return _cmd_memory_inspect(args)
    if args.command == "sleep-consolidate":
        return _cmd_sleep_consolidate(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
