"""AES-256-GCM encrypted in-memory SQLite FTS5 memory store (``.mem.enc`` + ``.wal.enc``).

Security & privacy properties:
- Zero plaintext SQLite ever touches disk: SQLite runs strictly in-memory and is
  persisted via ``serialize()`` -> ``AES-256-GCM`` -> atomic ``0o600`` write
  (temp file + ``fsync`` + ``os.replace``).
- Incremental ``O(delta)`` durability via an append-only AES-256-GCM delta WAL
  (``.wal.enc``) with strictly monotonic sequence numbers bound into the GCM AAD
  under exclusive POSIX ``flock`` + ``0o600`` + ``os.fsync()``. Fail-closed replay
  rejects tampering, reordering, sequence gaps, header corruption, and truncation.
- Hybrid retrieval (BM25 + token overlap + strength decay + Jaccard dedupe)
  requiring zero embedding API calls.
- Strict isolation by ``channel_id`` (and optionally ``(channel_id, user_id)``).
- Secret scrubbing BEFORE storage AND before view export.
- Hard ~1200-char recall budget wrapped via ``wrap_untrusted_text``.
- Idle ``sleep()`` consolidation (merges near-dupes, decays weak entries, prunes,
  and compacts the WAL into ``.mem.enc``).
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import json
import logging
import math
import os
import re
import sqlite3
import stat
import struct
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from campfire_companion.gates import wrap_untrusted_text

logger = logging.getLogger("campfire_companion.memory")

_MAGIC = b"CFMEM1\x00\x00"
_WAL_MAGIC = b"CFWAL1\x00\x00"
_WAL_FRAME_LEN_STRUCT = struct.Struct(">I")
_WAL_SEQ_STRUCT = struct.Struct(">Q")
_GCM_TAG_LEN = 16
_NONCE_LEN = 12
_KEY_LEN = 32
DEFAULT_WAL_COMPACT_THRESHOLD = 500
MAX_RECALL_CHARS = 1200
MAX_ENTRY_CHARS = 1000
MAX_VIEW_RESPONSE_BYTES = 15_000
MAX_TOTAL_MEMORIES = 10_000
_DECAY_HALF_LIFE_DAYS = 30.0
_JACCARD_RECALL_THRESHOLD = 0.72
_JACCARD_MERGE_THRESHOLD = 0.75

# Secret scrubbing patterns (applied before storage AND before export)
_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 _-]{2,64}-----.*?-----END [A-Z0-9 _-]{2,64}-----",
    re.DOTALL,
)
_BEARER_TOKEN_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._\-+/=]{8,}", re.IGNORECASE)
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b")
_AIZA_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_\-]{16,}\b")
_CFB_TOKEN_RE = re.compile(r"\bcfb_[0-9A-Za-z_\-]{12,}\b")
_GH_TOKEN_RE = re.compile(r"\bgh[pousr]_[0-9A-Za-z]{16,}\b")
_AKIA_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")
_HEADER_API_KEY_RE = re.compile(
    r"\b(x-(?:goog-)?api-key)(\s*[:=]\s*)(?:[\"']?)(?!\[REDACTED)([^\s\"',;&]+)(?:[\"']?)",
    re.IGNORECASE,
)
_GENERIC_SECRET_KV_RE = re.compile(
    r"\b(api[_-]?key|token|secret|password|passwd|auth[_-]?secret)"
    r"(\s*[:=]\s*)(?:[\"']?)(?!\[REDACTED)([^\s\"',;&]{8,})(?:[\"']?)",
    re.IGNORECASE,
)
_LONG_HEX_RE = re.compile(r"\b[0-9a-fA-F]{40,}\b")

# 43-char base64url reset tokens (e.g. Python ``secrets.token_urlsafe(32)``).
# - Labeled/path rule: any 43-char base64url token after ``reset-password/<domain>/`` or
#   ``reset[_-]?token[:=/]`` is always redacted.
# - Unlabeled rule: requires exact length 43, mixed lowercase + uppercase + digit, and
#   >= 16 distinct characters so normal identifiers, UUIDs (36 chars), and prose never match.
_LABELED_RESET_TOKEN_RE = re.compile(
    r"((?:reset[-_]?password/[^/\s]+/|reset[-_]?token\s*[:=]\s*))"
    r"([A-Za-z0-9_\-]{43})(?![A-Za-z0-9_\-])",
    re.IGNORECASE,
)
_B64URL_43_RE = re.compile(r"(?<![A-Za-z0-9_\-])([A-Za-z0-9_\-]{43})(?![A-Za-z0-9_\-])")

# BIP-39 recovery mnemonic scrubbing heuristic (24-word & labeled 12-word phrases):
# - Labeled rule: any 24-word or 12-word sequence of lowercase ASCII words (3..8 chars)
#   immediately following a recovery/seed/mnemonic/backup/bip39 label is redacted (even if
#   words repeat, e.g. the all-``abandon`` test vector).
# - Unlabeled rule: a maximal contiguous run of EXACTLY 24 whitespace-separated lowercase
#   ASCII words (3..8 chars, no internal punctuation/digits/uppercase) with >= 20 distinct
#   words and ZERO words from ``_NON_BIP39_PROSE_WORDS`` (common English function words
#   confirmed absent from the official BIP-39 English wordlist) is redacted.
#   Unlabeled 12-word sequences are intentionally NOT redacted to avoid false positives
#   on terse lowercase English phrases.
_BIP39_LABEL_RE = re.compile(
    r"(\b(?:bip[- ]?39|recovery|mnemonic|seed|backup)"
    r"(?:\s+(?:phrase|words|key|seed|mnemonic)){0,2}"
    r"\s*(?:is|=|:|-)?\s*[\"'`]?)"
    r"((?:[a-z]{3,8}\s+){23}[a-z]{3,8}|(?:[a-z]{3,8}\s+){11}[a-z]{3,8})"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_BIP39_WORD_RUN_RE = re.compile(
    r"(?<![A-Za-z0-9_])([a-z]{3,8}(?:\s+[a-z]{3,8}){23})(?![A-Za-z0-9_])"
)
_BIP39_MIN_UNIQUE_24 = 20
_NON_BIP39_PROSE_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "are",
        "was",
        "were",
        "been",
        "being",
        "has",
        "had",
        "did",
        "does",
        "not",
        "but",
        "from",
        "with",
        "into",
        "very",
        "some",
        "many",
        "much",
        "most",
        "could",
        "should",
        "would",
        "might",
        "must",
        "shall",
        "because",
        "during",
        "between",
        "through",
        "every",
        "those",
        "these",
        "your",
        "their",
        "them",
        "its",
        "our",
        "his",
        "her",
        "him",
        "she",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "with",
        "you",
        "your",
        "me",
        "my",
        "we",
        "our",
        "i",
    }
)


class MemoryStoreError(RuntimeError):
    """Raised when the encrypted memory store cannot be unlocked or persisted."""


@dataclass(frozen=True, slots=True)
class MemoryHit:
    id: str
    channel_id: str
    user_id: str
    content: str
    score: float
    strength: float
    created_at: float


def _looks_like_reset_token(candidate: str) -> bool:
    has_lower = any("a" <= ch <= "z" for ch in candidate)
    has_upper = any("A" <= ch <= "Z" for ch in candidate)
    has_digit = any("0" <= ch <= "9" for ch in candidate)
    return has_lower and has_upper and has_digit and len(set(candidate)) >= 16


def _redact_unlabeled_reset_token(match: re.Match[str]) -> str:
    token = match.group(1)
    if _looks_like_reset_token(token):
        return "[REDACTED_TOKEN]"
    return token


def _redact_labeled_mnemonic(match: re.Match[str]) -> str:
    phrase = match.group(2)
    words = phrase.split()
    # Keep label intact; require lowercase words so normal capitalized prose
    # following "backup" (e.g. "backup Server Notes ...") isn't redacted.
    if not all(w.islower() and w.isascii() for w in words):
        return match.group(0)
    return f"{match.group(1)}[REDACTED_MNEMONIC]"


def _redact_unlabeled_mnemonic(match: re.Match[str]) -> str:
    phrase = match.group(1)
    words = phrase.split()
    if len(words) != 24:
        return phrase
    if len(set(words)) < _BIP39_MIN_UNIQUE_24:
        return phrase
    if any(word in _NON_BIP39_PROSE_WORDS for word in words):
        return phrase
    return "[REDACTED_MNEMONIC]"


def scrub_secrets(text: str) -> str:
    """Redact API keys, tokens, reset tokens, JWTs, BIP-39 mnemonics, headers, PEMs, and hex."""
    cleaned = _PEM_BLOCK_RE.sub("[REDACTED_PEM]", text)
    cleaned = _BEARER_TOKEN_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _SK_KEY_RE.sub("[REDACTED_KEY]", cleaned)
    cleaned = _AIZA_KEY_RE.sub("[REDACTED_KEY]", cleaned)
    cleaned = _CFB_TOKEN_RE.sub("[REDACTED_TOKEN]", cleaned)
    cleaned = _GH_TOKEN_RE.sub("[REDACTED_TOKEN]", cleaned)
    cleaned = _AKIA_KEY_RE.sub("[REDACTED_AWS_KEY]", cleaned)
    cleaned = _JWT_RE.sub("[REDACTED_JWT]", cleaned)
    cleaned = _HEADER_API_KEY_RE.sub(r"\1\2[REDACTED_KEY]", cleaned)
    cleaned = _GENERIC_SECRET_KV_RE.sub(r"\1\2[REDACTED_SECRET]", cleaned)
    cleaned = _LABELED_RESET_TOKEN_RE.sub(r"\1[REDACTED_TOKEN]", cleaned)
    cleaned = _B64URL_43_RE.sub(_redact_unlabeled_reset_token, cleaned)
    cleaned = _LONG_HEX_RE.sub("[REDACTED_HEX]", cleaned)
    cleaned = _BIP39_LABEL_RE.sub(_redact_labeled_mnemonic, cleaned)
    cleaned = _BIP39_WORD_RUN_RE.sub(_redact_unlabeled_mnemonic, cleaned)
    return cleaned


def _tokenize(text: str) -> set[str]:
    tokens = {t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2 and t not in _STOPWORDS}
    if not tokens:
        tokens = set(_TOKEN_RE.findall(text.lower()))
    return tokens


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _build_fts_query(query: str) -> str:
    tokens = sorted(_tokenize(query))[:12]
    if not tokens:
        return ""
    # Strict alphanumeric terms quoted for safety against FTS5 operator injection.
    return " OR ".join(f'"{t}"' for t in tokens if t.isalnum())


def load_or_create_memory_key(
    path: str | Path,
    *,
    env_value: str | None = None,
    allow_local_keyfile: bool = True,
) -> bytes:
    """Load a 32-byte AES-256-GCM key from env (hex/base64) or a ``0o600`` key file."""
    if env_value:
        raw_str = env_value.strip()
        try:
            key = bytes.fromhex(raw_str)
            if len(key) == _KEY_LEN:
                return key
        except ValueError:
            pass
        try:
            key = base64.b64decode(raw_str, validate=True)
            if len(key) == _KEY_LEN:
                return key
        except (ValueError, binascii.Error) as exc:
            raise MemoryStoreError(
                "Memory key env value must be 32 raw bytes in hex or base64"
            ) from exc
        raise MemoryStoreError("Memory key env value must be 32 raw bytes in hex or base64")

    key_path = Path(path)
    if key_path.exists():
        if os.name == "posix":
            mode = stat.S_IMODE(key_path.stat().st_mode)
            if mode & 0o077:
                logger.warning(
                    "Memory key file %s has overly permissive mode %04o; expected 0600",
                    key_path,
                    mode,
                )
        raw = base64.b64decode(key_path.read_text(encoding="utf-8").strip(), validate=True)
        if len(raw) != _KEY_LEN:
            raise MemoryStoreError("Stored memory key has invalid length")
        return raw

    if not allow_local_keyfile:
        raise MemoryStoreError(
            "CAMPFIRE_COMPANION_MEMORY_KEY (or _FILE) is required when CAMPFIRE_DEV_MODE is false"
        )

    key = os.urandom(_KEY_LEN)
    encoded = base64.b64encode(key).decode("ascii")
    _atomic_write_private(key_path, encoded.encode("ascii"))
    return key


def _fsync_parent_dir(path: Path) -> None:
    if os.name != "posix":
        return
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    dir_fd = os.open(path.parent, dir_flags)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _atomic_write_private(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        if os.name == "posix":
            os.chmod(target, 0o600)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class EncryptedMemoryStore:
    """In-memory SQLite FTS5 store persisted strictly as AES-256-GCM ``.mem.enc`` + ``.wal.enc``."""

    def __init__(
        self,
        path: str | Path,
        key: bytes,
        *,
        max_total_memories: int | None = None,
        wal_compact_threshold: int = DEFAULT_WAL_COMPACT_THRESHOLD,
    ) -> None:
        if len(key) != _KEY_LEN:
            raise MemoryStoreError("AES-256-GCM memory key must be exactly 32 bytes")
        self.path = Path(path)
        self._wal_path = self.path.with_name(f"{self.path.name}.wal.enc")
        self._lock_path = self.path.with_name(f"{self.path.name}.lock")
        self._key = key
        self._aesgcm = AESGCM(key)
        self._max_total_memories = (
            int(max_total_memories) if max_total_memories is not None else MAX_TOTAL_MEMORIES
        )
        self._wal_compact_threshold = max(1, int(wal_compact_threshold))
        self._state_lock = threading.RLock()
        self._io_lock = threading.Lock()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA secure_delete = ON")
        self._dirty = False
        self._unlogged_structural_dirty = False
        self._access_dirty = False
        self._generation = 0
        self._persisted_generation = 0
        self._snapshot_nonce: bytes = bytes(_NONCE_LEN)
        self._wal_base_seq = 0
        self._wal_seq = 0
        self._wal_frame_count = 0

        if self.path.exists() or self._wal_path.exists():
            self._load_encrypted()
        else:
            self._init_schema()

    @property
    def is_dirty(self) -> bool:
        with self._state_lock:
            return self._dirty

    @contextlib.contextmanager
    def _file_lock(self, *, exclusive: bool) -> Iterator[None]:
        """Acquire a POSIX ``flock`` on ``<path>.lock`` around encrypted file reads/writes."""
        if fcntl is None:
            yield
            return
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR
        fd = os.open(self._lock_path, flags, 0o600)
        try:
            if os.name == "posix":
                with contextlib.suppress(OSError):
                    os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _mark_dirty(self) -> None:
        with self._state_lock:
            self._dirty = True
            self._generation += 1

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                channel_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                norm_tokens TEXT NOT NULL,
                strength REAL NOT NULL DEFAULT 1.0,
                access_count INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                expires_at REAL,
                source_message_id TEXT
            )
            """
        )
        cols = {
            str(r[1]) for r in self._conn.execute("PRAGMA table_info(memories)").fetchall()
        }
        if "source_message_id" not in cols:
            self._conn.execute("ALTER TABLE memories ADD COLUMN source_message_id TEXT")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_source_msg ON memories (source_message_id)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_channel_user ON memories (channel_id, user_id)"
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_user ON memories (user_id)")
        fts_row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'memories_fts'"
        ).fetchone()
        fts_sql = str(fts_row[0] or "") if fts_row is not None else ""
        needs_fts_migrate = fts_row is not None and "content='memories'" not in fts_sql.lower()
        if needs_fts_migrate:
            self._conn.execute("DROP TABLE memories_fts")
        self._conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                content,
                content='memories',
                content_rowid='rowid'
            )
            """
        )
        self._conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                INSERT INTO memories_fts(rowid, content) VALUES (new.rowid, new.content);
            END
            """
        )
        self._conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, content)
                VALUES('delete', old.rowid, old.content);
            END
            """
        )
        self._conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF content ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, content)
                VALUES('delete', old.rowid, old.content);
                INSERT INTO memories_fts(rowid, content) VALUES (new.rowid, new.content);
            END
            """
        )
        if needs_fts_migrate:
            self._conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")
        self._conn.commit()

    def _load_encrypted(self) -> None:
        with self._file_lock(exclusive=False):
            has_base = self.path.exists()
            if has_base:
                blob = self.path.read_bytes()
                if len(blob) < len(_MAGIC) + _NONCE_LEN + _GCM_TAG_LEN or not blob.startswith(
                    _MAGIC
                ):
                    raise MemoryStoreError("Encrypted memory file header is invalid or corrupted")
                nonce = blob[len(_MAGIC) : len(_MAGIC) + _NONCE_LEN]
                ciphertext = blob[len(_MAGIC) + _NONCE_LEN :]
                try:
                    sqlite_bytes = self._aesgcm.decrypt(nonce, ciphertext, _MAGIC)
                except InvalidTag as exc:
                    raise MemoryStoreError(
                        "Failed to decrypt memory store (wrong key or tampered file)"
                    ) from exc
                self._conn.deserialize(sqlite_bytes)
                self._snapshot_nonce = bytes(nonce)
            self._init_schema()
            self._replay_wal_locked()

    def _replay_wal_locked(self) -> None:
        """Read, authenticate, and replay ``.wal.enc`` strictly (fail-closed)."""
        if not self._wal_path.exists():
            self._wal_seq = self._wal_base_seq
            self._wal_frame_count = 0
            return
        raw = self._wal_path.read_bytes()
        if len(raw) < len(_WAL_MAGIC) or not raw.startswith(_WAL_MAGIC):
            raise MemoryStoreError("Encrypted WAL header is invalid or corrupted")

        offset = len(_WAL_MAGIC)
        total_len = len(raw)
        expected_seq = self._wal_base_seq + 1
        replayed_frames = 0
        last_seq = self._wal_base_seq

        while offset < total_len:
            if offset + _WAL_FRAME_LEN_STRUCT.size > total_len:
                raise MemoryStoreError(f"Encrypted WAL frame {expected_seq} header is truncated")
            (ct_len,) = _WAL_FRAME_LEN_STRUCT.unpack_from(raw, offset)
            offset += _WAL_FRAME_LEN_STRUCT.size
            if ct_len < _GCM_TAG_LEN:
                raise MemoryStoreError(
                    f"Encrypted WAL frame {expected_seq} has invalid ciphertext length"
                )
            frame_end = offset + _NONCE_LEN + ct_len
            if frame_end > total_len:
                raise MemoryStoreError(f"Encrypted WAL frame {expected_seq} payload is truncated")
            nonce = raw[offset : offset + _NONCE_LEN]
            ciphertext = raw[offset + _NONCE_LEN : frame_end]
            offset = frame_end

            aad = _WAL_MAGIC + self._snapshot_nonce + _WAL_SEQ_STRUCT.pack(expected_seq)
            try:
                plaintext = self._aesgcm.decrypt(nonce, ciphertext, aad)
            except InvalidTag as exc:
                raise MemoryStoreError(
                    f"Failed to decrypt WAL frame {expected_seq} "
                    "(wrong key, tampering, reordering, or sequence gap)"
                ) from exc

            try:
                record = json.loads(plaintext.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise MemoryStoreError(
                    f"Encrypted WAL frame {expected_seq} contains malformed JSON"
                ) from exc

            if not isinstance(record, dict) or record.get("seq") != expected_seq:
                raise MemoryStoreError(
                    f"Encrypted WAL frame sequence mismatch (expected {expected_seq})"
                )

            self._apply_wal_record(record, expected_seq)
            last_seq = expected_seq
            expected_seq += 1
            replayed_frames += 1

        self._conn.commit()
        self._wal_seq = last_seq
        self._wal_frame_count = replayed_frames

    def _apply_wal_record(self, record: dict[str, Any], expected_seq: int) -> None:
        op = record.get("op")
        if op == "insert":
            try:
                mem_id = str(record["id"])
                channel_id = str(record["channel_id"])
                user_id = str(record["user_id"])
                content = str(record["content"])
                norm_tokens = str(record["norm_tokens"])
                strength = float(record["strength"])
                access_count = int(record.get("access_count", 0))
                created_at = float(record["created_at"])
                updated_at = float(record["updated_at"])
                raw_expires = record.get("expires_at")
                expires_at = float(raw_expires) if raw_expires is not None else None
            except (KeyError, TypeError, ValueError) as exc:
                raise MemoryStoreError(
                    f"Encrypted WAL insert frame {expected_seq} is malformed"
                ) from exc
            raw_src_msg = record.get("source_message_id")
            src_msg_id = str(raw_src_msg) if raw_src_msg is not None else None
            self._conn.execute(
                """
                INSERT OR REPLACE INTO memories
                    (id, channel_id, user_id, content, norm_tokens, strength, access_count,
                     created_at, updated_at, expires_at, source_message_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mem_id,
                    channel_id,
                    user_id,
                    content,
                    norm_tokens,
                    strength,
                    access_count,
                    created_at,
                    updated_at,
                    expires_at,
                    src_msg_id,
                ),
            )
            evicted_ids = record.get("evicted_ids")
            if evicted_ids is not None:
                if not isinstance(evicted_ids, list):
                    raise MemoryStoreError(
                        f"Encrypted WAL insert frame {expected_seq} has invalid evicted_ids"
                    )
                if evicted_ids:
                    self._delete_ids([str(mid) for mid in evicted_ids])
            return

        if op == "delete_ids":
            ids = record.get("ids")
            if not isinstance(ids, list):
                raise MemoryStoreError(
                    f"Encrypted WAL delete_ids frame {expected_seq} has invalid ids"
                )
            self._delete_ids([str(mid) for mid in ids])
            return

        if op == "update_access":
            ids = record.get("ids")
            if not isinstance(ids, list):
                raise MemoryStoreError(
                    f"Encrypted WAL update_access frame {expected_seq} has invalid ids"
                )
            if ids:
                self._conn.executemany(
                    "UPDATE memories SET access_count = access_count + 1 WHERE id = ?",
                    [(str(mid),) for mid in ids],
                )
            return

        raise MemoryStoreError(f"Unsupported WAL op {op!r} at frame {expected_seq}")

    def _append_wal_frame(self, delta_payload: dict[str, Any]) -> None:
        with self._io_lock, self._file_lock(exclusive=True):
            with self._state_lock:
                next_seq = self._wal_seq + 1
                snap_nonce = self._snapshot_nonce
                record = dict(delta_payload)
                record["seq"] = next_seq
            plaintext = json.dumps(
                record,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
            nonce = os.urandom(_NONCE_LEN)
            aad = _WAL_MAGIC + snap_nonce + _WAL_SEQ_STRUCT.pack(next_seq)
            ciphertext = self._aesgcm.encrypt(nonce, plaintext, aad)
            frame = _WAL_FRAME_LEN_STRUCT.pack(len(ciphertext)) + nonce + ciphertext

            self._wal_path.parent.mkdir(parents=True, exist_ok=True)
            created_new = not self._wal_path.exists()
            flags = os.O_CREAT | os.O_WRONLY | os.O_APPEND
            fd = os.open(self._wal_path, flags, 0o600)
            try:
                if os.name == "posix":
                    with contextlib.suppress(OSError):
                        os.fchmod(fd, 0o600)
                file_size = os.fstat(fd).st_size
                data = (_WAL_MAGIC + frame) if file_size == 0 else frame
                view = memoryview(data)
                written = 0
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise MemoryStoreError("Short write appending encrypted WAL frame")
                    written += n
                os.fsync(fd)
            finally:
                os.close(fd)
            if created_new:
                with contextlib.suppress(OSError):
                    _fsync_parent_dir(self._wal_path)

            with self._state_lock:
                self._wal_seq = next_seq
                self._wal_frame_count += 1

    def _mark_wal_persisted(self) -> None:
        """Clear structural dirty state once the WAL frame is durably synced.

        ``access_count`` updates from ``recall()`` are tracked separately via
        ``_access_dirty`` (best-effort in-RAM) and flushed on ``compact()``,
        ``sleep()``, or ``close()`` so reads never pay per-call ``fsync`` cost
        or keep ``is_dirty`` stuck ``True`` after subsequent WAL appends.
        """
        with self._state_lock:
            if not self._unlogged_structural_dirty:
                self._persisted_generation = self._generation
                self._dirty = False

    def _snapshot_bytes(self) -> tuple[int, bytes, int]:
        with self._state_lock:
            self._conn.commit()
            return self._generation, self._conn.serialize(), self._wal_seq

    def _write_encrypted_snapshot_locked(
        self,
        generation: int,
        sqlite_bytes: bytes,
        wal_seq_at_snapshot: int | None = None,
        *,
        force: bool = False,
    ) -> None:
        if not force and generation < self._persisted_generation:
            return
        with self._state_lock:
            if wal_seq_at_snapshot is not None and self._wal_seq != wal_seq_at_snapshot:
                return
        nonce = os.urandom(_NONCE_LEN)
        ciphertext = self._aesgcm.encrypt(nonce, sqlite_bytes, _MAGIC)
        with self._file_lock(exclusive=True):
            _atomic_write_private(self.path, _MAGIC + nonce + ciphertext)
            self._wal_path.unlink(missing_ok=True)
        with self._state_lock:
            if generation > self._persisted_generation:
                self._persisted_generation = generation
            self._snapshot_nonce = bytes(nonce)
            self._wal_base_seq = 0
            self._wal_seq = 0
            self._wal_frame_count = 0
            if self._persisted_generation >= self._generation:
                self._dirty = False
                self._unlogged_structural_dirty = False
                self._access_dirty = False

    def _write_encrypted_snapshot(
        self,
        generation: int,
        sqlite_bytes: bytes,
        wal_seq_at_snapshot: int | None = None,
        *,
        force: bool = False,
    ) -> None:
        with self._io_lock:
            self._write_encrypted_snapshot_locked(
                generation, sqlite_bytes, wal_seq_at_snapshot, force=force
            )

    def compact(self) -> None:
        """Atomically write compacted base ``.mem.enc`` and unlink ``.wal.enc``."""
        with self._io_lock:
            generation, sqlite_bytes, wal_seq = self._snapshot_bytes()
            self._write_encrypted_snapshot_locked(generation, sqlite_bytes, wal_seq, force=True)

    def save(self) -> None:
        """Perform full compaction into ``.mem.enc`` and unlink ``.wal.enc``."""
        self.compact()

    async def save_async(self) -> None:
        """Snapshot on the calling thread and persist encrypted bytes via ``asyncio.to_thread``."""
        import asyncio

        generation, sqlite_bytes, wal_seq = self._snapshot_bytes()
        await asyncio.to_thread(self._write_encrypted_snapshot, generation, sqlite_bytes, wal_seq)

    def flush(self) -> None:
        """Ensure buffered changes are durably persisted."""
        if self.is_dirty:
            self.compact()

    def close(self) -> None:
        with self._state_lock:
            needs_compact = self._dirty or self._access_dirty or self._wal_frame_count > 0
        if needs_compact or self._wal_path.exists():
            self.compact()
        self._conn.close()

    def __enter__(self) -> EncryptedMemoryStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def remember(
        self,
        *,
        channel_id: str,
        user_id: str,
        content: str,
        strength: float = 1.0,
        ttl_seconds: float | None = None,
        source_message_id: str | None = None,
        now: float | None = None,
        persist: bool = True,
    ) -> str:
        """Scrub secrets and store a memory entry scoped to ``(channel_id, user_id)``."""
        ts = time.time() if now is None else float(now)
        scrubbed = scrub_secrets(str(content)).strip()[:MAX_ENTRY_CHARS]
        if not scrubbed:
            raise ValueError("Memory content cannot be empty")
        tokens_str = " ".join(sorted(_tokenize(scrubbed)))
        mem_id = str(uuid4())
        bounded_strength = max(0.05, min(float(strength), 2.0))
        expires_at = (ts + float(ttl_seconds)) if ttl_seconds is not None else None
        src_msg_id = str(source_message_id).strip().lower() if source_message_id else None

        with self._state_lock:
            self._conn.execute(
                """
                INSERT INTO memories
                    (id, channel_id, user_id, content, norm_tokens, strength, access_count,
                     created_at, updated_at, expires_at, source_message_id)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                """,
                (
                    mem_id,
                    channel_id,
                    user_id,
                    scrubbed,
                    tokens_str,
                    bounded_strength,
                    ts,
                    ts,
                    expires_at,
                    src_msg_id,
                ),
            )
            evicted_ids = self._enforce_memory_cap_ids()
            self._conn.commit()
            had_unlogged = self._unlogged_structural_dirty
            self._mark_dirty()
        if persist:
            if had_unlogged:
                self.compact()
            else:
                delta: dict[str, Any] = {
                    "op": "insert",
                    "id": mem_id,
                    "channel_id": channel_id,
                    "user_id": user_id,
                    "content": scrubbed,
                    "norm_tokens": tokens_str,
                    "strength": bounded_strength,
                    "access_count": 0,
                    "created_at": ts,
                    "updated_at": ts,
                    "expires_at": expires_at,
                    "source_message_id": src_msg_id,
                }
                if evicted_ids:
                    delta["evicted_ids"] = evicted_ids
                self._append_wal_frame(delta)
                self._mark_wal_persisted()
                if self._wal_frame_count >= self._wal_compact_threshold:
                    self.compact()
        else:
            with self._state_lock:
                self._unlogged_structural_dirty = True
        return mem_id

    def _enforce_memory_cap_ids(self) -> list[str]:
        """Deterministically evict oldest entries when exceeding ``_max_total_memories``."""
        cap = max(1, self._max_total_memories)
        total = self.count()
        excess = total - cap
        if excess <= 0:
            return []
        evict_rows = self._conn.execute(
            """
            SELECT id FROM memories
            ORDER BY created_at ASC, rowid ASC
            LIMIT ?
            """,
            (excess,),
        ).fetchall()
        evict_ids = [str(r["id"]) for r in evict_rows]
        self._delete_ids(evict_ids)
        return evict_ids

    def _enforce_memory_cap(self) -> int:
        """Deterministically evict oldest entries when exceeding ``_max_total_memories``."""
        return len(self._enforce_memory_cap_ids())

    def recall(
        self,
        query: str,
        *,
        channel_id: str,
        user_id: str | None = None,
        limit: int = 8,
        now: float | None = None,
    ) -> list[MemoryHit]:
        """Hybrid BM25 + token overlap + strength decay + Jaccard dedupe (channel-isolated)."""
        ts = time.time() if now is None else float(now)
        q_tokens = _tokenize(query)
        fts_query = _build_fts_query(query)
        if not fts_query:
            return []

        if user_id is not None:
            rows = self._conn.execute(
                """
                SELECT m.id, m.channel_id, m.user_id, m.content, m.norm_tokens,
                       m.strength, m.created_at, m.updated_at,
                       bm25(memories_fts) AS raw_bm25
                FROM memories_fts
                JOIN memories m ON m.rowid = memories_fts.rowid
                WHERE memories_fts MATCH ?
                  AND m.channel_id = ?
                  AND (m.expires_at IS NULL OR m.expires_at > ?)
                  AND m.user_id = ?
                ORDER BY raw_bm25 ASC
                LIMIT 40
                """,
                (fts_query, channel_id, ts, user_id),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT m.id, m.channel_id, m.user_id, m.content, m.norm_tokens,
                       m.strength, m.created_at, m.updated_at,
                       bm25(memories_fts) AS raw_bm25
                FROM memories_fts
                JOIN memories m ON m.rowid = memories_fts.rowid
                WHERE memories_fts MATCH ?
                  AND m.channel_id = ?
                  AND (m.expires_at IS NULL OR m.expires_at > ?)
                ORDER BY raw_bm25 ASC
                LIMIT 40
                """,
                (fts_query, channel_id, ts),
            ).fetchall()

        scored: list[tuple[float, set[str], MemoryHit]] = []
        for row in rows:
            bm25_val = float(row["raw_bm25"])
            # SQLite FTS5 bm25() returns negative scores (more negative = better match).
            bm25_norm = 1.0 / (1.0 + math.exp(bm25_val * 0.5))
            entry_tokens = (
                set(str(row["norm_tokens"]).split())
                if row["norm_tokens"]
                else _tokenize(str(row["content"]))
            )
            overlap = len(q_tokens & entry_tokens) / max(1, len(q_tokens))
            age_days = max(0.0, (ts - float(row["updated_at"])) / 86_400.0)
            decay = math.exp(-age_days / _DECAY_HALF_LIFE_DAYS)
            effective_strength = float(row["strength"]) * decay
            score = (0.45 * bm25_norm) + (0.35 * overlap) + (0.20 * min(effective_strength, 1.5))
            hit = MemoryHit(
                id=str(row["id"]),
                channel_id=str(row["channel_id"]),
                user_id=str(row["user_id"]),
                content=str(row["content"]),
                score=round(score, 4),
                strength=round(effective_strength, 4),
                created_at=float(row["created_at"]),
            )
            scored.append((score, entry_tokens, hit))

        scored.sort(key=lambda item: item[0], reverse=True)

        selected: list[MemoryHit] = []
        selected_tokens: list[set[str]] = []
        for _score, tokens, hit in scored:
            if any(_jaccard(tokens, prev) >= _JACCARD_RECALL_THRESHOLD for prev in selected_tokens):
                continue
            selected.append(hit)
            selected_tokens.append(tokens)
            if len(selected) >= max(1, limit):
                break

        if selected:
            ids = [(h.id,) for h in selected]
            self._conn.executemany(
                "UPDATE memories SET access_count = access_count + 1 WHERE id = ?",
                ids,
            )
            self._conn.commit()
            # Keep recall() fast (no per-read WAL fsync). access_count is
            # best-effort in-RAM and flushed on compact()/sleep()/close().
            with self._state_lock:
                self._access_dirty = True
        return selected

    def format_recall_context(
        self,
        query: str,
        *,
        channel_id: str,
        user_id: str | None = None,
        max_chars: int = MAX_RECALL_CHARS,
        now: float | None = None,
    ) -> str:
        """Recall memories within a hard char budget wrapped strictly as untrusted data."""
        hits = self.recall(query, channel_id=channel_id, user_id=user_id, now=now)
        if not hits:
            return ""
        budget = max(128, int(max_chars))
        # Account for untrusted wrapper tag overhead (~72 chars).
        inner_budget = max(64, budget - 80)
        lines: list[str] = []
        used = 0
        for hit in hits:
            line = f"- {scrub_secrets(hit.content)}"
            cost = len(line) + (1 if lines else 0)
            if used + cost > inner_budget:
                remaining = inner_budget - used - (1 if lines else 0)
                if not lines and remaining > 16:
                    lines.append(line[:remaining])
                break
            lines.append(line)
            used += cost
        if not lines:
            return ""
        wrapped = wrap_untrusted_text("recalled_memory", "\n".join(lines))
        if len(wrapped) > budget:
            excess = len(wrapped) - budget
            trimmed_inner = "\n".join(lines)[:-excess].rstrip()
            wrapped = wrap_untrusted_text("recalled_memory", trimmed_inner)
        return wrapped

    def sleep(
        self,
        *,
        now: float | None = None,
        decay_factor: float = 0.9,
        min_strength: float = 0.15,
        merge_threshold: float = _JACCARD_MERGE_THRESHOLD,
        persist: bool = True,
    ) -> dict[str, int]:
        """Idle consolidation: prune expired/low-strength rows, merge near-dupes, decay."""
        ts = time.time() if now is None else float(now)

        # 1. Prune expired rows
        expired_ids = [
            str(r["id"])
            for r in self._conn.execute(
                "SELECT id FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (ts,),
            ).fetchall()
        ]
        pruned_expired = self._delete_ids(expired_ids)

        # 2. Merge near-duplicate entries within the same (channel_id, user_id)
        rows = self._conn.execute(
            """
            SELECT id, channel_id, user_id, norm_tokens, strength, updated_at
            FROM memories
            ORDER BY channel_id, user_id, strength DESC, updated_at DESC
            """
        ).fetchall()

        kept_by_scope: dict[tuple[str, str], list[tuple[str, set[str], float]]] = {}
        merge_delete_ids: list[str] = []
        strength_boosts: dict[str, float] = {}
        for row in rows:
            scope = (str(row["channel_id"]), str(row["user_id"]))
            mem_id = str(row["id"])
            tokens = set(str(row["norm_tokens"]).split())
            strength = float(row["strength"])
            bucket = kept_by_scope.setdefault(scope, [])
            merged = False
            for idx, (keeper_id, keeper_tokens, keeper_strength) in enumerate(bucket):
                if _jaccard(tokens, keeper_tokens) >= merge_threshold:
                    new_strength = min(2.0, keeper_strength + min(0.25, strength * 0.25))
                    bucket[idx] = (keeper_id, keeper_tokens, new_strength)
                    strength_boosts[keeper_id] = new_strength
                    merge_delete_ids.append(mem_id)
                    merged = True
                    break
            if not merged:
                bucket.append((mem_id, tokens, strength))

        merged_count = self._delete_ids(merge_delete_ids)
        for keeper_id, new_strength in strength_boosts.items():
            self._conn.execute(
                "UPDATE memories SET strength = ?, updated_at = ? WHERE id = ?",
                (new_strength, ts, keeper_id),
            )

        # 3. Decay remaining entries and prune low-strength rows
        bounded_decay = max(0.05, min(float(decay_factor), 1.0))
        self._conn.execute(
            "UPDATE memories SET strength = strength * ?",
            (bounded_decay,),
        )
        weak_ids = [
            str(r["id"])
            for r in self._conn.execute(
                "SELECT id FROM memories WHERE strength < ?",
                (float(min_strength),),
            ).fetchall()
        ]
        pruned_weak = self._delete_ids(weak_ids)

        self._conn.commit()
        self._mark_dirty()
        if persist:
            self.compact()
        else:
            with self._state_lock:
                self._unlogged_structural_dirty = True
        return {
            "pruned_expired": pruned_expired,
            "merged": merged_count,
            "pruned_weak": pruned_weak,
        }

    def view_user_memories(
        self,
        user_id: str,
        *,
        channel_id: str | None = None,
        max_bytes: int = MAX_VIEW_RESPONSE_BYTES,
    ) -> dict[str, Any]:
        """Export scrubbed memories owned by ``user_id`` within the Wave 1 <= 16 KiB limit."""
        if channel_id is not None:
            rows = self._conn.execute(
                """
                SELECT id, channel_id, content, strength, created_at
                FROM memories
                WHERE user_id = ? AND channel_id = ?
                ORDER BY updated_at DESC
                """,
                (user_id, channel_id),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT id, channel_id, content, strength, created_at
                FROM memories
                WHERE user_id = ?
                ORDER BY updated_at DESC
                """,
                (user_id,),
            ).fetchall()

        entries: list[dict[str, Any]] = []
        truncated = False
        result: dict[str, Any] = {
            "user_id": user_id,
            "channel_id": channel_id,
            "count": 0,
            "truncated": False,
            "memories": entries,
        }
        for row in rows:
            candidate = {
                "id": str(row["id"]),
                "channel_id": str(row["channel_id"]),
                "content": scrub_secrets(str(row["content"])),
                "strength": round(float(row["strength"]), 3),
                "created_at": float(row["created_at"]),
            }
            entries.append(candidate)
            result["count"] = len(entries)
            encoded = json.dumps(result, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            if len(encoded) > max_bytes:
                entries.pop()
                truncated = True
                break
        result["count"] = len(entries)
        result["truncated"] = truncated
        return result

    def forget_user_memories(
        self,
        user_id: str,
        *,
        channel_id: str | None = None,
        persist: bool = True,
        compact_now: bool = False,
    ) -> int:
        """Delete memories belonging to ``user_id`` (optionally scoped to one channel)."""
        with self._state_lock:
            if channel_id is not None:
                raw_rows = self._conn.execute(
                    "SELECT id FROM memories WHERE user_id = ? AND channel_id = ?",
                    (user_id, channel_id),
                ).fetchall()
            else:
                raw_rows = self._conn.execute(
                    "SELECT id FROM memories WHERE user_id = ?",
                    (user_id,),
                ).fetchall()
            ids = [str(r["id"]) for r in raw_rows]
            deleted = self._delete_ids(ids)
            self._conn.commit()
            had_unlogged = self._unlogged_structural_dirty
            if deleted:
                self._mark_dirty()
        if deleted:
            if persist:
                if compact_now:
                    with self._state_lock:
                        self._conn.execute(
                            "INSERT INTO memories_fts(memories_fts) VALUES('optimize')"
                        )
                        self._conn.commit()
                        self._conn.execute("VACUUM")
                    self.compact()
                elif had_unlogged:
                    self.compact()
                else:
                    self._append_wal_frame({"op": "delete_ids", "ids": ids})
                    self._mark_wal_persisted()
                    if self._wal_frame_count >= self._wal_compact_threshold:
                        self.compact()
            else:
                with self._state_lock:
                    self._unlogged_structural_dirty = True
        return deleted

    def delete_by_source_message_ids(
        self, message_ids: list[str], *, persist: bool = True
    ) -> int:
        """Delete memories derived from deleted or expired source message IDs."""
        norm = [str(m).strip().lower() for m in message_ids if str(m).strip()]
        if not norm:
            return 0
        placeholders = ",".join("?" for _ in norm)
        with self._state_lock:
            rows = self._conn.execute(
                f"SELECT id FROM memories WHERE lower(source_message_id) IN ({placeholders})",  # noqa: S608
                norm,
            ).fetchall()
            ids = [str(r["id"]) for r in rows]
            deleted = self._delete_ids(ids)
            self._conn.commit()
            if deleted:
                self._mark_dirty()
            if persist:
                with self._state_lock:
                    self._conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('optimize')")
                    self._conn.commit()
                    self._conn.execute("VACUUM")
                self.compact()
            else:
                with self._state_lock:
                    self._unlogged_structural_dirty = True
        return deleted

    def purge_banned_user(self, user_id: str, *, persist: bool = True) -> int:
        """Purge ALL memories for a banned user across every channel.

        When ``persist=True``, optimizes FTS5 segments, runs ``VACUUM``, and
        immediately compacts into ``.mem.enc`` while unlinking ``.wal.enc`` so
        prior encrypted ``insert`` frames and SQLite freelist pages for the
        banned user are physically removed right away.
        """
        deleted = self.forget_user_memories(user_id, channel_id=None, persist=False)
        if persist:
            if deleted:
                with self._state_lock:
                    self._conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('optimize')")
                    self._conn.commit()
                    self._conn.execute("VACUUM")
            if deleted or self.is_dirty or self._wal_frame_count > 0 or self._wal_path.exists():
                self.compact()
        return deleted

    def _delete_ids(self, ids: list[str]) -> int:
        if not ids:
            return 0
        id_tuples = [(mid,) for mid in ids]
        self._conn.executemany("DELETE FROM memories WHERE id = ?", id_tuples)
        return len(ids)

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS c FROM memories").fetchone()
        return int(row["c"]) if row is not None else 0
