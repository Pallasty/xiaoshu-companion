"""Member hints, never credentials. The only persistent face data are sealed centroids."""
from __future__ import annotations

import os
import secrets
import sqlite3
import stat
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .household_store import HouseholdStore

MODEL = "sface-2021dec:normalized-f32:v1"
DIM = 128
MIN_SIMILARITY = .55
MIN_MARGIN = .10
MAX_AGE = 20.0


class IdentityError(ValueError):
    """Fail closed on missing keys, damaged records or ambiguous enrollment."""


def unit(vector: np.ndarray) -> np.ndarray:
    v = np.asarray(vector, dtype="<f4")
    if v.shape != (DIM,) or not np.isfinite(v).all() or not .99 <= np.linalg.norm(v) <= 1.01:
        raise IdentityError("invalid_vector")
    return v


def centroid(samples: list[np.ndarray]) -> np.ndarray:
    if len(samples) != 3:
        raise IdentityError("samples")
    matrix = np.stack([unit(v) for v in samples])
    if len({v.tobytes() for v in matrix}) != 3 or (matrix @ matrix.T).min() < MIN_SIMILARITY:
        raise IdentityError("inconsistent")
    mean = matrix.mean(axis=0)
    return unit(mean / np.linalg.norm(mean))


def _key(directory: Path, create: bool) -> bytes:
    if create:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise IdentityError("unsafe_directory")
    root = os.open(directory, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        filename = "sface-v1.key"
        if create:
            try:
                fd = os.open(filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=root)
            except FileExistsError:
                pass
            else:
                with os.fdopen(fd, "wb") as fp:
                    fp.write(AESGCM.generate_key(bit_length=256))
                    fp.flush()
                    os.fsync(fp.fileno())
                os.fsync(root)
        with os.fdopen(os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root), "rb") as fp:
            meta = os.fstat(fp.fileno())
            if (not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.getuid() or
                    meta.st_nlink != 1 or meta.st_mode & 0o077 or meta.st_size != 32):
                raise IdentityError("unsafe_key")
            return fp.read(32)
    finally:
        os.close(root)


def _aad(member: str, revision: str) -> bytes:
    return f"{MODEL}\0{revision}\0{member}".encode()


class FaceVault:
    def __init__(self, store: HouseholdStore, key_dir: Path | None = None) -> None:
        self.path = store.db_path
        self.keys = key_dir or (Path.home() / ".agent-bridge-secure" / "xiaoshu-identity-keys")

    def _db(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path.resolve().as_uri() + "?mode=rw", uri=True, timeout=1)

    def _read(self, db: sqlite3.Connection) -> dict[str, tuple[str, np.ndarray]]:
        rows = db.execute("SELECT member_id,revision,sealed FROM face_templates").fetchall()
        if not rows:
            return {}
        aes = AESGCM(_key(self.keys, False))
        templates = {}
        for member, rev, sealed in rows:
            if not isinstance(sealed, bytes) or len(sealed) != DIM*4 + 28:
                raise IdentityError("damaged")
            raw = aes.decrypt(sealed[:12], sealed[12:], _aad(member, rev))
            templates[member] = rev, unit(np.frombuffer(raw, dtype="<f4"))
        return templates

    def enroll(self, member: str, samples: list[np.ndarray]) -> None:
        vector = centroid(samples)
        with closing(self._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM members WHERE member_id=? AND role IN ('parent','child')",
                              (member,)).fetchone():
                raise IdentityError("member")
            templates = self._read(db)
            if member in templates:
                raise IdentityError("already_enrolled")
            if any(float(vector @ other) >= MIN_SIMILARITY - MIN_MARGIN for _, other in templates.values()):
                raise IdentityError("overlap")
            rev = secrets.token_hex(16)
            nonce = os.urandom(12)
            sealed = nonce + AESGCM(_key(self.keys, not templates)).encrypt(
                nonce, vector.tobytes(), _aad(member, rev))
            db.execute("INSERT INTO face_templates(member_id,revision,sealed,created_at) VALUES(?,?,?,?)",
                       (member, rev, sealed, int(time.time())))

    def forget(self, member: str) -> None:
        with closing(self._db()) as db, db:
            db.execute("DELETE FROM face_templates WHERE member_id=?", (member,))

    def observe(self, vectors: list[np.ndarray], context: str) -> Observation:
        if not 1 <= len(vectors) <= 6:
            return Observation({}, context)
        with closing(self._db()) as db:
            gallery = self._read(db)
        found = {}
        for v in vectors:
            scores = sorted(((float(unit(v) @ template), mid) for mid, (_, template) in gallery.items()),
                            reverse=True)
            if (not scores or scores[0][0] < MIN_SIMILARITY or
                    (len(scores) > 1 and scores[0][0] - scores[1][0] < MIN_MARGIN) or scores[0][1] in found):
                return Observation({}, context)
            member = scores[0][1]
            found[member] = gallery[member][0]
        return Observation(found, context)

    def current(self, observation: Observation) -> bool:
        with closing(self._db()) as db:
            active = dict(db.execute("SELECT member_id,revision FROM face_templates"))
        return bool(observation.matches) and all(active.get(mid) == rev for mid, rev in observation.matches.items())


@dataclass(frozen=True)
class Observation:
    matches: dict[str, str]
    context: str
    created: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class Decision:
    member: str | None
    reason: str
    lock: bool


def decide(current: str, voice: str | None, observed: Observation | None,
           vault: FaceVault, *, voice_attempted: bool) -> Decision:
    """Only a speaker match selects a profile. Context cannot break an ambiguous tie."""
    if observed is None:
        if voice:
            return Decision(voice, "voiceprint", voice != current)
        return Decision(None, "uncertain", voice_attempted)
    if (observed.context != current or not 0 <= time.monotonic()-observed.created <= MAX_AGE
            or not vault.current(observed)):
        return Decision(None, "stale_or_unknown", True)
    if not voice or voice not in observed.matches:
        return Decision(None, "conflict", True)
    group = len(observed.matches) > 1
    return Decision(voice, "group" if group else "joint", group or voice != current)


VAULT_ERRORS = (OSError, sqlite3.Error, ValueError, InvalidTag)
