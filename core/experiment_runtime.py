"""Filesystem helpers shared by the trainer and the frozen feature cache."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any


def stable_hash(payload: Any) -> str:
    """Return a deterministic SHA-256 digest for a JSON-serializable payload."""
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def replace_file(temporary: Path, destination: Path) -> None:
    """Replace a file, with a non-atomic fallback for limited shared filesystems."""
    try:
        os.replace(temporary, destination)
    except OSError as exc:
        unsupported_replace_errors = {errno.ENOSYS, errno.EXDEV}
        if hasattr(errno, "EOPNOTSUPP"):
            unsupported_replace_errors.add(errno.EOPNOTSUPP)
        if exc.errno not in unsupported_replace_errors:
            raise
        with temporary.open("rb") as source, destination.open("wb") as target:
            shutil.copyfileobj(source, target)
    finally:
        temporary.unlink(missing_ok=True)
