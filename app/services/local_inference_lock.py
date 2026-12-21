from __future__ import annotations

import contextlib
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Iterator


_LOCK_ROOT = Path(tempfile.gettempdir()) / "money-local-inference-locks"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _try_lock(stream) -> bool:
    stream.seek(0)
    if os.name == "nt":
        import msvcrt

        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    import fcntl

    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def _unlock(stream) -> None:
    stream.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        return

    import fcntl

    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def acquire(name: str, timeout_seconds: float) -> Iterator[None]:
    """Serialize local inference across processes; the file itself is not state."""
    safe_name = _SAFE_NAME_RE.sub("-", str(name or "").strip()).strip(".-")
    if not safe_name:
        raise ValueError("lock name must contain at least one safe character")
    timeout = max(0.0, float(timeout_seconds))
    _LOCK_ROOT.mkdir(parents=True, exist_ok=True)
    lock_path = _LOCK_ROOT / f"{safe_name}.lock"
    deadline = time.monotonic() + timeout

    with lock_path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()

        while not _try_lock(stream):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for local inference lock: {name}")
            time.sleep(min(0.05, max(0.001, deadline - time.monotonic())))

        try:
            yield
        finally:
            _unlock(stream)
