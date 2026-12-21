"""Process-safe coordination for balanced video encoding."""

from __future__ import annotations

import contextlib
import os
import tempfile
import time
from pathlib import Path
from typing import Iterator


_LOCK_ROOT = Path(tempfile.gettempdir()) / "money-resource-locks"
_LOCK_FILE_NAME = "video-encoder.lock"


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
def acquire_video_encoder(
    task_id: str,
    timeout_seconds: float,
) -> Iterator[None]:
    """Allow only one process to run heavy video encoding at a time."""
    task_label = str(task_id or "").strip()
    if not task_label:
        raise ValueError("task_id is required for video encoder coordination")
    timeout = max(0.0, float(timeout_seconds))
    _LOCK_ROOT.mkdir(parents=True, exist_ok=True)
    lock_path = _LOCK_ROOT / _LOCK_FILE_NAME
    deadline = time.monotonic() + timeout

    with lock_path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()

        while not _try_lock(stream):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"timed out waiting for video encoder: task_id={task_label}"
                )
            time.sleep(min(0.05, max(0.001, deadline - time.monotonic())))

        try:
            yield
        finally:
            _unlock(stream)


@contextlib.contextmanager
def acquire_local_vision(
    task_id: str,
    timeout_seconds: float,
) -> Iterator[None]:
    """Keep local vision inference from competing with video encoding for GPU memory."""
    try:
        with acquire_video_encoder(task_id, timeout_seconds):
            yield
    except TimeoutError as exc:
        raise TimeoutError(
            f"timed out waiting for local vision: task_id={str(task_id).strip()}"
        ) from exc
