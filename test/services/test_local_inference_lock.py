import threading
import time

import pytest

from app.services import local_inference_lock


def test_named_lock_blocks_a_second_owner_until_timeout(tmp_path, monkeypatch):
    """Removing OS-level exclusivity would let two 4GB-GPU jobs overlap."""
    monkeypatch.setattr(local_inference_lock, "_LOCK_ROOT", tmp_path)
    entered = threading.Event()
    release = threading.Event()

    def hold_lock():
        with local_inference_lock.acquire("subtitle-alignment", 1.0):
            entered.set()
            release.wait(timeout=2.0)

    owner = threading.Thread(target=hold_lock)
    owner.start()
    assert entered.wait(timeout=1.0)
    try:
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="subtitle-alignment"):
            with local_inference_lock.acquire("subtitle-alignment", 0.05):
                raise AssertionError("second owner must not enter")
        assert time.monotonic() - started >= 0.04
    finally:
        release.set()
        owner.join(timeout=2.0)


def test_existing_unlocked_lock_file_is_reusable(tmp_path, monkeypatch):
    """A process exit may leave the lock file, which must not become a stale lock."""
    monkeypatch.setattr(local_inference_lock, "_LOCK_ROOT", tmp_path)
    (tmp_path / "subtitle-alignment.lock").write_text("old owner", encoding="utf-8")

    with local_inference_lock.acquire("subtitle-alignment", 0.2):
        assert (tmp_path / "subtitle-alignment.lock").is_file()
