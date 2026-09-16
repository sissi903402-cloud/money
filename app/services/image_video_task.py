"""Background execution and bounded logs for persisted image-to-video batches."""

import re
import threading
from collections import deque

from loguru import logger

from app.config import config
from app.controllers.manager.memory_manager import InMemoryTaskManager
from app.models.image_video import ImageVideoBatch, ImageVideoBatchStatus, ImageVideoItemStatus
from app.services import image_video
from app.utils.logging_utils import format_log_record


_task_manager = InMemoryTaskManager(
    max_concurrent_tasks=1,
    max_queued_tasks=max(1, int(config.app.get("max_queued_tasks", 100))),
)
_batch_logs: dict[str, deque[str]] = {}
_batch_logs_lock = threading.RLock()
_MAX_LOG_BATCHES = 20
_MAX_LOG_LINES_PER_BATCH = 500
_GENERIC_FAILURE_MESSAGE = "批次处理失败，请检查日志后重试"
_ABSOLUTE_PATH_PATTERN = re.compile(
    r"(?<![\w.])(?:[A-Za-z]:[\\/]|/)[^\s'\"]+"
)
_DATA_URL_PATTERN = re.compile(r"data:[^\s,]+,[^\s]+", re.IGNORECASE)
_BASE64_PATTERN = re.compile(r"(?:[A-Za-z0-9+/]{4}){16,}={0,2}")
_CREDENTIAL_PATTERN = re.compile(
    r"(?i)\b(api[_ -]?key|authorization|bearer|token|secret|password)\b"
    r"\s*(?:=|:)\s*(?:bearer\s+)?[^\s,;]+"
)


def _sanitize_log_message(message: str) -> str:
    """Keep diagnostic text while excluding data that must never be retained."""
    message = _DATA_URL_PATTERN.sub("[redacted image data]", message)
    message = _BASE64_PATTERN.sub("[redacted base64]", message)
    message = _CREDENTIAL_PATTERN.sub(r"\1=[redacted]", message)
    return _ABSOLUTE_PATH_PATTERN.sub("[redacted path]", message)


def _append_batch_log(batch_id: str, message: str) -> None:
    """Store a bounded, sanitized log snapshot for the requested batch."""
    with _batch_logs_lock:
        records = _batch_logs.get(batch_id)
        if records is None:
            if len(_batch_logs) >= _MAX_LOG_BATCHES:
                _batch_logs.pop(next(iter(_batch_logs)), None)
            records = deque(maxlen=_MAX_LOG_LINES_PER_BATCH)
            _batch_logs[batch_id] = records
        records.append(_sanitize_log_message(message).rstrip())


def get_batch_logs(batch_id: str) -> list[str]:
    """Return a stable snapshot of the bounded worker logs for one batch."""
    with _batch_logs_lock:
        return list(_batch_logs.get(batch_id, ()))


def get_batch(batch_id: str) -> ImageVideoBatch:
    """Load the portable state written by the worker."""
    return image_video.load_batch(batch_id)


def _persist_safe_failure(batch_id: str) -> ImageVideoBatch:
    """Replace active row details with a retry-safe terminal failure state."""
    batch = image_video.load_batch(batch_id)
    batch.status = ImageVideoBatchStatus.failed
    for item in batch.items:
        if item.status not in {
            ImageVideoItemStatus.succeeded,
            ImageVideoItemStatus.failed,
            ImageVideoItemStatus.skipped,
        }:
            item.status = ImageVideoItemStatus.failed
            item.error = _GENERIC_FAILURE_MESSAGE
    image_video.save_batch(batch)
    return image_video.load_batch(batch_id)


def _run_batch(batch_id: str) -> ImageVideoBatch:
    """Reload a frozen batch id in a worker and return its final persisted state."""
    log_handler_id = None
    worker_thread_id = threading.get_ident()
    try:
        log_handler_id = logger.add(
            lambda message: _append_batch_log(batch_id, str(message)),
            level="DEBUG",
            format=format_log_record,
            colorize=False,
            filter=lambda record: record["thread"].id == worker_thread_id,
        )
        frozen_batch = image_video.load_batch(batch_id)
        image_video.run_batch(frozen_batch.id)
        return image_video.load_batch(batch_id)
    except Exception:
        # Do not retain exception text: providers may include credentials, URLs,
        # image payloads, or host paths in their diagnostics.
        logger.error("image-video batch worker failed unexpectedly")
        return _persist_safe_failure(batch_id)
    finally:
        if log_handler_id is not None:
            try:
                logger.remove(log_handler_id)
            except ValueError:
                logger.debug("image-video batch log handler already removed")


def submit_batch(batch_id: str) -> None:
    """Queue a batch by id so the worker reloads the confirmed on-disk snapshot."""
    _task_manager.add_task(_run_batch, batch_id=batch_id)
