from io import BytesIO

import pytest
from PIL import Image

from app.models.image_video import ImageVideoBatch
from app.services import image_video
from app.services import image_video_task


class ImmediateManager:
    """Task-manager double that records the exact worker payload."""

    def add_task(self, func, *args, **kwargs):
        self.func = func
        self.args = args
        self.kwargs = kwargs


@pytest.fixture
def draft_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    payload = BytesIO()
    Image.new("RGB", (1, 1), "white").save(payload, format="PNG")
    item = image_video.save_uploaded_image(
        batch_id="batch-a",
        row_id="row-a",
        original_name="frame.png",
        payload=payload.getvalue(),
    )
    batch = ImageVideoBatch(id="batch-a", items=[item])
    image_video.save_batch(batch)
    return batch


def test_submit_passes_only_batch_id_to_worker(monkeypatch):
    """Accidentally queueing a batch object could retain sensitive user data."""
    manager = ImmediateManager()
    monkeypatch.setattr(image_video_task, "_task_manager", manager)

    image_video_task.submit_batch("batch-a")

    assert manager.kwargs == {"batch_id": "batch-a"}


def test_get_batch_loads_the_persisted_batch(draft_batch):
    """Readers receive the portable state from disk, not worker-local memory."""
    result = image_video_task.get_batch(draft_batch.id)

    assert result == draft_batch


@pytest.mark.parametrize(
    "message, token",
    [
        ("Authorization: Bearer sk-live-colon-token", "sk-live-colon-token"),
        ("AUTHORIZATION = bearer sk-live-equals-token", "sk-live-equals-token"),
    ],
)
def test_batch_logs_redact_the_full_bearer_credential(message, token):
    """A bearer token after whitespace must never survive in readable task logs."""
    batch_id = f"log-redaction-{token}"
    with image_video_task._batch_logs_lock:
        image_video_task._batch_logs.pop(batch_id, None)

    image_video_task._append_batch_log(batch_id, message)

    assert token not in "\n".join(image_video_task.get_batch_logs(batch_id))


def test_unexpected_worker_error_persists_safe_failed_state(monkeypatch, draft_batch):
    """Raw provider exceptions must not be written into resumable batch state."""
    def fail(_batch_id):
        raise RuntimeError("secret")

    monkeypatch.setattr(image_video_task.image_video, "run_batch", fail)

    result = image_video_task._run_batch(draft_batch.id)

    assert result.status.value == "failed"
    assert result.items[0].error is not None
    assert "secret" not in result.items[0].error
    assert image_video.load_batch(draft_batch.id) == result
