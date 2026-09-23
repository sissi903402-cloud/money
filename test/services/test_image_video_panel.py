"""Standalone UI contracts; queued workers never execute in these tests."""

import base64
from datetime import datetime, timezone
from io import BytesIO
from uuid import UUID, uuid4

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from app.config import config
from app.services import image_video, image_video_task


APP = "from webui.image_video_panel import render_image_video_panel\nrender_image_video_panel()"


@pytest.fixture
def panel_env(tmp_path, monkeypatch):
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    monkeypatch.setitem(config.app, "grok_video_api_key", "sk-panel-secret")
    queued = []

    class Queue:
        def add_task(self, function, *args, **kwargs):
            queued.append((function, args, kwargs))

    monkeypatch.setattr(image_video_task, "_task_manager", Queue())

    def network_forbidden(*args, **kwargs):
        pytest.fail("Panel tests must never use the network")

    monkeypatch.setattr("requests.sessions.Session.request", network_forbidden)
    return tmp_path, queued


def start():
    app = AppTest.from_string(APP, default_timeout=30).run()
    assert not app.exception
    return app


def row_ids(app):
    return [
        widget.key.removeprefix("image_video_prompt_")
        for widget in app.text_area
        if widget.key.startswith("image_video_prompt_")
    ]


def upload_bytes(color="white"):
    payload = BytesIO()
    Image.new("RGB", (16, 9), color).save(payload, format="PNG")
    return payload.getvalue()


def fill_row(app, row_id, prompt="云朵缓缓移动"):
    app.file_uploader(key=f"image_video_upload_{row_id}").set_value(
        ("frame.png", upload_bytes(), "image/png")
    ).run()
    app.text_area(key=f"image_video_prompt_{row_id}").set_value(prompt).run()
    assert not app.exception


def confirm(app):
    app.checkbox(key="image_video_transfer_confirmed").check().run()
    app.checkbox(key="image_video_charge_confirmed").check().run()


def test_rows_keep_images_prompts_and_uuid_through_add_move_delete(panel_env):
    """Index-based widget keys would move one row's inputs onto another row."""
    app = start()
    first = row_ids(app)[0]
    UUID(first)
    fill_row(app, first, "第一张")
    app.button(key="image_video_add_row").click().run()
    second = row_ids(app)[1]
    UUID(second)
    fill_row(app, second, "第二张")
    app.button(key=f"image_video_up_{second}").click().run()
    assert row_ids(app) == [second, first]
    assert [
        item.value
        for item in app.text_area
        if item.key.startswith("image_video_prompt_")
    ] == ["第二张", "第一张"]
    assert app.file_uploader(key=f"image_video_upload_{first}").value.getvalue() == upload_bytes()
    app.button(key=f"image_video_delete_{second}").click().run()
    assert row_ids(app) == [first]
    assert app.text_area(key=f"image_video_prompt_{first}").value == "第一张"
    assert all(
        key.startswith(("image_video_", "ai_video_"))
        for key in app.session_state.filtered_state
    )
    assert not app.exception


def test_bulk_prompt_lines_create_ordered_segment_rows(panel_env):
    """Bulk prompts should create one editable segment row per non-empty line."""
    app = start()

    app.text_area(key="ai_video_bulk_prompts").set_value(
        "镜头一\n\n镜头二\n镜头三"
    ).run()

    ids = row_ids(app)
    assert len(ids) == 3
    assert app.text_area(key=f"image_video_prompt_{ids[0]}").value == "镜头一"
    assert app.text_area(key=f"image_video_prompt_{ids[1]}").value == "镜头二"
    assert app.text_area(key=f"image_video_prompt_{ids[2]}").value == "镜头三"
    assert not app.exception


def test_submission_requires_both_confirmations_and_persists_safe_ordered_snapshot(panel_env):
    """Missing either consent must prevent any worker or batch reservation."""
    root, queued = panel_env
    app = start()
    first = row_ids(app)[0]
    fill_row(app, first, "第一张")
    assert app.button(key="image_video_submit").disabled
    app.checkbox(key="image_video_transfer_confirmed").check().run()
    assert app.button(key="image_video_submit").disabled
    app.checkbox(key="image_video_transfer_confirmed").uncheck().run()
    app.checkbox(key="image_video_charge_confirmed").check().run()
    assert app.button(key="image_video_submit").disabled
    assert not queued
    assert not list(root.rglob("batch.json"))
    app.button(key="image_video_add_row").click().run()
    second = row_ids(app)[1]
    fill_row(app, second, "第二张")
    app.button(key=f"image_video_up_{second}").click().run()
    confirm(app)
    app.button(key="image_video_submit").click().run()
    assert not app.exception
    assert len(queued) == 1
    _, args, kwargs = queued[0]
    assert args == ()
    assert list(kwargs) == ["batch_id"]
    batch = image_video.load_batch(kwargs["batch_id"])
    UUID(batch.id)
    assert [item.id for item in batch.items] == [second, first]
    assert [item.prompt for item in batch.items] == ["第二张", "第一张"]
    assert batch.confirmation_signature == image_video.batch_input_signature(batch)
    persisted = (image_video.batch_directory(batch.id) / "batch.json").read_text(encoding="utf-8")
    assert "sk-panel-secret" not in persisted
    assert "base64" not in persisted
    assert base64.b64encode(upload_bytes()).decode() not in persisted
    assert str(root) not in persisted
    assert all(item.input_path.startswith("inputs/") for item in batch.items)
    assert not app.checkbox(key="image_video_charge_confirmed").value
    app.run()
    assert len(queued) == 1


@pytest.mark.parametrize("change", ["prompt", "duration", "resolution", "image", "add", "move", "delete"])
def test_input_changes_clear_both_confirmations(panel_env, change):
    """Consent must apply to the exact inputs, including ordering and image bytes."""
    app = start()
    first = row_ids(app)[0]
    fill_row(app, first)
    app.button(key="image_video_add_row").click().run()
    second = row_ids(app)[1]
    fill_row(app, second)
    confirm(app)
    if change == "prompt":
        app.text_area(key=f"image_video_prompt_{first}").set_value("新的运动").run()
    elif change == "duration":
        app.number_input(key=f"image_video_duration_{first}").set_value(15).run()
    elif change == "resolution":
        app.selectbox(key="image_video_resolution").select("480p").run()
    elif change == "image":
        app.file_uploader(key=f"image_video_upload_{first}").set_value(
            ("frame.png", upload_bytes("blue"), "image/png")
        ).run()
    elif change == "add":
        app.button(key="image_video_add_row").click().run()
    elif change == "move":
        app.button(key=f"image_video_up_{second}").click().run()
    else:
        app.button(key=f"image_video_delete_{second}").click().run()
    assert not app.exception
    assert not app.checkbox(key="image_video_transfer_confirmed").value
    assert not app.checkbox(key="image_video_charge_confirmed").value
    assert app.button(key="image_video_submit").disabled
    assert not panel_env[1]


def test_all_local_errors_are_visible_and_no_batch_is_submitted(panel_env, monkeypatch):
    """One bad upload must not hide another row's missing prompt or API key."""
    monkeypatch.setattr(image_video.grok, "is_enabled", lambda: False)
    app = start()
    first = row_ids(app)[0]
    app.file_uploader(key=f"image_video_upload_{first}").set_value(
        ("broken.png", b"broken image", "image/png")
    ).run()
    app.button(key="image_video_add_row").click().run()
    confirm(app)
    app.button(key="image_video_submit").click().run()
    assert not app.exception
    errors = "\n".join(message.value for message in app.error)
    assert "第 1 行" in errors and "第 2 行" in errors
    assert "提示词" in errors and "图片" in errors and "API" in errors
    assert not panel_env[1]
    assert not list(panel_env[0].rglob("batch.json"))


def test_active_batch_reloads_disk_and_offers_local_video_and_zip(panel_env):
    """Worker progress must render from disk without resubmission or remote playback."""
    app = start()
    fill_row(app, row_ids(app)[0])
    confirm(app)
    app.button(key="image_video_submit").click().run()
    batch_id = panel_env[1][0][2]["batch_id"]
    batch = image_video.load_batch(batch_id)
    batch.status = image_video.ImageVideoBatchStatus.completed
    item = batch.items[0]
    item.status = image_video.ImageVideoItemStatus.succeeded
    item.remote_task_id = "remote-123"
    item.output_path = f"outputs/{item.id}.mp4"
    output = image_video.batch_directory(batch_id) / item.output_path
    output.parent.mkdir()
    output.write_bytes(b"local-video-test-payload")
    image_video.save_batch(batch)
    app.button(key="image_video_refresh").click().run()
    assert not app.exception
    assert len(app.get("video")) == 1
    assert len(app.get("download_button")) == 2
    assert any("remote-123" in element.value for element in app.text)
    assert (image_video.batch_directory(batch_id) / "image-video-results.zip").is_file()
    assert len(panel_env[1]) == 1


def test_previous_batch_stays_selectable_after_submitting_another_batch(panel_env):
    """Submitting B must not strand A's running state or later output files."""
    app = start()
    row_id = row_ids(app)[0]
    fill_row(app, row_id, "批次 A")
    confirm(app)
    app.button(key="image_video_submit").click().run()
    first_id = panel_env[1][0][2]["batch_id"]
    first = image_video.load_batch(first_id)
    first.status = image_video.ImageVideoBatchStatus.running
    image_video.save_batch(first)
    app.text_area(key=f"image_video_prompt_{row_id}").set_value("批次 B").run()
    confirm(app)
    app.button(key="image_video_submit").click().run()
    second_id = panel_env[1][1][2]["batch_id"]
    assert not app.exception
    assert app.selectbox(key="image_video_active_batch_id").value == second_id
    history = app.session_state["image_video_batch_ids"]
    assert history == [first_id, second_id]
    assert all(str(UUID(batch_id)) == batch_id for batch_id in history)

    app.selectbox(key="image_video_active_batch_id").select(first_id).run()
    assert any("正在生成" in element.value for element in app.markdown)
    first.status = image_video.ImageVideoBatchStatus.completed
    first.items[0].status = image_video.ImageVideoItemStatus.succeeded
    first.items[0].output_path = f"outputs/{row_id}.mp4"
    output = image_video.batch_directory(first_id) / first.items[0].output_path
    output.parent.mkdir()
    output.write_bytes(b"batch-a-local-video")
    image_video.save_batch(first)
    app.button(key="image_video_refresh").click().run()
    assert not app.exception
    assert len(app.get("video")) == 1
    assert len(app.get("download_button")) == 2
    assert app.session_state["image_video_active_batch_id"] == first_id
    app.selectbox(key="image_video_active_batch_id").select(second_id).run()
    assert not app.get("video")
    assert len(panel_env[1]) == 2


def test_dispatch_warning_belongs_only_to_its_failed_batch(panel_env, monkeypatch):
    """A queue error for A must not label successfully queued B as uncertain."""
    working_manager = image_video_task._task_manager

    class FailFirstQueue:
        failed = False

        def add_task(self, function, *args, **kwargs):
            if not self.failed:
                self.failed = True
                raise RuntimeError("private queue diagnostic")
            working_manager.add_task(function, *args, **kwargs)

    monkeypatch.setattr(image_video_task, "_task_manager", FailFirstQueue())
    app = start()
    row_id = row_ids(app)[0]
    fill_row(app, row_id)
    confirm(app)
    app.button(key="image_video_submit").click().run()
    failed_id = app.session_state["image_video_active_batch_id"]
    assert any("任务提交状态无法确认" in warning.value for warning in app.warning)
    assert not panel_env[1]

    app.text_area(key=f"image_video_prompt_{row_id}").set_value("另一个批次").run()
    confirm(app)
    app.button(key="image_video_submit").click().run()
    successful_id = panel_env[1][0][2]["batch_id"]
    assert not app.exception
    assert app.session_state["image_video_active_batch_id"] == successful_id
    assert not app.warning
    app.selectbox(key="image_video_active_batch_id").select(failed_id).run()
    assert any("任务提交状态无法确认" in warning.value for warning in app.warning)
    app.selectbox(key="image_video_active_batch_id").select(successful_id).run()
    assert not app.warning
    assert len(panel_env[1]) == 1


def test_fresh_session_restores_persisted_progress_and_results(panel_env):
    """A browser reload must recover saved batches without previous session keys."""
    completed_id, running_id = str(uuid4()), str(uuid4())
    completed_row = image_video.save_uploaded_image(
        batch_id=completed_id, row_id=str(uuid4()), original_name="saved.png",
        payload=upload_bytes(),
    )
    completed_row.status = image_video.ImageVideoItemStatus.succeeded
    completed_row.output_path = f"outputs/{completed_row.id}.mp4"
    output = image_video.batch_directory(completed_id) / completed_row.output_path
    output.parent.mkdir()
    output.write_bytes(b"persisted-local-video")
    image_video.save_batch(image_video.ImageVideoBatch(
        id=completed_id, created_at=datetime(2026, 9, 14, tzinfo=timezone.utc),
        status=image_video.ImageVideoBatchStatus.completed, items=[completed_row],
    ))
    running_row = image_video.save_uploaded_image(
        batch_id=running_id, row_id=str(uuid4()), original_name="running.png",
        payload=upload_bytes(),
    )
    running_row.status = image_video.ImageVideoItemStatus.polling
    running_row.remote_task_id = "already-paid-123"
    image_video.save_batch(image_video.ImageVideoBatch(
        id=running_id, created_at=datetime(2026, 9, 15, tzinfo=timezone.utc),
        status=image_video.ImageVideoBatchStatus.running, items=[running_row],
    ))
    # Invalid state adjacent to good batches must not hide the recoverable ones.
    malformed = panel_env[0] / str(uuid4()) / "image-video" / "batch.json"
    malformed.parent.mkdir(parents=True)
    malformed.write_text("not json", encoding="utf-8")
    app = AppTest.from_string(APP, default_timeout=30)
    assert not app.session_state.filtered_state
    app.run()
    assert not app.exception
    selector = app.selectbox(key="image_video_active_batch_id")
    assert selector.options == [running_id, completed_id]
    assert selector.value == running_id
    assert any("already-paid-123" in element.value for element in app.text)
    assert any("正在生成" in element.value for element in app.markdown)
    selector.select(completed_id).run()
    assert len(app.get("video")) == 1
    assert len(app.get("download_button")) == 2
    app.button(key="image_video_refresh").click().run()
    assert app.session_state["image_video_active_batch_id"] == completed_id
    assert app.session_state["image_video_batch_ids"] == [running_id, completed_id]
    assert not panel_env[1]
