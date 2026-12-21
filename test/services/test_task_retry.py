from pathlib import Path

import pytest

from app.config import config
from app.models.schema import MaterialInfo, VideoParams
from app.services import task_artifacts


@pytest.fixture(autouse=True)
def configured_root(tmp_path):
    original = dict(config.app)
    root = tmp_path / "data"
    root.mkdir()
    config.app["data_root"] = str(root)
    config.app["historical_data_roots"] = []
    try:
        yield root
    finally:
        config.app.clear()
        config.app.update(original)


def _write_local_request(root: Path, *, audio: bool = False):
    task_root = root / "tasks" / "failed-task"
    uploads = task_root / "uploaded-materials"
    uploads.mkdir(parents=True)
    material = uploads / "shot-one.mp4"
    material.write_bytes(b"video")
    audio_path = task_root / "custom-audio.wav"
    if audio:
        audio_path.write_bytes(b"audio")
    params = VideoParams(
        video_subject="retry",
        video_source="local",
        video_materials=[MaterialInfo(provider="local", url=str(material))],
        custom_audio_file=str(audio_path) if audio else "",
    )
    task_artifacts.write_task_request("failed-task", params)
    return task_root, material, audio_path


def test_valid_checkpoint_is_resumed(configured_root):
    from app.services.task_retry import RetryAction, plan_failed_task_retry

    _write_local_request(configured_root)
    task_artifacts.write_pipeline_checkpoint(
        "failed-task",
        stage="script",
        artifacts={"video_script": "saved script"},
    )

    decision = plan_failed_task_retry("failed-task")

    assert decision.action == RetryAction.RESUME
    assert decision.missing_inputs == ()


def test_missing_checkpoint_restarts_with_intact_task_owned_inputs(configured_root):
    from app.services.task_retry import RetryAction, plan_failed_task_retry

    _write_local_request(configured_root, audio=True)

    decision = plan_failed_task_retry("failed-task")

    assert decision.action == RetryAction.RESTART
    assert decision.missing_inputs == ()


def test_missing_inputs_are_named_instead_of_requesting_every_upload(configured_root):
    from app.services.task_retry import RetryAction, plan_failed_task_retry

    _, material, audio = _write_local_request(configured_root, audio=True)
    material.unlink()
    audio.unlink()

    decision = plan_failed_task_retry("failed-task")

    assert decision.action == RetryAction.NEEDS_INPUT
    assert decision.missing_inputs == ("shot-one.mp4", "custom-audio.wav")


def test_path_outside_source_task_is_never_reused(configured_root):
    from app.services.task_retry import RetryAction, plan_failed_task_retry

    task_root = configured_root / "tasks" / "failed-task"
    task_root.mkdir(parents=True)
    outside = configured_root / "outside.mp4"
    outside.write_bytes(b"outside")
    params = VideoParams(
        video_subject="retry",
        video_source="local",
        video_materials=[MaterialInfo(provider="local", url=str(outside))],
    )
    task_artifacts.write_task_request("failed-task", params)

    decision = plan_failed_task_retry("failed-task")

    assert decision.action == RetryAction.NEEDS_INPUT
    assert decision.missing_inputs == ("outside.mp4",)


def test_corrupt_checkpoint_falls_back_to_restart(configured_root):
    from app.services.task_retry import RetryAction, plan_failed_task_retry

    task_root, _, _ = _write_local_request(configured_root)
    (task_root / "pipeline-checkpoint.json").write_text("not json", encoding="utf-8")

    decision = plan_failed_task_retry("failed-task")

    assert decision.action == RetryAction.RESTART

