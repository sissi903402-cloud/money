from pathlib import Path
from unittest.mock import patch

import pytest

from app.models import const
from app.models.schema import VideoParams
from app.services import task_artifacts, webui_task


def _write_request(root: Path, mode="balanced"):
    params = VideoParams(
        video_subject="恢复模式",
        video_source="local",
        video_generation_mode=mode,
    )
    with patch.object(task_artifacts.utils, "task_dir", return_value=str(root)):
        task_artifacts.write_task_request("task-1", params)


def test_mode_change_requires_explicit_confirmation(tmp_path):
    _write_request(tmp_path, "balanced")
    snapshot = {
        "state": const.TASK_STATE_GENERATION_BLOCKED,
        "generation_mode_requested": "balanced",
        "generation_block_reason": "precise_timeline_missing",
    }
    with (
        patch.object(task_artifacts.utils, "task_dir", return_value=str(tmp_path)),
        patch.object(webui_task.sm.state, "get_task", return_value=snapshot),
        patch.object(webui_task, "submit_generation") as submit,
    ):
        with pytest.raises(ValueError, match="confirm"):
            webui_task.resume_generation(
                "task-1",
                requested_mode="compatibility",
                confirm_mode_change=False,
            )

        restored = task_artifacts.read_task_request("task-1")

    assert restored["params"].video_generation_mode == "balanced"
    submit.assert_not_called()


def test_confirmed_mode_change_updates_saved_request_before_resume(tmp_path):
    _write_request(tmp_path, "balanced")
    snapshot = {
        "state": const.TASK_STATE_GENERATION_BLOCKED,
        "generation_mode_requested": "balanced",
        "generation_block_reason": "precise_timeline_missing",
    }
    with (
        patch.object(task_artifacts.utils, "task_dir", return_value=str(tmp_path)),
        patch.object(webui_task.sm.state, "get_task", return_value=snapshot),
        patch.object(webui_task.sm.state, "patch_task") as patch_task,
        patch.object(webui_task, "submit_generation") as submit,
    ):
        webui_task.resume_generation(
            "task-1",
            requested_mode="compatibility",
            confirm_mode_change=True,
        )
        restored = task_artifacts.read_task_request("task-1")

    assert restored["params"].video_generation_mode == "compatibility"
    assert submit.call_args.args[1].video_generation_mode == "compatibility"
    assert any(
        call.kwargs.get("generation_mode_requested") == "compatibility"
        and call.kwargs.get("generation_block_reason") is None
        for call in patch_task.call_args_list
    )


def test_ordinary_blocked_resume_preserves_requested_balanced_mode(tmp_path):
    _write_request(tmp_path, "balanced")
    snapshot = {
        "state": const.TASK_STATE_GENERATION_BLOCKED,
        "generation_mode_requested": "balanced",
        "generation_block_reason": "ffmpeg_missing",
    }
    with (
        patch.object(task_artifacts.utils, "task_dir", return_value=str(tmp_path)),
        patch.object(webui_task.sm.state, "get_task", return_value=snapshot),
        patch.object(
            task_artifacts,
            "read_pipeline_checkpoint",
            side_effect=ValueError("corrupt optional checkpoint"),
        ),
        patch.object(webui_task, "submit_generation") as submit,
    ):
        webui_task.resume_generation("task-1")

    assert submit.call_args.args[1].video_generation_mode == "balanced"


def test_retry_estimated_alignment_preserves_mode_and_reaches_worker(tmp_path):
    _write_request(tmp_path, "balanced")
    snapshot = {
        "state": const.TASK_STATE_ALIGNMENT_REQUIRED,
        "generation_mode_requested": "balanced",
    }
    with (
        patch.object(task_artifacts.utils, "task_dir", return_value=str(tmp_path)),
        patch.object(webui_task.sm.state, "get_task", return_value=snapshot),
        patch.object(webui_task, "submit_generation") as submit,
    ):
        webui_task.resume_generation("task-1", retry_estimated_alignment=True)
        restored = task_artifacts.read_task_request("task-1")

    assert restored["params"].video_generation_mode == "balanced"
    assert submit.call_args.args[1].video_generation_mode == "balanced"
    assert submit.call_args.kwargs["retry_estimated_alignment"] is True
