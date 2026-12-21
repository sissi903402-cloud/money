from unittest.mock import patch

from app.models import const
from app.models.schema import VideoParams
from app.services import webui_task


def test_submission_persists_requested_mode_in_task_state():
    params = VideoParams(
        video_subject="提交模式",
        video_source="local",
        video_generation_mode="balanced",
    )
    with (
        patch.object(webui_task.task_artifacts, "write_task_request", return_value="request.json"),
        patch.object(webui_task.sm.state, "update_task") as update_task,
        patch.object(webui_task._task_manager, "add_task"),
    ):
        webui_task.submit_generation("task-1", params)

    update_task.assert_called_once()
    assert update_task.call_args.kwargs["state"] == const.TASK_STATE_PROCESSING
    assert update_task.call_args.kwargs["generation_mode_requested"] == "balanced"
    assert update_task.call_args.kwargs["generation_mode_actual"] is None
    assert update_task.call_args.kwargs["generation_block_reason"] is None


def test_generation_mode_block_is_not_converted_to_failure_by_worker():
    params = VideoParams(video_subject="阻断", video_generation_mode="balanced")
    blocked_snapshot = {
        "state": const.TASK_STATE_GENERATION_BLOCKED,
        "generation_mode_requested": "balanced",
        "generation_block_reason": "ffmpeg_missing",
    }
    with (
        patch.object(webui_task.tm, "start", side_effect=webui_task.tm.GenerationModeBlocked("ffmpeg_missing")),
        patch.object(webui_task.sm.state, "get_task", return_value=blocked_snapshot),
        patch.object(webui_task.sm.state, "update_task") as update_task,
        patch.object(webui_task.config, "runtime_config_lock") as lock,
    ):
        lock.return_value.__enter__.return_value = None
        lock.return_value.__exit__.return_value = False
        result = webui_task._run_generation("task-1", params, capture_logs=False)

    assert result == blocked_snapshot
    update_task.assert_not_called()


def test_resume_restores_persisted_fine_progress_when_runtime_state_is_missing():
    params = VideoParams(video_subject="恢复进度", video_source="local")
    checkpoint = {
        "stage": const.PIPELINE_STAGE_SEGMENTS,
        "artifacts": {
            "progress_detail": {
                "stage": const.PIPELINE_STAGE_SEGMENTS,
                "current": 7,
                "total": 12,
                "resumed": True,
            }
        },
    }
    with (
        patch.object(webui_task.sm.state, "get_task", return_value=None),
        patch.object(webui_task.sm.state, "update_task") as update_task,
        patch.object(webui_task.task_artifacts, "read_task_request", return_value={"params": params}),
        patch.object(webui_task.task_artifacts, "read_pipeline_checkpoint", return_value=checkpoint),
        patch.object(webui_task, "submit_generation") as submit,
    ):
        webui_task.resume_generation("task-progress")

    fields = update_task.call_args.kwargs
    assert fields["progress_current"] == 7
    assert fields["progress_total"] == 12
    assert fields["progress_resumed"] is True
    submit.assert_called_once()


def test_resume_marks_existing_runtime_progress_as_resumed():
    params = VideoParams(video_subject="恢复任务", video_source="local")
    with (
        patch.object(webui_task.sm.state, "get_task", return_value={"state": const.TASK_STATE_PAUSED}),
        patch.object(webui_task.sm.state, "patch_task") as patch_task,
        patch.object(webui_task._task_manager, "add_task"),
    ):
        webui_task.submit_generation(
            "task-existing",
            params,
            resume_from_checkpoint=True,
            persist_request=False,
        )

    assert patch_task.call_args.kwargs["progress_resumed"] is True
