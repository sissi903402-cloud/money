from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.models import const
from app.models.schema import VideoParams
from app.services import fast_video, task


def _balanced_params(**updates):
    values = {
        "video_subject": "模式锁定",
        "video_source": "local",
        "video_generation_mode": "balanced",
        "video_count": 1,
        "bgm_type": "none",
        "bgm_volume": 0,
        "subtitle_enabled": True,
        "text_background_color": False,
        "rounded_subtitle_background": False,
    }
    values.update(updates)
    return VideoParams(**values)


def _timeline():
    return SimpleNamespace(
        alignment_strategy="asr_forced_alignment",
        segments=(SimpleNamespace(index=1, start=0.0, end=1.0),),
    )


def test_static_balanced_preflight_accepts_rounded_subtitle_background():
    params = _balanced_params(
        text_background_color="#000000",
        rounded_subtitle_background=True,
    )

    eligible, reason = task.balanced_static_preflight(params, ["one.jpg"])

    assert eligible is True
    assert reason == "eligible"


def test_block_generation_mode_persists_recoverable_state():
    with (
        patch.object(task.task_artifacts, "read_pipeline_checkpoint", side_effect=FileNotFoundError),
        patch.object(task.task_artifacts, "write_pipeline_checkpoint") as write_checkpoint,
        patch.object(task.sm.state, "patch_task") as patch_task,
    ):
        with pytest.raises(task.GenerationModeBlocked) as blocked:
            task.block_generation_mode(
                "task-1",
                reason_code="transition_unsupported",
                stage=const.PIPELINE_STAGE_TIMELINE,
                progress=45,
            )

    assert blocked.value.reason_code == "transition_unsupported"
    write_checkpoint.assert_called_once()
    patch_task.assert_called_once_with(
        "task-1",
        state=const.TASK_STATE_GENERATION_BLOCKED,
        progress=45,
        pipeline_stage=const.PIPELINE_STAGE_TIMELINE,
        generation_mode_requested="balanced",
        generation_mode_actual=None,
        generation_block_reason="transition_unsupported",
        action_required="confirm_generation_mode",
        pause_requested=False,
    )


def test_task_start_does_not_convert_mode_block_to_failure():
    params = _balanced_params()
    with (
        patch.object(
            task,
            "_run_pipeline",
            side_effect=task.GenerationModeBlocked("ffmpeg_missing"),
        ),
        patch.object(task, "_mark_task_failed") as mark_failed,
    ):
        with pytest.raises(task.GenerationModeBlocked):
            task.start("task-1", params)

    mark_failed.assert_not_called()


def test_balanced_ineligibility_never_calls_compatibility_renderer():
    params = _balanced_params()
    with (
        patch.object(task, "is_balanced_pipeline_eligible", return_value=(False, "precise_timeline_missing")),
        patch.object(task, "block_generation_mode", side_effect=task.GenerationModeBlocked("precise_timeline_missing")),
        patch.object(task.video, "combine_videos_with_timeline") as compatibility,
    ):
        with pytest.raises(task.GenerationModeBlocked):
            task.generate_final_videos(
                "task-1",
                params,
                ["one.jpg"],
                "audio.mp3",
                "subtitle.srt",
                1.0,
                segment_timeline=_timeline(),
            )

    compatibility.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [
        fast_video.FastVideoUnavailable("ffmpeg_missing"),
        fast_video.FastVideoEncodeError("segment", "failed", reason_code="encode_failed"),
    ],
)
def test_balanced_pipeline_failure_blocks_without_moviepy_fallback(failure):
    params = _balanced_params()
    with (
        patch.object(task, "is_balanced_pipeline_eligible", return_value=(True, "eligible")),
        patch.object(task.fast_video_pipeline, "run_balanced_pipeline", side_effect=failure),
        patch.object(task, "block_generation_mode", side_effect=task.GenerationModeBlocked(failure.reason_code)) as block,
        patch.object(task.video, "combine_videos_with_timeline") as compatibility,
        patch.object(task.sm.state, "patch_task"),
    ):
        with pytest.raises(task.GenerationModeBlocked):
            task.generate_final_videos(
                "task-1",
                params,
                ["one.jpg"],
                "audio.mp3",
                "subtitle.srt",
                1.0,
                segment_timeline=_timeline(),
            )

    block.assert_called_once()
    compatibility.assert_not_called()


def test_nvenc_to_libx264_stays_in_balanced_mode_and_reports_encoder():
    params = _balanced_params()
    result = SimpleNamespace(
        final_video="final.mp4",
        combined_video="combined.mp4",
        codec="libx264",
        warnings=("nvenc_runtime_failure",),
    )
    with (
        patch.object(task, "is_balanced_pipeline_eligible", return_value=(True, "eligible")),
        patch.object(task.fast_video_pipeline, "run_balanced_pipeline", return_value=result),
        patch.object(task.sm.state, "patch_task") as patch_task,
    ):
        videos, combined, warnings = task.generate_final_videos(
            "task-1",
            params,
            ["one.jpg"],
            "audio.mp3",
            "subtitle.srt",
            1.0,
            segment_timeline=_timeline(),
        )

    assert videos == ["final.mp4"]
    assert combined == ["combined.mp4"]
    assert warnings == [{"code": "balanced_notice", "reason": "nvenc_runtime_failure"}]
    assert any(
        call.kwargs.get("generation_mode_actual") == "balanced"
        and call.kwargs.get("generation_encoder_actual") == "libx264"
        for call in patch_task.call_args_list
    )
