from pathlib import Path
from unittest.mock import patch

import pytest

from app.models.schema import VideoParams
from app.services import fast_video, fast_video_pipeline
from app.services.segment_timeline import SegmentInterval, SegmentTimeline


def _timeline(count: int = 3) -> SegmentTimeline:
    return SegmentTimeline(
        version=1,
        audio_sha256="audio",
        script_sha256="script",
        audio_duration=float(count),
        alignment_strategy="test",
        coverage=1.0,
        segments=tuple(
            SegmentInterval(i, f"镜头{i}", f"文案{i}", i - 1, i, ())
            for i in range(1, count + 1)
        ),
        captions=(),
    )


def _media(duration: float = 1.0) -> fast_video.MediaInfo:
    return fast_video.MediaInfo("h264", 1080, 1920, 30.0, duration, "yuv420p", "1/15360")


@pytest.mark.parametrize("error", [PermissionError(), FileNotFoundError()])
def test_blocked_ffprobe_uses_libav(error):
    with patch.object(fast_video.subprocess, "run", side_effect=error), patch.object(
        fast_video, "_probe_with_pyav", side_effect=[_media(), True]
    ) as fallback:
        assert fast_video.probe_media("clip.mp4") == _media()
        fallback.assert_called_with("clip.mp4", audio_only=False, timeout=15)
        assert fast_video.has_audio_stream("clip.mp4")
        fallback.assert_called_with("clip.mp4", audio_only=True, timeout=15)


def test_invalid_media_does_not_trigger_probe_fallback():
    with patch.object(fast_video, "_run") as run, patch.object(
        fast_video, "_probe_with_pyav"
    ) as fallback:
        run.return_value.returncode = 1
        run.return_value.stderr = "invalid input"
        with pytest.raises(fast_video.FastVideoUnavailable, match="invalid input"):
            fast_video.probe_media("invalid.mp4")
        fallback.assert_not_called()


def test_checkpoint_persists_named_current_total_and_resume_flag():
    calls = []

    fast_video_pipeline._checkpoint(
        lambda **payload: calls.append(payload),
        stage="segments",
        state={"segments": []},
        progress=61,
        current=2,
        total=5,
        resumed=True,
    )

    detail = calls[0]["artifacts"]["progress_detail"]
    assert detail == {
        "stage": "segments",
        "current": 2,
        "total": 5,
        "resumed": True,
    }


def test_pause_after_segment_reuses_completed_segments_on_resume(tmp_path):
    params = VideoParams(
        video_subject="resume",
        video_generation_mode="balanced",
        video_aspect="9:16",
    )
    materials = []
    for name in ("a.png", "b.png", "c.png"):
        path = tmp_path / name
        path.write_bytes(name.encode())
        materials.append(str(path))
    created: dict[str, fast_video.SegmentArtifact] = {}
    render_calls: list[str] = []
    checkpoints: list[dict] = []

    def load_valid(spec, output):
        return created.get(output)

    def render(spec, output):
        render_calls.append(spec.source_path)
        artifact = fast_video.SegmentArtifact(output, fast_video.segment_fingerprint(spec), _media(spec.duration))
        created[output] = artifact
        Path(output).touch()
        return artifact

    class PauseNow(RuntimeError):
        pass

    def pause_after_two(**payload):
        checkpoints.append(payload)
        detail = payload["artifacts"]["progress_detail"]
        if detail["stage"] == "segments" and detail["current"] == 2:
            raise PauseNow

    capabilities = fast_video.FastVideoCapabilities(
        ffmpeg="ffmpeg", ffprobe="ffprobe", has_subtitles=True, has_ass=True,
        encoders=frozenset({"libx264"}),
    )
    common = (
        patch.object(fast_video_pipeline.utils, "task_dir", return_value=str(tmp_path)),
        patch.object(fast_video_pipeline.fast_video, "detect_capabilities", return_value=capabilities),
        patch.object(fast_video_pipeline.fast_video, "verify_encoder", return_value=True),
        patch.object(fast_video_pipeline.fast_video, "load_valid_segment", side_effect=load_valid),
        patch.object(fast_video_pipeline.fast_video, "render_image_segment", side_effect=render),
    )
    for manager in common:
        manager.start()
    try:
        with pytest.raises(PauseNow):
            fast_video_pipeline._run_balanced_pipeline_locked(
                "task", params, materials, _timeline(),
                "voice.mp3", "", resume_artifacts={}, checkpoint=pause_after_two,
            )
        saved = checkpoints[-1]["artifacts"]["balanced_video"]
        assert render_calls == materials[:2]

        with (
            patch.object(fast_video_pipeline.fast_video, "concat_segments_copy", return_value=_media(3.0)),
            patch.object(fast_video_pipeline.fast_video, "compose_final_video", return_value=_media(3.0)),
        ):
            fast_video_pipeline._run_balanced_pipeline_locked(
                "task", params, materials, _timeline(),
                "voice.mp3", "", resume_artifacts={"balanced_video": saved},
                checkpoint=lambda **payload: checkpoints.append(payload),
            )
    finally:
        for manager in reversed(common):
            manager.stop()

    assert render_calls == materials
    segment_details = [
        item["artifacts"]["progress_detail"] for item in checkpoints
        if item["artifacts"]["progress_detail"]["stage"] == "segments"
    ]
    assert all(item["resumed"] is True for item in segment_details[-3:])
    assert checkpoints[-1]["artifacts"]["progress_detail"]["resumed"] is True
    resumed_run = checkpoints[2:]
    assert [item["progress"] for item in resumed_run] == sorted(item["progress"] for item in resumed_run)


def test_style_change_reuses_segments_and_material_change_rebuilds_only_one(tmp_path):
    source_a = tmp_path / "a.png"
    source_b = tmp_path / "b.png"
    replacement_b = tmp_path / "b-new.png"
    for path in (source_a, source_b, replacement_b):
        path.write_bytes(path.name.encode())
    created: dict[str, fast_video.SegmentArtifact] = {}
    rendered: list[str] = []
    composed_styles: list[int] = []
    checkpoints: list[dict] = []

    def render(spec, output):
        rendered.append(spec.source_path)
        artifact = fast_video.SegmentArtifact(output, fast_video.segment_fingerprint(spec), _media(spec.duration))
        created[output] = artifact
        Path(output).touch()
        return artifact

    def compose(*_args, style, **_kwargs):
        composed_styles.append(style.font_size)
        return _media(2.0)

    capabilities = fast_video.FastVideoCapabilities(
        "ffmpeg", "ffprobe", True, True, frozenset({"libx264"})
    )
    base = VideoParams(video_subject="invalidate", video_generation_mode="balanced", font_size=50)
    changed_style = base.model_copy(update={"font_size": 72})
    prior = {}
    with (
        patch.object(fast_video_pipeline.utils, "task_dir", return_value=str(tmp_path)),
        patch.object(fast_video_pipeline.fast_video, "detect_capabilities", return_value=capabilities),
        patch.object(fast_video_pipeline.fast_video, "verify_encoder", return_value=True),
        patch.object(fast_video_pipeline.fast_video, "load_valid_segment", side_effect=lambda _spec, output: created.get(output)),
        patch.object(fast_video_pipeline.fast_video, "render_image_segment", side_effect=render),
        patch.object(fast_video_pipeline.fast_video, "concat_segments_copy", return_value=_media(2.0)),
        patch.object(fast_video_pipeline.fast_video, "compose_final_video", side_effect=compose),
    ):
        for params, materials in (
            (base, [str(source_a), str(source_b)]),
            (changed_style, [str(source_a), str(source_b)]),
            (changed_style, [str(source_a), str(replacement_b)]),
        ):
            checkpoints.clear()
            fast_video_pipeline._run_balanced_pipeline_locked(
                "task", params, materials, _timeline(2), "same-voice.mp3", "same.srt",
                resume_artifacts=prior, checkpoint=lambda **payload: checkpoints.append(payload),
            )
            prior = checkpoints[-1]["artifacts"]

    assert rendered == [str(source_a), str(source_b), str(replacement_b)]
    assert composed_styles == [50, 72, 72]


def test_pipeline_passes_selected_zoom_strength_into_segment_signature(tmp_path):
    source = tmp_path / "shot.png"
    source.write_bytes(b"image")
    captured_specs = []
    checkpoints = []
    capabilities = fast_video.FastVideoCapabilities(
        "ffmpeg", "ffprobe", True, True, frozenset({"libx264"})
    )
    params = VideoParams(
        video_subject="strong zoom",
        video_generation_mode="balanced",
        image_zoom_strength="strong",
    )

    def render(spec, output):
        captured_specs.append(spec)
        Path(output).touch()
        return fast_video.SegmentArtifact(
            output, fast_video.segment_fingerprint(spec), _media(spec.duration)
        )

    with (
        patch.object(fast_video_pipeline.utils, "task_dir", return_value=str(tmp_path)),
        patch.object(fast_video_pipeline.fast_video, "detect_capabilities", return_value=capabilities),
        patch.object(fast_video_pipeline.fast_video, "verify_encoder", return_value=True),
        patch.object(fast_video_pipeline.fast_video, "load_valid_segment", return_value=None),
        patch.object(fast_video_pipeline.fast_video, "render_image_segment", side_effect=render),
        patch.object(fast_video_pipeline.fast_video, "concat_segments_copy", return_value=_media()),
        patch.object(fast_video_pipeline.fast_video, "compose_final_video", return_value=_media()),
    ):
        fast_video_pipeline._run_balanced_pipeline_locked(
            "task", params, [str(source)], _timeline(1), "voice.mp3", "",
            resume_artifacts={}, checkpoint=lambda **payload: checkpoints.append(payload),
        )

    assert captured_specs[0].zoom_strength == "strong"
