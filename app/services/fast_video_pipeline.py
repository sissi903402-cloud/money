"""Resumable orchestration for the balanced FFmpeg video path."""

from __future__ import annotations

import time
import math
import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from app.models import const
from app.models.schema import VideoAspect, VideoParams
from app.services import fast_video, video_resource_gate
from app.utils import utils


PIPELINE_STAGE_SEGMENTS = const.PIPELINE_STAGE_SEGMENTS
PIPELINE_STAGE_CONCAT = const.PIPELINE_STAGE_CONCAT
ENCODER_WAIT_TIMEOUT_SECONDS = 3600.0


@dataclass(frozen=True)
class BalancedPipelineResult:
    final_video: str
    combined_video: str
    codec: str
    warnings: tuple[str, ...]


Checkpoint = Callable[..., None]
PrepareBgm = Callable[[str], str]


def _checkpoint(
    callback: Checkpoint,
    *,
    stage: str,
    state: Mapping[str, Any],
    progress: int,
    current: int | None = None,
    total: int | None = None,
    resumed: bool = False,
) -> None:
    detail = {
        "stage": stage,
        "current": int(current or 0),
        "total": int(total or 0),
        "resumed": bool(resumed),
    }
    callback(
        stage=stage,
        artifacts={
            "balanced_video": copy.deepcopy(dict(state)),
            "progress_detail": detail,
        },
        progress=int(progress),
        current=detail["current"],
        total=detail["total"],
        resumed=detail["resumed"],
    )


def _resolution(params: VideoParams) -> tuple[int, int]:
    aspect = getattr(params.video_aspect, "value", params.video_aspect)
    return VideoAspect.to_resolution(aspect)


def _segment_entry(index: int, artifact: fast_video.SegmentArtifact) -> dict[str, Any]:
    return {
        "index": index,
        "fingerprint": artifact.fingerprint,
        "output_path": artifact.output_path,
        "media": asdict(artifact.media),
    }


def _resume_state(resume_artifacts: Mapping[str, Any]) -> Mapping[str, Any]:
    balanced = resume_artifacts.get("balanced_video", resume_artifacts)
    return balanced if isinstance(balanced, Mapping) else {}


def _subtitle_style(params: VideoParams, *, canvas_height: int) -> fast_video.SubtitleStyle:
    background = params.text_background_color
    if background is True:
        background = "#000000"
    if not isinstance(background, str):
        background = ""
    font_name = str(params.font_name or "")
    font_path = Path(font_name)
    if font_name and not font_path.is_file():
        candidate = Path(utils.font_dir()) / font_name
        font_path = candidate if candidate.is_file() else Path("")
    canvas_width, _ = _resolution(params)
    return fast_video.SubtitleStyle(
        font_file=str(font_path) if font_name and font_path.is_file() else "",
        font_size=int(params.font_size),
        color=str(params.text_fore_color or "#FFFFFF"),
        background=background,
        stroke_color=str(params.stroke_color or "#000000"),
        stroke_width=float(params.stroke_width),
        position=str(params.subtitle_position or "bottom"),
        custom_position=float(params.custom_position),
        rounded_background=bool(params.rounded_subtitle_background and background),
        canvas_width=canvas_width,
        canvas_height=canvas_height,
    )


def _valid_concat(
    path: Path, expected_duration: float, *, width: int, height: int
) -> bool:
    if not path.is_file():
        return False
    try:
        media = fast_video.probe_media(str(path))
    except fast_video.FastVideoUnavailable:
        return False
    tolerance = max(0.1, 2 / max(1, media.fps))
    return (
        media.codec == "h264"
        and media.width == width
        and media.height == height
        and math.isclose(media.fps, 30, rel_tol=0.01, abs_tol=0.05)
        and abs(media.duration - expected_duration) <= tolerance
        and fast_video.is_decodable(str(path))
    )


def _frame_aligned_durations(segments, fps: int) -> list[float]:
    return [
        (round(float(segment.end) * fps) - round(float(segment.start) * fps)) / fps
        for segment in segments
    ]


def _can_reuse_concat(
    previous: Mapping[str, Any],
    segment_fingerprints: Sequence[str],
    path: Path,
    *,
    expected_duration: float,
    width: int,
    height: int,
) -> bool:
    return (
        list(previous.get("segment_fingerprints") or []) == list(segment_fingerprints)
        and _valid_concat(
            path, expected_duration, width=width, height=height
        )
    )


def _run_balanced_pipeline_locked(
    task_id: str,
    params: VideoParams,
    material_paths: Sequence[str],
    timeline,
    audio_file: str,
    subtitle_file: str,
    *,
    resume_artifacts: Mapping[str, Any],
    checkpoint: Checkpoint,
    bgm_file: str = "",
    loop_bgm: bool = False,
    prepare_bgm: PrepareBgm | None = None,
) -> BalancedPipelineResult:
    timeline_segments = list(timeline.segments)
    if not timeline_segments or len(material_paths) != len(timeline_segments):
        raise fast_video.FastVideoUnavailable(
            "timeline_material_count_mismatch",
            "balanced rendering requires one material per precise timeline segment",
        )

    capabilities = fast_video.detect_capabilities(utils.get_ffmpeg_binary())
    if subtitle_file and params.subtitle_enabled and not (
        capabilities.has_subtitles or capabilities.has_ass
    ):
        raise fast_video.FastVideoUnavailable("subtitle_filter_unavailable")
    if "libx264" not in capabilities.encoders or not fast_video.verify_encoder(
        "libx264", capabilities
    ):
        raise fast_video.FastVideoUnavailable("cpu_encoder_unavailable")

    previous = _resume_state(resume_artifacts)
    run_resumed = bool(previous)
    warnings: list[str] = []
    previous_codec = previous.get("codec")
    if previous_codec == "libx264":
        selected_codec = "libx264"
    elif "h264_nvenc" in capabilities.encoders and fast_video.verify_encoder(
        "h264_nvenc", capabilities
    ):
        selected_codec = "h264_nvenc"
    else:
        selected_codec = "libx264"
        warnings.append("nvenc_unavailable")

    task_root = Path(utils.task_dir(task_id))
    from app.services import project_speed
    cache = project_speed.ShotCache(task_root)
    render_start = time.monotonic()
    segment_root = task_root / "balanced-segments"
    segment_root.mkdir(parents=True, exist_ok=True)
    width, height = _resolution(params)
    durations = _frame_aligned_durations(timeline_segments, 30)
    expected_duration = sum(durations)
    state: dict[str, Any] = {
        "pipeline_version": fast_video.PIPELINE_VERSION,
        "codec": selected_codec,
        "segments": [],
        "fallback_reason": warnings[-1] if warnings else "",
    }
    total_steps = len(timeline_segments) + 2
    last_progress = 50

    def emit_checkpoint(
        *, stage: str, progress: int, current: int
    ) -> None:
        nonlocal last_progress
        last_progress = max(last_progress, int(progress))
        _checkpoint(
            checkpoint,
            stage=stage,
            state=state,
            progress=last_progress,
            current=current,
            total=total_steps,
            resumed=run_resumed,
        )

    def render_all(codec: str) -> list[fast_video.SegmentArtifact]:
        artifacts: list[fast_video.SegmentArtifact] = []
        state["codec"] = codec
        state["segments"] = []
        for offset, (material_path, interval, duration) in enumerate(
            zip(material_paths, timeline_segments, durations), start=1
        ):
            spec = fast_video.SegmentRenderSpec(
                source_path=str(material_path),
                duration=duration,
                width=width,
                height=height,
                fps=30,
                fit_mode=str(getattr(params.video_fit_mode, "value", params.video_fit_mode)),
                background_mode=params.visual_background_mode,
                position=params.visual_position,
                motion=params.image_motion_mode,
                zoom_strength=params.image_zoom_strength,
                codec=codec,
            )
            fingerprint = fast_video.segment_fingerprint(spec)
            output = segment_root / f"{offset:04d}-{fingerprint[:16]}.mp4"
            artifact = fast_video.load_valid_segment(spec, str(output))
            if artifact is None:
                key = cache.key(spec)
                artifact = cache.restore(key, spec, output, fingerprint)
                if artifact is None:
                    artifact = fast_video.render_image_segment(spec, str(output))
                cache.remember(key, output)
            artifacts.append(artifact)
            state["segments"].append(_segment_entry(offset, artifact))
            progress = 50 + round(35 * offset / len(timeline_segments))
            emit_checkpoint(
                stage=PIPELINE_STAGE_SEGMENTS,
                progress=progress,
                current=offset,
            )
        return artifacts

    try:
        segment_artifacts = render_all(selected_codec)
    except fast_video.FastVideoEncodeError as exc:
        if selected_codec != "h264_nvenc" or exc.reason_code != "nvenc_runtime_failure":
            raise
        selected_codec = "libx264"
        warnings.append("nvenc_runtime_failure")
        state["fallback_reason"] = "nvenc_runtime_failure"
        state["codec"] = selected_codec
        state["segments"] = []
        emit_checkpoint(
            stage=PIPELINE_STAGE_SEGMENTS,
            progress=last_progress,
            current=0,
        )
        segment_artifacts = render_all(selected_codec)

    combined_video = task_root / "combined-1.mp4"
    resume_concat = previous.get("concat") if isinstance(previous, Mapping) else None
    segment_fingerprints = [artifact.fingerprint for artifact in segment_artifacts]
    reuse_concat = (
        isinstance(resume_concat, Mapping)
        and resume_concat.get("codec") == selected_codec
        and _can_reuse_concat(
            resume_concat,
            segment_fingerprints,
            combined_video,
            expected_duration=expected_duration,
            width=width,
            height=height,
        )
    )
    if not reuse_concat:
        combined_media = fast_video.concat_segments_copy(
            segment_artifacts,
            str(combined_video),
            expected_duration=expected_duration,
        )
    else:
        combined_media = fast_video.probe_media(str(combined_video))
    state["concat"] = {
        "output_path": str(combined_video),
        "codec": selected_codec,
        "segment_fingerprints": segment_fingerprints,
        "media": asdict(combined_media),
    }
    emit_checkpoint(
        stage=PIPELINE_STAGE_CONCAT,
        progress=90,
        current=len(timeline_segments) + 1,
    )

    effective_bgm_file = bgm_file
    previous_bgm = str(previous.get("prepared_bgm") or "")
    if prepare_bgm is not None:
        if previous_bgm and Path(previous_bgm).is_file():
            effective_bgm_file = previous_bgm
        else:
            effective_bgm_file = str(prepare_bgm(str(combined_video)) or "")
        if effective_bgm_file:
            state["prepared_bgm"] = effective_bgm_file
            emit_checkpoint(
                stage=PIPELINE_STAGE_CONCAT,
                progress=90,
                current=len(timeline_segments) + 1,
            )

    final_video = task_root / "final-1.mp4"
    compose_start = time.monotonic()
    project_speed.log(task_root, shots=len(timeline_segments), reused=cache.hits,
                      render_s=round(compose_start-render_start,2), encoder=selected_codec)
    final_codec = selected_codec
    try:
        final_media = fast_video.compose_final_video(
            str(combined_video),
            audio_file,
            subtitle_file if params.subtitle_enabled else "",
            str(final_video),
            style=_subtitle_style(params, canvas_height=height),
            codec=final_codec,
            voice_volume=float(params.voice_volume or 0),
            bgm_file=effective_bgm_file,
            bgm_volume=float(params.bgm_volume or 0),
            loop_bgm=loop_bgm,
        )
    except fast_video.FastVideoEncodeError as exc:
        if final_codec != "h264_nvenc" or exc.reason_code != "nvenc_runtime_failure":
            raise
        final_codec = "libx264"
        if "nvenc_runtime_failure" not in warnings:
            warnings.append("nvenc_runtime_failure")
        state["fallback_reason"] = "nvenc_runtime_failure"
        final_media = fast_video.compose_final_video(
            str(combined_video),
            audio_file,
            subtitle_file if params.subtitle_enabled else "",
            str(final_video),
            style=_subtitle_style(params, canvas_height=height),
            codec=final_codec,
            voice_volume=float(params.voice_volume or 0),
            bgm_file=effective_bgm_file,
            bgm_volume=float(params.bgm_volume or 0),
            loop_bgm=loop_bgm,
        )
    project_speed.log(task_root, export_s=round(time.monotonic()-compose_start,2),
                      encoder=final_codec)
    state["final"] = {
        "output_path": str(final_video),
        "codec": final_codec,
        "media": asdict(final_media),
    }
    emit_checkpoint(
        stage=const.PIPELINE_STAGE_VIDEO,
        progress=100,
        current=total_steps,
    )
    return BalancedPipelineResult(
        final_video=str(final_video),
        combined_video=str(combined_video),
        codec=final_codec,
        warnings=tuple(warnings),
    )


def run_balanced_pipeline(
    task_id: str,
    params: VideoParams,
    material_paths: Sequence[str],
    timeline,
    audio_file: str,
    subtitle_file: str,
    *,
    resume_artifacts: Mapping[str, Any],
    checkpoint: Checkpoint,
    bgm_file: str = "",
    loop_bgm: bool = False,
    prepare_bgm: PrepareBgm | None = None,
) -> BalancedPipelineResult:
    """Run balanced encoding while preventing cross-process encoder overlap."""
    with video_resource_gate.acquire_video_encoder(
        task_id, ENCODER_WAIT_TIMEOUT_SECONDS
    ):
        return _run_balanced_pipeline_locked(
            task_id,
            params,
            material_paths,
            timeline,
            audio_file,
            subtitle_file,
            resume_artifacts=resume_artifacts,
            checkpoint=checkpoint,
            bgm_file=bgm_file,
            loop_bgm=loop_bgm,
            prepare_bgm=prepare_bgm,
        )
