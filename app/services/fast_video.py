"""Validated FFmpeg primitives for the balanced local-video pipeline."""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from app.services import image_motion
from app.utils import utils


PIPELINE_VERSION = "balanced-v6"


class FastVideoUnavailable(RuntimeError):
    def __init__(self, reason_code: str, detail: str = ""):
        self.reason_code = reason_code
        self.detail = detail
        super().__init__(detail or reason_code)


class FastVideoEncodeError(RuntimeError):
    def __init__(
        self,
        stage: str,
        detail: str,
        *,
        reason_code: str = "encode_failed",
    ):
        self.stage = stage
        self.detail = detail
        self.reason_code = reason_code
        super().__init__(f"{stage}: {detail}")


@dataclass(frozen=True)
class FastVideoCapabilities:
    ffmpeg: str
    ffprobe: str
    has_subtitles: bool
    has_ass: bool
    encoders: frozenset[str]


@dataclass(frozen=True)
class MediaInfo:
    codec: str
    width: int
    height: int
    fps: float
    duration: float
    pixel_format: str
    time_base: str


@dataclass(frozen=True)
class SegmentRenderSpec:
    source_path: str
    duration: float
    width: int = 1080
    height: int = 1920
    fps: int = 30
    fit_mode: str = "cover"
    background_mode: str = "black"
    position: str = "center"
    motion: str = "zoom_in"
    zoom_strength: str = "noticeable"
    codec: str = "h264_nvenc"
    pipeline_version: str = PIPELINE_VERSION


@dataclass(frozen=True)
class SegmentArtifact:
    output_path: str
    fingerprint: str
    media: MediaInfo


@dataclass(frozen=True)
class SubtitleStyle:
    font_file: str = ""
    font_size: int = 60
    color: str = "#FFFFFF"
    background: str = ""
    stroke_color: str = "#000000"
    stroke_width: float = 1.5
    position: str = "bottom"
    custom_position: float = 70.0
    rounded_background: bool = False
    canvas_width: int = 1080
    canvas_height: int = 1920


def _resolve_ffprobe(ffmpeg_binary: str | None = None) -> str:
    ffmpeg_binary = ffmpeg_binary or utils.get_ffmpeg_binary()
    ffmpeg_path = Path(ffmpeg_binary)
    executable = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    sibling = ffmpeg_path.with_name(executable)
    if ffmpeg_path.parent != Path(".") and sibling.is_file():
        return str(sibling)
    return shutil.which("ffprobe") or executable


def _run(command: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FastVideoUnavailable("ffmpeg_process_unavailable", str(exc)) from exc


def _names_from_listing(text: str) -> set[str]:
    names: set[str] = set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] not in {"--", "="}:
            flags = parts[0]
            if all(character in ".ABCDEFGHIJKLMNOPQRSTUVWXYZ" for character in flags):
                names.add(parts[1])
    return names


def detect_capabilities(ffmpeg_binary: str) -> FastVideoCapabilities:
    filters = _run(
        [ffmpeg_binary, "-hide_banner", "-filters"],
        timeout=15,
    )
    encoders = _run(
        [ffmpeg_binary, "-hide_banner", "-encoders"],
        timeout=15,
    )
    if filters.returncode != 0 or encoders.returncode != 0:
        detail = filters.stderr or encoders.stderr or "FFmpeg capability probe failed"
        raise FastVideoUnavailable("capability_probe_failed", detail[-2000:])
    filter_names = _names_from_listing(filters.stdout)
    encoder_names = _names_from_listing(encoders.stdout)
    return FastVideoCapabilities(
        ffmpeg=ffmpeg_binary,
        ffprobe=_resolve_ffprobe(ffmpeg_binary),
        has_subtitles="subtitles" in filter_names,
        has_ass="ass" in filter_names,
        encoders=frozenset(encoder_names),
    )


def _fraction(value: str | None) -> float:
    if not value or value in {"0/0", "N/A"}:
        return 0.0
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _probe_with_pyav(path: str, *, audio_only: bool, timeout: float):
    """Use local libav when Windows blocks the ffprobe executable."""
    try:
        import av

        with av.open(path, timeout=max(1, float(timeout))) as media:
            if audio_only:
                return bool(media.streams.audio)
            stream = media.streams.video[0]
            duration = (media.duration or 0) / av.time_base
            if not duration and stream.duration:
                duration = float(stream.duration * stream.time_base)
            info = MediaInfo(
                codec=stream.codec_context.name,
                width=stream.width,
                height=stream.height,
                fps=float(stream.average_rate or stream.base_rate or 0),
                duration=duration,
                pixel_format=stream.pix_fmt or "",
                time_base=str(stream.time_base),
            )
            if not info.codec or min(info.width, info.height, duration) <= 0:
                raise ValueError("missing video media facts")
            return info
    except (ImportError, OSError, IndexError, ValueError, TypeError) as exc:
        raise FastVideoUnavailable("probe_failed", str(exc)) from exc


def probe_media(path: str, timeout_seconds: float = 15) -> MediaInfo:
    try:
        return _probe_media_cli(path, timeout_seconds)
    except FastVideoUnavailable as exc:
        if not isinstance(exc.__cause__, (PermissionError, FileNotFoundError)):
            raise
        return _probe_with_pyav(path, audio_only=False, timeout=timeout_seconds)


def _probe_media_cli(path: str, timeout_seconds: float) -> MediaInfo:
    result = _run(
        [
            _resolve_ffprobe(),
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            path,
        ],
        timeout=max(1, float(timeout_seconds)),
    )
    if result.returncode != 0:
        raise FastVideoUnavailable("probe_failed", (result.stderr or "")[-2000:])
    try:
        payload = json.loads(result.stdout)
        stream = next(
            item
            for item in payload.get("streams", [])
            if item.get("codec_type") == "video"
        )
        duration = float(
            payload.get("format", {}).get("duration")
            or stream.get("duration")
            or 0
        )
        info = MediaInfo(
            codec=str(stream.get("codec_name") or ""),
            width=int(stream.get("width") or 0),
            height=int(stream.get("height") or 0),
            fps=_fraction(stream.get("avg_frame_rate") or stream.get("r_frame_rate")),
            duration=duration,
            pixel_format=str(stream.get("pix_fmt") or ""),
            time_base=str(stream.get("time_base") or ""),
        )
    except (KeyError, StopIteration, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise FastVideoUnavailable("invalid_probe_output", str(exc)) from exc
    if not info.codec or info.width <= 0 or info.height <= 0 or info.duration <= 0:
        raise FastVideoUnavailable("invalid_probe_output", "missing video media facts")
    return info


def verify_encoder(codec: str, capabilities: FastVideoCapabilities) -> bool:
    if codec not in capabilities.encoders:
        return False
    with tempfile.TemporaryDirectory(prefix="money-encoder-probe-") as temp_dir:
        output = str(Path(temp_dir) / "probe.mp4")
        result = _run(
            [
                capabilities.ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=320x240:r=30",
                "-frames:v",
                "16",
                "-an",
                "-c:v",
                codec,
                "-pix_fmt",
                "yuv420p",
                output,
            ],
            timeout=30,
        )
        return result.returncode == 0


def _hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def segment_fingerprint(spec: SegmentRenderSpec) -> str:
    payload = {
        **asdict(spec),
        "source_path": str(Path(spec.source_path).resolve()),
        "source_sha256": _hash_file(spec.source_path),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _media_matches(spec: SegmentRenderSpec, media: MediaInfo) -> bool:
    tolerance = max(0.1, 2 / max(1, spec.fps))
    return (
        media.codec == "h264"
        and media.width == spec.width
        and media.height == spec.height
        and math.isclose(media.fps, spec.fps, rel_tol=0.01, abs_tol=0.05)
        and abs(media.duration - spec.duration) <= tolerance
        and media.pixel_format == "yuv420p"
    )


def _sidecar_path(output: str) -> Path:
    return Path(f"{output}.json")


def load_valid_segment(
    spec: SegmentRenderSpec, output: str
) -> SegmentArtifact | None:
    output_path = Path(output)
    sidecar = _sidecar_path(output)
    if not output_path.is_file() or not sidecar.is_file():
        return None
    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        fingerprint = segment_fingerprint(spec)
        if metadata.get("fingerprint") != fingerprint:
            return None
        media = probe_media(str(output_path))
        if not is_decodable(str(output_path)):
            return None
    except (OSError, ValueError, json.JSONDecodeError, FastVideoUnavailable):
        return None
    if not _media_matches(spec, media):
        return None
    return SegmentArtifact(str(output_path), fingerprint, media)


def _encode_timeout(duration: float) -> float:
    return min(3600, max(60, float(duration) * 10 + 30))


def _vertical_expression(position: str, *, overlay: bool) -> str:
    if overlay:
        return {"top": "0", "bottom": "H-h"}.get(position, "(H-h)/2")
    return {"top": "0", "bottom": "ih-oh"}.get(position, "(ih-oh)/2")


def _pad_vertical_expression(position: str) -> str:
    return {"top": "0", "bottom": "oh-ih"}.get(position, "(oh-ih)/2")


def _even_dimension(value: float, limit: int) -> int:
    dimension = max(2, min(int(limit), int(round(value))))
    if dimension % 2:
        dimension = dimension - 1 if dimension == limit else dimension + 1
    return max(2, dimension)


def _fit_viewport(
    spec: SegmentRenderSpec,
    source_width: int,
    source_height: int,
) -> tuple[int, int, int, int]:
    """Return the fixed canvas viewport occupied by the source image."""
    if source_width <= 0 or source_height <= 0:
        raise FastVideoEncodeError("segment", "invalid source image dimensions")
    if spec.fit_mode == "cover":
        return (0, 0, spec.width, spec.height)

    scale = min(spec.width / source_width, spec.height / source_height)
    viewport_width = _even_dimension(source_width * scale, spec.width)
    viewport_height = _even_dimension(source_height * scale, spec.height)
    x = (spec.width - viewport_width) // 2
    if spec.position == "top":
        y = 0
    elif spec.position == "bottom":
        y = spec.height - viewport_height
    else:
        y = (spec.height - viewport_height) // 2
    return (x, y, viewport_width, viewport_height)


def _source_image_dimensions(path: str) -> tuple[int, int]:
    try:
        with Image.open(path) as source:
            return ImageOps.exif_transpose(source).size
    except (OSError, ValueError) as exc:
        raise FastVideoEncodeError("segment", f"cannot read source image: {path}") from exc


def _zoompan_filter(
    *, width: int, height: int, duration: float, fps: int, zoom_amount: float
) -> str:
    final_frame = max(1, round(float(duration) * fps) - 1)
    # A camera operator ramps into motion briefly, then keeps pushing until
    # the cut. The old full-shot smoothstep visibly surged in the middle and
    # came to a stop before every cut, especially when shot lengths varied.
    ramp_frames = min(final_frame, max(1, round(0.3 * fps)))
    ramp_half = ramp_frames / 2
    travel = final_frame - ramp_half
    progress = (
        f"if(lt(on\\,{ramp_frames})\\,"
        f"on*on/(2*{ramp_frames}*{travel:g})\\,"
        f"(on-{ramp_half:g})/{travel:g})"
    )
    return (
        f"scale={width * 3}:{height * 3}:flags=lanczos,setsar=1,"
        f"zoompan=z='1+{zoom_amount:g}*{progress}':"
        "x='(iw-iw/zoom)/2':y='(ih-ih/zoom)/2':"
        f"d={math.ceil(duration * fps) + 1}:s={width}x{height}:fps={fps}"
    )


def _normalize_video_output(filter_graph: str) -> str:
    return f"{filter_graph},scale=in_range=auto:out_range=tv,format=yuv420p"


def _video_filter(
    spec: SegmentRenderSpec,
    *,
    source_width: int | None = None,
    source_height: int | None = None,
) -> str:
    width, height = spec.width, spec.height
    try:
        zoom_amount = image_motion.zoom_amount(spec.zoom_strength)
    except ValueError as exc:
        raise FastVideoEncodeError("segment", str(exc)) from exc

    has_zoom = spec.motion == "zoom_in" and zoom_amount > 0
    if has_zoom and spec.fit_mode == "contain":
        if source_width is None or source_height is None:
            if Path(spec.source_path).is_file():
                source_width, source_height = _source_image_dimensions(spec.source_path)
            else:
                source_width, source_height = width, height
        x, y, viewport_width, viewport_height = _fit_viewport(
            spec, source_width, source_height
        )
        moving = _zoompan_filter(
            width=viewport_width,
            height=viewport_height,
            duration=spec.duration,
            fps=spec.fps,
            zoom_amount=zoom_amount,
        )
        # Scale one still per shot. Pad the static canvas at the output
        # frame rate so overlay does not drop frames on a 25 fps image input.
        hold = f"tpad=stop_mode=clone:stop_duration={spec.duration+1:.6f},fps={spec.fps}"
        if spec.background_mode == "blur":
            canvas = (
                f"[background]scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},boxblur=20:2,setsar=1,{hold}[canvas]"
            )
            return _normalize_video_output(
                f"split=2[background][foreground];{canvas};"
                f"[foreground]{moving}[moving];"
                f"[canvas][moving]overlay=x={x}:y={y}:shortest=1,setsar=1"
            )
        canvas = (
            f"[still]scale={viewport_width}:{viewport_height}:flags=lanczos,setsar=1,"
            f"pad={width}:{height}:{x}:{y}:color=black,{hold}[canvas]"
        )
        return _normalize_video_output(
            f"split=2[still][foreground];{canvas};"
            f"[foreground]{moving}[moving];"
            f"[canvas][moving]overlay=x={x}:y={y}:shortest=1,setsar=1"
        )

    if spec.fit_mode == "contain" and spec.background_mode == "blur":
        base = (
            "split=2[background][foreground];"
            f"[background]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},boxblur=20:2[blurred];"
            f"[foreground]scale={width}:{height}:force_original_aspect_ratio=decrease[main];"
            f"[blurred][main]overlay=x=(W-w)/2:y={_vertical_expression(spec.position, overlay=True)}"
        )
    elif spec.fit_mode == "contain":
        base = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:"
            f"{_pad_vertical_expression(spec.position)}:color=black"
        )
    else:
        base = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height}:(iw-ow)/2:"
            f"{_vertical_expression(spec.position, overlay=False)}"
        )
    base = f"{base},setsar=1"
    if has_zoom:
        base += "," + _zoompan_filter(
            width=width,
            height=height,
            duration=spec.duration,
            fps=spec.fps,
            zoom_amount=zoom_amount,
        )
    else:
        base += f",fps={spec.fps}"
    return _normalize_video_output(base)


def _temporary_output(output: Path) -> Path:
    return output.with_name(
        f".{output.stem}.{uuid.uuid4().hex}.part{output.suffix or '.mp4'}"
    )


def _codec_options(codec: str) -> list[str]:
    if codec == "h264_nvenc":
        return ["-preset", "p4", "-rc", "vbr", "-cq", "21", "-b:v", "0"]
    return ["-preset", "veryfast", "-crf", "20"]


def _write_metadata_atomic(output: str, fingerprint: str, media: MediaInfo) -> None:
    sidecar = _sidecar_path(output)
    temporary = sidecar.with_name(f".{sidecar.name}.{uuid.uuid4().hex}.part")
    payload = {"fingerprint": fingerprint, "media": asdict(media)}
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temporary, sidecar)
    finally:
        temporary.unlink(missing_ok=True)


def render_image_segment(spec: SegmentRenderSpec, output: str) -> SegmentArtifact:
    if spec.duration <= 0 or spec.width <= 0 or spec.height <= 0 or spec.fps <= 0:
        raise FastVideoEncodeError("segment", "invalid render dimensions or duration")
    if spec.fit_mode not in {"cover", "contain"}:
        raise FastVideoEncodeError("segment", f"unsupported fit mode: {spec.fit_mode}")
    if spec.background_mode not in {"black", "blur"}:
        raise FastVideoEncodeError(
            "segment", f"unsupported background mode: {spec.background_mode}"
        )
    if spec.position not in {"top", "center", "bottom"}:
        raise FastVideoEncodeError("segment", f"unsupported position: {spec.position}")
    if spec.motion not in {"zoom_in", "none"}:
        raise FastVideoEncodeError("segment", f"unsupported motion: {spec.motion}")

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_output(output_path)
    fingerprint = segment_fingerprint(spec)
    codec_options = _codec_options(spec.codec)
    source_width, source_height = _source_image_dimensions(spec.source_path)
    command = [
        utils.get_ffmpeg_binary(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        *([] if spec.motion == "zoom_in" and image_motion.zoom_amount(spec.zoom_strength) > 0
          else ["-loop", "1"]),
        "-i",
        spec.source_path,
        "-vf",
        _video_filter(
            spec,
            source_width=source_width,
            source_height=source_height,
        ),
        "-t",
        f"{spec.duration:.6f}",
        "-an",
        "-c:v",
        spec.codec,
        *codec_options,
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(spec.fps),
        "-g",
        str(spec.fps * 2),
        "-video_track_timescale",
        "90000",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    try:
        result = _run(command, timeout=_encode_timeout(spec.duration))
        if result.returncode != 0:
            reason_code = (
                "nvenc_runtime_failure"
                if spec.codec == "h264_nvenc"
                else "segment_encode_failed"
            )
            raise FastVideoEncodeError(
                "segment",
                (result.stderr or "FFmpeg segment encode failed")[-2000:],
                reason_code=reason_code,
            )
        media = probe_media(str(temporary))
        if not _media_matches(spec, media):
            raise FastVideoEncodeError(
                "segment",
                f"encoded media validation failed: {media}",
                reason_code="segment_validation_failed",
            )
        os.replace(temporary, output_path)
        _write_metadata_atomic(str(output_path), fingerprint, media)
        return SegmentArtifact(str(output_path), fingerprint, media)
    finally:
        temporary.unlink(missing_ok=True)


def _same_stream(left: MediaInfo, right: MediaInfo) -> bool:
    return (
        left.codec == right.codec
        and left.width == right.width
        and left.height == right.height
        and math.isclose(left.fps, right.fps, rel_tol=0.001, abs_tol=0.01)
        and left.pixel_format == right.pixel_format
        and left.time_base == right.time_base
    )


def _concat_path(path: str) -> str:
    normalized = str(Path(path).resolve()).replace("\\", "/")
    return normalized.replace("'", "'\\''")


def concat_segments_copy(
    segments: list[SegmentArtifact], output_file: str, expected_duration: float
) -> MediaInfo:
    if not segments:
        raise FastVideoEncodeError(
            "concat", "no validated segments", reason_code="concat_empty"
        )
    reference = segments[0].media
    if any(not _same_stream(reference, segment.media) for segment in segments[1:]):
        raise FastVideoEncodeError(
            "concat",
            "segment codec, pixel format, size, fps or time base differs",
            reason_code="concat_stream_mismatch",
        )
    output = Path(output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_output(output)
    concat_list = output.with_name(f".{output.stem}.{uuid.uuid4().hex}.concat.txt")
    try:
        concat_list.write_text(
            "".join(f"file '{_concat_path(segment.output_path)}'\n" for segment in segments),
            encoding="utf-8",
        )
        result = _run(
            [
                utils.get_ffmpeg_binary(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(temporary),
            ],
            timeout=_encode_timeout(expected_duration),
        )
        if result.returncode != 0:
            raise FastVideoEncodeError(
                "concat",
                (result.stderr or "FFmpeg concat failed")[-2000:],
                reason_code="concat_failed",
            )
        media = probe_media(str(temporary))
        tolerance = max(0.1, 2 / max(1, reference.fps))
        if not _same_stream(reference, media) or abs(media.duration - expected_duration) > tolerance:
            raise FastVideoEncodeError(
                "concat",
                f"concatenated media validation failed: {media}",
                reason_code="concat_validation_failed",
            )
        os.replace(temporary, output)
        return media
    finally:
        concat_list.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)


def _filter_path(path: str) -> str:
    value = str(Path(path).resolve()).replace("\\", "/")
    for source, replacement in (
        ("\\", "\\\\"),
        (":", "\\:"),
        ("'", "\\'"),
        (",", "\\,"),
        ("[", "\\["),
        ("]", "\\]"),
    ):
        value = value.replace(source, replacement)
    return value


def _ass_color(value: str, *, alpha: str = "00") -> str:
    color = str(value or "#000000").lstrip("#")
    if len(color) != 6 or any(character not in "0123456789abcdefABCDEF" for character in color):
        color = "000000"
    red, green, blue = color[0:2], color[2:4], color[4:6]
    return f"&H{alpha}{blue}{green}{red}"


def _ass_font_attributes(font_file: str) -> tuple[str, bool, bool]:
    """Return the internal family and face flags expected by libass."""
    font_path = Path(font_file)
    family = font_path.stem
    style_name = ""
    try:
        loaded_font = ImageFont.truetype(str(font_path), size=20)
        detected_family, detected_style = loaded_font.getname()
        family = str(detected_family or family).strip() or family
        style_name = str(detected_style or "").casefold()
    except (OSError, ValueError):
        pass
    bold = any(
        token in style_name
        for token in ("bold", "black", "heavy", "demi", "semibold")
    )
    italic = "italic" in style_name or "oblique" in style_name
    return family, bold, italic


def _subtitle_filter(subtitle_file: str, style: SubtitleStyle) -> str:
    play_res_y = 288
    scale = play_res_y / max(1, int(style.canvas_height))
    alignment = {"top": 8, "center": 5}.get(style.position, 2)
    if style.position == "custom":
        custom_position = max(0, min(100, style.custom_position))
        if math.isclose(custom_position, 50.0, abs_tol=0.01):
            alignment = 5
            margin_v = 0
        elif custom_position < 50:
            alignment = 8
            margin_v = round(play_res_y * custom_position / 100)
        else:
            alignment = 2
            margin_v = round(play_res_y * (100 - custom_position) / 100)
    elif style.position in {"top", "bottom"}:
        margin_v = round(play_res_y * 0.05)
    else:
        margin_v = 0
    outline = max(0, float(style.stroke_width) * scale)
    if style.background:
        # ASS BorderStyle=3 uses Outline as the opaque box padding.  A zero
        # text stroke previously collapsed the selected background tightly
        # against the glyphs, making it look as if no background was drawn.
        outline = max(4.0, outline)
    fields = [
        f"FontSize={max(1, round(float(style.font_size) * scale))}",
        f"PrimaryColour={_ass_color(style.color)}",
        f"OutlineColour={_ass_color(style.stroke_color)}",
        f"Outline={outline:g}",
        f"Alignment={alignment}",
        f"MarginV={margin_v}",
    ]
    if style.background:
        fields.extend(
            [
                "BorderStyle=3",
                f"BackColour={_ass_color(style.background)}",
            ]
        )
    else:
        fields.append("BorderStyle=1")
    options = [f"filename='{_filter_path(subtitle_file)}'"]
    if style.font_file:
        font_path = Path(style.font_file)
        options.append(f"fontsdir='{_filter_path(str(font_path.parent))}'")
        font_family, is_bold, is_italic = _ass_font_attributes(str(font_path))
        safe_font_name = font_family.replace("'", "\\'").replace(",", "\\,")
        fields.insert(0, f"FontName={safe_font_name}")
        fields.insert(1, f"Bold={-1 if is_bold else 0}")
        fields.insert(2, f"Italic={-1 if is_italic else 0}")
    force_style = ",".join(fields).replace("'", "\\'")
    options.append(f"force_style='{force_style}'")
    return "subtitles=" + ":".join(options)


_SRT_TIME_RE = re.compile(
    r"(?P<start>\d{1,2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*"
    r"(?P<end>\d{1,2}:\d{2}:\d{2}[,.]\d{3})"
)


def _srt_seconds(value: str) -> float:
    hours, minutes, tail = value.replace(",", ".").split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(tail)


def _ass_time(seconds: float) -> str:
    centiseconds = max(0, round(float(seconds) * 100))
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    whole_seconds, fraction = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{whole_seconds:02d}.{fraction:02d}"


def _parse_srt_cues(path: str) -> list[tuple[float, float, str]]:
    try:
        text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        raise FastVideoEncodeError(
            "subtitle",
            f"failed to read rounded subtitle source: {exc}",
            reason_code="rounded_subtitle_prepare_failed",
        ) from exc
    cues = []
    for block in re.split(r"\r?\n\s*\r?\n", text.strip()):
        if not block.strip():
            continue
        lines = block.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        timing_index = next(
            (index for index, line in enumerate(lines) if _SRT_TIME_RE.search(line)),
            None,
        )
        if timing_index is None:
            raise FastVideoEncodeError(
                "subtitle",
                "rounded subtitle source contains a block without valid timing",
                reason_code="rounded_subtitle_invalid",
            )
        match = _SRT_TIME_RE.search(lines[timing_index])
        caption = "\n".join(lines[timing_index + 1 :]).strip()
        start = _srt_seconds(match.group("start"))
        end = _srt_seconds(match.group("end"))
        if not caption or end <= start:
            raise FastVideoEncodeError(
                "subtitle",
                "rounded subtitle source contains an empty or reversed cue",
                reason_code="rounded_subtitle_invalid",
            )
        cues.append((start, end, caption))
    if not cues:
        raise FastVideoEncodeError(
            "subtitle",
            "rounded subtitle source does not contain any valid cues",
            reason_code="rounded_subtitle_invalid",
        )
    return cues


def _resolved_subtitle_font_file(style: SubtitleStyle) -> str:
    requested = Path(style.font_file) if style.font_file else None
    if requested is not None and requested.is_file():
        return str(requested)
    for fallback_name in ("STHeitiMedium.ttc", "MicrosoftYaHeiNormal.ttc"):
        fallback = Path(utils.font_dir()) / fallback_name
        if fallback.is_file():
            return str(fallback)
    return ""


def _load_subtitle_font(style: SubtitleStyle):
    font_file = _resolved_subtitle_font_file(style)
    try:
        if font_file:
            return ImageFont.truetype(font_file, max(1, int(style.font_size)))
    except (OSError, ValueError):
        pass
    return ImageFont.load_default()


def _measure_text(draw, text: str, font, spacing: int, stroke_width: int):
    return draw.multiline_textbbox(
        (0, 0),
        text,
        font=font,
        spacing=spacing,
        align="center",
        stroke_width=stroke_width,
    )


def _normalize_subtitle_text(text: str) -> str:
    value = html.unescape(str(text or ""))
    return re.sub(
        r"</?(?:i|b|u|s|font)(?:\s+[^>]*)?>",
        "",
        value,
        flags=re.IGNORECASE,
    )


def _wrap_subtitle_text(text: str, style: SubtitleStyle) -> str:
    font = _load_subtitle_font(style)
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    max_width = max(1, round(style.canvas_width * 0.9) - round(style.font_size * 0.8))
    lines = []
    normalized = _normalize_subtitle_text(text).replace("\r", "")
    for paragraph in normalized.split("\n"):
        current = ""
        for word in re.findall(r"\S+", paragraph):
            candidate = f"{current} {word}" if current else word
            if draw.textlength(candidate, font=font) <= max_width:
                current = candidate
                continue
            if current:
                lines.append(current)
                current = ""
            if draw.textlength(word, font=font) <= max_width:
                current = word
                continue
            fragment = ""
            for character in word:
                candidate = fragment + character
                if fragment and draw.textlength(candidate, font=font) > max_width:
                    lines.append(fragment)
                    fragment = character
                else:
                    fragment = candidate
            current = fragment
        if current or not paragraph:
            lines.append(current)
    return "\n".join(lines)


def _ass_text(text: str) -> str:
    """Encode visible caption text without allowing ASS control injection."""
    encoded_lines = []
    for line in str(text).split("\n"):
        encoded = line.replace("\\", "\\\u2060")
        encoded = encoded.replace("{", r"\{").replace("}", r"\}")
        encoded_lines.append(encoded)
    return r"\N".join(encoded_lines)


def _rounded_rectangle_path(left: int, top: int, width: int, height: int, radius: int) -> str:
    right = left + width
    bottom = top + height
    radius = max(1, min(radius, width // 2, height // 2))
    control = max(1, round(radius * 0.55228475))
    return " ".join(
        [
            f"m {left + radius} {top}",
            f"l {right - radius} {top}",
            f"b {right - radius + control} {top} {right} {top + radius - control} {right} {top + radius}",
            f"l {right} {bottom - radius}",
            f"b {right} {bottom - radius + control} {right - radius + control} {bottom} {right - radius} {bottom}",
            f"l {left + radius} {bottom}",
            f"b {left + radius - control} {bottom} {left} {bottom - radius + control} {left} {bottom - radius}",
            f"l {left} {top + radius}",
            f"b {left} {top + radius - control} {left + radius - control} {top} {left + radius} {top}",
        ]
    )


def _ass_override_color(value: str) -> str:
    """Return a six-digit BGR colour for use inside an ASS override tag."""
    ass_color = _ass_color(value)
    return f"&H{ass_color[4:]}&"


def _rounded_subtitle_ass(subtitle_file: str, output_file: str, style: SubtitleStyle) -> str:
    font = _load_subtitle_font(style)
    font_file = _resolved_subtitle_font_file(style)
    font_family, is_bold, is_italic = _ass_font_attributes(font_file)
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    spacing = max(2, round(style.font_size * 0.25))
    stroke_width = max(0, round(style.stroke_width))
    # Pillow sizes glyphs from the selected face's ascent/descent metrics while
    # libass interprets Fontsize against its em square.  Supplying the measured
    # line metrics normalizes faces with very different em ratios (for example
    # YaHei and Heiti) without changing the ordinary balanced subtitle path.
    try:
        ascent, descent = font.getmetrics()
        ass_font_size = max(1.0, float(ascent + descent))
    except AttributeError:
        ass_font_size = max(1.0, float(style.font_size))
    events = []
    for start, end, caption in _parse_srt_cues(subtitle_file):
        wrapped = _wrap_subtitle_text(caption, style)
        bbox = _measure_text(draw, wrapped, font, spacing, stroke_width)
        text_width = max(1, bbox[2] - bbox[0])
        text_height = max(1, bbox[3] - bbox[1])
        pad_x = round(style.font_size * 0.4)
        pad_y = round(style.font_size * 0.35)
        box_width = min(round(style.canvas_width * 0.9), text_width + 2 * pad_x)
        box_height = text_height + 2 * pad_y
        left = round((style.canvas_width - box_width) / 2)
        if style.position == "top":
            top = round(style.canvas_height * 0.05)
        elif style.position == "center":
            top = round((style.canvas_height - box_height) / 2)
        elif style.position == "custom":
            custom = max(0.0, min(100.0, float(style.custom_position)))
            top = round((style.canvas_height - box_height) * custom / 100)
        else:
            top = round(style.canvas_height * 0.95 - box_height)
        top = max(0, min(top, style.canvas_height - box_height))
        center_x = left + box_width / 2
        center_y = top + box_height / 2
        radius = max(8, round(style.font_size * 0.4))
        shape = _rounded_rectangle_path(left, top, box_width, box_height, radius)
        start_text, end_text = _ass_time(start), _ass_time(end)
        background_tag = (
            r"{\an7\pos(0,0)\p1\bord0\shad0"
            f"\\1c{_ass_override_color(style.background)}\\1a&H73&}}"
        )
        events.append(
            f"Dialogue: 0,{start_text},{end_text},Box,,0,0,0,,{background_tag}{shape}"
        )
        safe_text = _ass_text(wrapped)
        text_tag = f"{{\\an5\\pos({center_x:.1f},{center_y:.1f})}}"
        events.append(
            f"Dialogue: 1,{start_text},{end_text},Text,,0,0,0,,{text_tag}{safe_text}"
        )
    content = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {style.canvas_width}",
            f"PlayResY: {style.canvas_height}",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: Text,{font_family},{ass_font_size:g},{_ass_color(style.color)},&H000000FF,{_ass_color(style.stroke_color)},&H00000000,{-1 if is_bold else 0},{-1 if is_italic else 0},0,0,100,100,0,0,1,{max(0, float(style.stroke_width)):g},0,5,0,0,0,1",
            "Style: Box,Arial,10,&HFFFFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
            *events,
            "",
        ]
    )
    try:
        Path(output_file).write_text(content, encoding="utf-8-sig")
    except OSError as exc:
        raise FastVideoEncodeError(
            "subtitle",
            f"failed to write rounded subtitle instructions: {exc}",
            reason_code="rounded_subtitle_prepare_failed",
        ) from exc
    return output_file


def _rounded_ass_filter(subtitle_file: str, style: SubtitleStyle) -> str:
    options = [f"filename='{_filter_path(subtitle_file)}'"]
    font_file = _resolved_subtitle_font_file(style)
    if font_file:
        options.append(f"fontsdir='{_filter_path(str(Path(font_file).parent))}'")
    return "subtitles=" + ":".join(options)


def render_subtitle_preview_frame(
    image_bytes: bytes,
    subtitle_text: str,
    style: SubtitleStyle,
) -> bytes:
    """Burn one subtitle sample with the same ASS filter used by final output."""
    text = str(subtitle_text or "").strip()
    if not text:
        return bytes(image_bytes)

    with tempfile.TemporaryDirectory(prefix="money-subtitle-preview-") as directory:
        root = Path(directory)
        source = root / "frame.png"
        captions = root / "caption.srt"
        output = root / "preview.png"
        source.write_bytes(bytes(image_bytes))
        captions.write_text(
            "1\n00:00:00,000 --> 00:00:01,000\n"
            + text.replace("\r\n", "\n").replace("\r", "\n")
            + "\n",
            encoding="utf-8",
        )
        subtitle_filter = _subtitle_filter(str(captions), style)
        if style.rounded_background and style.background:
            rounded_ass = root / "rounded.ass"
            _rounded_subtitle_ass(str(captions), str(rounded_ass), style)
            subtitle_filter = _rounded_ass_filter(str(rounded_ass), style)
        result = _run(
            [
                utils.get_ffmpeg_binary(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-vf",
                subtitle_filter,
                "-frames:v",
                "1",
                "-c:v",
                "png",
                str(output),
            ],
            timeout=30,
        )
        if result.returncode != 0 or not output.is_file():
            raise FastVideoEncodeError(
                "preview",
                (result.stderr or "FFmpeg subtitle preview failed")[-2000:],
                reason_code="subtitle_preview_failed",
            )
        return output.read_bytes()


def is_decodable(path: str, timeout_seconds: float = 120) -> bool:
    """Return whether FFmpeg can decode the complete video stream."""
    result = _run(
        [
            utils.get_ffmpeg_binary(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ],
        timeout=max(1, float(timeout_seconds)),
    )
    return result.returncode == 0


def has_audio_stream(path: str, timeout_seconds: float = 15) -> bool:
    try:
        return _has_audio_stream_cli(path, timeout_seconds)
    except FastVideoUnavailable as exc:
        if not isinstance(exc.__cause__, (PermissionError, FileNotFoundError)):
            raise
        return _probe_with_pyav(path, audio_only=True, timeout=timeout_seconds)


def _has_audio_stream_cli(path: str, timeout_seconds: float) -> bool:
    result = _run(
        [
            _resolve_ffprobe(),
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            path,
        ],
        timeout=max(1, float(timeout_seconds)),
    )
    return result.returncode == 0 and "audio" in result.stdout.lower()


def compose_final_video(
    video_file: str,
    audio_file: str,
    subtitle_file: str,
    output_file: str,
    *,
    style: SubtitleStyle,
    codec: str,
    voice_volume: float,
    bgm_file: str = "",
    bgm_volume: float = 0,
    loop_bgm: bool = False,
) -> MediaInfo:
    source_media = probe_media(video_file)
    duration = source_media.duration
    output = Path(output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_output(output)
    command = [
        utils.get_ffmpeg_binary(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        video_file,
        "-i",
        audio_file,
    ]
    if bgm_file and bgm_volume > 0:
        if loop_bgm:
            command.extend(["-stream_loop", "-1"])
        command.extend(["-i", bgm_file])

    rounded_ass = None
    filters: list[str] = []
    if subtitle_file:
        subtitle_filter = _subtitle_filter(subtitle_file, style)
        if style.rounded_background and style.background:
            rounded_ass = output.with_name(f".{output.stem}.{uuid.uuid4().hex}.rounded.ass")
            try:
                _rounded_subtitle_ass(subtitle_file, str(rounded_ass), style)
            except FastVideoEncodeError:
                rounded_ass.unlink(missing_ok=True)
                raise
            except Exception as exc:
                rounded_ass.unlink(missing_ok=True)
                raise FastVideoEncodeError(
                    "subtitle",
                    f"failed to prepare rounded subtitle instructions: {exc}",
                    reason_code="rounded_subtitle_prepare_failed",
                ) from exc
            subtitle_filter = _rounded_ass_filter(str(rounded_ass), style)
        filters.append(f"[0:v]{subtitle_filter}[vout]")
    else:
        filters.append("[0:v]null[vout]")
    filters.append(f"[1:a]volume={float(voice_volume):.6f}[voice]")
    if bgm_file and bgm_volume > 0:
        fade_duration = min(3.0, max(0.0, duration))
        fade_start = max(0.0, duration - fade_duration)
        filters.append(
            f"[2:a]volume={float(bgm_volume):.6f},"
            f"atrim=duration={duration:.6f},asetpts=PTS-STARTPTS,"
            f"afade=t=out:st={fade_start:.6f}:d={fade_duration:.6f}[music]"
        )
        filters.append(
            "[voice][music]amix=inputs=2:duration=first:"
            "dropout_transition=2:normalize=0[aout]"
        )
    else:
        filters.append("[voice]anull[aout]")
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-t",
            f"{duration:.6f}",
            "-c:v",
            codec,
            *_codec_options(codec),
            "-pix_fmt",
            "yuv420p",
            "-r",
            f"{source_media.fps:g}",
            "-video_track_timescale",
            "90000",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            str(temporary),
        ]
    )
    try:
        result = _run(command, timeout=_encode_timeout(duration))
        if result.returncode != 0:
            reason_code = (
                "nvenc_runtime_failure"
                if codec == "h264_nvenc"
                else "final_compose_failed"
            )
            raise FastVideoEncodeError(
                "compose",
                (result.stderr or "FFmpeg final composition failed")[-2000:],
                reason_code=reason_code,
            )
        media = probe_media(str(temporary))
        tolerance = max(0.1, 2 / max(1, source_media.fps))
        if (
            not _same_stream(source_media, media)
            or abs(media.duration - duration) > tolerance
            or not is_decodable(str(temporary), timeout_seconds=_encode_timeout(duration))
            or not has_audio_stream(str(temporary))
        ):
            raise FastVideoEncodeError(
                "compose",
                f"final media validation failed: {media}",
                reason_code="final_validation_failed",
            )
        os.replace(temporary, output)
        return media
    finally:
        if rounded_ass is not None:
            rounded_ass.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)


def system_ffmpeg_ready() -> bool:
    ffmpeg = utils.get_ffmpeg_binary()
    ffprobe = _resolve_ffprobe(ffmpeg)
    return bool(shutil.which(ffmpeg) or Path(ffmpeg).is_file()) and bool(
        shutil.which(ffprobe) or Path(ffprobe).is_file()
    )
