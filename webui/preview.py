import hashlib
import io
import json
import os
import re
import tempfile
from dataclasses import replace
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from app.models.schema import VideoAspect, VideoFitMode
from app.services import fast_video, fast_video_pipeline
from app.services.segment_timeline import SegmentTimeline


PEXELS_VIDEO_SEARCH_URL = "https://api.pexels.com/videos/search"
PEXELS_IMAGE_SEARCH_URL = "https://api.pexels.com/v1/search"
DEFAULT_PREVIEW_LIMIT = 6
_LOCAL_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
_LOCAL_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".flv", ".mkv"}
_PREVIEW_LONG_EDGE = 480


def timeline_preview_points(timeline: SegmentTimeline) -> list[dict]:
    """Return deterministic start/middle/end anchors from canonical segments."""
    segments = tuple(timeline.segments)
    if not segments:
        return []
    indexes = [0, len(segments) // 2, len(segments) - 1]
    positions = ["start", "middle", "end"]
    points = []
    seen = set()
    for position, index in zip(positions, indexes):
        segment = segments[index]
        if segment.index in seen:
            continue
        seen.add(segment.index)
        points.append(
            {
                "position": position,
                "segment_index": segment.index,
                "title": segment.title,
                "text": segment.text,
                "timestamp": float(segment.start),
            }
        )
    return points


def load_timeline_preview_points(file_path: str) -> list[dict]:
    """Read persisted canonical segments for UI-only three-point preview."""
    try:
        payload = json.loads(Path(file_path).read_text(encoding="utf-8"))
        segments = payload["segments"]
        if payload.get("version") != 1 or not isinstance(segments, list):
            return []
        selected = [0, len(segments) // 2, len(segments) - 1]
        positions = ["start", "middle", "end"]
        result = []
        seen = set()
        for position, index in zip(positions, selected):
            item = segments[index]
            segment_index = int(item["index"])
            timestamp = float(item["start"])
            if segment_index in seen or timestamp < 0:
                continue
            seen.add(segment_index)
            result.append(
                {
                    "position": position,
                    "segment_index": segment_index,
                    "title": str(item.get("title") or f"镜头{segment_index}"),
                    "text": str(item.get("text") or ""),
                    "timestamp": timestamp,
                }
            )
        return result
    except (OSError, UnicodeError, ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError):
        return []


def _split_terms(value: str) -> list[str]:
    return [
        term.strip()
        for term in re.split(r"[,，\n]", str(value or ""))
        if term.strip()
    ]


def _compact_query(value: str, *, max_words: int = 7) -> str:
    words = re.findall(r"[\w\u4e00-\u9fff]+", str(value or ""))
    return " ".join(words[:max_words]).strip()


def build_preview_query(video_terms: str, video_subject: str, video_script: str) -> str:
    terms = _split_terms(video_terms)
    if terms:
        return terms[0]

    subject = _compact_query(video_subject)
    if subject:
        return subject

    return _compact_query(video_script)


def _preview_image_url(video_item: dict) -> str:
    for picture in video_item.get("video_pictures") or []:
        image_url = str(picture.get("picture") or "").strip()
        if image_url:
            return image_url
    return str(video_item.get("image") or "").strip()


def normalize_pexels_preview_items(payload: dict, *, limit: int) -> list[dict]:
    cards = []
    for item in payload.get("videos") or []:
        image_url = _preview_image_url(item)
        if not image_url:
            continue
        cards.append(
            {
                "id": str(item.get("id") or ""),
                "image_url": image_url,
                "page_url": str(item.get("url") or ""),
                "duration": item.get("duration"),
                "creator": str((item.get("user") or {}).get("name") or ""),
            }
        )
        if len(cards) >= limit:
            break
    return cards


def normalize_pexels_image_preview_items(payload: dict, *, limit: int) -> list[dict]:
    cards = []
    for item in payload.get("photos") or []:
        src = item.get("src") or {}
        image_url = str(
            src.get("large") or src.get("medium") or src.get("original") or ""
        ).strip()
        if not image_url:
            continue
        cards.append(
            {
                "id": str(item.get("id") or ""),
                "image_url": image_url,
                "page_url": str(item.get("url") or ""),
                "duration": None,
                "creator": str(item.get("photographer") or ""),
            }
        )
        if len(cards) >= limit:
            break
    return cards


def fetch_pexels_preview_items(
    query: str,
    *,
    api_key: str,
    orientation: str = "portrait",
    limit: int = DEFAULT_PREVIEW_LIMIT,
    session=requests,
) -> list[dict]:
    clean_query = str(query or "").strip()
    if not clean_query:
        return []

    safe_limit = max(1, min(int(limit or DEFAULT_PREVIEW_LIMIT), 12))
    response = session.get(
        PEXELS_VIDEO_SEARCH_URL,
        headers={"Authorization": str(api_key or "").strip()},
        params={
            "query": clean_query,
            "orientation": orientation,
            "per_page": safe_limit,
        },
        timeout=15,
    )
    response.raise_for_status()
    return normalize_pexels_preview_items(response.json(), limit=safe_limit)


def fetch_pexels_image_preview_items(
    query: str,
    *,
    api_key: str,
    orientation: str = "portrait",
    limit: int = DEFAULT_PREVIEW_LIMIT,
    session=requests,
) -> list[dict]:
    clean_query = str(query or "").strip()
    if not clean_query:
        return []

    safe_limit = max(1, min(int(limit or DEFAULT_PREVIEW_LIMIT), 12))
    response = session.get(
        PEXELS_IMAGE_SEARCH_URL,
        headers={"Authorization": str(api_key or "").strip()},
        params={
            "query": clean_query,
            "orientation": orientation,
            "per_page": safe_limit,
        },
        timeout=15,
    )
    response.raise_for_status()
    return normalize_pexels_image_preview_items(response.json(), limit=safe_limit)


def preview_caption_text(video_script: str, video_subject: str, *, max_length: int = 34) -> str:
    source = str(video_script or video_subject or "").strip()
    first_line = re.split(r"[。！？.!?\n]", source, maxsplit=1)[0].strip()
    if not first_line:
        return ""
    return first_line[:max_length]


def _preview_canvas_size(video_aspect) -> tuple[int, int]:
    aspect = VideoAspect(video_aspect)
    if aspect == VideoAspect.landscape:
        return _PREVIEW_LONG_EDGE, 270
    if aspect == VideoAspect.square:
        return _PREVIEW_LONG_EDGE, _PREVIEW_LONG_EDGE
    return 270, _PREVIEW_LONG_EDGE


def _read_upload_bytes(upload) -> bytes:
    if hasattr(upload, "getvalue"):
        return bytes(upload.getvalue())

    original_position = None
    try:
        original_position = upload.tell()
    except (AttributeError, OSError):
        pass
    try:
        upload.seek(0)
        return bytes(upload.read())
    finally:
        if original_position is not None:
            upload.seek(original_position)


def _local_preview_source(uploaded_files, persisted_materials):
    uploads = list(uploaded_files or [])
    if uploads:
        def upload_sort_key(item):
            index, upload = item
            name = Path(str(getattr(upload, "name", ""))).name
            match = re.match(r"^\D*(\d+)", name)
            return (
                match is None,
                int(match.group(1)) if match else index,
                index,
            )

        _, upload = min(enumerate(uploads), key=upload_sort_key)
        name = Path(str(getattr(upload, "name", "material"))).name
        return {
            "source_name": name,
            "suffix": Path(name).suffix.lower(),
            "payload": _read_upload_bytes(upload),
            "path": "",
        }

    for entry in persisted_materials or []:
        path = str((entry or {}).get("url") or "").strip()
        if not path or not os.path.isfile(path):
            continue
        return {
            "source_name": Path(path).name,
            "suffix": Path(path).suffix.lower(),
            "payload": b"",
            "path": path,
        }
    return None


def _load_preview_frame(source) -> Image.Image:
    suffix = source["suffix"]
    if suffix in _LOCAL_IMAGE_EXTENSIONS:
        image_source = source["path"] or io.BytesIO(source["payload"])
        with Image.open(image_source) as image:
            return image.convert("RGB")

    if suffix not in _LOCAL_VIDEO_EXTENSIONS:
        raise ValueError(f"unsupported local preview format: {suffix or 'unknown'}")

    from moviepy import VideoFileClip

    temporary_path = ""
    video_path = source["path"]
    if not video_path:
        descriptor, temporary_path = tempfile.mkstemp(suffix=suffix)
        with os.fdopen(descriptor, "wb") as output:
            output.write(source["payload"])
        video_path = temporary_path

    clip = None
    try:
        clip = VideoFileClip(video_path, audio=False)
        frame = clip.get_frame(0)
        return Image.fromarray(frame.astype("uint8"), mode="RGB")
    finally:
        if clip is not None:
            clip.close()
        if temporary_path:
            try:
                os.remove(temporary_path)
            except OSError:
                pass


def _fit_preview_frame(image: Image.Image, params, size: tuple[int, int]) -> Image.Image:
    target_width, target_height = size
    fit_mode = VideoFitMode(params.video_fit_mode)
    if fit_mode == VideoFitMode.cover:
        return ImageOps.fit(
            image,
            size,
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )

    contained = ImageOps.contain(image, size, method=Image.Resampling.LANCZOS)
    if str(getattr(params, "visual_background_mode", "black")) == "blur":
        background = ImageOps.fit(
            image,
            size,
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        ).filter(ImageFilter.GaussianBlur(radius=6))
    else:
        background = Image.new("RGB", size, "black")

    position = str(getattr(params, "visual_position", "center"))
    x = (target_width - contained.width) // 2
    if position == "top":
        y = 0
    elif position == "bottom":
        y = target_height - contained.height
    else:
        y = (target_height - contained.height) // 2
    background.paste(contained, (x, y))
    return background


def _wrap_preview_text(
    draw, text: str, font, max_width: int, max_lines: int = 2
) -> str:
    clean_text = str(text or "").strip()
    if not clean_text:
        return ""

    lines = []
    for paragraph in clean_text.splitlines():
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", paragraph))
        tokens = list(paragraph) if has_cjk else paragraph.split()
        separator = "" if has_cjk else " "
        current = ""
        for token in tokens:
            candidate = token if not current else f"{current}{separator}{token}"
            bbox = draw.textbbox((0, 0), candidate, font=font)
            if current and bbox[2] - bbox[0] > max_width:
                lines.append(current)
                current = token
            else:
                current = candidate
        if current:
            lines.append(current)

    if max_lines > 0 and len(lines) > max_lines:
        lines = lines[:max_lines]
        last_line = lines[-1].rstrip()
        while last_line:
            candidate = f"{last_line}…"
            bbox = draw.textbbox((0, 0), candidate, font=font)
            if bbox[2] - bbox[0] <= max_width:
                lines[-1] = candidate
                break
            last_line = last_line[:-1].rstrip()
        if not last_line:
            lines[-1] = "…"
    return "\n".join(lines)


def wrap_subtitle_preview_text(
    text: str,
    *,
    font_path: str,
    font_size: int,
    max_width: int,
    max_lines: int = 2,
) -> str:
    """Wrap one subtitle sample without letting the preview become a transcript."""
    font = ImageFont.truetype(font_path, font_size)
    draw = ImageDraw.Draw(Image.new("RGB", (max_width, max(font_size * 4, 1))))
    return _wrap_preview_text(draw, text, font, max_width, max_lines=max_lines)


def _draw_subtitle_preview(image: Image.Image, params, text: str, font_path: str):
    if not bool(getattr(params, "subtitle_enabled", False)) or not str(text or "").strip():
        return image

    canvas = image.convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    full_width = VideoAspect(params.video_aspect).to_resolution()[0]
    scale = canvas.width / full_width
    font_size = max(10, round(int(params.font_size) * scale))
    stroke_width = max(0, round(float(params.stroke_width or 0) * scale))
    font = ImageFont.truetype(font_path, font_size)
    max_width = int(canvas.width * 0.9)
    wrapped = _wrap_preview_text(draw, text, font, max_width=max_width)
    spacing = max(2, round(font_size * 0.25))
    bbox = draw.multiline_textbbox(
        (0, 0),
        wrapped,
        font=font,
        spacing=spacing,
        align="center",
        stroke_width=stroke_width,
    )
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    background_color = getattr(params, "text_background_color", False)
    if isinstance(background_color, bool):
        background_color = "#000000" if background_color else ""
    has_background = bool(background_color)
    rounded = bool(getattr(params, "rounded_subtitle_background", False)) and has_background
    pad_x = round(font_size * (0.4 if rounded else 0.6)) if has_background else 0
    pad_y = round(font_size * 0.35) if has_background else 0
    box_width = min(max_width, text_width + 2 * pad_x)
    if has_background and not rounded:
        box_width = max_width
    box_height = text_height + 2 * pad_y
    x = (canvas.width - box_width) // 2

    subtitle_position = str(getattr(params, "subtitle_position", "bottom"))
    if subtitle_position == "top":
        y = round(canvas.height * 0.05)
    elif subtitle_position == "center":
        y = (canvas.height - box_height) // 2
    elif subtitle_position == "custom":
        custom = max(0.0, min(100.0, float(getattr(params, "custom_position", 70.0))))
        y = round((canvas.height - box_height) * custom / 100)
    else:
        y = round(canvas.height * 0.95 - box_height)
    y = max(0, min(y, canvas.height - box_height))

    if has_background:
        color = Image.new("RGBA", (1, 1), str(background_color)).getpixel((0, 0))
        alpha = 140 if rounded else 255
        fill = (*color[:3], alpha)
        radius = max(4, round(font_size * 0.4)) if rounded else 0
        draw.rounded_rectangle(
            (x, y, x + box_width, y + box_height),
            radius=radius,
            fill=fill,
        )

    text_x = x + (box_width - text_width) / 2 - bbox[0]
    text_y = y + (box_height - text_height) / 2 - bbox[1]
    draw.multiline_text(
        (text_x, text_y),
        wrapped,
        font=font,
        fill=str(params.text_fore_color),
        spacing=spacing,
        align="center",
        stroke_width=stroke_width,
        stroke_fill=str(params.stroke_color),
    )
    return Image.alpha_composite(canvas, overlay).convert("RGB")


def _render_subtitle_frame(
    image: Image.Image,
    params,
    subtitle_text: str,
    font_path: str,
) -> tuple[bytes, str]:
    """Render one preview frame with the renderer selected for final output."""
    output = io.BytesIO()
    image.save(output, format="PNG")
    image_bytes = output.getvalue()
    if not bool(getattr(params, "subtitle_enabled", False)) or not str(
        subtitle_text or ""
    ).strip():
        return image_bytes, "none"

    generation_mode = getattr(params, "video_generation_mode", "balanced")
    generation_mode = getattr(generation_mode, "value", generation_mode)
    if str(generation_mode) == "balanced":
        final_canvas_height = VideoAspect(params.video_aspect).to_resolution()[1]
        style = fast_video_pipeline._subtitle_style(
            params, canvas_height=final_canvas_height
        )
        if font_path and Path(font_path).is_file():
            style = replace(style, font_file=str(font_path))
        return (
            fast_video.render_subtitle_preview_frame(
                image_bytes, subtitle_text, style
            ),
            "balanced",
        )

    rendered = _draw_subtitle_preview(image, params, subtitle_text, font_path)
    output = io.BytesIO()
    rendered.save(output, format="PNG")
    return output.getvalue(), "compatibility"


def _render_first_frame_source(*, source, params, subtitle_text: str, font_path: str):
    size = _preview_canvas_size(params.video_aspect)
    frame = _load_preview_frame(source)
    rendered = _fit_preview_frame(frame, params, size)
    image_bytes, subtitle_renderer = _render_subtitle_frame(
        rendered, params, subtitle_text, font_path
    )
    return {
        "image_bytes": image_bytes,
        "source_name": source["source_name"],
        "width": size[0],
        "height": size[1],
        "subtitle_renderer": subtitle_renderer,
    }


def render_local_first_frame_preview(
    *,
    uploaded_files,
    persisted_materials,
    params,
    subtitle_text: str,
    font_path: str,
):
    """Render the first local material as a canvas-accurate PNG preview."""
    source = _local_preview_source(uploaded_files, persisted_materials)
    if source is None:
        return None
    return _render_first_frame_source(
        source=source,
        params=params,
        subtitle_text=subtitle_text,
        font_path=font_path,
    )


def render_remote_first_frame_preview(
    *,
    image_url: str,
    source_name: str,
    params,
    subtitle_text: str,
    font_path: str,
    session=requests,
):
    """Download a trusted preview thumbnail and render it like a local first frame."""
    response = session.get(str(image_url), timeout=15)
    response.raise_for_status()
    payload = bytes(response.content)
    if not payload or len(payload) > 20 * 1024 * 1024:
        raise ValueError("preview image is empty or too large")
    suffix = Path(str(image_url).split("?", 1)[0]).suffix.lower()
    if suffix not in _LOCAL_IMAGE_EXTENSIONS:
        suffix = ".jpg"
    source = {
        "source_name": str(source_name or "Pexels 预览"),
        "suffix": suffix,
        "payload": payload,
        "path": "",
    }
    return _render_first_frame_source(
        source=source,
        params=params,
        subtitle_text=subtitle_text,
        font_path=font_path,
    )


def select_first_frame_preview_strategy(
    *, mode: str, video_source: str, has_local_materials: bool
) -> str:
    """Choose the preview source that matches the complete-video workflow."""
    if mode == "upload" or (mode == "mixed" and has_local_materials):
        return "local"
    if str(video_source or "") == "pexels_image":
        return "pexels_image"
    return "pexels"


def render_subtitle_style_preview(*, params, subtitle_text: str, font_path: str) -> bytes:
    """Render the current subtitle controls on a neutral preview canvas."""
    size = _preview_canvas_size(params.video_aspect)
    background = Image.new("RGB", size, "#30343B")
    image_bytes, _ = _render_subtitle_frame(
        background, params, subtitle_text, font_path
    )
    return image_bytes


def subtitle_style_preview_signature(params, subtitle_text: str) -> str:
    """Fingerprint every setting that can change the rendered subtitle preview."""
    generation_mode = getattr(params, "video_generation_mode", "balanced")
    generation_mode = getattr(generation_mode, "value", generation_mode)
    payload = {
        "text": str(subtitle_text or ""),
        "enabled": bool(getattr(params, "subtitle_enabled", False)),
        "generation_mode": str(generation_mode),
        "font": getattr(params, "font_name", ""),
        "size": getattr(params, "font_size", None),
        "position": getattr(params, "subtitle_position", "bottom"),
        "custom_position": getattr(params, "custom_position", None),
        "fore": getattr(params, "text_fore_color", ""),
        "stroke": getattr(params, "stroke_color", ""),
        "stroke_width": getattr(params, "stroke_width", None),
        "background": getattr(params, "text_background_color", False),
        "rounded": bool(
            getattr(params, "rounded_subtitle_background", False)
        ),
        "aspect": str(getattr(params, "video_aspect", "")),
    }
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()
