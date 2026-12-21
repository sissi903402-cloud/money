"""Representative-frame extraction and cached local material descriptions."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Callable

import numpy as np
from moviepy import VideoFileClip
from PIL import Image, ImageOps, UnidentifiedImageError

from app.services import task_artifacts
from app.services.local_vision import (
    DESCRIPTOR_PROMPT_VERSION,
    LocalVisionError,
    LocalVisionSettings,
    VisualDescriptor,
    describe_image,
)


MAX_FRAME_WIDTH = 384
MAX_FRAME_HEIGHT = 216
MAX_CONTACT_SHEET_WIDTH = 1920
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


class MaterialVisionError(ValueError):
    """A local material cannot be decoded or described."""


@dataclass(frozen=True)
class MaterialAnalysis:
    material_id: str
    material_path: str
    content_sha256: str
    descriptor: VisualDescriptor
    cache_key: str
    cache_hit: bool
    elapsed_seconds: float


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fit_frame(image: Image.Image) -> Image.Image:
    frame = ImageOps.exif_transpose(image).convert("RGB")
    frame.thumbnail((MAX_FRAME_WIDTH, MAX_FRAME_HEIGHT), Image.Resampling.LANCZOS)
    return frame.copy()


def _sample_timestamps(duration: float, frame_count: int) -> tuple[float, ...]:
    if not math.isfinite(duration) or duration <= 0:
        return (0.0,)
    count = max(1, int(frame_count))
    safe_end = max(0.0, duration - min(0.001, duration / 1000.0))
    if count == 1:
        candidates = (safe_end / 2.0,)
    else:
        candidates = tuple(safe_end * index / (count - 1) for index in range(count))
    unique: list[float] = []
    seen: set[float] = set()
    for timestamp in candidates:
        # Video decoders generally cannot distinguish samples a few milliseconds
        # apart; coalesce them to avoid asking for the same first frame repeatedly.
        rounded = min(round(timestamp, 2), safe_end)
        if rounded not in seen:
            seen.add(rounded)
            unique.append(rounded)
    return tuple(unique) or (0.0,)


def _video_frames(path: Path, frame_count: int) -> list[Image.Image]:
    frames: list[Image.Image] = []
    try:
        with VideoFileClip(str(path), audio=False) as clip:
            for timestamp in _sample_timestamps(float(clip.duration or 0), frame_count):
                try:
                    array = clip.get_frame(timestamp)
                    frames.append(_fit_frame(Image.fromarray(np.asarray(array).astype("uint8"))))
                except Exception:
                    continue
    except Exception as exc:
        raise MaterialVisionError(f"无法读取素材 {path.name}: {exc}") from exc
    if not frames:
        raise MaterialVisionError(f"素材 {path.name} 没有可用的视频画面")
    return frames


def _image_frames(path: Path) -> list[Image.Image]:
    try:
        with Image.open(path) as image:
            return [_fit_frame(image)]
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise MaterialVisionError(f"无法读取素材 {path.name}: {exc}") from exc


def build_material_contact_sheet(
    material_path: str | Path,
    frame_count: int = 5,
) -> bytes:
    """Return a bounded JPEG containing an image or representative video frames."""
    path = Path(material_path)
    if not path.is_file():
        raise MaterialVisionError(f"素材不存在: {path.name or path}")
    frames = (
        _image_frames(path)
        if path.suffix.lower() in _IMAGE_SUFFIXES
        else _video_frames(path, frame_count)
    )
    width = min(MAX_CONTACT_SHEET_WIDTH, sum(frame.width for frame in frames))
    height = max(frame.height for frame in frames)
    sheet = Image.new("RGB", (max(1, width), max(1, height)), "black")
    x = 0
    for frame in frames:
        if x >= width:
            break
        available = width - x
        placed = frame
        if placed.width > available:
            placed = placed.copy()
            placed.thumbnail((available, height), Image.Resampling.LANCZOS)
        y = (height - placed.height) // 2
        sheet.paste(placed, (x, y))
        x += placed.width
    output = BytesIO()
    sheet.save(output, format="JPEG", quality=88, optimize=True)
    return output.getvalue()


def _cache_key(content_hash: str, settings: LocalVisionSettings) -> str:
    identity = json.dumps(
        {
            "content_sha256": content_hash,
            "model_name": settings.model_name,
            "frame_count": settings.frame_count,
            "prompt_version": DESCRIPTOR_PROMPT_VERSION,
        },
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _analysis_from_cache(path: Path, payload: dict, cache_key: str) -> MaterialAnalysis:
    descriptor_payload = payload["descriptor"]
    descriptor = VisualDescriptor(
        summary=str(descriptor_payload["summary"]),
        objects=tuple(descriptor_payload["objects"]),
        people=tuple(descriptor_payload["people"]),
        setting=str(descriptor_payload["setting"]),
        actions=tuple(descriptor_payload["actions"]),
        mood=str(descriptor_payload["mood"]),
        visible_text=tuple(descriptor_payload["visible_text"]),
    )
    return MaterialAnalysis(
        material_id=str(payload["material_id"]),
        material_path=str(path),
        content_sha256=str(payload["content_sha256"]),
        descriptor=descriptor,
        cache_key=cache_key,
        cache_hit=True,
        elapsed_seconds=0.0,
    )


def analyze_material(
    material_path: str | Path,
    settings: LocalVisionSettings,
    cache_root: str | Path,
    *,
    describe: Callable[[bytes, LocalVisionSettings], VisualDescriptor] | None = None,
) -> MaterialAnalysis:
    """Describe one material once and reuse it by content/configuration identity."""
    path = Path(material_path).resolve()
    if not path.is_file():
        raise MaterialVisionError(f"素材不存在: {path.name or path}")
    started = time.monotonic()
    content_hash = _sha256_file(path)
    cache_key = _cache_key(content_hash, settings)
    cached = task_artifacts.read_material_analysis_cache(cache_root, cache_key)
    if cached is not None:
        try:
            return _analysis_from_cache(path, cached, cache_key)
        except (KeyError, TypeError, ValueError):
            pass

    contact_sheet = build_material_contact_sheet(path, settings.frame_count)
    try:
        descriptor = (describe or describe_image)(contact_sheet, settings)
    except LocalVisionError as exc:
        raise MaterialVisionError(f"分析素材 {path.name} 失败: {exc}") from exc
    elapsed = time.monotonic() - started
    material_id = content_hash
    result = MaterialAnalysis(
        material_id=material_id,
        material_path=str(path),
        content_sha256=content_hash,
        descriptor=descriptor,
        cache_key=cache_key,
        cache_hit=False,
        elapsed_seconds=elapsed,
    )
    task_artifacts.write_material_analysis_cache(
        cache_root,
        cache_key,
        {
            "version": 1,
            "material_id": material_id,
            "content_sha256": content_hash,
            "model_name": settings.model_name,
            "frame_count": settings.frame_count,
            "prompt_version": DESCRIPTOR_PROMPT_VERSION,
            "descriptor": asdict(descriptor),
            "elapsed_seconds": elapsed,
        },
    )
    return result
