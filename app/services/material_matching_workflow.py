"""Durable local-vision matching over files already persisted on disk."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from loguru import logger

from app.services import (
    local_vision,
    material_matcher,
    material_plan,
    material_upload,
    material_vision,
    video_resource_gate,
)
from app.services.material_matcher import MaterialMatch
from app.services.segmented_script import ScriptSegment


@dataclass(frozen=True)
class MatchProgress:
    stage: str
    current: int
    total: int
    filename: str = ""
    cache_hit: bool = False


@dataclass(frozen=True)
class PersistedMatchResult:
    matches: tuple[MaterialMatch, ...]
    name_by_id: dict[str, str]
    unused_material_ids: tuple[str, ...]
    signature: str


def material_input_signature(
    paths: Sequence[Path], segments: Sequence[ScriptSegment]
) -> str:
    digest = hashlib.sha256()
    for segment in segments:
        digest.update(
            f"{segment.index}\0{segment.title}\0{segment.text}\0".encode("utf-8")
        )
    for path in material_upload.sort_uploads_by_filename_number(paths):
        resolved = Path(path).resolve()
        digest.update(resolved.name.encode("utf-8"))
        with resolved.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def match_persisted_materials(
    paths: Sequence[Path],
    segments: Sequence[ScriptSegment],
    *,
    cache_root: Path,
    progress: Callable[[MatchProgress], None] | None = None,
) -> PersistedMatchResult:
    ordered = tuple(
        Path(path).resolve()
        for path in material_upload.sort_uploads_by_filename_number(paths)
    )
    pool = material_plan.summarize_material_pool(len(segments), len(ordered))
    if not pool.ready:
        raise material_matcher.MaterialMatchError(
            f"素材不足，还缺少 {pool.missing_count} 份"
        )
    if any(not path.is_file() for path in ordered):
        missing = next(path for path in ordered if not path.is_file())
        raise material_matcher.MaterialMatchError(f"素材不存在：{missing.name}")

    settings = local_vision.configured_settings()
    health = local_vision.check_local_vision(settings)
    if not health.service_available or not health.model_present:
        raise material_matcher.MaterialMatchError(
            health.error or health.guidance or "本地多模态模型不可用"
        )

    signature = material_input_signature(ordered, segments)
    analyses = []
    name_by_id: dict[str, str] = {}
    cache_root = Path(cache_root)
    try:
        with video_resource_gate.acquire_local_vision(
            f"visual-match-{signature[:12]}", settings.request_timeout_seconds
        ):
            for index, path in enumerate(ordered, start=1):
                analysis = material_vision.analyze_material(path, settings, cache_root)
                analyses.append(analysis)
                name_by_id[analysis.material_id] = path.name
                if progress:
                    progress(
                        MatchProgress(
                            "analysis",
                            index,
                            len(ordered),
                            path.name,
                            analysis.cache_hit,
                        )
                    )

            checkpoint = cache_root / "matches" / f"{signature}.json"

            def matching_progress(current: int, total: int) -> None:
                if progress:
                    progress(MatchProgress("matching", current, total))

            result = material_matcher.match_material_pool(
                segments,
                analyses,
                settings,
                checkpoint_path=checkpoint,
                progress=matching_progress,
            )
            persisted = PersistedMatchResult(
                matches=tuple(result.matches),
                name_by_id=name_by_id,
                unused_material_ids=tuple(result.unused_material_ids),
                signature=signature,
            )
            if progress:
                progress(MatchProgress("complete", len(ordered), len(ordered)))
            return persisted
    except TimeoutError as exc:
        raise material_matcher.MaterialMatchingUnavailable(
            "视频正在使用显卡，画面分析暂未开始；请稍后直接重试"
        ) from exc
    finally:
        try:
            local_vision.release_model(settings)
        except local_vision.LocalVisionError as exc:
            logger.warning(f"failed to release local vision model after matching: {exc}")

