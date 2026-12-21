"""任务目录中持久化文件的安全读写。"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from loguru import logger

from app.models.schema import VideoParams
from app.utils import utils


_ARTIFACT_SCHEMA_VERSION = 1
_CACHE_KEY_RE = re.compile(r"^[a-f0-9]{32,128}$")
_FALLBACK_REASON_RE = re.compile(r"^[a-z0-9_]*$")


def _script_file(task_id: str) -> Path:
    """返回任务脚本清单路径，并复用统一的任务目录创建逻辑。"""
    return Path(utils.task_dir(task_id)) / "script.json"


def _task_request_file(task_id: str) -> Path:
    return Path(utils.task_dir(task_id)) / "task-request.json"


def _pipeline_checkpoint_file(task_id: str) -> Path:
    return Path(utils.task_dir(task_id)) / "pipeline-checkpoint.json"


def _segment_timeline_file(task_id: str) -> Path:
    return Path(utils.task_dir(task_id)) / "segment-timeline.json"


def _material_selection_file(task_id: str) -> Path:
    return Path(utils.task_dir(task_id)) / "material-selection.json"


def _write_json_atomic(target: Path, payload: Mapping[str, Any]) -> None:
    """
    在目标目录内原子写入 JSON，避免进程中断留下半个文件。

    临时文件和目标文件必须位于同一目录，才能保证 ``os.replace`` 在常见
    本地文件系统和 Docker 挂载目录中保持原子替换语义。写入成功前不会修改
    现有文件；异常时只清理本次创建的临时文件，并把错误交给调用方决定是否
    影响主流程。
    """
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(
                payload,
                temp_file,
                ensure_ascii=False,
                indent=4,
                default=lambda value: value.__dict__,
            )
            temp_file.write("\n")
            temp_file.flush()
            os.fsync(temp_file.fileno())

        os.replace(temp_path, target)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _material_cache_file(cache_root: str | Path, cache_key: str) -> Path:
    if not _CACHE_KEY_RE.fullmatch(str(cache_key)):
        raise ValueError("invalid material analysis cache key")
    return Path(cache_root) / f"{cache_key}.json"


def _subtitle_asr_task_root(task_id: str | Path) -> Path:
    if isinstance(task_id, Path):
        return task_id.resolve()
    return Path(utils.task_dir(task_id))


def _subtitle_asr_chunk_file(task_id: str | Path, cache_id: str) -> Path:
    if not _CACHE_KEY_RE.fullmatch(str(cache_id)):
        raise ValueError("invalid subtitle ASR cache key")
    return _subtitle_asr_task_root(task_id) / "subtitle-asr-chunks" / f"{cache_id}.json"


def _validated_subtitle_asr_chunk(
    payload: Mapping[str, Any], *, expected_cache_id: str
) -> dict[str, Any]:
    try:
        if int(payload["version"]) != _ARTIFACT_SCHEMA_VERSION:
            raise ValueError("unsupported subtitle ASR chunk version")
        if str(payload["cache_id"]) != expected_cache_id:
            raise ValueError("subtitle ASR cache id mismatch")
        index = int(payload["index"])
        start = float(payload["start"])
        end = float(payload["end"])
        context_start = float(payload["context_start"])
        context_end = float(payload["context_end"])
        elapsed_seconds = float(payload["elapsed_seconds"])
        fingerprint = tuple(str(value) for value in payload["model_fingerprint"])
        failure_reason = str(payload.get("failure_reason", ""))
        raw_tokens = payload["tokens"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid subtitle ASR chunk") from exc
    if not (
        index > 0
        and all(
            math.isfinite(value)
            for value in (start, end, context_start, context_end, elapsed_seconds)
        )
        and 0 <= context_start <= start < end <= context_end
        and elapsed_seconds >= 0
        and len(fingerprint) == 3
        and all(fingerprint)
        and len(failure_reason) <= 240
        and isinstance(raw_tokens, list)
    ):
        raise ValueError("invalid subtitle ASR chunk")

    tokens = []
    previous_end = context_start
    for raw_token in raw_tokens:
        try:
            text = str(raw_token["text"])
            token_start = float(raw_token["start"])
            token_end = float(raw_token["end"])
            probability = raw_token.get("probability")
            probability = None if probability is None else float(probability)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid subtitle ASR token") from exc
        if not (
            text
            and math.isfinite(token_start)
            and math.isfinite(token_end)
            and context_start <= token_start < token_end <= context_end
            and token_start >= previous_end
            and (
                probability is None
                or (math.isfinite(probability) and 0 <= probability <= 1)
            )
        ):
            raise ValueError("invalid subtitle ASR token")
        tokens.append(
            {
                "text": text,
                "start": token_start,
                "end": token_end,
                "probability": probability,
            }
        )
        previous_end = token_end
    return {
        "version": _ARTIFACT_SCHEMA_VERSION,
        "cache_id": expected_cache_id,
        "index": index,
        "start": start,
        "end": end,
        "context_start": context_start,
        "context_end": context_end,
        "model_fingerprint": list(fingerprint),
        "tokens": tokens,
        "elapsed_seconds": elapsed_seconds,
        "failure_reason": failure_reason,
    }


def write_subtitle_asr_chunk(
    task_id: str | Path,
    cache_id: str,
    payload: Mapping[str, Any],
) -> Path:
    target = _subtitle_asr_chunk_file(task_id, cache_id)
    validated = _validated_subtitle_asr_chunk(
        {
            **dict(payload),
            "version": _ARTIFACT_SCHEMA_VERSION,
            "cache_id": cache_id,
        },
        expected_cache_id=cache_id,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(target, validated)
    return target


def read_subtitle_asr_chunk(
    task_id: str | Path,
    cache_id: str,
) -> dict[str, Any] | None:
    target = _subtitle_asr_chunk_file(task_id, cache_id)
    try:
        with target.open("r", encoding="utf-8") as cache_file:
            payload = json.load(cache_file)
        if not isinstance(payload, dict):
            return None
        return _validated_subtitle_asr_chunk(
            payload, expected_cache_id=cache_id
        )
    except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError):
        return None


def subtitle_asr_manifest(task_id: str | Path) -> tuple[dict[str, Any], ...]:
    cache_dir = _subtitle_asr_task_root(task_id) / "subtitle-asr-chunks"
    records = []
    try:
        candidates = tuple(cache_dir.glob("*.json"))
    except OSError:
        return ()
    for candidate in candidates:
        cache_id = candidate.stem
        if not _CACHE_KEY_RE.fullmatch(cache_id):
            continue
        record = read_subtitle_asr_chunk(task_id, cache_id)
        if record is not None:
            records.append(record)
    return tuple(sorted(records, key=lambda item: (item["index"], item["cache_id"])))


def write_material_analysis_cache(
    cache_root: str | Path,
    cache_key: str,
    payload: Mapping[str, Any],
) -> Path:
    """Atomically persist a reusable, non-secret local visual descriptor."""
    target = _material_cache_file(cache_root, cache_key)
    target.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(target, payload)
    return target


def read_material_analysis_cache(
    cache_root: str | Path,
    cache_key: str,
) -> dict[str, Any] | None:
    target = _material_cache_file(cache_root, cache_key)
    try:
        with target.open("r", encoding="utf-8") as cache_file:
            payload = json.load(cache_file)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return payload if isinstance(payload, dict) else None


def write_script_data(task_id: str, payload: Mapping[str, Any]) -> None:
    """创建或完整替换任务的 ``script.json`` 清单。"""
    _write_json_atomic(_script_file(task_id), payload)


def patch_script_data(task_id: str, **updates: Any) -> bool:
    """
    在保留原有字段的前提下补充任务清单，失败时返回 ``False``。

    素材来源属于辅助诊断信息，不能因为文件权限、磁盘瞬时异常或历史文件损坏
    阻断视频生成。因此该入口会记录完整异常并降级；首次创建任务清单仍使用
    ``write_script_data``，由主流程决定基础任务数据写入失败时如何处理。
    """
    try:
        target = _script_file(task_id)
        with target.open("r", encoding="utf-8") as script_file:
            payload = json.load(script_file)
        if not isinstance(payload, dict):
            raise ValueError("task script data must be a JSON object")

        payload.update(updates)
        _write_json_atomic(target, payload)
        return True
    except FileNotFoundError:
        # ``download_videos`` 也可能被测试、脚本或第三方代码独立调用，此时没有
        # 任务清单属于正常场景，不应制造警告或为了辅助记录创建残缺文件。
        logger.debug(
            f"skip task script update because script.json does not exist: "
            f"task_id={task_id}"
        )
        return False
    except Exception as exc:
        logger.warning(
            "failed to update task script data: "
            f"task_id={task_id}, fields={sorted(updates)}, "
            f"error={type(exc).__name__}, detail={exc}"
        )
        return False


def write_task_request(
    task_id: str,
    params: VideoParams,
    *,
    stop_at: str = "video",
    source_task_id: str | None = None,
) -> Path:
    """Persist a validated, non-secret generation request for later resume."""
    payload = {
        "version": _ARTIFACT_SCHEMA_VERSION,
        "stop_at": str(stop_at or "video"),
        "source_task_id": str(source_task_id) if source_task_id else None,
        "params": params.model_dump(mode="json", warnings=False),
    }
    target = _task_request_file(task_id)
    _write_json_atomic(target, payload)
    return target


def read_task_request(task_id: str) -> dict[str, Any]:
    """Read and validate a persisted generation request."""
    target = _task_request_file(task_id)
    with target.open("r", encoding="utf-8") as request_file:
        payload = json.load(request_file)
    if not isinstance(payload, dict):
        raise ValueError("task request must be a JSON object")
    if payload.get("version") != _ARTIFACT_SCHEMA_VERSION:
        raise ValueError("unsupported task request version")
    params = payload.get("params")
    if not isinstance(params, dict):
        raise ValueError("task request params must be a JSON object")
    return {
        **payload,
        "params": VideoParams.model_validate(params),
    }


def write_pipeline_checkpoint(
    task_id: str,
    *,
    stage: str,
    artifacts: Mapping[str, Any],
) -> Path:
    """Atomically replace the latest resumable pipeline checkpoint."""
    payload = {
        "version": _ARTIFACT_SCHEMA_VERSION,
        "stage": str(stage),
        "artifacts": dict(artifacts),
    }
    target = _pipeline_checkpoint_file(task_id)
    _write_json_atomic(target, payload)
    return target


def read_pipeline_checkpoint(task_id: str) -> dict[str, Any]:
    """Read the latest checkpoint and reject unsupported/corrupt structures."""
    target = _pipeline_checkpoint_file(task_id)
    with target.open("r", encoding="utf-8") as checkpoint_file:
        payload = json.load(checkpoint_file)
    if not isinstance(payload, dict):
        raise ValueError("pipeline checkpoint must be a JSON object")
    if payload.get("version") != _ARTIFACT_SCHEMA_VERSION:
        raise ValueError("unsupported pipeline checkpoint version")
    if not isinstance(payload.get("stage"), str) or not isinstance(
        payload.get("artifacts"), dict
    ):
        raise ValueError("invalid pipeline checkpoint structure")
    balanced = payload["artifacts"].get("balanced_video")
    if balanced is not None:
        _validate_balanced_video_artifacts(balanced)
    return payload


def write_material_selection(
    task_id: str,
    *,
    canonical_segment_signature: str,
    selected_material_ids: Sequence[str],
    unused_material_ids: Sequence[str],
    source_counts: Mapping[str, int],
) -> Path:
    """Persist the exact selected subset used by the generation timeline."""
    signature = str(canonical_segment_signature)
    selected = [str(value) for value in selected_material_ids]
    unused = [str(value) for value in unused_material_ids]
    counts = {str(key): int(value) for key, value in source_counts.items()}
    if not _CACHE_KEY_RE.fullmatch(signature):
        raise ValueError("invalid canonical segment signature")
    if any(not _CACHE_KEY_RE.fullmatch(value) for value in selected + unused):
        raise ValueError("invalid material selection id")
    if len(set(selected + unused)) != len(selected) + len(unused):
        raise ValueError("material selection contains duplicate ids")
    if any(value < 0 for value in counts.values()):
        raise ValueError("material selection source counts cannot be negative")
    payload = {
        "version": _ARTIFACT_SCHEMA_VERSION,
        "canonical_segment_signature": signature,
        "selected_material_ids": selected,
        "unused_material_ids": unused,
        "source_counts": counts,
    }
    target = _material_selection_file(task_id)
    _write_json_atomic(target, payload)
    return target


def read_material_selection(task_id: str) -> dict[str, Any]:
    target = _material_selection_file(task_id)
    with target.open("r", encoding="utf-8") as selection_file:
        payload = json.load(selection_file)
    if not isinstance(payload, dict) or payload.get("version") != _ARTIFACT_SCHEMA_VERSION:
        raise ValueError("unsupported material selection version")
    required = {
        "canonical_segment_signature",
        "selected_material_ids",
        "unused_material_ids",
        "source_counts",
    }
    if not required.issubset(payload):
        raise ValueError("invalid material selection structure")
    return payload


def _validate_balanced_video_artifacts(payload: Any) -> None:
    if not isinstance(payload, dict):
        raise ValueError("invalid balanced video artifacts")
    if not isinstance(payload.get("pipeline_version"), str):
        raise ValueError("invalid balanced pipeline version")
    if payload.get("codec") not in {"h264_nvenc", "libx264"}:
        raise ValueError("invalid balanced video codec")
    fallback_reason = payload.get("fallback_reason", "")
    if not isinstance(fallback_reason, str) or not _FALLBACK_REASON_RE.fullmatch(
        fallback_reason
    ):
        raise ValueError("invalid balanced fallback reason")
    segments = payload.get("segments")
    if not isinstance(segments, list):
        raise ValueError("invalid balanced video segments")
    for item in segments:
        if not isinstance(item, dict) or not isinstance(item.get("index"), int):
            raise ValueError("invalid balanced segment entry")
        if not _CACHE_KEY_RE.fullmatch(str(item.get("fingerprint", ""))):
            raise ValueError("invalid balanced segment fingerprint")
        if not isinstance(item.get("output_path"), str):
            raise ValueError("invalid balanced segment output")
        media = item.get("media")
        required_media = {
            "codec",
            "width",
            "height",
            "fps",
            "duration",
            "pixel_format",
            "time_base",
        }
        if not isinstance(media, dict) or not required_media.issubset(media):
            raise ValueError("invalid balanced segment media facts")


def write_segment_timeline(task_id: str, timeline):
    from app.services import segment_timeline

    return segment_timeline.write_timeline_file(
        _segment_timeline_file(task_id), timeline
    )


def read_segment_timeline(
    task_id: str,
    *,
    expected_audio_sha256: str,
    expected_script_sha256: str,
):
    from app.services import segment_timeline

    return segment_timeline.read_timeline_file(
        _segment_timeline_file(task_id),
        expected_audio_sha256=expected_audio_sha256,
        expected_script_sha256=expected_script_sha256,
    )


def copy_reusable_task_inputs(
    source_task_id: str,
    target_task_id: str,
    paths: Sequence[str],
) -> list[str]:
    """Copy selected source-task files into an isolated target-task directory."""
    source_root = Path(utils.task_dir(source_task_id)).resolve()
    target_root = Path(utils.task_dir(target_task_id)).resolve()
    destination_root = target_root / "reused-inputs"
    destination_root.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    for index, raw_path in enumerate(paths, start=1):
        source = Path(raw_path).resolve()
        try:
            source.relative_to(source_root)
        except ValueError as exc:
            raise ValueError("reusable input is outside the source task") from exc
        if not source.is_file():
            raise ValueError("reusable input is not a regular source task file")

        destination = destination_root / source.name
        if destination.exists():
            destination = destination_root / f"{index}-{source.name}"
        shutil.copy2(source, destination)
        copied.append(os.fspath(destination))

    return copied
