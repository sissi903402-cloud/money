"""Atomic, file-backed persistence for batch manifests."""

from __future__ import annotations

import os
import hashlib
import json
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence, TYPE_CHECKING
from uuid import uuid4

from loguru import logger

from app.models.batch import (
    BatchManifest,
    BatchMode,
    BatchPhase,
    BatchStatus,
    BatchTaskRecord,
    BatchTaskStatus,
)
from app.models.schema import MaterialInfo
from app.services import storage_roots
from app.services import material_upload, task_artifacts

if TYPE_CHECKING:
    from webui.batch_workspace import BatchDraftTask


class BatchStoreError(RuntimeError):
    pass


class BatchNotFoundError(BatchStoreError):
    pass


class BatchConflictError(BatchStoreError):
    pass


_locks_guard = threading.Lock()
_locks: dict[str, threading.RLock] = {}


def _lock(batch_id: str) -> threading.RLock:
    with _locks_guard:
        return _locks.setdefault(batch_id, threading.RLock())


def _root_for_id(root_id: str) -> Path:
    for root in storage_roots.configured_roots():
        if root.root_id == root_id:
            return root.path
    raise BatchNotFoundError(f"unknown storage root: {root_id}")


def _manifest_path(batch_id: str, root_id: str) -> Path:
    return _root_for_id(root_id) / "batches" / batch_id / "batch.json"


def _read_path(path: Path) -> BatchManifest:
    return BatchManifest.model_validate_json(path.read_text(encoding="utf-8"))


def _find_path(batch_id: str, root_id: str | None = None) -> Path:
    if root_id:
        candidate = _manifest_path(batch_id, root_id)
        if candidate.is_file():
            return candidate
        raise BatchNotFoundError(batch_id)
    for root in storage_roots.configured_roots():
        if not root.available:
            continue
        candidate = root.path / "batches" / batch_id / "batch.json"
        if candidate.is_file():
            return candidate
    raise BatchNotFoundError(batch_id)


def _atomic_write(path: Path, manifest: BatchManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(manifest.model_dump_json(indent=2))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def create_batch(manifest: BatchManifest) -> BatchManifest:
    with _lock(manifest.batch_id):
        path = _manifest_path(manifest.batch_id, manifest.root_id)
        if path.exists():
            raise BatchConflictError(f"batch already exists: {manifest.batch_id}")
        saved = manifest.model_copy(
            update={"revision": 1, "updated_at": datetime.now(timezone.utc)}
        )
        _atomic_write(path, saved)
        return saved


def read_batch(batch_id: str, *, root_id: str | None = None) -> BatchManifest:
    with _lock(batch_id):
        return _read_path(_find_path(batch_id, root_id))


def write_batch(
    manifest: BatchManifest, *, expected_revision: int | None = None
) -> BatchManifest:
    with _lock(manifest.batch_id):
        path = _manifest_path(manifest.batch_id, manifest.root_id)
        if not path.is_file():
            raise BatchNotFoundError(manifest.batch_id)
        current = _read_path(path)
        if expected_revision is not None and current.revision != expected_revision:
            raise BatchConflictError(
                f"stale batch revision {expected_revision}; current is {current.revision}"
            )
        saved = manifest.model_copy(
            update={
                "revision": current.revision + 1,
                "updated_at": datetime.now(timezone.utc),
            }
        )
        _atomic_write(path, saved)
        return saved


def mutate_batch(
    batch_id: str, update: Callable[[BatchManifest], BatchManifest]
) -> BatchManifest:
    with _lock(batch_id):
        current = read_batch(batch_id)
        changed = update(current)
        if changed.batch_id != current.batch_id or changed.root_id != current.root_id:
            raise BatchStoreError("batch identity cannot change")
        return write_batch(changed, expected_revision=current.revision)


def discover_batches() -> tuple[BatchManifest, ...]:
    manifests: list[BatchManifest] = []
    for root in storage_roots.configured_roots():
        batches_dir = root.path / "batches"
        if not root.available or not batches_dir.is_dir():
            continue
        for path in batches_dir.glob("*/batch.json"):
            try:
                manifests.append(_read_path(path))
            except Exception as exc:
                logger.warning(f"skip malformed batch manifest {path}: {exc}")
    manifests.sort(key=lambda item: item.updated_at, reverse=True)
    return tuple(manifests)


@dataclass(frozen=True)
class BatchPreflightIssue:
    task_id: str
    task_index: int
    code: str
    message: str


@dataclass(frozen=True)
class BatchEditorTask:
    index: int
    task_id: str
    params: Any
    segments: tuple[Any, ...]
    material_paths: tuple[Path, ...]
    match_strategy: str
    matches: tuple[dict[str, Any], ...] = ()
    unused_material_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class BatchEditorPayload:
    manifest: BatchManifest
    tasks: tuple[BatchEditorTask, ...]


def _safe_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    blocked = (
        "api_key",
        "token",
        "password",
        "secret",
        "credential",
        "confirmation",
    )

    def sanitize(value):
        if isinstance(value, Mapping):
            return {
                str(key): sanitize(item)
                for key, item in value.items()
                if not any(word in str(key).lower() for word in blocked)
                and isinstance(item, (str, int, float, bool, list, dict, type(None)))
            }
        if isinstance(value, list):
            return [
                sanitize(item)
                for item in value
                if isinstance(item, (str, int, float, bool, list, dict, type(None)))
            ]
        return value

    return sanitize(settings)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _write_bytes_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _input_signature(
    draft: "BatchDraftTask", upload_hashes: Sequence[tuple[str, str]], settings: Mapping
) -> str:
    params = draft.params.model_dump(mode="json", warnings=False)
    params.pop("video_materials", None)
    params.pop("material_matches", None)
    payload = {
        "params": params,
        "segments": [item.model_dump(mode="json") for item in draft.segments],
        "materials": list(upload_hashes),
        "match_strategy": draft.match_strategy,
        "settings": _safe_settings(settings),
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def save_pending_batch(
    *,
    batch_id: str | None,
    title: str,
    settings: Mapping[str, Any],
    tasks: Sequence["BatchDraftTask"],
    auto_clean: bool,
) -> BatchManifest:
    existing = read_batch(batch_id) if batch_id else None
    if existing and existing.status not in {
        BatchStatus.PENDING,
        BatchStatus.REVIEW_PENDING,
        BatchStatus.COMPLETE,
        BatchStatus.PARTIAL_FAILURE,
        BatchStatus.FAILED,
    }:
        raise BatchConflictError("running batches cannot be edited")
    chosen_batch_id = batch_id or uuid4().hex
    if existing:
        root = _root_for_id(existing.root_id)
        root_id = existing.root_id
        old_by_index = {item.index: item for item in existing.tasks}
    else:
        root = storage_roots.current_root()
        root_id = storage_roots.configured_roots()[0].root_id
        old_by_index = {}

    estimated_bytes = max(
        512 * 1024 * 1024 * len(tasks),
        sum(
            upload.size if hasattr(upload, "size") else len(upload.content)
            for draft in tasks for upload in draft.uploads
        ) * 3,
    )
    if shutil.disk_usage(root).free < estimated_bytes:
        raise BatchStoreError("可用空间不足，请切换数据目录或先清理空间")

    records: list[BatchTaskRecord] = []
    for draft in sorted(tasks, key=lambda item: item.index):
        previous = old_by_index.get(draft.index)
        prepared_uploads = [
            (
                material_upload.sanitize_material_filename(upload.name),
                _sha256(content),
                content,
            )
            for upload in draft.uploads
            for content in (upload.content,)
        ]
        upload_hashes = [(name, digest) for name, digest, _ in prepared_uploads]
        signature = _input_signature(draft, upload_hashes, settings)
        task_id = previous.task_id if previous else f"{chosen_batch_id}-{draft.index:03d}"
        if previous and previous.input_signature != signature:
            # A new identity prevents old checkpoints/finals from being resumed
            # after the script, segmentation, settings, or materials changed.
            task_id = f"{chosen_batch_id}-{draft.index:03d}-{uuid4().hex[:8]}"
        task_root = root / "tasks" / task_id
        upload_root = task_root / "uploaded-materials"
        material_paths: list[str] = []
        material_hashes: dict[str, str] = {}
        absolute_paths: list[Path] = []
        for safe_name, digest, content in prepared_uploads:
            target = upload_root / safe_name
            _write_bytes_atomic(target, content)
            relative = target.relative_to(root).as_posix()
            material_paths.append(relative)
            material_hashes[relative] = digest
            absolute_paths.append(target)
        del prepared_uploads
        params = draft.params.model_copy(deep=True)
        if absolute_paths:
            params.video_source = "local"
        params.script_segments = list(draft.segments)
        params.material_match_strategy = draft.match_strategy
        if absolute_paths:
            params.video_materials = [
                MaterialInfo(provider="local", url=str(path)) for path in absolute_paths
            ]
        if settings.get("project_dirs"):
            from app.services import project_speed
            project_speed.save(task_root / project_speed.OPTIONS, {
                "reuse": bool(settings.get("reuse", True)),
                "parallel": bool(settings.get("parallel", False)),
            })
        request_path = task_artifacts.write_task_request(task_id, params)
        request_relative = request_path.relative_to(root).as_posix()

        if previous and previous.input_signature == signature:
            record = previous.model_copy(
                update={
                    "title": params.video_subject,
                    "request_path": request_relative,
                    "material_paths": material_paths,
                    "material_hashes": material_hashes,
                }
            )
        else:
            record = BatchTaskRecord(
                index=draft.index,
                task_id=task_id,
                title=params.video_subject,
                status=BatchTaskStatus.PENDING,
                input_signature=signature,
                request_path=request_relative,
                material_paths=material_paths,
                material_hashes=material_hashes,
            )
        records.append(record)

    common = {
        "title": str(title).strip() or "未命名批次",
        "settings": _safe_settings(settings),
        "auto_clean": bool(auto_clean),
        "tasks": records,
    }
    if existing:
        updated = existing.model_copy(update=common)
        return write_batch(updated, expected_revision=existing.revision)
    manifest = BatchManifest(
        root_id=root_id,
        batch_id=chosen_batch_id,
        mode=BatchMode.ANALYZE_AND_GENERATE,
        status=BatchStatus.PENDING,
        phase=BatchPhase.PENDING,
        **common,
    )
    return create_batch(manifest)


def preflight(manifest: BatchManifest, *, task_id: str | None = None) -> tuple[BatchPreflightIssue, ...]:
    root = _root_for_id(manifest.root_id)
    issues: list[BatchPreflightIssue] = []
    material_bytes = sum(
        (root / relative).stat().st_size
        for child in manifest.tasks
        for relative in child.material_paths
        if (root / relative).is_file()
    )
    required_bytes = max(
        512 * 1024 * 1024 * len(manifest.tasks), material_bytes * 3
    )
    insufficient_space = shutil.disk_usage(root).free < required_bytes
    for child in manifest.tasks:
        if task_id is not None and child.task_id != task_id:
            continue
        def issue(code: str, message: str) -> None:
            issues.append(BatchPreflightIssue(child.task_id, child.index, code, message))

        if insufficient_space:
            issue("insufficient_storage", "可用空间不足，请切换数据目录或先清理空间")

        try:
            request = task_artifacts.read_task_request(child.task_id)
            params = request["params"]
        except Exception as exc:
            issue("invalid_request", f"任务请求不可用：{exc}")
            continue
        if not str(params.video_script or "").strip():
            issue("missing_script", "缺少文案")
        if not params.script_segments:
            issue("missing_segments", "缺少分镜")
        if not child.material_paths:
            issue("missing_materials", "缺少画面素材")
        if len(child.material_paths) < len(params.script_segments):
            issue("material_count_shortage", "画面素材数量少于分镜数量")
        if not str(params.voice_name or "").strip() and not params.custom_audio_file:
            issue("missing_voice", "缺少配音")
        for relative in child.material_paths:
            path = root / relative
            if not path.is_file():
                issue("missing_file", f"素材文件不存在：{Path(relative).name}")
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != child.material_hashes.get(relative):
                issue("material_hash_mismatch", f"素材内容已变化：{path.name}")
    return tuple(issues)


def load_batch_editor(batch_id: str) -> BatchEditorPayload:
    manifest = read_batch(batch_id)
    root = _root_for_id(manifest.root_id)
    editor_tasks = []
    for child in manifest.tasks:
        request = task_artifacts.read_task_request(child.task_id)
        params = request["params"]
        editor_tasks.append(
            BatchEditorTask(
                index=child.index,
                task_id=child.task_id,
                params=params,
                segments=tuple(params.script_segments),
                material_paths=tuple(root / path for path in child.material_paths),
                match_strategy=params.material_match_strategy,
                matches=tuple(child.matches),
                unused_material_ids=tuple(child.unused_material_ids),
            )
        )
    return BatchEditorPayload(manifest=manifest, tasks=tuple(editor_tasks))
