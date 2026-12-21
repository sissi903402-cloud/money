"""Allowlisted task cleanup and storage usage reporting."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from app.services import fast_video, storage_roots


class UnsafeCleanupPath(ValueError):
    pass


@dataclass(frozen=True)
class CleanupEntry:
    path: Path
    size: int


@dataclass(frozen=True)
class CleanupPlan:
    task_id: str
    task_root: Path
    entries: tuple[CleanupEntry, ...]
    reclaimable_bytes: int
    removes_retry_inputs: bool = False


@dataclass(frozen=True)
class CleanupResult:
    deleted_count: int = 0
    deleted_bytes: int = 0
    failed: tuple[str, ...] = ()


@dataclass(frozen=True)
class StorageCategoryUsage:
    category: str
    bytes: int
    file_count: int


_RECLAIMABLE_DIRS = {
    "uploaded-materials",
    "reused-inputs",
    "materials",
    "frames",
    "segments",
    "temp",
    "intermediate",
}
_PRESERVED_FILES = {
    "task-request.json",
    "script.json",
    "material-selection.json",
    "pipeline-checkpoint.json",
    "thumbnail.jpg",
    "thumbnail.jpeg",
    "thumbnail.png",
}
_INTERMEDIATE_PREFIXES = (
    "audio",
    "subtitle",
    "combined",
    "concat",
    "segment-",
    "clip-",
    "temp-",
    "narration",
)
_FINAL_RE = re.compile(r"^final-\d+\.(?:mp4|mov|mkv|webm)$", re.IGNORECASE)


def _assert_inside(path: Path, root: Path) -> Path:
    root_resolved = root.resolve()
    if path.is_symlink():
        raise UnsafeCleanupPath(f"refusing symlink cleanup target: {path}")
    resolved = path.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise UnsafeCleanupPath(f"cleanup target is outside task: {path}") from exc
    if resolved == root_resolved:
        raise UnsafeCleanupPath("individual cleanup entries cannot be the task root")
    return resolved


def _safe_files_under(directory: Path, task_root: Path):
    if directory.is_symlink():
        raise UnsafeCleanupPath(f"refusing symlink directory: {directory}")
    if not directory.is_dir():
        return
    for walk_root, dirnames, filenames in os.walk(directory, followlinks=False):
        base = Path(walk_root)
        for name in list(dirnames):
            child = base / name
            if child.is_symlink():
                raise UnsafeCleanupPath(f"refusing symlink directory: {child}")
        for name in filenames:
            path = base / name
            resolved = _assert_inside(path, task_root)
            yield CleanupEntry(resolved, resolved.stat().st_size)


def build_cleanup_plan(task_id: str) -> CleanupPlan:
    task_root = storage_roots.resolve_task_dir(task_id)
    if not task_root.is_dir():
        raise FileNotFoundError(task_id)
    if task_root.is_symlink():
        raise UnsafeCleanupPath("task directory is a symlink")
    resolved_task_root = task_root.resolve()
    allowed_parents = {
        root.resolve()
        for root in storage_roots.iter_task_roots()
        if root.is_dir() and not root.is_symlink()
    }
    if resolved_task_root.parent not in allowed_parents or resolved_task_root.name != task_id:
        raise UnsafeCleanupPath("task directory is outside registered task roots")
    entries: list[CleanupEntry] = []
    for directory_name in _RECLAIMABLE_DIRS:
        entries.extend(_safe_files_under(task_root / directory_name, task_root) or ())
    for path in task_root.iterdir():
        if not path.is_file() or path.name in _PRESERVED_FILES or _FINAL_RE.match(path.name):
            continue
        if path.name.lower().startswith(_INTERMEDIATE_PREFIXES):
            resolved = _assert_inside(path, task_root)
            entries.append(CleanupEntry(resolved, resolved.stat().st_size))
    unique = {entry.path: entry for entry in entries}
    ordered = tuple(unique[path] for path in sorted(unique, key=lambda item: str(item)))
    retry_input_roots = tuple(
        (resolved_task_root / name).resolve()
        for name in ("uploaded-materials", "reused-inputs")
    )
    removes_retry_inputs = any(
        any(entry.path.is_relative_to(root) for root in retry_input_roots)
        for entry in ordered
    )
    return CleanupPlan(
        task_id=task_id,
        task_root=resolved_task_root,
        entries=ordered,
        reclaimable_bytes=sum(entry.size for entry in ordered),
        removes_retry_inputs=removes_retry_inputs,
    )


def clean_reclaimable(plan: CleanupPlan) -> CleanupResult:
    current_root = storage_roots.resolve_task_dir(plan.task_id)
    if (
        current_root.is_symlink()
        or current_root.resolve() != plan.task_root.resolve()
        or current_root.resolve().name != plan.task_id
    ):
        raise UnsafeCleanupPath("task directory changed or is unsafe")
    validated = [(_assert_inside(entry.path, plan.task_root), entry) for entry in plan.entries]
    deleted_count = 0
    deleted_bytes = 0
    failed = []
    for path, entry in validated:
        try:
            checked = _assert_inside(path, plan.task_root)
            if checked.is_file():
                checked.unlink()
                deleted_count += 1
                deleted_bytes += entry.size
        except OSError as exc:
            failed.append(f"{path.name}: {exc}")
    for directory_name in _RECLAIMABLE_DIRS:
        directory = plan.task_root / directory_name
        if directory.is_dir() and not directory.is_symlink():
            for candidate in sorted(directory.rglob("*"), reverse=True):
                if candidate.is_dir() and not candidate.is_symlink():
                    try:
                        candidate.rmdir()
                    except OSError:
                        pass
            try:
                directory.rmdir()
            except OSError:
                pass
    return CleanupResult(deleted_count, deleted_bytes, tuple(failed))


def validate_final_outputs(task_id: str) -> tuple[Path, ...]:
    task_root = storage_roots.resolve_task_dir(task_id)
    valid = []
    if not task_root.is_dir():
        return ()
    for path in sorted(task_root.iterdir()):
        if (
            not path.is_file()
            or path.is_symlink()
            or not _FINAL_RE.fullmatch(path.name)
            or path.stat().st_size <= 0
        ):
            continue
        try:
            fast_video.probe_media(str(path))
        except Exception:
            continue
        valid.append(path)
    return tuple(valid)


def delete_task_tree(task_id: str) -> CleanupResult:
    task_root = storage_roots.resolve_task_dir(task_id)
    if not task_root.is_dir() or task_root.is_symlink():
        raise UnsafeCleanupPath("task directory is unavailable or unsafe")
    resolved = task_root.resolve()
    allowed_parents = {
        root.resolve()
        for root in storage_roots.iter_task_roots()
        if root.is_dir() and not root.is_symlink()
    }
    if resolved.parent not in allowed_parents or resolved.name != task_id:
        raise UnsafeCleanupPath("task directory is outside registered task roots")
    size, count = _directory_size(resolved)
    shutil.rmtree(resolved)
    return CleanupResult(count, size, ())


def _directory_size(root: Path) -> tuple[int, int]:
    size = 0
    count = 0
    if not root.is_dir() or root.is_symlink():
        return size, count
    for walk_root, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(walk_root)
        dirnames[:] = [name for name in dirnames if not (base / name).is_symlink()]
        for name in filenames:
            path = base / name
            if path.is_symlink():
                continue
            try:
                size += path.stat().st_size
                count += 1
            except OSError:
                continue
    return size, count


def storage_usage(root: Path) -> tuple[StorageCategoryUsage, ...]:
    root = Path(root).resolve()
    categories = {
        "task_reclaimable": (0, 0),
        "finals": (0, 0),
        "video_cache": _directory_size(root / "cache_videos"),
        "image_cache": _directory_size(root / "cache_images"),
        "material_search_cache": _directory_size(root / "cache_material_search"),
        "vision_cache": _directory_size(root / "cache" / "local-vision"),
        "temp": _directory_size(root / "temp"),
    }
    tasks_root = root / "tasks"
    if tasks_root.is_dir():
        for task_root in tasks_root.iterdir():
            if not task_root.is_dir() or task_root.is_symlink():
                continue
            try:
                plan = build_cleanup_plan(task_root.name)
                old_size, old_count = categories["task_reclaimable"]
                categories["task_reclaimable"] = (
                    old_size + plan.reclaimable_bytes,
                    old_count + len(plan.entries),
                )
            except (OSError, UnsafeCleanupPath):
                pass
            for final in task_root.iterdir():
                if final.is_file() and not final.is_symlink() and _FINAL_RE.match(final.name):
                    old_size, old_count = categories["finals"]
                    categories["finals"] = (old_size + final.stat().st_size, old_count + 1)
    return tuple(
        StorageCategoryUsage(category, values[0], values[1])
        for category, values in categories.items()
    )
