"""Configurable storage roots with backward-compatible task discovery."""

from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from app.config import config


class StorageRootError(ValueError):
    pass


class StorageRootBusyError(StorageRootError):
    pass


@dataclass(frozen=True)
class StorageRoot:
    root_id: str
    path: Path
    current: bool
    available: bool


@dataclass(frozen=True)
class StorageRootValidation:
    path: Path
    writable: bool
    free_bytes: int
    error: str | None = None


def _project_root() -> Path:
    return Path(config.root_dir).resolve()


def _default_root() -> Path:
    return _project_root() / "storage"


def _normalize(path: str | Path) -> Path:
    raw = str(path).strip()
    return Path(raw).expanduser().resolve() if raw else _default_root().resolve()


def _root_id(path: Path) -> str:
    normalized = os.path.normcase(str(path.resolve())).encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()[:16]


def current_root() -> Path:
    return _normalize(config.app.get("data_root", ""))


def configured_roots() -> tuple[StorageRoot, ...]:
    current = current_root()
    paths = [current]
    for value in config.app.get("historical_data_roots", []) or []:
        try:
            candidate = _normalize(value)
        except (OSError, ValueError):
            continue
        if candidate not in paths:
            paths.append(candidate)
    return tuple(
        StorageRoot(
            root_id=_root_id(path),
            path=path,
            current=path == current,
            available=path.is_dir(),
        )
        for path in paths
    )


def iter_task_roots() -> tuple[Path, ...]:
    return tuple(root.path / "tasks" for root in configured_roots() if root.available)


def validate_root(path: str | Path) -> StorageRootValidation:
    candidate = _normalize(path)
    if candidate == Path(candidate.anchor):
        return StorageRootValidation(candidate, False, 0, "不能直接使用磁盘根目录")
    if candidate == _project_root():
        return StorageRootValidation(candidate, False, 0, "不能使用项目根目录")

    probe_dir = candidate / ".money-write-probe"
    source = probe_dir / f"{uuid4().hex}.tmp"
    target = source.with_suffix(".renamed")
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        probe_dir.mkdir(exist_ok=True)
        with source.open("wb") as handle:
            handle.write(b"money")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(source, target)
        free_bytes = shutil.disk_usage(candidate).free
        return StorageRootValidation(candidate, True, free_bytes)
    except OSError as exc:
        return StorageRootValidation(candidate, False, 0, str(exc))
    finally:
        for probe in (source, target):
            try:
                probe.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            probe_dir.rmdir()
        except OSError:
            pass


def set_current_root(
    path: str | Path, *, active_batch_count: int
) -> StorageRoot:
    if active_batch_count:
        raise StorageRootBusyError("有批量任务正在运行，暂时不能切换存储目录")
    validation = validate_root(path)
    if not validation.writable:
        raise StorageRootError(validation.error or "目录不可写")

    previous = current_root()
    new_root = validation.path
    historical = []
    for value in config.app.get("historical_data_roots", []) or []:
        normalized = _normalize(value)
        if normalized not in {new_root} and normalized not in historical:
            historical.append(normalized)
    if previous != new_root and previous not in historical:
        historical.append(previous)

    config.app["data_root"] = str(new_root)
    config.app["historical_data_roots"] = [str(item) for item in historical]
    config.save_config()
    return StorageRoot(_root_id(new_root), new_root, True, True)


def resolve_task_dir(task_id: str, *, create: bool = False) -> Path:
    if not task_id or Path(task_id).name != task_id or task_id in {".", ".."}:
        raise StorageRootError("无效的任务编号")
    for root in configured_roots():
        candidate = root.path / "tasks" / task_id
        if root.available and candidate.is_dir():
            return candidate
    candidate = current_root() / "tasks" / task_id
    if create:
        candidate.mkdir(parents=True, exist_ok=True)
    return candidate

