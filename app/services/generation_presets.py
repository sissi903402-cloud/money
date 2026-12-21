"""Atomic storage and safe projection for named generation presets."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from loguru import logger

from app.models.generation_preset import GenerationPreset
from app.models.schema import VideoParams
from app.services import storage_roots


class PresetError(RuntimeError):
    pass


class InvalidPresetNameError(PresetError):
    pass


class PresetConflictError(PresetError):
    pass


class PresetNotFoundError(PresetError):
    pass


_LOCK = threading.RLock()
_INVALID_NAME_CHARS = frozenset('<>:"/\\|?*')
_EXCLUDED_PARAM_KEYS = frozenset(
    {
        "video_subject",
        "video_script",
        "video_terms",
        "video_materials",
        "script_segments",
        "material_matches",
        "custom_audio_file",
        "bgm_file",
        "storyboard_project",
    }
)
_CREDENTIAL_MARKERS = (
    "api_key",
    "api_keys",
    "api_token",
    "access_key",
    "secret_key",
    "password",
    "credential",
)


def _store_dir() -> Path:
    return storage_roots.current_root() / "presets" / "generation"


def _metadata_path() -> Path:
    return _store_dir() / "metadata.json"


def _validate_name(name: str) -> str:
    normalized = str(name).strip()
    if (
        not normalized
        or len(normalized) > 80
        or normalized.endswith((".", " "))
        or any(char in _INVALID_NAME_CHARS or ord(char) < 32 for char in normalized)
    ):
        raise InvalidPresetNameError("预设名称为空或包含 Windows 不支持的字符")
    return normalized


def _preset_path(name: str) -> Path:
    digest = hashlib.sha256(name.casefold().encode("utf-8")).hexdigest()
    return _store_dir() / f"preset-{digest}.json"


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_preset(path: Path) -> GenerationPreset:
    return GenerationPreset.model_validate_json(path.read_text(encoding="utf-8"))


def _strip_credentials(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _strip_credentials(item)
            for key, item in value.items()
            if not any(marker in str(key).casefold() for marker in _CREDENTIAL_MARKERS)
        }
    if isinstance(value, list):
        return [_strip_credentials(item) for item in value]
    return value


def project_preset_params(params: VideoParams | Mapping[str, Any]) -> dict[str, Any]:
    """Return only reusable, model-validated, non-file generation settings."""
    raw = (
        params.model_dump(mode="json", warnings=False)
        if isinstance(params, VideoParams)
        else dict(params)
    )
    raw = _strip_credentials(raw)
    safe = {key: value for key, value in raw.items() if key not in _EXCLUDED_PARAM_KEYS}
    safe["video_subject"] = ""
    validated = VideoParams.model_validate(safe).model_dump(mode="json", warnings=False)
    return {
        key: value
        for key, value in validated.items()
        if key not in _EXCLUDED_PARAM_KEYS and key != "video_subject"
    }


def validate_preset_params(params: Mapping[str, Any]) -> dict[str, Any]:
    return project_preset_params(params)


def list_presets() -> tuple[GenerationPreset, ...]:
    with _LOCK:
        result: list[GenerationPreset] = []
        root = _store_dir()
        if not root.is_dir():
            return ()
        for path in root.glob("preset-*.json"):
            try:
                result.append(_read_preset(path))
            except Exception as exc:
                logger.warning(f"skip malformed generation preset {path}: {exc}")
        result.sort(key=lambda item: item.name.casefold())
        return tuple(result)


def _find(name: str) -> GenerationPreset | None:
    wanted = _validate_name(name).casefold()
    return next((item for item in list_presets() if item.name.casefold() == wanted), None)


def get_preset(name: str) -> GenerationPreset:
    with _LOCK:
        preset = _find(name)
        if preset is None:
            raise PresetNotFoundError(name)
        return preset


def save_preset(
    name: str, params: VideoParams | Mapping[str, Any], *, overwrite: bool = False
) -> GenerationPreset:
    with _LOCK:
        normalized = _validate_name(name)
        existing = _find(normalized)
        if existing and not overwrite:
            raise PresetConflictError(normalized)
        if existing:
            # Windows treats case-only filename differences as the same file.
            # An explicit overwrite updates the existing preset without silently
            # changing the user-visible spelling of its name.
            normalized = existing.name
        now = datetime.now(timezone.utc)
        preset = GenerationPreset(
            name=normalized,
            params=project_preset_params(params),
            created_at=existing.created_at if existing else now,
            updated_at=now,
        )
        _atomic_write_json(_preset_path(normalized), preset.model_dump(mode="json"))
        return preset


def rename_preset(old_name: str, new_name: str) -> GenerationPreset:
    with _LOCK:
        old = get_preset(old_name)
        was_default = get_default_name() == old.name
        normalized = _validate_name(new_name)
        collision = _find(normalized)
        if collision and collision.name.casefold() != old.name.casefold():
            raise PresetConflictError(normalized)
        renamed = GenerationPreset(
            name=normalized,
            params=old.params,
            created_at=old.created_at,
            updated_at=datetime.now(timezone.utc),
        )
        _atomic_write_json(_preset_path(normalized), renamed.model_dump(mode="json"))
        old_path = _preset_path(old.name)
        if old_path != _preset_path(normalized):
            old_path.unlink(missing_ok=True)
        if was_default:
            set_default_name(normalized)
        return renamed


def delete_preset(name: str) -> None:
    with _LOCK:
        preset = get_preset(name)
        _preset_path(preset.name).unlink(missing_ok=True)
        if get_default_name() == preset.name:
            set_default_name(None)


def get_default_name() -> str | None:
    with _LOCK:
        path = _metadata_path()
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8")).get("default_name")
            if not value:
                return None
            return get_preset(str(value)).name
        except Exception as exc:
            logger.warning(f"ignore invalid generation preset metadata {path}: {exc}")
            return None


def set_default_name(name: str | None) -> None:
    with _LOCK:
        normalized = get_preset(name).name if name is not None else None
        _atomic_write_json(_metadata_path(), {"version": 1, "default_name": normalized})

