"""Choose a safe retry path for failed durable generation tasks."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from app.services import storage_roots, task_artifacts


class RetryAction(str, Enum):
    RESUME = "resume"
    RESTART = "restart"
    NEEDS_INPUT = "needs_input"


@dataclass(frozen=True)
class RetryDecision:
    action: RetryAction
    missing_inputs: tuple[str, ...] = ()
    reason: str = ""


class MissingRetryInputs(ValueError):
    def __init__(self, missing_inputs: tuple[str, ...]):
        self.missing_inputs = tuple(missing_inputs)
        super().__init__("缺少原任务输入：" + "、".join(self.missing_inputs))


def _task_owned_file(task_root: Path, raw_path: str) -> bool:
    candidate = Path(raw_path)
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(task_root)
    except (OSError, RuntimeError, ValueError):
        return False
    return resolved.is_file() and not candidate.is_symlink()


def _required_input_paths(params) -> tuple[str, ...]:
    paths: list[str] = []
    if str(params.video_source or "") == "local":
        for material in params.video_materials or []:
            path = str(getattr(material, "url", "") or "")
            if path:
                paths.append(path)
    custom_audio = str(params.custom_audio_file or "")
    if custom_audio:
        paths.append(custom_audio)
    return tuple(paths)


def plan_failed_task_retry(task_id: str) -> RetryDecision:
    """Inspect durable state and choose resume, restart, or required user input."""
    try:
        request = task_artifacts.read_task_request(task_id)
    except (FileNotFoundError, OSError, ValueError) as exc:
        return RetryDecision(
            RetryAction.NEEDS_INPUT,
            ("任务配置",),
            f"saved request is unavailable: {exc}",
        )

    task_root = storage_roots.resolve_task_dir(task_id).resolve()
    missing = tuple(
        Path(path).name or "未知文件"
        for path in _required_input_paths(request["params"])
        if not _task_owned_file(task_root, path)
    )
    if missing:
        return RetryDecision(
            RetryAction.NEEDS_INPUT,
            missing,
            "原任务输入文件已缺失或不再安全可用",
        )

    try:
        task_artifacts.read_pipeline_checkpoint(task_id)
    except (FileNotFoundError, OSError, ValueError):
        return RetryDecision(RetryAction.RESTART, reason="没有可用断点，将从头生成")
    return RetryDecision(RetryAction.RESUME, reason="从最近的安全断点继续")

