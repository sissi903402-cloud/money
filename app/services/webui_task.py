import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

from loguru import logger

from app.config import config
from app.controllers.manager.memory_manager import InMemoryTaskManager
from app.models import const
from app.models.schema import MaterialInfo, VideoParams
from app.services import state as sm
from app.services import task as tm
from app.services import task_artifacts
from app.services import task_retry
from app.services.loomloom import LoomLoomConfirmedVideoRequest
from app.utils.logging_utils import format_log_record


# WebUI 的配置保存在进程级全局字典中。原来的同步实现会在完整生成期间持有
# runtime_config_lock，因此不同浏览器会话实际上也是串行执行。这里把并发数固定
# 为 1，既延续原有配置一致性，也避免多个线程只是在配置锁外无意义地等待。
_task_manager = InMemoryTaskManager(
    max_concurrent_tasks=1,
    max_queued_tasks=max(1, int(config.app.get("max_queued_tasks", 100))),
)
_task_logs: dict[str, deque[str]] = {}
_task_logs_lock = threading.RLock()
_MAX_LOG_TASKS = 20
_MAX_LOG_RECORDS_PER_TASK = 1000
# Streamlit 无法由后台线程直接推送组件更新，只能通过 Fragment 轮询。0.5 秒
# 足以让 WebUI 日志接近终端实时输出，又不会像高频刷新那样持续占用浏览器资源。
TASK_LOG_REFRESH_INTERVAL_SECONDS = 0.5

# This registry covers only work owned by this WebUI process.  Durable request
# and checkpoint files remain the source of truth after a process restart.
_generation_registry_lock = threading.RLock()
_scheduled_task_ids: set[str] = set()
_running_task_ids: set[str] = set()
_retry_targets_by_source: dict[str, str] = {}


@dataclass(frozen=True)
class TaskExecutionSnapshot:
    task_id: str
    scheduled: bool
    running: bool
    state: int | None
    progress: int
    videos: tuple[str, ...]
    error: str | None
    checkpoint_available: bool
    progress_stage: str = ""
    progress_label: str = ""
    progress_current: int = 0
    progress_total: int = 0
    progress_resumed: bool = False


def task_execution_snapshot(task_id: str) -> TaskExecutionSnapshot:
    """Return one stable view of in-memory execution and durable checkpoints."""
    with _generation_registry_lock:
        scheduled = task_id in _scheduled_task_ids
        running = task_id in _running_task_ids
    durable = sm.state.get_task(task_id) or {}
    checkpoint = Path(task_artifacts._pipeline_checkpoint_file(task_id)).is_file()
    return TaskExecutionSnapshot(
        task_id=task_id,
        scheduled=scheduled,
        running=running,
        state=durable.get("state"),
        progress=int(durable.get("progress") or 0),
        videos=tuple(str(item) for item in (durable.get("videos") or [])),
        error=str(durable.get("error")) if durable.get("error") else None,
        checkpoint_available=checkpoint,
        progress_stage=str(durable.get("progress_stage") or ""),
        progress_label=str(durable.get("generation_stage_label") or ""),
        progress_current=int(durable.get("progress_current") or 0),
        progress_total=int(durable.get("progress_total") or 0),
        progress_resumed=bool(durable.get("progress_resumed")),
    )


def is_task_scheduled(task_id: str) -> bool:
    with _generation_registry_lock:
        return task_id in _scheduled_task_ids


def request_pause(task_id: str) -> str:
    """Request a safe pause, removing queued work immediately when possible."""
    snapshot = sm.state.get_task(task_id)
    if not snapshot:
        return "unavailable"
    state = snapshot.get("state")
    if state == const.TASK_STATE_COMPLETE:
        return "complete"
    if state == const.TASK_STATE_PAUSED:
        return "paused"
    if state == const.TASK_STATE_FAILED:
        return "unavailable"

    with _generation_registry_lock:
        scheduled = task_id in _scheduled_task_ids
        running = task_id in _running_task_ids
        if scheduled and not running:
            removed = _task_manager.remove_queued_task(task_id)
            if removed is not None:
                _scheduled_task_ids.discard(task_id)
                sm.state.patch_task(
                    task_id,
                    state=const.TASK_STATE_PAUSED,
                    pause_requested=False,
                    resume_error=None,
                )
                return "paused"

        # A persisted processing task without a worker belongs to a previous
        # process.  No atomic operation is still running, so it can pause now.
        if not scheduled:
            sm.state.patch_task(
                task_id,
                state=const.TASK_STATE_PAUSED,
                pause_requested=False,
                resume_error=None,
            )
            return "paused"

        # Do not replace the state field here.  If completion races this write,
        # checkpoint_or_pause sees COMPLETE first and leaves the result intact.
        sm.state.patch_task(task_id, pause_requested=True, resume_error=None)
        return "pause_requested"


def resume_generation(
    task_id: str,
    *,
    paid_confirmation: LoomLoomConfirmedVideoRequest | bool | None = None,
    requested_mode: Literal["balanced", "compatibility"] | None = None,
    confirm_mode_change: bool = False,
    retry_estimated_alignment: bool = False,
) -> None:
    """Schedule a paused or failed task from durable request/checkpoint files."""
    if is_task_scheduled(task_id):
        return
    snapshot = sm.state.get_task(task_id)
    if snapshot and snapshot.get("state") not in {
        const.TASK_STATE_PAUSED,
        const.TASK_STATE_FAILED,
        const.TASK_STATE_ALIGNMENT_REQUIRED,
        const.TASK_STATE_GENERATION_BLOCKED,
    }:
        raise ValueError("only a paused, failed, or alignment-required task can be resumed")
    try:
        request = task_artifacts.read_task_request(task_id)
    except (FileNotFoundError, OSError, ValueError) as exc:
        message = f"saved request is unavailable: {exc}"
        sm.state.patch_task(task_id, resume_error=message)
        raise ValueError(message) from exc

    if not snapshot:
        try:
            checkpoint = task_artifacts.read_pipeline_checkpoint(task_id)
        except (FileNotFoundError, OSError, ValueError) as exc:
            raise ValueError(f"saved checkpoint is unavailable: {exc}") from exc
        stage_progress = {
            const.PIPELINE_STAGE_SCRIPT: 10,
            const.PIPELINE_STAGE_TERMS: 20,
            const.PIPELINE_STAGE_AUDIO: 30,
            const.PIPELINE_STAGE_SUBTITLE: 40,
            const.PIPELINE_STAGE_TIMELINE: 45,
            const.PIPELINE_STAGE_MATERIALS: 50,
            const.PIPELINE_STAGE_SEGMENTS: 70,
            const.PIPELINE_STAGE_CONCAT: 90,
            const.PIPELINE_STAGE_VIDEO: 100,
        }
        detail = (checkpoint.get("artifacts") or {}).get("progress_detail") or {}
        sm.state.update_task(
            task_id,
            state=const.TASK_STATE_PAUSED,
            progress=stage_progress.get(checkpoint.get("stage"), 0),
            progress_stage=str(detail.get("stage") or checkpoint.get("stage") or ""),
            progress_current=int(detail.get("current") or 0),
            progress_total=int(detail.get("total") or 0),
            progress_resumed=bool(detail.get("resumed")),
            video_subject=(
                request["params"].video_subject
                or request["params"].video_script
                or task_id
            ),
        )

    params = request["params"]
    saved_mode = str(getattr(params, "video_generation_mode", "balanced"))
    target_mode = str(requested_mode or saved_mode)
    if target_mode != saved_mode:
        if not confirm_mode_change:
            raise ValueError("confirm_mode_change is required to change generation mode")
        params.video_generation_mode = target_mode
        task_artifacts.write_task_request(
            task_id,
            params,
            stop_at=request.get("stop_at", "video"),
            source_task_id=request.get("source_task_id"),
        )
        sm.state.patch_task(
            task_id,
            generation_mode_requested=target_mode,
            generation_mode_actual=None,
            generation_block_reason=None,
            action_required=None,
        )
    paid_sources = {
        "loomloom",
        "wavespeed",
        "volcengine_seedance",
        "grok",
        "ofox",
        "metaso_minimax",
        "openai_image",
    }
    needs_paid_confirmation = params.video_source in paid_sources
    if needs_paid_confirmation:
        try:
            checkpoint = task_artifacts.read_pipeline_checkpoint(task_id)
            stage = checkpoint.get("stage", "")
            needs_paid_confirmation = not tm._stage_at_least(
                stage, const.PIPELINE_STAGE_MATERIALS
            )
        except (FileNotFoundError, OSError, ValueError):
            pass
    confirmation_is_valid = (
        isinstance(paid_confirmation, LoomLoomConfirmedVideoRequest)
        if params.video_source == "loomloom"
        else paid_confirmation is True
    )
    if needs_paid_confirmation and not confirmation_is_valid:
        message = "fresh paid-provider confirmation is required before resuming"
        sm.state.patch_task(task_id, resume_error=message)
        raise ValueError(message)

    submit_generation(
        task_id,
        params,
        loomloom_video_request=(
            paid_confirmation
            if isinstance(paid_confirmation, LoomLoomConfirmedVideoRequest)
            else None
        ),
        stop_at=request.get("stop_at", "video"),
        source_task_id=request.get("source_task_id"),
        resume_from_checkpoint=True,
        retry_estimated_alignment=retry_estimated_alignment,
        persist_request=False,
    )


def prepare_regeneration_params(
    source_task_id: str,
    target_task_id: str,
    params: VideoParams,
    reusable_inputs: dict | None,
    *,
    replaced_fields: set[str] | None = None,
) -> VideoParams:
    """Copy selected original uploads into a new task and update its parameters."""
    result = params.model_copy(deep=True)
    reusable_inputs = reusable_inputs or {}
    replaced_fields = replaced_fields or set()
    requested: list[tuple[str, str]] = []
    if "video_materials" not in replaced_fields:
        for item in reusable_inputs.get("video_materials") or []:
            requested.append(("video_materials", str(item)))
    if "custom_audio_file" not in replaced_fields:
        audio_file = reusable_inputs.get("custom_audio_file")
        if audio_file:
            requested.append(("custom_audio_file", str(audio_file)))

    if not requested:
        return result
    copied = task_artifacts.copy_reusable_task_inputs(
        source_task_id,
        target_task_id,
        [item[1] for item in requested],
    )
    copied_materials = []
    for (field, _source), copied_path in zip(requested, copied):
        if field == "video_materials":
            copied_materials.append(
                MaterialInfo(provider="local", url=copied_path)
            )
        elif field == "custom_audio_file":
            result.custom_audio_file = copied_path
    if copied_materials:
        result.video_materials = copied_materials
    return result


def _new_retry_task_id() -> str:
    return str(uuid4())


def _reusable_inputs_from_params(params: VideoParams) -> dict[str, object]:
    materials = [
        str(item.url)
        for item in params.video_materials or []
        if str(getattr(item, "url", "") or "")
    ]
    reusable: dict[str, object] = {}
    if params.video_source == "local" and materials:
        reusable["video_materials"] = materials
    if params.custom_audio_file:
        reusable["custom_audio_file"] = str(params.custom_audio_file)
    return reusable


def _validate_fresh_paid_retry(params: VideoParams, paid_confirmation) -> None:
    paid_sources = {
        "loomloom",
        "wavespeed",
        "volcengine_seedance",
        "grok",
        "ofox",
        "metaso_minimax",
        "openai_image",
    }
    if params.video_source not in paid_sources:
        return
    valid = (
        isinstance(paid_confirmation, LoomLoomConfirmedVideoRequest)
        if params.video_source == "loomloom"
        else paid_confirmation is True
    )
    if not valid:
        raise ValueError("fresh paid-provider confirmation is required before retry")


def retry_failed_generation(
    task_id: str,
    *,
    paid_confirmation: LoomLoomConfirmedVideoRequest | bool | None = None,
) -> str:
    """Resume a failed task or restart it with task-owned persisted inputs."""
    decision = task_retry.plan_failed_task_retry(task_id)
    if decision.action == task_retry.RetryAction.NEEDS_INPUT:
        raise task_retry.MissingRetryInputs(decision.missing_inputs)
    if decision.action == task_retry.RetryAction.RESUME:
        resume_generation(task_id, paid_confirmation=paid_confirmation)
        return task_id

    with _generation_registry_lock:
        existing = _retry_targets_by_source.get(task_id)
        if existing and is_task_scheduled(existing):
            return existing
        _retry_targets_by_source.pop(task_id, None)

    request = task_artifacts.read_task_request(task_id)
    params = request["params"]
    _validate_fresh_paid_retry(params, paid_confirmation)
    target_task_id = _new_retry_task_id()
    prepared = prepare_regeneration_params(
        task_id,
        target_task_id,
        params,
        _reusable_inputs_from_params(params),
    )
    with _generation_registry_lock:
        _retry_targets_by_source[task_id] = target_task_id
    try:
        submit_generation(
            target_task_id,
            prepared,
            stop_at=request.get("stop_at", "video"),
            source_task_id=task_id,
            loomloom_video_request=(
                paid_confirmation
                if isinstance(paid_confirmation, LoomLoomConfirmedVideoRequest)
                else None
            ),
        )
    except Exception:
        with _generation_registry_lock:
            if _retry_targets_by_source.get(task_id) == target_task_id:
                _retry_targets_by_source.pop(task_id, None)
        raise
    return target_task_id


def _append_task_log(task_id: str, message: str) -> None:
    """按任务保存有限数量的日志，供 Streamlit Fragment 安全轮询。"""
    with _task_logs_lock:
        records = _task_logs.get(task_id)
        if records is None:
            # 只保留最近任务的日志，避免 WebUI 服务长时间运行后持续占用内存。
            # dict 保持插入顺序；任务日志仅用于界面诊断，淘汰最早记录不影响任务。
            if len(_task_logs) >= _MAX_LOG_TASKS:
                oldest_task_id = next(iter(_task_logs))
                _task_logs.pop(oldest_task_id, None)
            records = deque(maxlen=_MAX_LOG_RECORDS_PER_TASK)
            _task_logs[task_id] = records
        records.append(message.rstrip())


def get_task_logs(task_id: str) -> list[str]:
    """返回日志快照，避免页面渲染期间持有后台线程使用的锁。"""
    with _task_logs_lock:
        return list(_task_logs.get(task_id, ()))


def _run_generation(
    task_id: str,
    params: VideoParams,
    capture_logs: bool,
    voice_preview: dict | None = None,
    loomloom_video_request: LoomLoomConfirmedVideoRequest | None = None,
    stop_at: str = "video",
    resume_from_checkpoint: bool = False,
    retry_estimated_alignment: bool = False,
) -> dict:
    """
    在后台线程中执行现有视频流水线。

    Loguru 的 sink 是进程级资源，因此必须按当前工作线程过滤。否则同时运行的
    API 任务或其它页面日志会混入当前任务。页面只读取普通列表快照，不会从后台
    线程访问 Streamlit session_state，从根源上避免刷新时的 delta 路径错乱。
    """
    log_handler_id = None
    worker_thread_id = threading.get_ident()
    with _generation_registry_lock:
        _scheduled_task_ids.add(task_id)
        _running_task_ids.add(task_id)
    try:
        if capture_logs:
            log_handler_id = logger.add(
                lambda message: _append_task_log(task_id, str(message)),
                level="DEBUG",
                format=format_log_record,
                colorize=False,
                filter=lambda record: record["thread"].id == worker_thread_id,
            )

        # 完整任务仍使用原来的配置锁，防止另一个 WebUI 会话在生成中途修改
        # Provider、密钥等进程级配置，造成同一条视频前后使用不同设置。
        with config.runtime_config_lock():
            return tm.start(
                task_id=task_id,
                params=params,
                stop_at=stop_at,
                voice_preview=voice_preview,
                loomloom_video_request=loomloom_video_request,
                resume_from_checkpoint=resume_from_checkpoint,
                retry_estimated_alignment=retry_estimated_alignment,
            )
    except tm.TaskPaused:
        snapshot = sm.state.get_task(task_id) or {}
        if snapshot.get("state") != const.TASK_STATE_PAUSED:
            sm.state.patch_task(
                task_id,
                state=const.TASK_STATE_PAUSED,
                pause_requested=False,
            )
            snapshot = sm.state.get_task(task_id) or snapshot
        return snapshot
    except tm.GenerationModeBlocked:
        return sm.state.get_task(task_id) or {
            "task_id": task_id,
            "state": const.TASK_STATE_GENERATION_BLOCKED,
        }
    except Exception as exc:
        # tm.start 已负责把流水线异常转换成失败状态；这里额外保护日志 sink、
        # 配置锁等 WebUI 包装层。任何后台线程异常都必须留下终态，不能让任务
        # 管理器在工作线程退出后仍永久显示“生成中”。
        error = f"{type(exc).__name__}: {exc}"
        failure = {
            "task_id": task_id,
            "state": const.TASK_STATE_FAILED,
            "progress": 0,
            "failed_stage": "webui_worker",
            "error": error,
        }
        sm.state.update_task(
            task_id,
            state=failure["state"],
            progress=failure["progress"],
            failed_stage=failure["failed_stage"],
            error=failure["error"],
        )
        logger.exception(
            f"unexpected WebUI generation worker failure, "
            f"task_id={task_id}, error={exc}"
        )
        return failure
    finally:
        with _generation_registry_lock:
            _running_task_ids.discard(task_id)
            _scheduled_task_ids.discard(task_id)
            for source_id, target_id in tuple(_retry_targets_by_source.items()):
                if target_id == task_id:
                    _retry_targets_by_source.pop(source_id, None)
        if log_handler_id is not None:
            try:
                logger.remove(log_handler_id)
            except ValueError:
                logger.debug(
                    f"WebUI task log handler already removed: task_id={task_id}"
                )


def submit_generation(
    task_id: str,
    params: VideoParams,
    capture_logs: bool = True,
    voice_preview: dict | None = None,
    loomloom_video_request: LoomLoomConfirmedVideoRequest | None = None,
    stop_at: str = "video",
    source_task_id: str | None = None,
    resume_from_checkpoint: bool = False,
    persist_request: bool = True,
    retry_estimated_alignment: bool = False,
) -> None:
    """
    登记并提交 WebUI 视频生成任务，调用后立即返回。

    任务状态必须在线程启动前写入。这样页面本次脚本执行结束时即可查询到任务，
    浏览器刷新或 WebSocket 重连也不依赖旧页面内存中的占位符。
    """
    task_params = params.model_copy(deep=True)
    # 预览载荷只包含不可变音频路径、参数快照和只读字幕时间轴。复制外层字典，
    # 避免页面后续 rerun 替换缓存字段时影响已经提交到后台队列的任务。
    voice_preview_snapshot = dict(voice_preview) if voice_preview else None
    # 已确认请求是冻结的数据对象，只在当前进程内传递。API Key 不会进入
    # VideoParams、任务状态、日志或落盘历史，也不会受后续页面 rerun 影响。
    loomloom_request_snapshot = loomloom_video_request
    request_path = None
    if persist_request:
        request_path = task_artifacts.write_task_request(
            task_id,
            task_params,
            stop_at=stop_at,
            source_task_id=source_task_id,
        )
    with _generation_registry_lock:
        if task_id in _scheduled_task_ids:
            return
        _scheduled_task_ids.add(task_id)
    if resume_from_checkpoint and sm.state.get_task(task_id):
        sm.state.patch_task(
            task_id,
            state=const.TASK_STATE_PROCESSING,
            pause_requested=False,
            resume_error=None,
            generation_mode_requested=task_params.video_generation_mode,
            generation_mode_actual=None,
            progress_resumed=True,
        )
    else:
        sm.state.update_task(
            task_id,
            state=const.TASK_STATE_PROCESSING,
            progress=0,
            source_task_id=source_task_id,
            request_snapshot=str(request_path) if request_path else None,
            video_subject=(
                task_params.video_subject or task_params.video_script or task_id
            ),
            generation_mode_requested=task_params.video_generation_mode,
            generation_mode_actual=None,
            generation_block_reason=None,
        )
    try:
        _task_manager.add_task(
            _run_generation,
            task_id=task_id,
            params=task_params,
            capture_logs=capture_logs,
            voice_preview=voice_preview_snapshot,
            loomloom_video_request=loomloom_request_snapshot,
            stop_at=stop_at,
            resume_from_checkpoint=resume_from_checkpoint,
            retry_estimated_alignment=retry_estimated_alignment,
        )
    except Exception as exc:
        # 调度失败与流水线失败一样必须成为可查询状态，避免任务管理器永久显示
        # “生成中”。保留异常类型便于从 Docker 或本机日志快速定位队列问题。
        error = f"{type(exc).__name__}: {exc}"
        sm.state.update_task(
            task_id,
            state=const.TASK_STATE_FAILED,
            progress=0,
            failed_stage="scheduling",
            error=error,
        )
        logger.exception(
            f"failed to submit WebUI generation task, task_id={task_id}, error={exc}"
        )
        with _generation_registry_lock:
            _scheduled_task_ids.discard(task_id)
            _running_task_ids.discard(task_id)
        raise
