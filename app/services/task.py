import hashlib
import math
import os
import re
import socket
import threading
import time
from collections import Counter
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from functools import partial
from os import path
from pathlib import Path
from uuid import uuid4

from loguru import logger

from app.config import config
from app.models import const
from app.models.schema import VideoConcatMode, VideoParams
from app.services import bgm as bgm_service
from app.services import (
    elevenlabs_music,
    fast_video,
    fast_video_pipeline,
    llm,
    loomloom,
    material,
    material_plan,
    metaso_minimax,
    ofox,
    grok,
    sonilo,
    subtitle,
    subtitle_alignment,
    segment_timeline,
    task_artifacts,
    twelvelabs,
    video,
    volcengine_seedance,
    voice,
)
from app.services import upload_post
from app.services import state as sm
from app.utils import file_security, utils


# 发布请求最长可等待数分钟，不能继续占用视频生成任务的并发名额。
# 固定大小的线程池将发布吞吐限制在可控范围内，同时让视频产物生成后
# 立即进入完成状态。
_cross_post_executor = ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="mpt-cross-post",
)
_cross_post_max_pending_tasks = max(
    1,
    int(config.app.get("upload_post_max_pending_tasks", 10)),
)
_cross_post_slots = threading.BoundedSemaphore(_cross_post_max_pending_tasks)
_cross_post_registry_lock = threading.RLock()
_cross_post_futures: dict[str, Future] = {}
_cross_post_process_owner = f"{socket.gethostname()}:{os.getpid()}:{uuid4().hex}"
_ACTIVE_CROSS_POST_STATES = {
    const.CROSS_POST_STATE_PENDING,
    const.CROSS_POST_STATE_PROCESSING,
}
_CROSS_POST_STATE_WRITE_ATTEMPTS = 3
_CROSS_POST_STATE_RETRY_DELAY_SECONDS = 0.1
_LOOMLOOM_STATE_WRITE_ATTEMPTS = 3
_LOOMLOOM_STATE_RETRY_DELAY_SECONDS = 0.1
_INTERRUPTED_CROSS_POST_ERROR = (
    "cross-posting was interrupted before the process completed"
)
# Map upload-post platform ids to the social platform names llm.py accepts.
_CROSS_POST_SOCIAL_PLATFORMS = {
    "tiktok": "tiktok",
    "instagram": "instagram_reels",
    "facebook": "facebook_reels",
}
# 视频配乐服务只需实现 ``is_enabled`` 和 ``generate_bgm``。供应商差异集中在
# 文件扩展名、领域异常和 WebUI 警告代码；任务编排、0 音量短路及失败降级
# 全部复用同一路径，避免后续新增供应商时维护多份相似流程。
_VIDEO_MUSIC_PROVIDERS = {
    "sonilo": {
        "service": sonilo,
        "error_type": sonilo.SoniloError,
        "suffix": ".m4a",
        "warning_code": "sonilo_bgm_failed",
        "display_name": "Sonilo",
    },
    "elevenlabs": {
        "service": elevenlabs_music,
        "error_type": elevenlabs_music.ElevenLabsMusicError,
        "suffix": ".mp3",
        "warning_code": "elevenlabs_bgm_failed",
        "display_name": "ElevenLabs",
    },
}

_PIPELINE_STAGE_ORDER = {
    const.PIPELINE_STAGE_SCRIPT: 1,
    const.PIPELINE_STAGE_TERMS: 2,
    const.PIPELINE_STAGE_AUDIO: 3,
    const.PIPELINE_STAGE_SUBTITLE: 4,
    const.PIPELINE_STAGE_TIMELINE: 5,
    const.PIPELINE_STAGE_MATERIALS: 6,
    const.PIPELINE_STAGE_SEGMENTS: 7,
    const.PIPELINE_STAGE_CONCAT: 8,
    const.PIPELINE_STAGE_VIDEO: 9,
}

_GENERATION_STAGE_LABELS = {
    const.PIPELINE_STAGE_SEGMENTS: "分镜渲染",
    const.PIPELINE_STAGE_CONCAT: "片段拼接",
    const.PIPELINE_STAGE_VIDEO: "字幕、配音与配乐合成",
}
_BALANCED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class TaskPaused(Exception):
    """Internal control signal indicating a safe persisted pause boundary."""


class GenerationModeBlocked(RuntimeError):
    """The requested generation mode cannot continue without user action."""

    def __init__(self, reason_code: str):
        self.reason_code = str(reason_code or "generation_mode_unavailable")
        super().__init__(self.reason_code)


def block_generation_mode(
    task_id: str,
    *,
    reason_code: str,
    stage: str,
    progress: int,
) -> None:
    """Persist a recoverable mode block and release the generation worker."""
    artifacts = {}
    try:
        checkpoint = task_artifacts.read_pipeline_checkpoint(task_id)
        artifacts.update(checkpoint.get("artifacts") or {})
    except (FileNotFoundError, OSError, ValueError):
        pass
    artifacts.update(
        generation_mode_requested="balanced",
        generation_mode_actual=None,
        generation_block_reason=str(reason_code),
    )
    task_artifacts.write_pipeline_checkpoint(
        task_id,
        stage=stage,
        artifacts=artifacts,
    )
    sm.state.patch_task(
        task_id,
        state=const.TASK_STATE_GENERATION_BLOCKED,
        progress=int(progress),
        pipeline_stage=stage,
        generation_mode_requested="balanced",
        generation_mode_actual=None,
        generation_block_reason=str(reason_code),
        action_required="confirm_generation_mode",
        pause_requested=False,
    )
    raise GenerationModeBlocked(str(reason_code))


def _stage_at_least(stage: str, expected: str) -> bool:
    return _PIPELINE_STAGE_ORDER.get(stage, 0) >= _PIPELINE_STAGE_ORDER[expected]


def _read_resume_artifacts(task_id: str, params: VideoParams) -> dict:
    try:
        checkpoint = task_artifacts.read_pipeline_checkpoint(task_id)
    except (FileNotFoundError, OSError, ValueError):
        return {}

    stage = checkpoint["stage"]
    artifacts = dict(checkpoint["artifacts"])
    script = artifacts.get("video_script")
    if not _stage_at_least(stage, const.PIPELINE_STAGE_SCRIPT) or not isinstance(
        script, str
    ) or not script.strip():
        return {}

    valid = {"video_script": script, "stage": const.PIPELINE_STAGE_SCRIPT}
    if _stage_at_least(stage, const.PIPELINE_STAGE_TERMS):
        terms = artifacts.get("video_terms", [])
        if isinstance(terms, list):
            valid.update(video_terms=terms, stage=const.PIPELINE_STAGE_TERMS)
        else:
            return valid

    if _stage_at_least(stage, const.PIPELINE_STAGE_AUDIO):
        audio_file = str(artifacts.get("audio_file") or "")
        try:
            audio_duration = float(artifacts.get("audio_duration", 0))
        except (TypeError, ValueError):
            audio_duration = 0
        if os.path.isfile(audio_file) and audio_duration > 0:
            valid.update(
                audio_file=audio_file,
                audio_duration=audio_duration,
                sub_maker=artifacts.get("sub_maker"),
                stage=const.PIPELINE_STAGE_AUDIO,
            )
        else:
            return valid

    if _stage_at_least(stage, const.PIPELINE_STAGE_SUBTITLE):
        subtitle_path = str(artifacts.get("subtitle_path") or "")
        if not params.subtitle_enabled or (
            subtitle_path and os.path.isfile(subtitle_path)
        ):
            valid.update(
                subtitle_path=subtitle_path,
                stage=const.PIPELINE_STAGE_SUBTITLE,
            )
        else:
            return valid

    if _stage_at_least(stage, const.PIPELINE_STAGE_TIMELINE):
        timeline_path = str(artifacts.get("segment_timeline_path") or "")
        timeline_mode = str(artifacts.get("timeline_mode") or "")
        precise_timing_required = _should_use_smart_fish_alignment(
            params, _configured_subtitle_provider(params)
        )
        if (
            not precise_timing_required
            or (
                timeline_mode in {"precise", "hybrid"}
                and os.path.isfile(timeline_path)
            )
            or (timeline_mode == "estimated" and params.allow_estimated_timeline)
        ):
            valid.update(
                segment_timeline_path=timeline_path,
                timeline_mode=timeline_mode or "legacy",
                timeline_warning=artifacts.get("timeline_warning"),
                subtitle_alignment_summary=artifacts.get(
                    "subtitle_alignment_summary"
                ),
                stage=const.PIPELINE_STAGE_TIMELINE,
            )
        else:
            return valid

    if _stage_at_least(stage, const.PIPELINE_STAGE_MATERIALS):
        materials = artifacts.get("materials")
        if isinstance(materials, list) and materials and all(
            os.path.isfile(str(item)) for item in materials
        ):
            valid.update(materials=materials, stage=const.PIPELINE_STAGE_MATERIALS)
            partial_videos = artifacts.get("partial_videos")
            partial_combined = artifacts.get("partial_combined_videos")
            if (
                isinstance(partial_videos, list)
                and isinstance(partial_combined, list)
                and len(partial_videos) == len(partial_combined)
                and all(os.path.isfile(str(item)) for item in partial_videos)
                and all(os.path.isfile(str(item)) for item in partial_combined)
            ):
                valid.update(
                    partial_videos=partial_videos,
                    partial_combined_videos=partial_combined,
                    partial_warnings=artifacts.get("partial_warnings") or [],
                )
            balanced_video = artifacts.get("balanced_video")
            if isinstance(balanced_video, dict):
                valid["balanced_video"] = balanced_video
                if stage in {
                    const.PIPELINE_STAGE_SEGMENTS,
                    const.PIPELINE_STAGE_CONCAT,
                }:
                    valid["stage"] = stage
        else:
            return valid

    if _stage_at_least(stage, const.PIPELINE_STAGE_VIDEO):
        videos = artifacts.get("videos")
        combined = artifacts.get("combined_videos")
        if (
            isinstance(videos, list)
            and videos
            and all(os.path.isfile(str(item)) for item in videos)
            and isinstance(combined, list)
            and all(os.path.isfile(str(item)) for item in combined)
        ):
            valid.update(
                videos=videos,
                combined_videos=combined,
                warnings=artifacts.get("warnings") or [],
                stage=const.PIPELINE_STAGE_VIDEO,
            )
    return valid


def checkpoint_or_pause(
    task_id: str,
    *,
    stage: str,
    progress: int,
    artifacts: dict,
    current: int | None = None,
    total: int | None = None,
    resumed: bool = False,
) -> None:
    """Persist stage output, then honor a pause request at this safe boundary."""
    merged = {}
    effective_stage = stage
    try:
        existing_checkpoint = task_artifacts.read_pipeline_checkpoint(task_id)
        merged.update(existing_checkpoint["artifacts"])
        existing_stage = existing_checkpoint["stage"]
        if _PIPELINE_STAGE_ORDER.get(existing_stage, 0) > _PIPELINE_STAGE_ORDER.get(
            stage, 0
        ):
            effective_stage = existing_stage
    except (FileNotFoundError, OSError, ValueError):
        pass
    merged.update(artifacts)
    detail = merged.get("progress_detail")
    if current is not None or total is not None or not isinstance(detail, dict):
        resolved_total = int(total) if total is not None else 1
        resolved_current = int(current) if current is not None else resolved_total
        detail = {
            "stage": effective_stage,
            "current": resolved_current,
            "total": resolved_total,
            "resumed": bool(resumed),
        }
        merged["progress_detail"] = detail
    task_artifacts.write_pipeline_checkpoint(
        task_id,
        stage=effective_stage,
        artifacts=merged,
    )

    current = sm.state.get_task(task_id) or {}
    if current.get("state") == const.TASK_STATE_COMPLETE:
        return
    progress = max(int(progress), int(current.get("progress", 0) or 0))
    fields = {
        "progress": progress,
        "pipeline_stage": effective_stage,
        "progress_stage": str(detail.get("stage") or effective_stage),
        "progress_current": int(detail.get("current") or 0),
        "progress_total": int(detail.get("total") or 0),
        "progress_resumed": bool(detail.get("resumed")),
    }
    if effective_stage in _GENERATION_STAGE_LABELS:
        fields["generation_stage_label"] = _GENERATION_STAGE_LABELS[effective_stage]
    if current.get("state") == const.TASK_STATE_PAUSE_REQUESTED or current.get(
        "pause_requested"
    ):
        sm.state.patch_task(
            task_id,
            state=const.TASK_STATE_PAUSED,
            pause_requested=False,
            **fields,
        )
        raise TaskPaused(effective_stage)
    sm.state.patch_task(
        task_id,
        state=const.TASK_STATE_PROCESSING,
        pause_requested=False,
        **fields,
    )


def _get_video_music_prompt(params: VideoParams) -> str:
    """
    读取当前视频配乐供应商实际使用的提示词。

    新任务统一使用供应商无关字段；旧 Sonilo CLI 参数和历史任务仍可能只有
    ``sonilo_bgm_prompt``，因此仅在 Sonilo 通用字段为空时读取旧字段。
    """
    prompt = str(params.video_music_prompt or "").strip()
    if params.bgm_type == "sonilo" and not prompt:
        prompt = str(params.sonilo_bgm_prompt or "").strip()
    return prompt


def is_task_busy(task: dict | None) -> bool:
    """判断任务是否仍在生成或发布，供所有删除入口复用。"""
    if not task:
        return False

    state = task.get("state")
    try:
        state = int(state)
    except (TypeError, ValueError):
        pass

    # 视频生成和跨平台发布都可能继续读取任务目录。统一视为忙碌状态，
    # 可以避免 API 与 WebUI 分别维护规则后出现一个允许删除、另一个禁止
    # 删除的不一致行为。
    return (
        state == const.TASK_STATE_PROCESSING
        or task.get("cross_post_state") in _ACTIVE_CROSS_POST_STATES
    )


def _register_cross_post_future(task_id: str, future: Future) -> None:
    """登记当前进程持有的发布 Future，供启动恢复和测试判断真实运行状态。"""
    with _cross_post_registry_lock:
        _cross_post_futures[task_id] = future


def _unregister_cross_post_future(task_id: str, future: Future | None = None) -> None:
    """仅移除匹配的 Future，避免旧回调误删同任务后续注册的新工作。"""
    with _cross_post_registry_lock:
        current = _cross_post_futures.get(task_id)
        if current is None or (future is not None and current is not future):
            return
        _cross_post_futures.pop(task_id, None)


def _is_cross_post_active_in_process(task_id: str) -> bool:
    """判断当前进程是否仍持有未结束的发布任务。"""
    with _cross_post_registry_lock:
        future = _cross_post_futures.get(task_id)
        return future is not None and not future.done()


def _is_windows_process_alive(process_id: int) -> bool:
    """通过只读 Win32 API 判断进程状态，避免用 os.kill 误终止进程。"""
    import ctypes

    process_query_limited_information = 0x1000
    still_active = 259
    error_access_denied = 5
    error_invalid_parameter = 87
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # ctypes 默认把未声明的返回值当作 32 位 int。Windows 64 位进程句柄可能
    # 因此被截断，必须显式声明 Win32 函数签名后再调用。
    kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.GetExitCodeProcess.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_ulong),
    ]
    kernel32.GetExitCodeProcess.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    handle = kernel32.OpenProcess(
        process_query_limited_information,
        False,
        process_id,
    )
    if not handle:
        error_code = ctypes.get_last_error()
        if error_code == error_invalid_parameter:
            return False
        if error_code == error_access_denied:
            # 进程存在但当前用户无查询权限时，必须保守地视为存活，避免错误
            # 回收其它账户正在执行的发布任务。
            return True
        logger.warning(
            "failed to open cross-post owner process on Windows, "
            f"process_id: {process_id}, error_code: {error_code}"
        )
        return True

    try:
        exit_code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            error_code = ctypes.get_last_error()
            logger.warning(
                "failed to read cross-post owner process state on Windows, "
                f"process_id: {process_id}, error_code: {error_code}"
            )
            return True
        return exit_code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def _is_cross_post_owner_alive(owner: str | None) -> bool:
    """判断持久化发布任务的本机进程是否仍存在。"""
    if not owner:
        return False

    try:
        hostname, process_id_text, _ = owner.split(":", 2)
        process_id = int(process_id_text)
    except (TypeError, ValueError):
        logger.warning(f"invalid cross-post owner metadata: {owner}")
        return False

    # 无法可靠探测其它主机上的进程。共享 Redis 的多主机部署中必须保守地
    # 视为仍在运行，避免当前节点误删另一节点正在读取的视频文件。
    if hostname != socket.gethostname():
        return True

    # 当前进程内是否仍有真实发布工作，已经由 Future 注册表准确判断。运行到
    # 这里说明注册表中没有对应 Future，即使 owner 与当前进程完全一致，也应
    # 视为已中断；这可以覆盖终态写入持续失败、Future 已结束的场景。
    if process_id == os.getpid():
        return False

    # Windows 的 os.kill(pid, 0) 与 POSIX 语义不同，可能直接终止目标进程。
    # 使用只申请查询权限的 Win32 API，不向目标进程发送任何信号。
    if os.name == "nt":
        return _is_windows_process_alive(process_id)

    try:
        os.kill(process_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        logger.warning(
            f"failed to inspect cross-post owner process, owner: {owner}, error: {exc}"
        )
        return True
    return True


def _mark_task_failed(
    task_id: str,
    stage: str,
    error: str,
    details: dict | None = None,
) -> dict:
    """记录结构化失败信息，并保留任务失败前已经到达的进度。"""
    existing_task = None
    try:
        existing_task = sm.state.get_task(task_id)
    except Exception as exc:
        logger.warning(f"failed to read task state before failure update: {exc}")

    # 具体服务函数通常比编排层拥有更准确的错误原因。后续的空结果检查
    # 不能再用通用文案覆盖它，否则 API 调用方仍然只能看到模糊信息。
    if (
        existing_task
        and existing_task.get("state") == const.TASK_STATE_FAILED
        and existing_task.get("error")
    ):
        return existing_task

    message = str(error or "unknown task error").strip()
    progress = int((existing_task or {}).get("progress", 0) or 0)
    logger.error(f"task failed, task_id: {task_id}, stage: {stage}, error: {message}")
    failure = {
        "task_id": task_id,
        "state": const.TASK_STATE_FAILED,
        "progress": progress,
        "failed_stage": stage,
        "error": message,
    }
    # 某些外部任务已经创建了可用于恢复或排障的远端 ID。失败状态需要保留
    # 这些非敏感字段，但不能允许调用方覆盖统一的状态、进度和错误结构。
    failure_details = {
        key: value for key, value in dict(details or {}).items() if key not in failure
    }
    failure.update(failure_details)
    sm.state.update_task(
        task_id,
        state=failure["state"],
        progress=failure["progress"],
        failed_stage=failure["failed_stage"],
        error=failure["error"],
        **failure_details,
    )
    return failure


def _mark_alignment_required(
    task_id: str,
    *,
    reason: str,
    audio_file: str,
    subtitle_path: str,
) -> dict:
    """Persist a non-failure state that can retry from the existing audio."""
    result = {
        "task_id": task_id,
        "state": const.TASK_STATE_ALIGNMENT_REQUIRED,
        "progress": 45,
        "pipeline_stage": const.PIPELINE_STAGE_SUBTITLE,
        "action_required": "retry_alignment",
        "alignment_failure_reason": str(reason or "alignment_unavailable"),
        "audio_file": audio_file,
        "subtitle_path": subtitle_path,
        "error": (
            "Precise narration timing is not ready. Retry alignment to continue "
            "without regenerating the narration."
        ),
    }
    sm.state.update_task(task_id, **{key: value for key, value in result.items() if key != "task_id"})
    return result


def generate_script(task_id, params):
    logger.info("\n\n## generating video script")
    video_script = params.video_script.strip()
    if not video_script:
        video_script = llm.generate_script(
            video_subject=params.video_subject,
            language=params.video_language,
            paragraph_number=params.paragraph_number,
            video_script_prompt=params.video_script_prompt,
            custom_system_prompt=params.custom_system_prompt,
        )
    else:
        logger.debug(f"video script: \n{video_script}")

    if not video_script:
        _mark_task_failed(task_id, "script", "failed to generate video script")
        return None

    return video_script


def generate_terms(task_id, params, video_script):
    logger.info("\n\n## generating video terms")
    video_terms = params.video_terms
    if not video_terms:
        # 开启素材按文案顺序匹配后，关键词本身也必须按脚本叙事顺序生成；
        # 否则后续即使顺序下载和顺序拼接，也只能复用一组全局主题词，
        # 无法改善“后面内容的画面提前出现”的问题。
        video_terms = llm.generate_terms(
            video_subject=params.video_subject,
            video_script=video_script,
            amount=8 if params.match_materials_to_script else 5,
            match_script_order=params.match_materials_to_script,
        )
    else:
        if isinstance(video_terms, str):
            video_terms = [term.strip() for term in re.split(r"[,，]", video_terms)]
        elif isinstance(video_terms, list):
            video_terms = [term.strip() for term in video_terms]
        else:
            raise ValueError("video_terms must be a string or a list of strings.")

        logger.debug(f"video terms: {utils.to_json(video_terms)}")

    if not video_terms:
        _mark_task_failed(
            task_id,
            "terms",
            "failed to generate video search terms",
        )
        return None

    # 可选的 TwelveLabs Marengo 语义重排：未启用时返回原顺序，无任何副作用。
    # 顺序匹配模式下关键词顺序本身就是脚本叙事顺序，必须保持原样，故跳过。
    if not params.match_materials_to_script:
        video_terms = twelvelabs.rerank_terms_by_subject(
            video_subject=params.video_subject,
            search_terms=video_terms,
        )

    return video_terms


def save_script_data(task_id, video_script, video_terms, params):
    script_data = {
        "script": video_script,
        "search_terms": video_terms,
        "params": params,
    }
    task_artifacts.write_script_data(task_id, script_data)


def resolve_custom_audio_file(
    task_id: str,
    custom_audio_file: str | None,
    *,
    allow_server_file_input: bool = False,
) -> str:
    requested_file = (custom_audio_file or "").strip()
    if not requested_file:
        return ""

    task_dir = utils.task_dir(task_id)
    try:
        return file_security.resolve_path_within_directory(
            task_dir,
            requested_file,
        )
    except ValueError as exc:
        task_dir_error = exc

    # A missing path that otherwise stays inside the task directory is safe to
    # report precisely. Paths outside that boundary use the same generic error
    # regardless of whether they exist, so callers cannot probe the host filesystem.
    if str(task_dir_error) == "file does not exist":
        raise task_dir_error

    # HTTP requests and other untrusted callers must never turn a submitted path
    # into a server-side file read. WebUI uploads already live in the task directory;
    # only the local CLI explicitly opts into resolving files elsewhere on the host.
    if not allow_server_file_input:
        raise ValueError(
            "custom audio file must be stored within the current task directory"
        ) from task_dir_error

    server_audio_file = path.realpath(
        requested_file
        if path.isabs(requested_file)
        else path.join(utils.root_dir(), requested_file)
    )
    if not path.isabs(requested_file):
        project_root = path.realpath(utils.root_dir())
        try:
            if path.commonpath([project_root, server_audio_file]) != project_root:
                raise ValueError(
                    "relative custom audio paths must stay within the project directory"
                )
        except ValueError as exc:
            raise ValueError(
                "custom audio file must be task-local or an existing server-side file"
            ) from exc

    if not path.isfile(server_audio_file):
        raise ValueError(
            "custom audio file does not exist or is not a file"
        ) from task_dir_error

    return server_audio_file


def _resolve_reusable_voice_preview(
    task_id: str,
    params,
    video_script: str,
    voice_preview: dict | None,
) -> tuple[str, float, object] | None:
    """
    校验并解析 WebUI 提交的完整试听缓存。

    该载荷不是公开 API 参数，只能来自当前进程的 WebUI。即便如此，后台任务
    仍重新核对文案和全部配音参数，并限制音频位于当前任务目录；任何不一致都
    回退普通 TTS，不让过期试听污染正式成片。
    """
    if not voice_preview:
        return None

    expected_values = {
        "script": str(video_script or "").strip(),
        "voice_name": params.voice_name,
        "voice_rate": float(params.voice_rate),
        "voice_volume": float(params.voice_volume),
    }
    if not math.isclose(float(params.voice_volume), 1.0) or any(
        voice_preview.get(key) != value for key, value in expected_values.items()
    ):
        logger.info(
            f"skip stale voice preview cache, task_id: {task_id}, "
            "reason: voice parameters changed"
        )
        return None

    preview_file = path.realpath(str(voice_preview.get("audio_file") or ""))
    task_root = path.realpath(utils.task_dir(task_id))
    try:
        preview_is_task_local = path.commonpath([task_root, preview_file]) == task_root
    except ValueError:
        preview_is_task_local = False

    duration = voice_preview.get("duration")
    sub_maker = voice_preview.get("sub_maker")
    if (
        not preview_is_task_local
        or not path.isfile(preview_file)
        or not isinstance(duration, (int, float))
        or not math.isfinite(duration)
        or duration <= 0
        or sub_maker is None
    ):
        logger.warning(
            f"skip invalid voice preview cache, task_id: {task_id}, "
            f"audio_file: {preview_file or '<empty>'}"
        )
        return None

    logger.info(
        f"using full voice preview audio, task_id: {task_id}, duration: {duration:.2f}s"
    )
    return preview_file, math.ceil(duration), sub_maker


def generate_audio(
    task_id,
    params,
    video_script,
    voice_preview=None,
    *,
    allow_server_file_input: bool = False,
):
    """
    Generate audio for the video script.
    If a custom audio file is provided, it will be used directly.
    There will be no subtitle maker object returned in this case.
    Otherwise, TTS will be used to generate the audio.
    Returns:
        - audio_file: path to the generated or provided audio file
        - audio_duration: duration of the audio in seconds
        - sub_maker: subtitle maker object if TTS is used, None otherwise
    """
    logger.info("\n\n## generating audio")
    if getattr(params, "storyboard_project", None) is not None:
        from app.services.storyboard_audio import generate_storyboard_audio
        return generate_storyboard_audio(params.storyboard_project, utils.task_dir(task_id))

    # /audio 和 /subtitle 请求模型不包含 custom_audio_file，
    # 这里统一做兼容读取，避免直调接口时抛属性错误。
    requested_custom_audio_file = getattr(params, "custom_audio_file", None)
    try:
        custom_audio_file = resolve_custom_audio_file(
            task_id,
            requested_custom_audio_file,
            allow_server_file_input=allow_server_file_input,
        )
    except ValueError as exc:
        _mark_task_failed(
            task_id,
            "audio",
            f"invalid custom audio file: {exc}",
        )
        return None, None, None

    subtitle_provider = config.app.get("subtitle_provider", "edge").strip().lower()
    if _should_use_smart_fish_alignment(params, subtitle_provider):
        subtitle_alignment.prepare_fish_alignment()

    if not custom_audio_file:
        reusable_preview = _resolve_reusable_voice_preview(
            task_id,
            params,
            video_script,
            voice_preview,
        )
        if reusable_preview:
            return reusable_preview

        from app.services import project_speed
        folder = Path(utils.task_dir(task_id))
        if (folder / project_speed.OPTIONS).is_file():
            prepared = project_speed.prepare_voice(folder, params, video_script)
            if prepared:
                return prepared
        logger.info("no custom audio file provided, using TTS to generate audio.")
        audio_file = path.join(utils.task_dir(task_id), "audio.mp3")
        sub_maker = voice.tts(
            text=video_script,
            voice_name=voice.parse_voice_name(params.voice_name),
            voice_rate=params.voice_rate,
            voice_file=audio_file,
        )
        if sub_maker is None:
            _mark_task_failed(
                task_id,
                "audio",
                "failed to synthesize audio; verify the selected voice and TTS connectivity",
            )
            return None, None, None
        # Measure the real written audio_file, not sub_maker.cues[-1].end:
        # the latter is the last WORD BOUNDARY, and TTS leaves a fixed tail
        # past it (Edge TTS: ~0.88s at any length - 19% of a 7-word clip but
        # 1.4% of a 153-word one, so short scripts suffer most). The
        # under-count sizes paid generate_bgm() calls, is reported as
        # audio_duration to the API/WebUI, and under-sources
        # download_videos() material, scaled by video_count.
        file_duration = voice.get_audio_duration(audio_file)
        audio_duration = math.ceil(
            file_duration if file_duration > 0 else voice.get_audio_duration(sub_maker)
        )
        if audio_duration == 0:
            _mark_task_failed(task_id, "audio", "generated audio duration is zero")
            return None, None, None
        return audio_file, audio_duration, sub_maker
    else:
        logger.info(f"using custom audio file: {custom_audio_file}")
        audio_duration = voice.get_audio_duration(custom_audio_file)
        if audio_duration == 0:
            _mark_task_failed(
                task_id,
                "audio",
                "custom audio duration is zero",
            )
            return None, None, None
        return custom_audio_file, audio_duration, None


def _should_use_smart_fish_alignment(params, subtitle_provider: str) -> bool:
    settings = subtitle_alignment.AlignmentSettings.from_mapping(
        config.subtitle_alignment
    )
    precise_timing_requested = bool(
        getattr(params, "audio_timing_recognition_enabled", False)
    ) or voice.is_fish_audio_voice(getattr(params, "voice_name", ""))
    return (
        subtitle_provider == "edge"
        and settings.mode == "smart"
        and bool(getattr(params, "subtitle_enabled", False))
        and precise_timing_requested
        and not getattr(params, "custom_audio_file", None)
        and getattr(params, "storyboard_project", None) is None
    )


def _configured_subtitle_provider(params) -> str:
    provider = str(config.app.get("subtitle_provider", "edge") or "").strip().lower()
    if getattr(params, "storyboard_project", None) is not None:
        return "edge"
    return provider


def generate_subtitle(
    task_id,
    params,
    video_script,
    sub_maker,
    audio_file,
    *,
    return_alignment: bool = False,
    progress_callback=None,
    retry_estimated_alignment: bool = False,
):
    """
    Generate subtitle for the video script.
    If subtitle generation is disabled or no subtitle maker is provided, it will return an empty string.
    Otherwise, it will generate the subtitle using the specified provider.
    Returns:
        - subtitle_path: path to the generated subtitle file
    """
    logger.info("\n\n## generating subtitle")
    if not params.subtitle_enabled:
        return ""

    subtitle_path = path.join(utils.task_dir(task_id), "subtitle.srt")
    subtitle_provider = _configured_subtitle_provider(params)
    logger.info(f"\n\n## generating subtitle, provider: {subtitle_provider}")

    if not subtitle_provider:
        logger.info("subtitle provider is empty, skip subtitle generation")
        return ""

    if sub_maker is None and subtitle_provider != "whisper":
        # 自定义音频不会经过 TTS，因此没有 Edge/Azure 等 TTS 返回的
        # sub_maker 时间轴。只有 Whisper 可以直接从音频文件转写字幕；
        # 其他字幕提供方继续保持原有行为，避免生成错误的空时间轴。
        logger.warning(
            "subtitle maker is missing, skip subtitle generation for provider: "
            f"{subtitle_provider}"
        )
        return ""

    smart_alignment_used = False
    alignment_result = None
    if _should_use_smart_fish_alignment(params, subtitle_provider):
        try:
            alignment_kwargs = {}
            if progress_callback is not None:
                alignment_kwargs["progress_callback"] = progress_callback
            if retry_estimated_alignment:
                alignment_kwargs["retry_estimated_only"] = True
            alignment_result = subtitle_alignment.generate_fish_aligned_subtitle(
                audio_file=audio_file,
                script=video_script,
                subtitle_file=subtitle_path,
                short_subtitles=getattr(
                    params, "short_voiceover_subtitles", False
                ),
                **alignment_kwargs,
            )
            smart_alignment_used = True
            report = alignment_result.report
            from app.services import project_speed
            project_speed.log(Path(subtitle_path).parent, subtitle_s=round(report.elapsed_seconds, 2),
                              subtitles="复用对齐" if report.cache_hit else "重新对齐")
            logger.info(
                "Fish Audio subtitle alignment: "
                f"strategy={report.strategy}, elapsed={report.elapsed_seconds:.2f}s, "
                f"coverage={report.coverage:.3f}, cache_hit={report.cache_hit}, "
                f"fallback={report.fallback_reason or '<none>'}"
            )
        except Exception as exc:
            logger.warning(
                "Fish Audio smart subtitle alignment failed; using legacy "
                f"timeline: {type(exc).__name__}: {exc}"
            )

    if subtitle_provider == "edge" and not smart_alignment_used:
        voice.create_subtitle(
            text=video_script, sub_maker=sub_maker, subtitle_file=subtitle_path
        )
        if not os.path.exists(subtitle_path):
            # Edge 字幕偶尔会因为时间轴与文案无法匹配而没有产出文件。这里不能
            # 自动切换到 Whisper，否则首次失败会在用户不知情的情况下下载数 GB
            # 的模型。只有显式配置 Whisper 时才允许加载模型，Edge 失败则保留
            # 无字幕视频并记录原因，避免意外的网络和磁盘开销。
            logger.warning(
                "edge subtitle generation did not produce a subtitle file; "
                "skip subtitles without falling back to whisper"
            )
            return ""

    if subtitle_provider == "whisper":
        subtitle.create(audio_file=audio_file, subtitle_file=subtitle_path)
        logger.info("\n\n## correcting subtitle")
        subtitle.correct(subtitle_file=subtitle_path, video_script=video_script)

    if getattr(params, "storyboard_project", None) is not None:
        from app.services.storyboard_render import reflow_storyboard_subtitles
        reflow_storyboard_subtitles(
            subtitle_path, utils.font_dir(params.font_name),
            params.font_size, params.stroke_width,
        )
    elif (
        getattr(params, "short_voiceover_subtitles", False)
        and not smart_alignment_used
    ):
        subtitle.reflow_srt_with_short_voiceover_subtitles(subtitle_path)

    subtitle_lines = subtitle.file_to_subtitles(subtitle_path)
    if not subtitle_lines:
        logger.warning(f"subtitle file is invalid: {subtitle_path}")
        return ""

    if return_alignment:
        return subtitle_path, alignment_result
    return subtitle_path


def _sha256_file(file_path: str) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _subtitle_chunk_progress_callback(
    task_id: str,
    audio_file: str,
    audio_duration: float,
    subtitle_path: str,
):
    """Persist safe per-chunk alignment boundaries within the 40-45% stage."""

    def update(progress: subtitle_alignment.ChunkProgress) -> None:
        total = max(1, int(progress.total))
        current = min(total, max(0, int(progress.current)))
        overall = min(45, 40 + int((5 * current) / total))
        checkpoint_or_pause(
            task_id,
            stage=const.PIPELINE_STAGE_SUBTITLE,
            progress=overall,
            artifacts={
                "audio_file": audio_file,
                "audio_duration": float(audio_duration),
                "subtitle_path": subtitle_path,
                "subtitle_alignment_progress": {
                    "cache_hits": int(progress.cache_hits),
                    "precise": int(progress.precise),
                    "hybrid": int(progress.hybrid),
                    "estimated": int(progress.estimated),
                },
            },
            current=current,
            total=total,
            resumed=bool(progress.resumed),
        )

    return update


def order_task_local_materials(task_id: str, params: VideoParams):
    """Validate task ownership and select one unique local material per segment."""
    materials = list(params.video_materials or [])
    segments = list(getattr(params, "script_segments", []) or [])
    matches = list(getattr(params, "material_matches", []) or [])
    if not segments and not matches:
        return materials

    expected_count = len(segments)
    if not expected_count or len(materials) < expected_count:
        raise ValueError(
            f"素材不足：当前 {expected_count} 段、{len(materials)} 个素材，"
            f"还缺少 {max(0, expected_count - len(materials))} 份"
        )
    segment_indexes = [item.index for item in segments]
    if segment_indexes != list(range(1, expected_count + 1)):
        raise ValueError("分镜编号必须从 1 开始连续排列")

    upload_root = (
        os.path.realpath(os.path.join(utils.task_dir(task_id), "uploaded-materials"))
    )
    by_hash = {}
    for item in materials:
        resolved = os.path.realpath(str(item.url or ""))
        try:
            owned = os.path.commonpath([upload_root, resolved]) == upload_root
        except ValueError:
            owned = False
        if not owned or not os.path.isfile(resolved):
            raise ValueError("素材不属于当前任务，不能跨任务复用匹配路径")
        content_hash = _sha256_file(resolved)
        if content_hash in by_hash:
            raise ValueError("素材内容重复，无法建立一一对应")
        by_hash[content_hash] = item

    strategy = getattr(params, "material_match_strategy", "filename_order")
    if strategy == "filename_order":
        if matches:
            raise ValueError("文件名顺序模式不能携带本地模型匹配结果")
        selected = materials[:expected_count]
        selected_ids = list(by_hash)[:expected_count]
        unused_ids = list(by_hash)[expected_count:]
        source_counts = {"filename_order": expected_count}
    else:
        if len(matches) != expected_count:
            raise ValueError("分镜与已确认匹配数量必须一致")
        match_indexes = [item.segment_index for item in matches]
        if sorted(match_indexes) != segment_indexes or len(set(match_indexes)) != len(matches):
            raise ValueError("已确认匹配缺少分镜或含有重复分镜")
        match_ids = [item.material_id for item in matches]
        if len(set(match_ids)) != len(match_ids) or not set(match_ids).issubset(by_hash):
            raise ValueError("素材内容已变化，请重新分析并确认画面匹配")
        ordered_matches = sorted(matches, key=lambda value: value.segment_index)
        selected_ids = [item.material_id for item in ordered_matches]
        selected = [by_hash[material_id] for material_id in selected_ids]
        selected_set = set(selected_ids)
        unused_ids = [material_id for material_id in by_hash if material_id not in selected_set]
        source_counts = dict(
            Counter(str(getattr(item, "source", "filename_order")) for item in ordered_matches)
        )

    task_artifacts.write_material_selection(
        task_id,
        canonical_segment_signature=material_plan.canonical_segment_signature(segments),
        selected_material_ids=selected_ids,
        unused_material_ids=unused_ids,
        source_counts=source_counts,
    )
    return selected


def balanced_static_preflight(
    params: VideoParams,
    material_paths,
) -> tuple[bool, str]:
    """Check balanced-mode constraints that do not depend on audio alignment."""
    if getattr(params, "video_generation_mode", "balanced") == "compatibility":
        return False, "explicit_compatibility"
    if params.video_source != "local":
        return False, "unsupported_source"
    if getattr(params, "storyboard_project", None) is not None:
        return False, "storyboard_unsupported"
    if int(params.video_count or 1) != 1:
        return False, "multiple_outputs_unsupported"
    transition = getattr(params.video_transition_mode, "value", params.video_transition_mode)
    if transition not in (None, "", "None"):
        return False, "transition_unsupported"
    if float(params.video_clip_speed or 1.0) != 1.0:
        return False, "clip_speed_unsupported"
    materials = [str(item) for item in (material_paths or [])]
    if any(Path(item).suffix.lower() not in _BALANCED_IMAGE_EXTENSIONS for item in materials):
        return False, "non_image_material"
    return True, "eligible"


def is_balanced_pipeline_eligible(
    params: VideoParams,
    material_paths,
    timeline,
) -> tuple[bool, str]:
    """Return whether the task can use the deterministic FFmpeg fast path."""
    static_eligible, static_reason = balanced_static_preflight(params, material_paths)
    if not static_eligible:
        return False, static_reason
    materials = [str(item) for item in (material_paths or [])]
    strategy = str(getattr(timeline, "alignment_strategy", "") or "")
    segments = list(getattr(timeline, "segments", ()) or ())
    if not segments or strategy not in {
        "asr_forced_alignment",
        "hybrid_chunk_alignment",
    }:
        return False, "precise_timeline_missing"
    if len(materials) != len(segments):
        return False, "timeline_material_count_mismatch"
    return True, "eligible"


def prepare_segment_timeline(
    task_id: str,
    params: VideoParams,
    video_script: str,
    audio_file: str,
    audio_duration: float,
    subtitle_path: str,
    alignment_result=None,
    *,
    progress_callback=None,
    retry_estimated_alignment: bool = False,
) -> dict:
    """Build the canonical timeline, retrying alignment on resume when needed."""
    if alignment_result is None:
        alignment_kwargs = {}
        if progress_callback is not None:
            alignment_kwargs["progress_callback"] = progress_callback
        if retry_estimated_alignment:
            alignment_kwargs["retry_estimated_only"] = True
        alignment_result = subtitle_alignment.generate_fish_aligned_subtitle(
            audio_file=audio_file,
            script=video_script,
            subtitle_file=subtitle_path,
            short_subtitles=getattr(params, "short_voiceover_subtitles", False),
            **alignment_kwargs,
        )

    report = alignment_result.report
    failure_reason = report.fallback_reason or (
        "low_alignment_coverage"
        if report.coverage < 0.75
        else "precise_alignment_unavailable"
    )
    try:
        explicit_boundaries = tuple(
            segment_timeline.SegmentBoundary(item.index, item.title, item.text)
            for item in (getattr(params, "script_segments", []) or [])
        )
        timeline = segment_timeline.build_segment_timeline(
            video_script,
            explicit_boundaries,
            alignment_result,
            audio_duration,
            audio_sha256=_sha256_file(audio_file),
        )
    except segment_timeline.TimelineAlignmentRequired:
        if not params.allow_estimated_timeline:
            return {
                "mode": "required",
                "failure_reason": failure_reason,
                "alignment_result": alignment_result,
            }
        return {
            "mode": "estimated",
            "path": "",
            "warning": {
                "code": "estimated_timeline",
                "message": (
                    "Precise narration alignment was unavailable; the video used "
                    "an estimated timeline and may drift."
                ),
                "reason": failure_reason,
            },
        }

    timeline_path = task_artifacts.write_segment_timeline(task_id, timeline)
    mode = (
        "hybrid"
        if alignment_result.report.strategy == "hybrid_chunk_alignment"
        else "precise"
    )
    return {
        "mode": mode,
        "path": os.fspath(timeline_path),
        "timeline": timeline,
        "subtitle_alignment_summary": {
            "total": int(report.total_chunks),
            "precise": int(report.precise_chunks),
            "hybrid": int(report.hybrid_chunks),
            "estimated": int(report.estimated_chunks),
        },
    }


def get_video_materials(
    task_id,
    params,
    video_terms,
    audio_duration,
    loomloom_video_request: loomloom.LoomLoomConfirmedVideoRequest | None = None,
    preserve_local_images: bool = False,
):
    if getattr(params, "storyboard_project", None) is not None:
        from app.services import storyboard
        project = storyboard.Project.model_validate(params.storyboard_project)
        return storyboard.validate_ready(project)
    if params.video_source == "local":
        logger.info("\n\n## preprocess local materials")
        try:
            local_materials = order_task_local_materials(task_id, params)
        except ValueError as exc:
            _mark_task_failed(task_id, "materials", str(exc))
            return None
        if preserve_local_images and local_materials and all(
            Path(str(item.url)).suffix.lower() in _BALANCED_IMAGE_EXTENSIONS
            for item in local_materials
        ):
            return [str(item.url) for item in local_materials]
        materials = video.preprocess_video(
            materials=local_materials,
            clip_duration=params.video_clip_duration,
            image_motion_mode=params.image_motion_mode,
            image_zoom_strength=params.image_zoom_strength,
            allowed_material_dirs=[
                path.join(utils.task_dir(task_id), "uploaded-materials")
            ],
        )
        if not materials:
            _mark_task_failed(
                task_id,
                "materials",
                "no valid local video materials were found",
            )
            return None
        return [material_info.url for material_info in materials]
    elif params.video_source == "loomloom":
        if not isinstance(
            loomloom_video_request, loomloom.LoomLoomConfirmedVideoRequest
        ):
            _mark_task_failed(
                task_id,
                "materials",
                "LoomLoom video generation requires a confirmed quote",
            )
            return None

        request = loomloom_video_request
        logger.info(
            "\n\n## generating "
            f"{len(request.batch.input_rows)} video materials with LoomLoom"
        )
        run_id = ""
        try:
            request.validate()
            backend = loomloom.LoomLoomVideoBackend(request.settings)
            execution = backend.execute(
                request.batch,
                client_request_id=request.client_request_id,
                listing_version_id=request.listing_version_id,
                confirm=True,
            )
            run_id = execution.run_id
            # execute 返回即表示付费任务已经由远端接受。必须先把 run ID 写入
            # 进程日志，即使 Redis 等状态后端随后不可用，运维人员仍能凭日志
            # 在胜算云侧定位任务，不能让唯一标识只存在于局部变量中。
            logger.info(
                "LoomLoom paid video run created: "
                f"task_id={task_id}, run_id={run_id}, "
                f"listing_version_id={request.listing_version_id}"
            )
            # 付费任务一旦创建就立即记录远端 ID。即使后续轮询超时，日志和任务
            # 状态仍能帮助用户或平台支持人员定位并找回已经生成的产物。状态后端
            # 故障只能降低可观测性，不能中断已经开始计费的远端任务和产物下载。
            _record_loomloom_run_reference(
                task_id=task_id,
                run_id=run_id,
                listing_version_id=request.listing_version_id,
            )
            backend.wait_for_run(run_id)
            return list(
                backend.download_video_results(
                    run_id,
                    utils.task_dir(task_id),
                )
            )
        except (loomloom.LoomLoomError, ValueError) as exc:
            _mark_task_failed(
                task_id,
                "materials",
                str(exc),
                details={
                    "loomloom_run_id": run_id,
                    "loomloom_listing_version_id": request.listing_version_id,
                },
            )
            return None
    else:
        logger.info(f"\n\n## downloading videos from {params.video_source}")
        uploaded_material_urls = []
        if getattr(params, "video_materials", None):
            logger.info("\n\n## preprocess uploaded materials before remote search")
            uploaded_materials = video.preprocess_video(
                materials=params.video_materials,
                clip_duration=params.video_clip_duration,
                image_motion_mode=params.image_motion_mode,
                image_zoom_strength=params.image_zoom_strength,
            )
            uploaded_material_urls = [
                material_info.url for material_info in uploaded_materials
            ]
        # 顺序匹配模式只在用户显式开启时生效。这里强制素材下载按关键词顺序
        # 轮询，避免某个早期关键词下载太多素材，把后续脚本主题挤出最终时间线。
        try:
            downloaded_videos = material.download_videos(
                task_id=task_id,
                search_terms=video_terms,
                source=params.video_source,
                video_aspect=getattr(params, "material_aspect", None)
                or params.video_aspect,
                video_concat_mode=(
                    VideoConcatMode.sequential
                    if params.match_materials_to_script
                    else params.video_concat_mode
                ),
                audio_duration=audio_duration * params.video_count,
                max_clip_duration=params.video_clip_duration,
                match_script_order=params.match_materials_to_script,
                image_motion_mode=params.image_motion_mode,
                image_zoom_strength=params.image_zoom_strength,
            )
        except volcengine_seedance.VolcEngineSeedanceError as exc:
            # 未确认状态和已生成但下载失败都对应一个可在方舟控制台恢复的远端
            # 任务。统一从异常携带的 task_id 写入失败状态，避免不同异常分支
            # 各自维护恢复信息并在后续扩展时再次遗漏。
            remote_task_id = str(getattr(exc, "task_id", "") or "").strip()
            details = (
                {"volcengine_seedance_task_id": remote_task_id}
                if remote_task_id
                else None
            )
            _mark_task_failed(
                task_id,
                "materials",
                str(exc),
                details=details,
            )
            return None
        except grok.GrokError as exc:
            # 与方舟同一恢复语义：未确认状态和已生成但下载失败都对应一个可在
            # Grok 控制台恢复的远端任务，统一从异常携带的 task_id 写入失败状态。
            remote_task_id = str(getattr(exc, "task_id", "") or "").strip()
            details = (
                {"grok_task_id": remote_task_id} if remote_task_id else None
            )
            _mark_task_failed(
                task_id,
                "materials",
                str(exc),
                details=details,
            )
            return None
        except ofox.OFoxError as exc:
            # 与方舟同一恢复语义：未确认状态和已生成但下载失败都对应一个可在
            # OFox 控制台恢复的远端任务，统一从异常携带的 task_id 写入失败状态。
            remote_task_id = str(getattr(exc, "task_id", "") or "").strip()
            details = (
                {"ofox_task_id": remote_task_id} if remote_task_id else None
            )
            _mark_task_failed(
                task_id,
                "materials",
                str(exc),
                details=details,
            )
            return None
        except metaso_minimax.MetasoMiniMaxError as exc:
            # 秘塔任务与方舟任务使用不同的恢复入口和字段名，不能合并成一个
            # 模糊的 remote_task_id。保留明确 Provider 前缀便于 API、WebUI
            # 和运维日志直接定位对应平台。
            remote_task_id = str(getattr(exc, "task_id", "") or "").strip()
            details = (
                {"metaso_minimax_task_id": remote_task_id} if remote_task_id else None
            )
            _mark_task_failed(
                task_id,
                "materials",
                str(exc),
                details=details,
            )
            return None
        if not downloaded_videos:
            _mark_task_failed(
                task_id,
                "materials",
                f"failed to download video materials from {params.video_source}",
            )
            return None
        return uploaded_material_urls + downloaded_videos


def _record_loomloom_run_reference(
    *, task_id: str, run_id: str, listing_version_id: str
) -> bool | None:
    """
    尽最大努力保存已创建的付费 LoomLoom Run，不让状态故障中断远端任务。

    返回 True 表示保存成功，False 表示任务记录已经不存在，None 表示状态后端
    在有限重试后仍不可用。调用方无论得到哪种结果都应继续轮询和下载，因为
    execute 已经产生外部付费副作用，停止本地流程只会让产物更难找回。
    """
    fields = {
        "loomloom_run_id": run_id,
        "loomloom_listing_version_id": listing_version_id,
    }
    for attempt in range(1, _LOOMLOOM_STATE_WRITE_ATTEMPTS + 1):
        try:
            updated = sm.state.patch_task(task_id, **fields)
        except Exception as exc:
            if attempt >= _LOOMLOOM_STATE_WRITE_ATTEMPTS:
                logger.exception(
                    "failed to persist LoomLoom paid run after retries: "
                    f"task_id={task_id}, run_id={run_id}, attempts={attempt}, "
                    f"error={exc}"
                )
                return None
            logger.warning(
                "retry LoomLoom paid run state update: "
                f"task_id={task_id}, run_id={run_id}, attempt={attempt}, "
                f"error={exc}"
            )
            time.sleep(_LOOMLOOM_STATE_RETRY_DELAY_SECONDS)
            continue

        if updated is False:
            logger.warning(
                "could not persist LoomLoom paid run because task is missing: "
                f"task_id={task_id}, run_id={run_id}"
            )
        return updated

    return None


def generate_final_videos(
    task_id,
    params,
    downloaded_videos,
    audio_file,
    subtitle_path,
    audio_duration,
    resume_artifacts=None,
    segment_timeline=None,
):
    resume_artifacts = resume_artifacts or {}
    final_video_paths = list(resume_artifacts.get("partial_videos") or [])
    combined_video_paths = list(
        resume_artifacts.get("partial_combined_videos") or []
    )
    warnings = list(resume_artifacts.get("partial_warnings") or [])
    video_music_provider = _VIDEO_MUSIC_PROVIDERS.get(params.bgm_type)
    video_music_requested = (
        video_music_provider is not None
        and bgm_service.should_use_bgm(params.bgm_type, params.bgm_volume)
    )
    balanced_resume = resume_artifacts.get("balanced_video")
    prepared_provider_bgm = ""
    if isinstance(balanced_resume, dict):
        candidate = str(balanced_resume.get("prepared_bgm") or "")
        if candidate and path.isfile(candidate):
            prepared_provider_bgm = candidate
    balanced_eligible, balanced_reason = is_balanced_pipeline_eligible(
        params, downloaded_videos, segment_timeline
    )
    requested_mode = getattr(params, "video_generation_mode", "balanced")
    if requested_mode == "balanced" and not balanced_eligible:
        block_generation_mode(
            task_id,
            reason_code=balanced_reason,
            stage=const.PIPELINE_STAGE_TIMELINE,
            progress=45,
        )
    if balanced_eligible:
        local_bgm_file = ""
        if video_music_provider is None and bgm_service.should_use_bgm(
            params.bgm_type, params.bgm_volume
        ):
            local_bgm_file = video.get_bgm_file(params.bgm_type, params.bgm_file)

        prepare_bgm = None
        if video_music_requested:
            provider = video_music_provider

            def prepare_bgm(combined_video_path: str) -> str:
                nonlocal prepared_provider_bgm
                if prepared_provider_bgm and path.isfile(prepared_provider_bgm):
                    return prepared_provider_bgm
                service = provider["service"]
                generated_bgm_path = path.join(
                    utils.task_dir(task_id),
                    f"{params.bgm_type}-bgm-1{provider['suffix']}",
                )
                try:
                    service.generate_bgm(
                        video_path=combined_video_path,
                        output_path=generated_bgm_path,
                        video_duration=audio_duration,
                        prompt=_get_video_music_prompt(params),
                    )
                    prepared_provider_bgm = generated_bgm_path
                    return prepared_provider_bgm
                except provider["error_type"] as exc:
                    logger.warning(
                        f"{provider['display_name']} BGM generation failed: "
                        f"task_id={task_id}, video_index=1, error={exc}"
                    )
                    warnings.append(
                        {"code": provider["warning_code"], "video_index": 1}
                    )
                    return ""

        sm.state.patch_task(
            task_id,
            generation_mode_actual="balanced",
            generation_stage_label=_GENERATION_STAGE_LABELS[
                const.PIPELINE_STAGE_SEGMENTS
            ],
            generation_fallback_reason=None,
        )
        try:
            result = fast_video_pipeline.run_balanced_pipeline(
                task_id,
                params,
                downloaded_videos,
                segment_timeline,
                audio_file,
                subtitle_path,
                resume_artifacts=resume_artifacts,
                checkpoint=partial(checkpoint_or_pause, task_id),
                bgm_file=local_bgm_file,
                loop_bgm=bool(local_bgm_file),
                prepare_bgm=prepare_bgm,
            )
            warnings.extend(
                {"code": "balanced_notice", "reason": reason}
                for reason in result.warnings
            )
            sm.state.patch_task(
                task_id,
                generation_mode_actual="balanced",
                generation_encoder_actual=result.codec,
                generation_stage_label="完成",
                generation_block_reason=None,
                generation_fallback_reason=None,
            )
            return [result.final_video], [result.combined_video], warnings
        except (fast_video.FastVideoUnavailable, fast_video.FastVideoEncodeError) as exc:
            logger.warning(
                "balanced video path unavailable; task requires user action: "
                f"task_id={task_id}, reason={exc.reason_code}"
            )
            block_generation_mode(
                task_id,
                reason_code=exc.reason_code,
                stage=const.PIPELINE_STAGE_SEGMENTS,
                progress=50,
            )

    sm.state.patch_task(
        task_id,
        generation_mode_actual="compatibility",
        generation_stage_label="兼容模式合成",
        generation_block_reason=None,
        generation_fallback_reason=None,
    )
    # 多视频生成默认会打散素材以增加差异；但“按文案顺序匹配素材”追求的是
    # 时间线稳定性和可解释性，所以开启后所有输出都使用顺序拼接。
    if params.match_materials_to_script or getattr(params, "script_segments", None):
        video_concat_mode = VideoConcatMode.sequential
    elif params.video_count == 1:
        video_concat_mode = params.video_concat_mode
    else:
        video_concat_mode = VideoConcatMode.random
    video_transition_mode = params.video_transition_mode

    _progress = 50
    for i in range(len(final_video_paths), params.video_count):
        index = i + 1
        combined_video_path = path.join(
            utils.task_dir(task_id), f"combined-{index}.mp4"
        )
        logger.info(f"\n\n## combining video: {index} => {combined_video_path}")
        if getattr(params, "storyboard_project", None) is not None:
            from app.services.storyboard_render import render_storyboard
            render_storyboard(
                shots=params.storyboard_project["shots"],
                image_paths=downloaded_videos,
                subtitle_path=subtitle_path,
                audio_duration=voice.get_audio_duration(audio_file),
                output_path=combined_video_path,
                zoom=params.storyboard_project["preset"]["zoom"],
                threads=params.n_threads,
            )
        elif (
            params.video_source == "local"
            and segment_timeline is not None
        ):
            video.combine_videos_with_timeline(
                combined_video_path=combined_video_path,
                video_paths=downloaded_videos,
                timeline=segment_timeline,
                audio_file=audio_file,
                video_aspect=params.video_aspect,
                video_fit_mode=params.video_fit_mode,
                visual_background_mode=params.visual_background_mode,
                visual_position=params.visual_position,
                image_motion_mode=params.image_motion_mode,
                image_zoom_strength=params.image_zoom_strength,
                threads=params.n_threads,
                clip_speed=params.video_clip_speed,
            )
        else:
            video.combine_videos(
                combined_video_path=combined_video_path,
                video_paths=downloaded_videos,
                audio_file=audio_file,
                video_aspect=params.video_aspect,
                video_fit_mode=params.video_fit_mode,
                visual_background_mode=params.visual_background_mode,
                visual_position=params.visual_position,
                video_concat_mode=video_concat_mode,
                video_transition_mode=video_transition_mode,
                max_clip_duration=params.video_clip_duration,
                threads=params.n_threads,
                clip_speed=params.video_clip_speed,
            )

        _progress += 50 / params.video_count / 2
        sm.state.patch_task(task_id, progress=_progress)

        final_video_path = path.join(utils.task_dir(task_id), f"final-{index}.mp4")

        # 视频配乐模式先明确禁用默认 BGM 解析，避免旧任务残留的 bgm_file 被
        # 误用。只有音量大于 0 才生成代理并调用付费 API；0 音量统一跳过。
        bgm_file_override = "" if video_music_provider else None
        if video_music_requested:
            service = video_music_provider["service"]
            display_name = video_music_provider["display_name"]
            warning_code = video_music_provider["warning_code"]
            generated_bgm_path = path.join(
                utils.task_dir(task_id),
                (f"{params.bgm_type}-bgm-{index}{video_music_provider['suffix']}"),
            )
            if prepared_provider_bgm and path.isfile(prepared_provider_bgm):
                bgm_file_override = prepared_provider_bgm
            else:
                try:
                    service.generate_bgm(
                        video_path=combined_video_path,
                        output_path=generated_bgm_path,
                        video_duration=audio_duration,
                        prompt=_get_video_music_prompt(params),
                    )
                    bgm_file_override = generated_bgm_path
                except video_music_provider["error_type"] as exc:
                    # 视频、旁白和字幕都已生成时，第三方配乐临时失败不应浪费整条
                    # 任务。当前视频明确禁用 BGM，并把降级结果返回 WebUI 提醒用户。
                    logger.warning(
                        f"{display_name} BGM generation failed: task_id={task_id}, "
                        f"video_index={index}, error={exc}"
                    )
                    bgm_file_override = ""
                    warnings.append({"code": warning_code, "video_index": index})

        logger.info(f"\n\n## generating video: {index} => {final_video_path}")
        bgm_mix_succeeded = video.generate_video(
            video_path=combined_video_path,
            audio_path=audio_file,
            subtitle_path=subtitle_path,
            output_file=final_video_path,
            params=params,
            bgm_file_override=bgm_file_override,
        )
        if (
            video_music_provider is not None
            and bgm_file_override
            and not bgm_mix_succeeded
        ):
            # 第三方已成功返回并通过 FFmpeg 校验，但 MoviePy 最终混音仍可能
            # 因运行环境失败。视频服务会保留无 BGM 成片；API 生成失败时
            # override 为空，因此不会重复追加警告。
            warnings.append(
                {
                    "code": video_music_provider["warning_code"],
                    "video_index": index,
                }
            )

        _progress += 50 / params.video_count / 2
        sm.state.patch_task(task_id, progress=_progress)

        final_video_paths.append(final_video_path)
        combined_video_paths.append(combined_video_path)
        checkpoint_or_pause(
            task_id,
            stage=const.PIPELINE_STAGE_MATERIALS,
            progress=min(98, int(_progress)),
            artifacts={
                "materials": downloaded_videos,
                "partial_videos": final_video_paths,
                "partial_combined_videos": combined_video_paths,
                "partial_warnings": warnings,
            },
        )

    return final_video_paths, combined_video_paths, warnings


def _patch_cross_post_state(task_id: str, **kwargs) -> bool | None:
    """安全更新发布字段；短暂状态后端故障时有限重试。"""
    for attempt in range(1, _CROSS_POST_STATE_WRITE_ATTEMPTS + 1):
        try:
            return sm.state.patch_task(task_id, **kwargs)
        except Exception as exc:
            # Redis 短暂断连不应让任务永久停留在 pending/processing。发布状态
            # 写入频率很低，这里使用固定次数和短等待即可覆盖瞬时故障，同时
            # 避免后台线程无限阻塞。最后一次失败保留完整堆栈便于定位。
            if attempt >= _CROSS_POST_STATE_WRITE_ATTEMPTS:
                logger.exception(
                    f"failed to update cross-post state after retries, "
                    f"task_id: {task_id}, fields: {', '.join(kwargs)}, "
                    f"attempts: {attempt}, error: {exc}"
                )
                return None

            logger.warning(
                f"retry cross-post state update, task_id: {task_id}, "
                f"fields: {', '.join(kwargs)}, attempt: {attempt}, error: {exc}"
            )
            time.sleep(_CROSS_POST_STATE_RETRY_DELAY_SECONDS)

    return None


def _record_cross_post_failure(
    task_id: str,
    error: Exception,
    results: list[dict] | None = None,
) -> None:
    """尽最大努力保存发布失败；状态后端不可用时由日志保留诊断信息。"""
    updated = _patch_cross_post_state(
        task_id,
        cross_post_state=const.CROSS_POST_STATE_FAILED,
        cross_post_results=results or None,
        cross_post_error=str(error),
        cross_post_owner=None,
    )
    if updated is False:
        logger.warning(f"discard cross-post failure for missing task: {task_id}")


def _ensure_cross_post_terminal_state(task_id: str) -> None:
    """Future 结束后把仍处于活动态的任务收敛为失败。"""
    try:
        task = sm.state.get_task(task_id)
    except Exception as exc:
        # 此处已经是 Future 的最终回调，没有后续同步调用方可以处理异常。
        # 状态后端恢复后，下一次进程启动仍会通过恢复逻辑处理遗留状态。
        logger.exception(
            f"failed to verify final cross-post state, task_id: {task_id}, error: {exc}"
        )
        return

    if not task or task.get("cross_post_state") not in _ACTIVE_CROSS_POST_STATES:
        return

    logger.warning(
        f"cross-post worker ended without terminal state, task_id: {task_id}, "
        f"state: {task.get('cross_post_state')}"
    )
    _record_cross_post_failure(
        task_id,
        RuntimeError("cross-post worker ended without persisting a terminal state"),
        task.get("cross_post_results"),
    )


def recover_interrupted_cross_posts(page_size: int = 100) -> int | None:
    """
    将进程重启后无法恢复的发布任务标记为失败。

    跨平台发布使用当前进程内的线程池，不是持久化任务队列。进程启动时，
    Redis 中残留的 pending/processing 不会自动继续执行；如果继续把它们视为
    运行中，用户将永久无法删除任务。这里分页扫描状态，只处理当前进程没有
    对应 Future 的活动记录，并保留已经生成的视频结果。
    """
    recovered = 0
    page = 1

    while True:
        try:
            tasks, total = sm.state.get_all_tasks(page, page_size)
        except Exception as exc:
            logger.exception(f"failed to recover interrupted cross-post tasks: {exc}")
            return None

        for task in tasks:
            task_id = str(task.get("task_id") or "")
            if (
                not task_id
                or task.get("cross_post_state") not in _ACTIVE_CROSS_POST_STATES
                or _is_cross_post_active_in_process(task_id)
                or _is_cross_post_owner_alive(task.get("cross_post_owner"))
            ):
                continue

            updated = _patch_cross_post_state(
                task_id,
                cross_post_state=const.CROSS_POST_STATE_FAILED,
                cross_post_error=_INTERRUPTED_CROSS_POST_ERROR,
                cross_post_owner=None,
            )
            if updated is True:
                recovered += 1

        if page * page_size >= total or not tasks:
            break
        page += 1

    if recovered:
        logger.warning(f"recovered interrupted cross-post tasks: {recovered}")
    return recovered


def _run_cross_post(
    task_id: str,
    video_paths: tuple[str, ...],
    video_subject: str,
    video_script: str,
    video_language: str,
    platforms: tuple[str, ...],
    youtube_privacy_status: str,
) -> None:
    """后台执行跨平台发布，并只补充发布相关的任务字段。"""
    results = []
    try:
        state_updated = _patch_cross_post_state(
            task_id,
            cross_post_state=const.CROSS_POST_STATE_PROCESSING,
            cross_post_error=None,
            cross_post_owner=_cross_post_process_owner,
        )
        if state_updated is not True:
            # False 表示任务已删除，None 表示状态后端暂时不可用。两种情况都
            # 不应继续调用第三方接口，否则用户无法查询或控制这次发布。
            if state_updated is False:
                logger.warning(f"skip cross-post for missing task: {task_id}")
            else:
                _record_cross_post_failure(
                    task_id,
                    RuntimeError("failed to persist cross-post processing state"),
                )
            return

        logger.info(
            f"cross-post started, task_id: {task_id}, platforms: {', '.join(platforms)}"
        )
        youtube_extra = None
        post_title = video_subject or "Check out this video! #shorts #viral"
        if platforms:
            has_youtube = any(platform.startswith("youtube") for platform in platforms)
            social_platform = "youtube_shorts"
            if not has_youtube:
                first = (platforms[0] or "").strip().lower()
                # llm.py resolves unknown ids to its default platform.
                social_platform = _CROSS_POST_SOCIAL_PLATFORMS.get(first, first)
            metadata = llm.generate_social_metadata(
                video_subject=video_subject,
                video_script=video_script,
                language=video_language or "",
                platform=social_platform,
            )
            if has_youtube:
                youtube_extra = {
                    "youtube_title": metadata.get("title", video_subject),
                    "youtube_description": metadata.get("caption", ""),
                    "tags": metadata.get("hashtags", []),
                    "privacyStatus": youtube_privacy_status,
                    "containsSyntheticMedia": True,
                }
            post_title = (
                metadata.get("caption")
                or metadata.get("title")
                or video_subject
                or "Check out this video! #shorts #viral"
            )

        for video_path in video_paths:
            result = upload_post.cross_post_video(
                video_path=video_path,
                title=post_title,
                platforms=list(platforms),
                youtube_extra=youtube_extra,
            )
            if not isinstance(result, dict):
                result = {
                    "success": False,
                    "error": "Upload-Post returned an invalid response",
                }
            results.append(result)

        failures = [result for result in results if not result.get("success")]
        if failures:
            error_messages = [
                str(
                    result.get("error")
                    or result.get("message")
                    or "unknown upload error"
                )
                for result in failures
            ]
            cross_post_state = const.CROSS_POST_STATE_FAILED
            cross_post_error = "; ".join(error_messages)
            logger.warning(
                f"cross-post completed with failures, task_id: {task_id}, "
                f"failed: {len(failures)}, total: {len(results)}"
            )
        else:
            cross_post_state = const.CROSS_POST_STATE_COMPLETE
            cross_post_error = None
            logger.success(
                f"cross-post completed, task_id: {task_id}, videos: {len(results)}"
            )

        state_updated = _patch_cross_post_state(
            task_id,
            cross_post_state=cross_post_state,
            cross_post_results=results,
            cross_post_error=cross_post_error,
            cross_post_owner=None,
        )
        if state_updated is False:
            logger.warning(f"discard cross-post result for missing task: {task_id}")
        elif state_updated is None:
            # 上传已经结束但结果没有持久化时，不能继续保留 processing。
            # 失败状态写入会再次经过有限重试，至少让调用方得到明确终态。
            _record_cross_post_failure(
                task_id,
                RuntimeError("failed to persist final cross-post result"),
                results,
            )
    except Exception as exc:
        # 发布失败只影响发布状态，不能反向覆盖已经完成的视频任务。
        # 异常原文写入任务状态，API 调用方无需访问服务端日志也能定位问题。
        logger.exception(f"cross-post failed, task_id: {task_id}, error: {exc}")
        _record_cross_post_failure(task_id, exc, results)


def _run_cross_post_with_slot(*args) -> None:
    """执行发布任务，并确保成功、失败或异常时都会归还队列容量。"""
    try:
        _run_cross_post(*args)
    except Exception as exc:
        # _run_cross_post 已处理预期异常；这里是最后一道保护，避免未来新增
        # 逻辑抛出的异常只保存在无人读取的 Future 中。
        task_id = str(args[0]) if args else "unknown"
        logger.exception(f"cross-post worker crashed, task_id: {task_id}, error: {exc}")
        if args:
            _record_cross_post_failure(task_id, exc)
    finally:
        _cross_post_slots.release()


def _finalize_cross_post_future(task_id: str, future: Future) -> None:
    """清理 Future 注册，并确保取消、异常和状态写入失败都能收敛。"""
    _unregister_cross_post_future(task_id, future)

    try:
        error = future.exception()
    except CancelledError:
        logger.warning(f"cross-post future was cancelled, task_id: {task_id}")
        # Future 在开始执行前被取消时，worker 的 finally 不会运行，因此需要
        # 在回调中归还队列容量，并把持久化状态改为失败。
        _cross_post_slots.release()
        _record_cross_post_failure(
            task_id,
            RuntimeError("cross-post job was cancelled before execution"),
        )
        return
    except Exception as exc:
        logger.exception(
            f"failed to inspect cross-post future, task_id: {task_id}, error: {exc}"
        )
        _ensure_cross_post_terminal_state(task_id)
        return

    if error is not None:
        logger.error(
            f"cross-post future failed, task_id: {task_id}, "
            f"error: {type(error).__name__}: {error}"
        )

    _ensure_cross_post_terminal_state(task_id)


def _schedule_cross_post(
    task_id: str,
    video_paths: list[str],
    params: VideoParams,
    video_script: str,
    platforms: list[str],
    youtube_privacy_status: str,
) -> str | None:
    """提交后台发布任务；成功返回 None，调度失败返回可查询的错误原因。"""
    if not _cross_post_slots.acquire(blocking=False):
        error = "cross-post queue is full; publishing was skipped"
        logger.warning(
            f"skip cross-post because queue is full, task_id: {task_id}, "
            f"capacity: {_cross_post_max_pending_tasks}"
        )
        _patch_cross_post_state(
            task_id,
            cross_post_state=const.CROSS_POST_STATE_FAILED,
            cross_post_error=error,
            cross_post_owner=None,
        )
        return error

    try:
        future = _cross_post_executor.submit(
            _run_cross_post_with_slot,
            task_id,
            tuple(video_paths),
            params.video_subject or "",
            video_script,
            params.video_language or "",
            tuple(platforms),
            youtube_privacy_status,
        )
        _register_cross_post_future(task_id, future)
        future.add_done_callback(partial(_finalize_cross_post_future, task_id))
    except RuntimeError as exc:
        _unregister_cross_post_future(task_id)
        _cross_post_slots.release()
        logger.exception(
            f"failed to schedule cross-post, task_id: {task_id}, error: {exc}"
        )
        _patch_cross_post_state(
            task_id,
            cross_post_state=const.CROSS_POST_STATE_FAILED,
            cross_post_error=f"failed to schedule cross-post: {exc}",
            cross_post_owner=None,
        )
        return f"failed to schedule cross-post: {exc}"

    return None


def _run_pipeline(
    task_id,
    params: VideoParams,
    stop_at: str = "video",
    voice_preview: dict | None = None,
    loomloom_video_request: loomloom.LoomLoomConfirmedVideoRequest | None = None,
    allow_server_file_input: bool = False,
    resume_from_checkpoint: bool = False,
    retry_estimated_alignment: bool = False,
):
    logger.info(f"start task: {task_id}, stop_at: {stop_at}")
    existing_task = sm.state.get_task(task_id)
    if existing_task:
        if existing_task.get("state") != const.TASK_STATE_PAUSE_REQUESTED:
            sm.state.patch_task(
                task_id,
                state=const.TASK_STATE_PROCESSING,
                progress=max(5, int(existing_task.get("progress", 0) or 0)),
            )
    else:
        sm.state.update_task(task_id, state=const.TASK_STATE_PROCESSING, progress=5)

    if getattr(params, "storyboard_project", None) is not None:
        from app.services import storyboard
        try:
            storyboard.validate_video_params(params)
        except (ValueError, OSError) as exc:
            return _mark_task_failed(task_id, "preflight", str(exc))

    if (
        stop_at in {"materials", "video"}
        and params.video_source == "volcengine_seedance"
        and not volcengine_seedance.is_enabled()
    ):
        return _mark_task_failed(
            task_id,
            "preflight",
            "Volcano Engine Seedance requires an Ark API key",
        )

    if (
        stop_at in {"materials", "video"}
        and params.video_source == "grok"
        and not grok.is_enabled()
    ):
        return _mark_task_failed(
            task_id,
            "preflight",
            "Grok video generation requires an Grok API key",
        )

    if (
        stop_at in {"materials", "video"}
        and params.video_source == "ofox"
        and not ofox.is_enabled()
    ):
        return _mark_task_failed(
            task_id,
            "preflight",
            "OFox video generation requires an OFox API key",
        )

    if (
        stop_at in {"materials", "video"}
        and params.video_source == "metaso_minimax"
        and not metaso_minimax.is_enabled()
    ):
        return _mark_task_failed(
            task_id,
            "preflight",
            "Metaso MiniMax requires an API key",
        )

    if (
        stop_at in {"materials", "video"}
        and params.video_source == "openai_image"
        and not material.is_openai_image_enabled(
            config.snapshot_config_with_pending(config.app)
        )
    ):
        return _mark_task_failed(
            task_id,
            "preflight",
            "OpenAI image source requires openai_image_base_url and "
            "openai_image_model in config.toml (openai_image_api_keys is "
            "optional for local gateways that need no auth)",
        )

    # 只有完整成片流程需要视频配乐供应商。尽早阻止缺少 Key 的完整任务，避免
    # 先消耗 LLM、TTS 和素材服务额度；中间产物接口仍可独立使用。
    video_music_provider = _VIDEO_MUSIC_PROVIDERS.get(params.bgm_type)
    video_music_enabled = (
        stop_at == "video"
        and video_music_provider is not None
        and bgm_service.should_use_bgm(params.bgm_type, params.bgm_volume)
    )
    if video_music_enabled:
        service = video_music_provider["service"]
        display_name = video_music_provider["display_name"]
        if not service.is_enabled():
            return _mark_task_failed(
                task_id,
                "preflight",
                f"{display_name} background music requires an API key",
            )

        # WebUI 会限制输入长度，但 API、CLI 和历史任务可以绕过前端控件。
        # 在生成脚本、配音和素材之前按供应商上限再次校验，避免完整视频合成后
        # 才由第三方请求拒绝。服务层仍保留同一校验，作为直接调用时的最后防线。
        music_prompt = _get_video_music_prompt(params)
        max_prompt_length = int(getattr(service, "MAX_PROMPT_LENGTH", 0) or 0)
        if max_prompt_length and len(music_prompt) > max_prompt_length:
            return _mark_task_failed(
                task_id,
                "preflight",
                (f"{display_name} music prompt exceeds {max_prompt_length} characters"),
            )

        # 供应商可以选择提供不计费的账号前置检查。检查函数只应抛出确定性
        # 错误；网络波动或权限范围无法确认时由服务层记录警告并继续实际生成。
        validate_access = getattr(service, "validate_generation_access", None)
        if callable(validate_access):
            try:
                validate_access()
            except video_music_provider["error_type"] as exc:
                return _mark_task_failed(task_id, "preflight", str(exc))

    # 只有 script/terms 中间产物不需要 FFmpeg（它们不生成音频或视频）。API、
    # CLI 和 WebUI 都通过这个共享入口执行任务，因此在此统一探测，而不是
    # 分别在各个入口重复检查，能保证三条路径的行为一致。放在配乐 Key 校验
    # 之后，是为了不改变那些校验原有的"最先失败"顺序和错误信息。
    if stop_at not in ("script", "terms") and not utils.check_ffmpeg_ready():
        return _mark_task_failed(
            task_id,
            "preflight",
            "ffmpeg is not available; install ffmpeg or set app.ffmpeg_path "
            "in config.toml to a working ffmpeg executable",
        )

    # Checkpoints are deliberately opt-in.  New submissions use unique ids in
    # normal operation, but an explicit flag also prevents a reused id (tests,
    # CLI callers, or a recovered database) from silently inheriting stale work.
    resume = _read_resume_artifacts(task_id, params) if resume_from_checkpoint else {}

    # 1. Generate or restore script.
    video_script = resume.get("video_script")
    if not video_script:
        video_script = generate_script(task_id, params)
        if not video_script or "Error: " in video_script:
            error = (
                video_script.removeprefix("Error: ").strip()
                if isinstance(video_script, str) and "Error: " in video_script
                else "failed to generate video script"
            )
            return _mark_task_failed(task_id, "script", error)
    checkpoint_or_pause(
        task_id,
        stage=const.PIPELINE_STAGE_SCRIPT,
        progress=10,
        artifacts={"video_script": video_script},
    )
    if stop_at == "script":
        sm.state.update_task(
            task_id, state=const.TASK_STATE_COMPLETE, progress=100, script=video_script
        )
        return {"script": video_script}

    # 2. Generate or restore search terms.
    if _stage_at_least(resume.get("stage", ""), const.PIPELINE_STAGE_TERMS):
        video_terms = resume.get("video_terms", [])
    else:
        video_terms = []
        if params.video_source != "local":
            video_terms = generate_terms(task_id, params, video_script)
            if not video_terms:
                return _mark_task_failed(
                    task_id,
                    "terms",
                    "failed to generate video search terms",
                )
        save_script_data(task_id, video_script, video_terms, params)
    checkpoint_or_pause(
        task_id,
        stage=const.PIPELINE_STAGE_TERMS,
        progress=20,
        artifacts={"video_script": video_script, "video_terms": video_terms},
    )
    if stop_at == "terms":
        sm.state.update_task(
            task_id, state=const.TASK_STATE_COMPLETE, progress=100, terms=video_terms
        )
        return {"script": video_script, "terms": video_terms}

    # 3. Generate or restore narration.
    if _stage_at_least(resume.get("stage", ""), const.PIPELINE_STAGE_AUDIO):
        audio_file = resume["audio_file"]
        audio_duration = resume["audio_duration"]
        sub_maker = voice.restore_sub_maker(resume.get("sub_maker"))
    else:
        audio_file, audio_duration, sub_maker = generate_audio(
            task_id,
            params,
            video_script,
            voice_preview=voice_preview,
            allow_server_file_input=allow_server_file_input,
        )
        if not audio_file:
            return _mark_task_failed(
                task_id,
                "audio",
                "failed to prepare narration audio",
            )
    checkpoint_or_pause(
        task_id,
        stage=const.PIPELINE_STAGE_AUDIO,
        progress=30,
        artifacts={
            "audio_file": audio_file,
            "audio_duration": audio_duration,
            "sub_maker": voice.serialize_sub_maker(sub_maker),
        },
    )
    if stop_at == "audio":
        sm.state.update_task(
            task_id,
            state=const.TASK_STATE_COMPLETE,
            progress=100,
            audio_file=audio_file,
        )
        return {"audio_file": audio_file, "audio_duration": audio_duration}

    # 4. Generate or restore subtitles.
    smart_timeline_required = _should_use_smart_fish_alignment(
        params, _configured_subtitle_provider(params)
    )
    alignment_result = None
    subtitle_path_hint = path.join(utils.task_dir(task_id), "subtitle.srt")
    alignment_progress = _subtitle_chunk_progress_callback(
        task_id, audio_file, audio_duration, subtitle_path_hint
    )
    if _stage_at_least(resume.get("stage", ""), const.PIPELINE_STAGE_SUBTITLE):
        subtitle_path = resume.get("subtitle_path", "")
    else:
        if smart_timeline_required:
            subtitle_result = generate_subtitle(
                task_id,
                params,
                video_script,
                sub_maker,
                audio_file,
                return_alignment=True,
                progress_callback=alignment_progress,
                retry_estimated_alignment=retry_estimated_alignment,
            )
            subtitle_path, alignment_result = subtitle_result
        else:
            subtitle_path = generate_subtitle(
                task_id, params, video_script, sub_maker, audio_file
            )
    checkpoint_or_pause(
        task_id,
        stage=const.PIPELINE_STAGE_SUBTITLE,
        progress=40,
        artifacts={"subtitle_path": subtitle_path},
    )
    if stop_at == "subtitle":
        sm.state.update_task(
            task_id,
            state=const.TASK_STATE_COMPLETE,
            progress=100,
            subtitle_path=subtitle_path,
        )
        return {"subtitle_path": subtitle_path}

    # 5. Establish one canonical audio-grounded timeline before any visual work.
    pipeline_warnings = []
    canonical_segment_timeline = None
    subtitle_alignment_summary = resume.get("subtitle_alignment_summary")
    if _stage_at_least(resume.get("stage", ""), const.PIPELINE_STAGE_TIMELINE):
        timeline_mode = resume.get("timeline_mode", "legacy")
        segment_timeline_path = resume.get("segment_timeline_path", "")
        if timeline_mode in {"precise", "hybrid"}:
            canonical_segment_timeline = task_artifacts.read_segment_timeline(
                task_id,
                expected_audio_sha256=_sha256_file(audio_file),
                expected_script_sha256=hashlib.sha256(
                    video_script.encode("utf-8")
                ).hexdigest(),
            )
        if resume.get("timeline_warning"):
            pipeline_warnings.append(resume["timeline_warning"])
    elif smart_timeline_required:
        timeline_result = prepare_segment_timeline(
            task_id,
            params,
            video_script,
            audio_file,
            audio_duration,
            subtitle_path,
            alignment_result,
            progress_callback=alignment_progress,
            retry_estimated_alignment=retry_estimated_alignment,
        )
        timeline_mode = timeline_result["mode"]
        if timeline_mode == "required":
            return _mark_alignment_required(
                task_id,
                reason=timeline_result["failure_reason"],
                audio_file=audio_file,
                subtitle_path=subtitle_path,
            )
        segment_timeline_path = timeline_result.get("path", "")
        canonical_segment_timeline = timeline_result.get("timeline")
        subtitle_alignment_summary = timeline_result.get(
            "subtitle_alignment_summary"
        )
        if timeline_result.get("warning"):
            pipeline_warnings.append(timeline_result["warning"])
    else:
        timeline_mode = "legacy"
        segment_timeline_path = ""
    checkpoint_or_pause(
        task_id,
        stage=const.PIPELINE_STAGE_TIMELINE,
        progress=45,
        artifacts={
            "segment_timeline_path": segment_timeline_path,
            "timeline_mode": timeline_mode,
            "timeline_warning": pipeline_warnings[0] if pipeline_warnings else None,
            "subtitle_alignment_summary": subtitle_alignment_summary,
        },
    )
    if stop_at == "timeline":
        sm.state.update_task(
            task_id,
            state=const.TASK_STATE_COMPLETE,
            progress=100,
            segment_timeline_path=segment_timeline_path,
            timeline_mode=timeline_mode,
        )
        return {
            "segment_timeline_path": segment_timeline_path,
            "timeline_mode": timeline_mode,
        }

    # 6. Get or restore video materials.
    if _stage_at_least(resume.get("stage", ""), const.PIPELINE_STAGE_MATERIALS):
        downloaded_videos = resume["materials"]
    else:
        raw_local_paths = [
            str(item.url) for item in (getattr(params, "video_materials", None) or [])
        ]
        requested_mode = getattr(params, "video_generation_mode", "balanced")
        preserve_local_images = False
        if stop_at == "video" and requested_mode == "balanced":
            static_eligible, static_reason = balanced_static_preflight(
                params, raw_local_paths
            )
            if not static_eligible:
                block_generation_mode(
                    task_id,
                    reason_code=static_reason,
                    stage=const.PIPELINE_STAGE_TIMELINE,
                    progress=45,
                )
            timeline_eligible, timeline_reason = is_balanced_pipeline_eligible(
                params, raw_local_paths, canonical_segment_timeline
            )
            if not timeline_eligible:
                block_generation_mode(
                    task_id,
                    reason_code=timeline_reason,
                    stage=const.PIPELINE_STAGE_TIMELINE,
                    progress=45,
                )
            preserve_local_images = True
        downloaded_videos = get_video_materials(
            task_id,
            params,
            video_terms,
            audio_duration,
            loomloom_video_request=loomloom_video_request,
            preserve_local_images=preserve_local_images,
        )
        if not downloaded_videos:
            return _mark_task_failed(
                task_id,
                "materials",
                "failed to prepare video materials",
            )
    checkpoint_or_pause(
        task_id,
        stage=const.PIPELINE_STAGE_MATERIALS,
        progress=50,
        artifacts={"materials": downloaded_videos},
    )
    if stop_at == "materials":
        sm.state.update_task(
            task_id,
            state=const.TASK_STATE_COMPLETE,
            progress=100,
            materials=downloaded_videos,
        )
        return {"materials": downloaded_videos}

    # 仅完整视频生成流程才需要处理视频拼接模式；
    # 这样可以避免 /subtitle 和 /audio 这类请求访问不存在的字段。
    if type(params.video_concat_mode) is str:
        params.video_concat_mode = VideoConcatMode(params.video_concat_mode)

    # 7. Generate or restore final videos.
    if _stage_at_least(resume.get("stage", ""), const.PIPELINE_STAGE_VIDEO):
        final_video_paths = resume["videos"]
        combined_video_paths = resume["combined_videos"]
        generation_warnings = resume.get("warnings", [])
    else:
        final_video_kwargs = {}
        if resume.get("partial_videos") or resume.get("balanced_video"):
            final_video_kwargs["resume_artifacts"] = resume
        if canonical_segment_timeline is not None:
            final_video_kwargs["segment_timeline"] = canonical_segment_timeline
        final_video_paths, combined_video_paths, generation_warnings = (
            generate_final_videos(
                task_id,
                params,
                downloaded_videos,
                audio_file,
                subtitle_path,
                audio_duration,
                **final_video_kwargs,
            )
        )
    generation_warnings = list(generation_warnings or [])
    generation_warnings = pipeline_warnings + generation_warnings

    if not final_video_paths:
        return _mark_task_failed(
            task_id,
            "video",
            "failed to generate final video",
        )
    checkpoint_or_pause(
        task_id,
        stage=const.PIPELINE_STAGE_VIDEO,
        progress=99,
        artifacts={
            "videos": final_video_paths,
            "combined_videos": combined_video_paths,
            "warnings": generation_warnings,
            "generation_mode_actual": (
                (sm.state.get_task(task_id) or {}).get("generation_mode_actual")
            ),
            "generation_mode_requested": getattr(
                params, "video_generation_mode", "balanced"
            ),
            "generation_encoder_actual": (
                (sm.state.get_task(task_id) or {}).get("generation_encoder_actual")
            ),
            "generation_block_reason": (
                (sm.state.get_task(task_id) or {}).get("generation_block_reason")
            ),
            "generation_stage_label": "完成",
            "generation_fallback_reason": (
                (sm.state.get_task(task_id) or {}).get("generation_fallback_reason")
            ),
        },
    )

    logger.success(
        f"task {task_id} finished, generated {len(final_video_paths)} videos."
    )

    # 7. 先完成视频生成任务，再按需提交跨平台发布。第三方上传可能耗时
    # 数分钟，不应阻塞视频结果返回，也不能反向影响已经生成的成片。
    cross_post_enabled = (
        getattr(params, "storyboard_project", None) is None
        and upload_post.upload_post_service.is_configured()
        and upload_post.upload_post_service.auto_upload
    )
    platforms = (
        list(upload_post.upload_post_service.platforms) if cross_post_enabled else []
    )
    should_cross_post = cross_post_enabled and bool(platforms)
    if cross_post_enabled and not platforms:
        logger.warning(
            f"skip cross-post because no platforms are configured, task_id: {task_id}"
        )
    cross_post_state = const.CROSS_POST_STATE_PENDING if should_cross_post else None

    generation_state = sm.state.get_task(task_id) or {}
    kwargs = {
        "videos": final_video_paths,
        "combined_videos": combined_video_paths,
        "script": video_script,
        "terms": video_terms,
        "audio_file": audio_file,
        "audio_duration": audio_duration,
        "subtitle_path": subtitle_path,
        "materials": downloaded_videos,
        "cross_post_state": cross_post_state,
        "cross_post_results": None,
        "cross_post_error": None,
        "cross_post_owner": _cross_post_process_owner if should_cross_post else None,
        "warnings": generation_warnings or None,
        "generation_mode_actual": generation_state.get("generation_mode_actual"),
        "generation_mode_requested": getattr(
            params, "video_generation_mode", "balanced"
        ),
        "generation_encoder_actual": generation_state.get(
            "generation_encoder_actual"
        ),
        "generation_block_reason": generation_state.get(
            "generation_block_reason"
        ),
        "generation_stage_label": "完成",
        "generation_fallback_reason": generation_state.get(
            "generation_fallback_reason"
        ),
    }
    sm.state.update_task(
        task_id, state=const.TASK_STATE_COMPLETE, progress=100, **kwargs
    )

    if should_cross_post:
        scheduling_error = _schedule_cross_post(
            task_id=task_id,
            video_paths=final_video_paths,
            params=params,
            video_script=video_script,
            platforms=platforms,
            youtube_privacy_status=(
                upload_post.upload_post_service.youtube_privacy_status
            ),
        )
        # 队列满或线程池关闭属于同步可知的调度失败。任务状态已经由调度函数
        # 更新，这里同步修正返回快照，避免调用方收到与后续查询不一致的 pending。
        if scheduling_error:
            kwargs["cross_post_state"] = const.CROSS_POST_STATE_FAILED
            kwargs["cross_post_error"] = scheduling_error
            kwargs["cross_post_owner"] = None

    return kwargs


def start(
    task_id,
    params: VideoParams,
    stop_at: str = "video",
    voice_preview: dict | None = None,
    loomloom_video_request: loomloom.LoomLoomConfirmedVideoRequest | None = None,
    allow_server_file_input: bool = False,
    resume_from_checkpoint: bool = False,
    retry_estimated_alignment: bool = False,
):
    """
    执行任务流水线，并确保未预期异常也会转换成可查询的失败状态。

    ``allow_server_file_input`` 只供本机 CLI 使用。HTTP API 和 WebUI 必须保持
    默认值，让自定义音频始终受当前任务目录约束。
    """
    try:
        return _run_pipeline(
            task_id,
            params,
            stop_at=stop_at,
            voice_preview=voice_preview,
            loomloom_video_request=loomloom_video_request,
            allow_server_file_input=allow_server_file_input,
            resume_from_checkpoint=resume_from_checkpoint,
            retry_estimated_alignment=retry_estimated_alignment,
        )
    except (TaskPaused, GenerationModeBlocked):
        raise
    except Exception as exc:
        logger.exception(
            f"unexpected task pipeline failure, task_id: {task_id}, error: {exc}"
        )
        return _mark_task_failed(
            task_id,
            "pipeline",
            f"{type(exc).__name__}: {exc}",
        )


if __name__ == "__main__":
    task_id = "task_id"
    params = VideoParams(
        video_subject="金钱的作用",
        voice_name="zh-CN-XiaoyiNeural-Female",
        voice_rate=1.0,
    )
    start(task_id, params, stop_at="video")
