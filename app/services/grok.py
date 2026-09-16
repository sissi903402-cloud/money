import base64
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import quote_plus, urlsplit

import requests
from loguru import logger

from app.config import config
from app.models.image_video import GeneratedImageVideo
from app.models.schema import MaterialInfo, VideoAspect


DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_MODEL_ID = "grok-imagine-video"
DEFAULT_RESOLUTION = "720p"
DEFAULT_MIN_DURATION_SECONDS = 1
DEFAULT_MAX_DURATION_SECONDS = 15
DEFAULT_POLL_INTERVAL_SECONDS = 5.0
DEFAULT_RUN_TIMEOUT_SECONDS = 1800.0
MAX_POLL_RETRIES = 5
RETRY_BASE_SECONDS = 1.0
MAX_ERROR_TEXT_LENGTH = 500
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
TERMINAL_SUCCESS_STATUSES = frozenset({"done"})
TERMINAL_FAILURE_STATUSES = frozenset(
    {"failed", "error", "cancelled", "canceled", "expired"}
)
# xAI 返回 pending，完成时为 done。
ACTIVE_STATUSES = frozenset({"pending", "queued", "in_progress"})
SUPPORTED_IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})


class GrokError(RuntimeError):
    """确定性的配置、请求或响应错误。"""

    def __init__(self, message: str, task_id: str = ""):
        super().__init__(message)
        # 只要远端任务已经创建，所有错误类型都统一携带任务 ID。上层无需
        # 根据异常子类分别维护恢复逻辑，WebUI/API 也能稳定展示排障依据。
        self.task_id = task_id


class GrokUnconfirmedTaskError(GrokError):
    """远端可能已创建付费任务，但本机无法确认其最终状态。"""

    def __init__(self, message: str, task_id: str = ""):
        super().__init__(message, task_id=task_id)


class GrokDownloadError(GrokError):
    """远端付费任务已成功，但生成的视频未能下载到本机。"""

    def __init__(self, message: str, task_id: str):
        super().__init__(message, task_id=task_id)


def get_api_key(settings: Mapping[str, Any] | None = None) -> str:
    """
    按明确且唯一的优先级读取 Grok 凭据。

    配置文件里的专用键优先级最高；唯一支持的运行时环境变量是语义明确的
    ``XAI_API_KEY``。
    """
    settings = config.app if settings is None else settings
    configured = str(settings.get("grok_video_api_key", "") or "").strip()
    environment_key = os.getenv("XAI_API_KEY", "").strip()
    return configured or environment_key


def is_enabled(settings: Mapping[str, Any] | None = None) -> bool:
    return bool(get_api_key(settings))


def _base_url() -> str:
    return str(
        config.app.get("grok_video_base_url", DEFAULT_BASE_URL) or DEFAULT_BASE_URL
    ).rstrip("/")


def _model_id() -> str:
    return DEFAULT_MODEL_ID


def _resolution() -> str:
    value = str(config.app.get("grok_resolution", DEFAULT_RESOLUTION) or DEFAULT_RESOLUTION).strip()
    if value not in {"480p", "720p"}:
        raise GrokError("Grok 旧版仅支持 480p 或 720p")
    return value


def _config_bool(key: str, default: bool) -> bool:
    value = config.app.get(key, default)
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off", ""}
    return bool(value)


def _bounded_float(key: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(config.app.get(key, default))
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    return min(max(value, minimum), maximum)


def _duration_bounds() -> tuple[int, int]:
    return 1, 15


def _tls_verify() -> bool:
    return _config_bool("tls_verify", True)


def _status_code(response: Any) -> int:
    try:
        return int(getattr(response, "status_code", 200))
    except (TypeError, ValueError):
        return 200


def _redact_secret(value: Any, secret: str) -> str:
    text = str(value or "")
    if secret:
        text = text.replace(secret, "***")
        encoded = quote_plus(secret)
        if encoded != secret:
            text = text.replace(encoded, "***")
    for proxy_url in config.proxy.values():
        proxy_secret = str(proxy_url or "")
        if proxy_secret:
            text = text.replace(proxy_secret, "***")
    return text[:MAX_ERROR_TEXT_LENGTH]


def _response_error(response: Any, api_key: str) -> str:
    try:
        payload = response.json()
    except Exception:
        return f"HTTP {_status_code(response)}"
    if not isinstance(payload, dict):
        return f"HTTP {_status_code(response)}"
    error = payload.get("error")
    if isinstance(error, dict):
        code = error.get("code") or payload.get("code")
        message = error.get("message") or payload.get("message")
    else:
        code = payload.get("code")
        message = payload.get("message") or error
    detail = ": ".join(str(item) for item in (code, message) if item not in (None, ""))
    return _redact_secret(detail or f"HTTP {_status_code(response)}", api_key)


def _is_retryable_error(error: Exception) -> bool:
    if isinstance(
        error,
        (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ),
    ):
        return True
    response = getattr(error, "response", None)
    return response is not None and _status_code(response) in RETRYABLE_STATUS_CODES


def generate_videos(
    search_term: str,
    minimum_duration: int,
    video_aspect: VideoAspect = VideoAspect.portrait,
) -> list[MaterialInfo]:
    """提交一个 Grok 文生视频任务，并等待可下载的结果地址。"""
    api_key = get_api_key()
    if not api_key:
        raise GrokError("Grok video generation requires an Grok API key")

    term = str(search_term or "").strip()
    if not term:
        # 空提示词可能来自上游脚本拆分异常。付费生成源不能把它提交到远端，
        # 否则即使接口接受请求，也只会得到无法使用且已经计费的视频。
        raise GrokError("Grok search term must not be empty")

    aspect = VideoAspect(video_aspect)
    video_width, video_height = aspect.to_resolution()
    requested_duration = max(int(minimum_duration), 1)
    minimum, maximum = _duration_bounds()
    duration = min(max(requested_duration, minimum), maximum)
    if duration != requested_duration:
        # 生成比请求更长不会影响成片：剪辑流程仍按片段时长裁剪；生成比请求
        # 更短只发生在请求超过模型上限时，此时也只能收敛到上限。
        logger.info(
            f"grok clip duration clamped to the configured model range: "
            f"requested={requested_duration}s, using={duration}s "
            f"(configured {minimum}-{maximum}s)"
        )
    payload = {
        "model": _model_id(),
        "prompt": term,
        "duration": duration,
        "resolution": _resolution(),
        "aspect_ratio": aspect.value,
    }
    generated = _submit_and_wait(
        payload,
        prompt=term,
        fallback_duration=duration,
    )
    if generated is None:
        return []

    return [
        MaterialInfo(
            provider="grok",
            url=generated.url,
            duration=generated.duration,
            source_info={
                "provider": "grok",
                "search_term": term,
                "asset_id": generated.remote_task_id,
                "rendition": {
                    "id": generated.remote_task_id,
                    "width": video_width,
                    "height": video_height,
                },
            },
        )
    ]


def generate_image_video(
    *,
    image_path: Path,
    image_mime_type: str,
    prompt: str,
    duration: int,
    resolution: str,
    on_submitted: Callable[[str], None] | None = None,
) -> GeneratedImageVideo | None:
    """Submit a legacy Grok image-to-video task and wait for its video."""
    local_image_path = Path(image_path)
    if not local_image_path.is_file():
        raise GrokError(f"Grok image file does not exist: {local_image_path}")

    mime_type = str(image_mime_type or "").strip().lower()
    if mime_type not in SUPPORTED_IMAGE_MIME_TYPES:
        raise GrokError("Grok image video requires a JPEG, PNG, or WebP image")

    term = str(prompt or "").strip()
    if not term:
        raise GrokError("Grok image video prompt must not be empty")

    if isinstance(duration, bool) or not isinstance(duration, int):
        raise GrokError("Grok image video duration must be an integer")
    minimum, maximum = _duration_bounds()
    if not minimum <= duration <= maximum:
        raise GrokError(
            f"Grok image video duration must be between {minimum} and {maximum} seconds"
        )

    requested_resolution = str(resolution or "").strip()
    if requested_resolution not in {"480p", "720p"}:
        raise GrokError("Grok 旧版仅支持 480p 或 720p")

    try:
        image_bytes = local_image_path.read_bytes()
    except OSError as exc:
        raise GrokError(f"Unable to read Grok image file: {local_image_path}") from exc

    payload = {
        "model": _model_id(),
        "prompt": term,
        "duration": duration,
        "resolution": requested_resolution,
        "image": {
            "url": f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode()}",
        },
    }
    return _submit_and_wait(
        payload,
        prompt=term,
        fallback_duration=duration,
        on_submitted=on_submitted,
    )


def _submit_and_wait(
    payload: dict[str, Any], *, prompt: str, fallback_duration: int,
    on_submitted: Callable[[str], None] | None = None,
) -> GeneratedImageVideo | None:
    """Submit one Grok task without retrying, then return its completed video."""
    api_key = get_api_key()
    if not api_key:
        raise GrokError("Grok video generation requires an Grok API key")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    videos_url = f"{_base_url()}/videos"
    logger.info(
        "generating video with Grok: "
        f"model={payload['model']}, term={prompt!r}, "
        f"duration={fallback_duration}s"
    )

    # 提交接口不做自动重试：超时或 5xx 可能发生在付费任务已经创建之后，
    # 盲目重试会造成重复扣费。只有拿到明确拒绝响应时才判定为确定性失败。
    try:
        response = requests.post(
            f"{videos_url}/generations",
            json=payload,
            headers=headers,
            proxies=config.proxy,
            verify=_tls_verify(),
            timeout=(30, 60),
        )
    except Exception as exc:
        raise GrokUnconfirmedTaskError(
            "Grok submission returned no response; a paid task may already "
            "exist remotely: "
            f"error={type(exc).__name__}, detail={_redact_secret(exc, api_key)}"
        ) from exc

    status_code = _status_code(response)
    if status_code >= 500:
        raise GrokUnconfirmedTaskError(
            f"Grok submission failed with HTTP {status_code}; a paid task may "
            "already exist remotely"
        )
    if not 200 <= status_code < 300:
        # 4xx 是明确拒绝（如 duration/resolution 超出模型支持范围），远端
        # 没有创建任务，不存在重复计费风险；错误信息里带着服务端给出的
        # 合法取值范围，直接抛给用户修配置。
        raise GrokError(
            "Grok video generation request rejected: "
            f"HTTP {status_code}, {_response_error(response, api_key)}"
        )
    try:
        body = response.json()
    except Exception as exc:
        raise GrokUnconfirmedTaskError(
            "Grok submission returned an unreadable response; a paid task may "
            f"already exist remotely: error={type(exc).__name__}"
        ) from exc
    task_id = str(body.get("request_id") or "").strip() if isinstance(body, dict) else ""
    if not task_id:
        raise GrokUnconfirmedTaskError(
            "Grok accepted the submission without returning a task id"
        )
    if on_submitted is not None:
        try:
            # Persist acceptance before any polling. A failed callback must never
            # be treated as a rejected POST or cause another paid submission.
            on_submitted(task_id)
        except Exception:
            raise GrokUnconfirmedTaskError(
                "Grok accepted the task but local submission state could not be "
                "saved; polling stopped",
                task_id=task_id,
            ) from None
    logger.info(f"Grok video task created: id={task_id}")

    task = _wait_for_task(
        task_id=task_id,
        videos_url=videos_url,
        headers=headers,
        api_key=api_key,
    )
    if task is None:
        return None

    video = task.get("video")
    video = video if isinstance(video, dict) else {}
    if video.get("respect_moderation") is False:
        raise GrokError("Grok 视频未通过审核", task_id=task_id)
    video_url = video.get("url")
    try:
        parsed_url = urlsplit(video_url) if isinstance(video_url, str) else None
        valid_url = (
            parsed_url is not None
            and parsed_url.scheme == "https"
            and bool(parsed_url.hostname)
            and not parsed_url.username
            and not parsed_url.password
        )
    except ValueError:
        valid_url = False
    if not valid_url:
        raise GrokDownloadError(
            f"Grok task completed without a downloadable video: id={task_id}",
            task_id=task_id,
        )

    try:
        actual_duration = float(video.get("duration", fallback_duration))
    except (ValueError, TypeError):
        actual_duration = fallback_duration
    if not math.isfinite(actual_duration) or actual_duration <= 0:
        actual_duration = fallback_duration

    respect_moderation = video.get("respect_moderation")
    return GeneratedImageVideo(
        provider_id="grok_legacy",
        remote_task_id=task_id,
        url=video_url,
        duration=actual_duration,
        respect_moderation=(
            respect_moderation if isinstance(respect_moderation, bool) else None
        ),
    )


def _wait_for_task(
    *,
    task_id: str,
    videos_url: str,
    headers: dict[str, str],
    api_key: str,
) -> dict[str, Any] | None:
    deadline = time.monotonic() + _bounded_float(
        "grok_run_timeout",
        DEFAULT_RUN_TIMEOUT_SECONDS,
        60.0,
        7200.0,
    )
    poll_interval = _bounded_float(
        "grok_poll_interval",
        DEFAULT_POLL_INTERVAL_SECONDS,
        0.5,
        60.0,
    )
    consecutive_failures = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise GrokUnconfirmedTaskError(
                "Grok task is still running after the configured local wait "
                f"timeout: id={task_id}",
                task_id=task_id,
            )

        # requests 的 connect/read timeout 分别计时，因此各使用剩余总时间的
        # 一半。即使连接和读取都走到上限，单轮请求也不会有意超过总截止时间；
        # 网络库仍可能有极小调度误差，下一处 deadline 检查会阻止再次重试。
        phase_timeout = max(min(remaining / 2.0, 30.0), 0.001)
        try:
            response = requests.get(
                f"{videos_url}/{quote_plus(task_id)}",
                headers=headers,
                proxies=config.proxy,
                verify=_tls_verify(),
                timeout=(phase_timeout, phase_timeout),
            )
            status_code = _status_code(response)
            if status_code in RETRYABLE_STATUS_CODES:
                raise requests.exceptions.HTTPError(
                    f"HTTP {status_code}", response=response
                )
            if not 200 <= status_code < 300:
                raise GrokUnconfirmedTaskError(
                    "Grok task status is unknown: "
                    f"http_status={status_code}, "
                    f"detail={_response_error(response, api_key)}",
                    task_id=task_id,
                )
            body = response.json()
            if not isinstance(body, dict):
                raise GrokUnconfirmedTaskError(
                    "Grok task status response is malformed", task_id=task_id
                )
        except GrokUnconfirmedTaskError:
            raise
        except Exception as exc:
            if not _is_retryable_error(exc):
                raise GrokUnconfirmedTaskError(
                    "Grok polling failed and the paid task state is unknown: "
                    f"error={type(exc).__name__}, "
                    f"detail={_redact_secret(exc, api_key)}",
                    task_id=task_id,
                ) from exc

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GrokUnconfirmedTaskError(
                    "Grok task is still running after the configured local wait "
                    f"timeout: id={task_id}",
                    task_id=task_id,
                ) from exc
            consecutive_failures += 1
            if consecutive_failures > MAX_POLL_RETRIES:
                raise GrokUnconfirmedTaskError(
                    "Grok polling failed after retries; the paid task may still "
                    f"be running remotely: id={task_id}",
                    task_id=task_id,
                ) from exc
            delay = min(RETRY_BASE_SECONDS * consecutive_failures, remaining)
            logger.warning(
                "Grok polling hit a transient error; retrying the same task: "
                f"id={task_id}, attempt={consecutive_failures}/{MAX_POLL_RETRIES}, "
                f"retry_in={delay:.1f}s"
            )
            time.sleep(delay)
            continue

        consecutive_failures = 0
        status = str(body.get("status") or "").strip().lower()
        if status in TERMINAL_SUCCESS_STATUSES:
            return body
        if status in TERMINAL_FAILURE_STATUSES:
            error_detail = body.get("error")
            logger.error(
                "Grok task did not produce a video: "
                f"id={task_id}, status={status}, "
                f"detail={_redact_secret(error_detail, api_key)}"
            )
            # 远端明确失败意味着任务已经结束，可以安全地继续后续片段；由
            # 调用方决定是否换一个关键词重试。
            return None
        if status not in ACTIVE_STATUSES:
            raise GrokUnconfirmedTaskError(
                f"Grok returned an unknown task status: id={task_id}, "
                f"status={status!r}",
                task_id=task_id,
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise GrokUnconfirmedTaskError(
                "Grok task is still running after the configured local wait "
                f"timeout: id={task_id}",
                task_id=task_id,
            )
        time.sleep(min(poll_interval, remaining))
