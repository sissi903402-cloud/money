"""Safe local persistence and preflight checks for image-to-video batches."""

import hashlib
import json
import os
import stat
from datetime import timezone
from decimal import Decimal
from io import BytesIO
from itertools import islice
from pathlib import Path, PureWindowsPath
from typing import Callable, Protocol
from urllib.parse import urlsplit
from uuid import UUID
from zipfile import ZIP_DEFLATED, ZipFile

import requests
from PIL import Image, UnidentifiedImageError

from app.config import config
from app.models.image_video import (
    GeneratedImageVideo,
    ImageVideoBatch,
    ImageVideoBatchStatus,
    ImageVideoItem,
    ImageVideoItemStatus,
)
from app.services import grok


SUPPORTED_IMAGE_FORMATS = {
    "PNG": ("png", "image/png"),
    "JPEG": ("jpg", "image/jpeg"),
    "WEBP": ("webp", "image/webp"),
}
SUPPORTED_PROVIDER_IDS = {"grok_legacy"}
SUPPORTED_RESOLUTIONS = {"480p", "720p"}
MIN_DURATION_SECONDS = 1
MAX_DURATION_SECONDS = 15


class ImageVideoValidationError(ValueError):
    """Raised when untrusted image-video data cannot safely be persisted."""


class ProviderRejected(RuntimeError):
    """A deterministic rejection permits the next row to run."""

    def __init__(self, message: str, remote_task_id: str = ""):
        super().__init__(message)
        self.remote_task_id = remote_task_id


class ProviderUncertain(RuntimeError):
    """A paid task may exist; stop without automatically submitting again."""

    def __init__(self, message: str, remote_task_id: str = ""):
        super().__init__(message)
        self.remote_task_id = remote_task_id


class ProviderDownloadFailed(RuntimeError):
    """A paid result exists remotely but could not be saved locally."""

    def __init__(self, message: str, remote_task_id: str):
        super().__init__(message)
        self.remote_task_id = remote_task_id


class ImageVideoProvider(Protocol):
    provider_id: str

    def estimate_cost(self, *, duration: int, resolution: str) -> Decimal: ...

    def generate(
        self, *, image_path: Path, image_mime_type: str, prompt: str,
        duration: int, resolution: str,
        on_submitted: Callable[[str], None] | None = None,
    ) -> GeneratedImageVideo | None: ...


class GrokLegacyImageVideoProvider:
    provider_id = "grok_legacy"
    rates = {"480p": Decimal("0.05"), "720p": Decimal("0.07")}

    def estimate_cost(self, *, duration: int, resolution: str) -> Decimal:
        if (
            resolution not in self.rates
            or isinstance(duration, bool)
            or not isinstance(duration, int)
            or not MIN_DURATION_SECONDS <= duration <= MAX_DURATION_SECONDS
        ):
            raise ImageVideoValidationError("分辨率或视频时长无效")
        return self.rates[resolution] * duration

    def generate(
        self, *, image_path: Path, image_mime_type: str, prompt: str,
        duration: int, resolution: str,
        on_submitted: Callable[[str], None] | None = None,
    ) -> GeneratedImageVideo | None:
        try:
            return grok.generate_image_video(
                image_path=image_path, image_mime_type=image_mime_type,
                prompt=prompt, duration=duration, resolution=resolution,
                on_submitted=on_submitted,
            )
        except grok.GrokUnconfirmedTaskError as exc:
            raise ProviderUncertain("远程任务状态不确定", exc.task_id) from exc
        except grok.GrokDownloadError as exc:
            raise ProviderDownloadFailed("已生成视频下载失败", exc.task_id) from exc
        except grok.GrokError as exc:
            raise ProviderRejected("远程请求被拒绝或视频未通过审核", exc.task_id) from exc


PROVIDERS: dict[str, ImageVideoProvider] = {
    "grok_legacy": GrokLegacyImageVideoProvider(),
}


def get_provider(provider_id: str) -> ImageVideoProvider:
    try:
        return PROVIDERS[provider_id]
    except KeyError as exc:
        raise ImageVideoValidationError("视频提供商无效") from exc


def estimate_batch_cost(batch: ImageVideoBatch) -> Decimal:
    provider = get_provider(batch.provider_id)
    return sum(
        (
            provider.estimate_cost(duration=item.duration, resolution=batch.resolution)
            for item in batch.items
        ),
        Decimal("0"),
    )


def tasks_root() -> Path:
    return Path(__file__).resolve().parents[2] / "storage" / "tasks"


def batch_directory(batch_id: str) -> Path:
    """Return the dedicated directory for a batch after validating its identifier."""
    root = tasks_root().resolve()
    directory = (root / _safe_identifier(batch_id, "批次编号") / "image-video").resolve()
    try:
        directory.relative_to(root)
    except ValueError as exc:
        raise ImageVideoValidationError("批次路径越界") from exc
    return directory


def save_uploaded_image(
    *, batch_id: str, row_id: str, original_name: str, payload: bytes
) -> ImageVideoItem:
    """Validate image bytes before creating any directories, then store by row id."""
    extension, mime_type = _decoded_image_type(payload)
    safe_row_id = _safe_identifier(row_id, "行编号")
    directory = batch_directory(batch_id)
    relative_path = f"inputs/{safe_row_id}.{extension}"
    destination = _resolve_batch_path(directory, relative_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return ImageVideoItem(
        id=safe_row_id,
        original_name=_safe_original_name(original_name),
        input_path=relative_path,
        image_sha256=hashlib.sha256(payload).hexdigest(),
        image_mime_type=mime_type,
    )


def save_batch(batch: ImageVideoBatch) -> Path:
    """Persist a portable batch document by atomically replacing ``batch.json``."""
    directory = batch_directory(batch.id)
    _validate_persisted_paths(batch, directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = _resolve_batch_path(directory, "batch.json")
    temporary = _resolve_batch_path(directory, "batch.json.tmp")
    temporary.write_text(
        json.dumps(batch.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, target)
    return target


def load_batch(batch_id: str) -> ImageVideoBatch:
    """Load a batch while rejecting a mismatched id or unsafe stored paths."""
    directory = batch_directory(batch_id)
    source = _resolve_batch_path(directory, "batch.json")
    try:
        batch = ImageVideoBatch.model_validate_json(
            source.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise ImageVideoValidationError("无法读取图片转视频批次") from exc
    if batch.id != batch_id:
        raise ImageVideoValidationError("批次编号不匹配")
    _validate_persisted_paths(batch, directory)
    return batch


def discover_batch_ids(*, limit: int = 100, scan_limit: int = 1000) -> list[str]:
    """Recover safe UUIDs, newest-created first with UUID as a stable tie-breaker.

    Inspect at most ``scan_limit`` root entries in filesystem enumeration order;
    return at most ``limit`` valid batches from that window. Linked directories
    or metadata, nonregular files, and metadata over 1 MiB are not discovered.
    Discovery never resumes or submits work.
    """
    if limit <= 0 or scan_limit <= 0:
        return []
    candidates = []
    try:
        root = tasks_root().resolve()
        with os.scandir(root) as entries:
            for entry in islice(entries, scan_limit):
                try:
                    if str(UUID(entry.name)) != entry.name or not entry.is_dir(follow_symlinks=False):
                        continue
                    directory = batch_directory(entry.name)
                    if directory != root / entry.name / "image-video":
                        continue
                    source = _resolve_batch_path(directory, "batch.json")
                    if source != directory / "batch.json":
                        continue
                    metadata = source.stat()
                    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > 1024 * 1024:
                        continue
                    batch = load_batch(entry.name)
                    created_at = batch.created_at
                    if created_at.tzinfo is None:
                        created_at = created_at.replace(tzinfo=timezone.utc)
                    candidates.append((created_at.timestamp(), batch.id))
                except (OSError, ValueError, RuntimeError, OverflowError):
                    # Ignore individual unreadable or untrusted entries without
                    # exposing host paths or disrupting recovery of other batches.
                    continue
    except (OSError, RuntimeError):
        pass
    candidates.sort(reverse=True)
    return [batch_id for _, batch_id in candidates[:limit]]


def validate_batch(batch: ImageVideoBatch, *, api_key_available: bool) -> list[str]:
    """Return Chinese preflight errors without mutating local batch state."""
    errors: list[str] = []
    if not api_key_available:
        errors.append("缺少 API 密钥")
    if batch.provider_id not in SUPPORTED_PROVIDER_IDS:
        errors.append("视频提供商无效")
    if batch.resolution not in SUPPORTED_RESOLUTIONS:
        errors.append("分辨率无效")

    try:
        directory = batch_directory(batch.id)
    except ImageVideoValidationError as exc:
        return [*errors, str(exc)]

    for index, item in enumerate(batch.items, start=1):
        label = f"第 {index} 行"
        _validate_item(item, directory, label, errors)
    return errors


def batch_input_signature(batch: ImageVideoBatch) -> str:
    """Hash exactly the ordered inputs that require user confirmation."""
    input_data = {
        "provider_id": batch.provider_id,
        "resolution": batch.resolution,
        "items": [
            {
                "id": item.id,
                "image_sha256": item.image_sha256,
                "prompt": item.prompt,
                "duration": item.duration,
            }
            for item in batch.items
        ],
    }
    encoded = json.dumps(
        input_data, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def run_batch(batch_id: str, provider: ImageVideoProvider | None = None) -> ImageVideoBatch:
    """Run a confirmed, fresh batch once, persisting every completed row."""
    batch = load_batch(batch_id)
    # A refresh/restart must never recreate an already submitted paid task.
    if batch.status not in {ImageVideoBatchStatus.draft, ImageVideoBatchStatus.queued}:
        return batch
    if any(
        item.status not in {ImageVideoItemStatus.draft, ImageVideoItemStatus.queued}
        or item.remote_task_id or item.output_path
        for item in batch.items
    ):
        raise ImageVideoValidationError("已开始的批次不能重新提交，请新建批次")

    selected_provider = provider if provider is not None else get_provider(batch.provider_id)
    if selected_provider.provider_id != batch.provider_id:
        raise ImageVideoValidationError("视频提供商与确认的批次不匹配")
    api_key_available = (
        not isinstance(selected_provider, GrokLegacyImageVideoProvider)
        or grok.is_enabled()
    )
    errors = validate_batch(batch, api_key_available=api_key_available)
    if not batch.items:
        errors.append("请至少添加一行任务")
    if len({item.id for item in batch.items}) != len(batch.items):
        errors.append("行编号重复")
    directory = batch_directory(batch.id)
    for item in batch.items:
        _safe_identifier(item.id, "行编号")
        path = _resolve_batch_path(directory, item.input_path)
        try:
            payload = path.read_bytes()
            _, detected_mime = _decoded_image_type(payload)
            digest = hashlib.sha256(payload).hexdigest()
        except ImageVideoValidationError as exc:
            errors.append(str(exc))
        except OSError:
            errors.append("无法读取图片")
        else:
            if digest != item.image_sha256:
                errors.append("图片内容已改变，请重新上传并确认")
            if detected_mime != item.image_mime_type:
                errors.append("图片内容与格式不匹配")
    if batch.confirmation_signature != batch_input_signature(batch):
        errors.append("批次内容尚未确认或已改变，请重新确认费用")
    if errors:
        raise ImageVideoValidationError("；".join(errors))

    batch.status = ImageVideoBatchStatus.queued
    for item in batch.items:
        item.status = ImageVideoItemStatus.queued
    save_batch(batch)
    batch.status = ImageVideoBatchStatus.running
    save_batch(batch)
    for item in batch.items:
        if batch.status == ImageVideoBatchStatus.stopped:
            item.status = ImageVideoItemStatus.skipped
            save_batch(batch)
            continue
        item.status = ImageVideoItemStatus.submitting
        save_batch(batch)

        def on_submitted(remote_task_id: str) -> None:
            item.remote_task_id = remote_task_id
            item.status = ImageVideoItemStatus.polling
            save_batch(batch)

        try:
            generated = selected_provider.generate(
                image_path=_resolve_batch_path(directory, item.input_path),
                image_mime_type=item.image_mime_type, prompt=item.prompt,
                duration=item.duration, resolution=batch.resolution,
                on_submitted=on_submitted,
            )
            if generated is None:
                raise ProviderRejected("远程任务未生成视频")
            item.remote_task_id = generated.remote_task_id
            # Persist the known remote id before attempting the local download.
            save_batch(batch)
            if generated.respect_moderation is False:
                raise ProviderRejected("视频未通过审核", generated.remote_task_id)
            relative_output = f"outputs/{item.id}.mp4"
            _download_result(generated, _resolve_batch_path(directory, relative_output))
            item.output_path = relative_output
            item.status = ImageVideoItemStatus.succeeded
        except ProviderRejected as exc:
            item.status = ImageVideoItemStatus.failed
            item.remote_task_id = exc.remote_task_id or item.remote_task_id
            item.error = "远程任务未生成视频或未通过审核"
        except ProviderDownloadFailed as exc:
            item.status = ImageVideoItemStatus.failed
            item.remote_task_id = exc.remote_task_id or item.remote_task_id
            item.error = "视频已生成，但下载失败；已停止后续任务，请保留远程任务编号"
            batch.status = ImageVideoBatchStatus.stopped
        except Exception as exc:
            # Unknown exceptions after a submission may conceal a paid task.
            item.status = ImageVideoItemStatus.uncertain
            if isinstance(exc, ProviderUncertain):
                item.remote_task_id = exc.remote_task_id or item.remote_task_id
            item.error = "远程任务状态不确定；已停止后续任务，请勿重复提交"
            batch.status = ImageVideoBatchStatus.stopped
        save_batch(batch)
    if batch.status != ImageVideoBatchStatus.stopped:
        batch.status = ImageVideoBatchStatus.completed
        save_batch(batch)
    return batch


def _download_result(generated: GeneratedImageVideo, destination: Path) -> None:
    """Make one HTTPS download attempt, committing only complete nonempty files."""
    response = None
    temporary = destination.with_suffix(".mp4.part")
    temporary_created = False
    try:
        temporary = _resolve_batch_path(destination.parent, temporary.name)
        parsed = urlsplit(generated.url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Invalid download address")
        destination.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(
            generated.url, stream=True, timeout=(30, 120), allow_redirects=False,
            proxies=config.proxy, verify=grok._tls_verify(),
        )
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError("Unexpected download response")
        with temporary.open("wb") as output:
            temporary_created = True
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
        if temporary.stat().st_size == 0:
            raise ValueError("Empty download")
        os.replace(temporary, destination)
    except Exception as exc:
        if temporary_created:
            temporary.unlink(missing_ok=True)
        raise ProviderDownloadFailed("已生成视频下载失败", generated.remote_task_id) from exc
    finally:
        if response is not None:
            response.close()


def build_results_zip(batch_id: str) -> Path:
    """Export successful files with an allowlisted, portable result manifest."""
    batch = load_batch(batch_id)
    directory = batch_directory(batch.id)
    target = _resolve_batch_path(directory, "image-video-results.zip")
    temporary = _resolve_batch_path(directory, "image-video-results.zip.tmp")
    manifest = {
        "id": batch.id, "provider_id": batch.provider_id,
        "resolution": batch.resolution, "status": batch.status.value, "items": [],
    }
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for item in batch.items:
            row_id = _safe_identifier(item.id, "行编号")
            entry = {"id": row_id, "duration": item.duration, "status": item.status.value, "output_path": None}
            if item.status == ImageVideoItemStatus.succeeded and item.output_path:
                output = _resolve_batch_path(directory, item.output_path)
                if output.suffix.lower() != ".mp4" or not output.is_file():
                    raise ImageVideoValidationError("成功的视频文件不可用")
                relative_path = f"videos/{row_id}.mp4"
                archive.write(output, relative_path)
                entry["output_path"] = relative_path
            manifest["items"].append(entry)
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    os.replace(temporary, target)
    return target


def _decoded_image_type(payload: bytes) -> tuple[str, str]:
    try:
        with Image.open(BytesIO(payload)) as image:
            image_format = image.format
            image.verify()
    except (Image.DecompressionBombError, OSError, UnidentifiedImageError) as exc:
        raise ImageVideoValidationError("图片无法读取，请上传 PNG、JPG 或 WEBP") from exc
    image_type = SUPPORTED_IMAGE_FORMATS.get(str(image_format).upper())
    if image_type is None:
        raise ImageVideoValidationError("图片格式无效，仅支持 PNG、JPG 或 WEBP")
    return image_type


def _safe_identifier(value: str, label: str) -> str:
    identifier = str(value or "").strip()
    if (
        not identifier
        or identifier in {".", ".."}
        or "/" in identifier
        or "\\" in identifier
        or ":" in identifier
    ):
        raise ImageVideoValidationError(f"{label}无效")
    return identifier


def _safe_original_name(original_name: str) -> str:
    return PureWindowsPath(str(original_name or "")).name[:255]


def _resolve_batch_path(directory: Path, relative_path: str) -> Path:
    value = str(relative_path or "")
    if not value:
        raise ImageVideoValidationError("图片路径无效")
    candidate = Path(value)
    if (
        candidate.is_absolute()
        or candidate.drive
        or ":" in value
        or any(part in {"", ".", ".."} for part in candidate.parts)
    ):
        raise ImageVideoValidationError("图片路径越界")
    resolved_directory = directory.resolve()
    resolved_path = (directory / candidate).resolve()
    try:
        resolved_path.relative_to(resolved_directory)
    except ValueError as exc:
        raise ImageVideoValidationError("图片路径越界") from exc
    return resolved_path


def _validate_persisted_paths(batch: ImageVideoBatch, directory: Path) -> None:
    for item in batch.items:
        _resolve_batch_path(directory, item.input_path)
        if item.output_path is not None:
            _resolve_batch_path(directory, item.output_path)


def _validate_item(
    item: ImageVideoItem, directory: Path, label: str, errors: list[str]
) -> None:
    if item.image_mime_type not in {mime for _, mime in SUPPORTED_IMAGE_FORMATS.values()}:
        errors.append(f"{label}图片格式无效")
    try:
        image_path = _resolve_batch_path(directory, item.input_path)
    except ImageVideoValidationError:
        errors.append(f"{label}图片路径越界")
    else:
        if not image_path.is_file():
            errors.append(f"{label}缺少图片")
    if not item.prompt.strip():
        errors.append(f"{label}缺少提示词")
    if not isinstance(item.duration, int) or isinstance(item.duration, bool) or not (
        MIN_DURATION_SECONDS <= item.duration <= MAX_DURATION_SECONDS
    ):
        errors.append(f"{label}视频时长无效")
