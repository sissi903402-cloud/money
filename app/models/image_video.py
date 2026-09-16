"""Domain objects for persisted image-to-video batches."""

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field


class ImageVideoItemStatus(str, Enum):
    draft = "draft"
    queued = "queued"
    submitting = "submitting"
    polling = "polling"
    succeeded = "succeeded"
    failed = "failed"
    uncertain = "uncertain"
    skipped = "skipped"


class ImageVideoBatchStatus(str, Enum):
    draft = "draft"
    queued = "queued"
    running = "running"
    completed = "completed"
    stopped = "stopped"
    failed = "failed"


class GeneratedImageVideo(BaseModel):
    provider_id: str
    remote_task_id: str
    url: str
    duration: float
    respect_moderation: bool | None = None


class ImageVideoItem(BaseModel):
    id: str
    original_name: str = ""
    input_path: str = ""
    image_sha256: str = ""
    image_mime_type: str = ""
    prompt: str = ""
    duration: int = 5
    status: ImageVideoItemStatus = ImageVideoItemStatus.draft
    remote_task_id: str | None = None
    output_path: str | None = None
    error: str | None = None


class ImageVideoBatch(BaseModel):
    id: str
    provider_id: str = "grok_legacy"
    resolution: str = "720p"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: ImageVideoBatchStatus = ImageVideoBatchStatus.draft
    confirmation_signature: str | None = None
    items: list[ImageVideoItem] = Field(default_factory=list)
