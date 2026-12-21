"""Persistent batch manifest models."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class BatchMode(str, Enum):
    ANALYZE_ONLY = "analyze_only"
    ANALYZE_AND_GENERATE = "analyze_and_generate"


class BatchStatus(str, Enum):
    PENDING = "pending"
    ANALYZING = "analyzing"
    REVIEW_PENDING = "review_pending"
    MATCH_REVIEW = "review_pending"
    GENERATING = "generating"
    PAUSED = "paused"
    COMPLETE = "complete"
    PARTIAL_FAILURE = "partial_failure"
    FAILED = "failed"


class BatchPhase(str, Enum):
    PENDING = "pending"
    ANALYSIS = "analysis"
    REVIEW = "review"
    GENERATION = "generation"
    COMPLETE = "complete"


class BatchTaskStatus(str, Enum):
    DRAFT = "draft"
    PENDING = "pending"
    INCOMPLETE_SKIPPED = "incomplete_skipped"
    ANALYSIS_QUEUED = "analysis_queued"
    ANALYZING = "analyzing"
    ANALYSIS_COMPLETE = "analysis_complete"
    ANALYSIS_FAILED = "analysis_failed"
    GENERATION_QUEUED = "generation_queued"
    GENERATING = "generating"
    COMPLETE = "complete"
    GENERATION_FAILED = "generation_failed"
    PAUSE_REQUESTED = "pause_requested"
    PAUSED = "paused"


class BatchError(BaseModel):
    error_type: str
    message: str
    stage: str
    attempt: int = Field(ge=1, le=2)
    timestamp: datetime = Field(default_factory=utc_now)


class BatchCleanupState(BaseModel):
    completed: bool = False
    deleted_count: int = Field(default=0, ge=0)
    deleted_bytes: int = Field(default=0, ge=0)
    cleaned_categories: list[str] = Field(default_factory=list)
    warning: str | None = None
    completed_at: datetime | None = None


class BatchProgressDetail(BaseModel):
    stage: str = ""
    label: str = ""
    current: int = Field(default=0, ge=0)
    total: int = Field(default=0, ge=0)
    percent: int = Field(default=0, ge=0, le=100)
    message: str = ""
    updated_at: datetime | None = None


class BatchTaskRecord(BaseModel):
    index: int = Field(gt=0)
    task_id: str = Field(min_length=1)
    title: str = ""
    status: BatchTaskStatus = BatchTaskStatus.PENDING
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    progress_detail: BatchProgressDetail | None = None
    analysis_attempts: int = Field(default=0, ge=0, le=2)
    generation_attempts: int = Field(default=0, ge=0, le=2)
    error: BatchError | None = None
    input_signature: str = ""
    matched_input_signature: str = ""
    paused_from: BatchTaskStatus | None = None
    request_path: str
    material_paths: list[str] = Field(default_factory=list)
    material_hashes: dict[str, str] = Field(default_factory=dict)
    matches: list[dict[str, Any]] = Field(default_factory=list)
    unused_material_ids: list[str] = Field(default_factory=list)
    output_paths: list[str] = Field(default_factory=list)
    cleanup: BatchCleanupState = Field(default_factory=BatchCleanupState)

    @field_validator("request_path")
    @classmethod
    def request_path_is_relative(cls, value: str) -> str:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("manifest paths must be relative to the data root")
        return value.replace("\\", "/")

    @field_validator("material_paths", "output_paths")
    @classmethod
    def paths_are_relative(cls, values: list[str]) -> list[str]:
        for value in values:
            path = Path(value)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("manifest paths must be relative to the data root")
        return [value.replace("\\", "/") for value in values]


class BatchManifest(BaseModel):
    version: Literal[1] = 1
    revision: int = Field(default=0, ge=0)
    root_id: str = Field(min_length=1)
    batch_id: str = Field(min_length=1)
    title: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    last_heartbeat_at: datetime | None = None
    mode: BatchMode = BatchMode.ANALYZE_AND_GENERATE
    status: BatchStatus = BatchStatus.PENDING
    phase: BatchPhase = BatchPhase.PENDING
    pause_requested: bool = False
    user_paused: bool = False
    auto_clean: bool = False
    settings: dict[str, Any] = Field(default_factory=dict)
    tasks: list[BatchTaskRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def ordered_unique_tasks(self):
        indexes = [task.index for task in self.tasks]
        task_ids = [task.task_id for task in self.tasks]
        if indexes != sorted(indexes) or len(indexes) != len(set(indexes)):
            raise ValueError("task indexes must be ordered and unique")
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("task IDs must be unique")
        if self.status == BatchStatus.COMPLETE and self.phase != BatchPhase.COMPLETE:
            raise ValueError("completed batches must use the complete phase")
        return self
