"""Persistent named generation settings."""

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class GenerationPreset(BaseModel):
    schema_name: str = "moneyprinterturbo.generation-preset"
    version: int = 1
    name: str
    params: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

