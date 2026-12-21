"""Bounded local-only Ollama client for visual material understanding."""

from __future__ import annotations

import base64
import json
import math
import time
from dataclasses import dataclass
from typing import Mapping

import requests

from app.config import config


DESCRIPTOR_PROMPT_VERSION = "1"
_DESCRIPTOR_KEYS = {
    "summary",
    "objects",
    "people",
    "setting",
    "actions",
    "mood",
    "visible_text",
}
_PRIMARY_CONTEXT_TOKENS = 2048
_FALLBACK_CONTEXT_TOKENS = 1536
_MAX_DESCRIPTOR_TOKENS = 384


class LocalVisionError(RuntimeError):
    pass


@dataclass(frozen=True)
class LocalVisionSettings:
    base_url: str = "http://127.0.0.1:11434"
    model_name: str = "qwen3-vl:2b"
    frame_count: int = 5
    request_timeout_seconds: float = 180.0
    total_timeout_seconds: float = 600.0
    keep_alive: str = "5m"
    max_concurrent_requests: int = 1

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> "LocalVisionSettings":
        def positive_float(key: str, default: float) -> float:
            try:
                value = float(values.get(key, default))
            except (TypeError, ValueError):
                return default
            return value if math.isfinite(value) and value > 0 else default

        try:
            frame_count = int(values.get("frame_count", 5))
        except (TypeError, ValueError):
            frame_count = 5
        try:
            concurrency = int(values.get("max_concurrent_requests", 1))
        except (TypeError, ValueError):
            concurrency = 1
        return cls(
            base_url=str(
                values.get("base_url", "http://127.0.0.1:11434")
                or "http://127.0.0.1:11434"
            ).rstrip("/"),
            model_name=str(values.get("model_name", "qwen3-vl:2b") or "qwen3-vl:2b").strip(),
            frame_count=min(9, max(1, frame_count)),
            request_timeout_seconds=positive_float("request_timeout_seconds", 180.0),
            total_timeout_seconds=positive_float("total_timeout_seconds", 600.0),
            keep_alive=str(values.get("keep_alive", "5m") or "5m").strip(),
            max_concurrent_requests=min(1, max(1, concurrency)),
        )


@dataclass(frozen=True)
class VisionHealth:
    service_available: bool
    model_present: bool
    model_name: str
    guidance: str = ""
    error: str = ""


@dataclass(frozen=True)
class VisualDescriptor:
    summary: str
    objects: tuple[str, ...]
    people: tuple[str, ...]
    setting: str
    actions: tuple[str, ...]
    mood: str
    visible_text: tuple[str, ...]


def check_local_vision(
    settings: LocalVisionSettings,
    *,
    session=requests,
) -> VisionHealth:
    try:
        response = session.get(
            f"{settings.base_url}/api/tags",
            timeout=min(10.0, settings.request_timeout_seconds),
        )
        response.raise_for_status()
        payload = response.json()
        names = {
            str(item.get("name") or item.get("model") or "")
            for item in payload.get("models", [])
            if isinstance(item, dict)
        }
        present = settings.model_name in names
        return VisionHealth(
            service_available=True,
            model_present=present,
            model_name=settings.model_name,
            guidance=(
                "" if present else f"Run: ollama pull {settings.model_name}"
            ),
        )
    except (requests.RequestException, ValueError, TypeError) as exc:
        return VisionHealth(
            service_available=False,
            model_present=False,
            model_name=settings.model_name,
            guidance="Start Ollama, then retry the local model check.",
            error=f"{type(exc).__name__}: {exc}",
        )


def _descriptor_schema() -> dict:
    properties = {
        "summary": {"type": "string", "maxLength": 240},
        "objects": {
            "type": "array",
            "maxItems": 5,
            "items": {"type": "string", "maxLength": 80},
        },
        "people": {
            "type": "array",
            "maxItems": 5,
            "items": {"type": "string", "maxLength": 80},
        },
        "setting": {"type": "string", "maxLength": 120},
        "actions": {
            "type": "array",
            "maxItems": 5,
            "items": {"type": "string", "maxLength": 80},
        },
        "mood": {"type": "string", "maxLength": 80},
        "visible_text": {
            "type": "array",
            "maxItems": 5,
            "items": {"type": "string", "maxLength": 80},
        },
    }
    return {
        "type": "object",
        "properties": properties,
        "required": sorted(properties),
        "additionalProperties": False,
    }


def _parse_descriptor(content: str) -> VisualDescriptor:
    if not isinstance(content, str):
        raise ValueError("response is not valid JSON")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        payload = None
        for offset, character in enumerate(content):
            if character != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(content[offset:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                payload = candidate
                break
    if not isinstance(payload, dict):
        raise ValueError("response is not valid JSON")

    summary = payload.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("descriptor summary is missing")

    def scalar(key: str) -> str:
        value = payload.get(key, "")
        return value.strip() if isinstance(value, str) else ""

    def string_list(key: str) -> tuple[str, ...]:
        value = payload.get(key, [])
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return ()
        normalized: list[str] = []
        for item in value:
            if isinstance(item, str):
                text = item.strip()
            elif isinstance(item, dict):
                text = next(
                    (
                        candidate.strip()
                        for candidate in (
                            item.get("name"),
                            item.get("label"),
                            item.get("text"),
                            item.get("description"),
                        )
                        if isinstance(candidate, str) and candidate.strip()
                    ),
                    "",
                )
            else:
                text = ""
            if text and text not in normalized:
                normalized.append(text)
            if len(normalized) == 5:
                break
        return tuple(normalized)

    return VisualDescriptor(
        summary=summary.strip(),
        objects=string_list("objects"),
        people=string_list("people"),
        setting=scalar("setting"),
        actions=string_list("actions"),
        mood=scalar("mood"),
        visible_text=string_list("visible_text"),
    )


def _descriptor_request_payload(
    encoded_image: str,
    settings: LocalVisionSettings,
    *,
    context_tokens: int,
) -> dict:
    prompt = (
        "Describe only what is visibly present in this image/contact sheet. "
        "Be extremely concise. Use at most five short strings in every array. "
        "visible_text must contain only literal readable text, never inferred dates "
        "or labels. Return only the required JSON object without markdown or prose."
    )
    return {
        "model": settings.model_name,
        "stream": False,
        "keep_alive": settings.keep_alive,
        "think": False,
        "format": _descriptor_schema(),
        "options": {
            "temperature": 0,
            "num_ctx": context_tokens,
            "num_predict": _MAX_DESCRIPTOR_TOKENS,
        },
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [encoded_image],
            }
        ],
    }


def _response_is_out_of_memory(response) -> bool:
    if int(getattr(response, "status_code", 0) or 0) < 500:
        return False
    detail = str(getattr(response, "text", "") or "").lower()
    return any(
        marker in detail
        for marker in ("out of memory", "cuda error", "projector cpu offload")
    )


def describe_image(
    image_bytes: bytes,
    settings: LocalVisionSettings,
    *,
    session=requests,
) -> VisualDescriptor:
    if not image_bytes:
        raise LocalVisionError("image data is empty")
    started = time.monotonic()
    encoded = base64.b64encode(image_bytes).decode("ascii")
    last_error = ""
    for attempt in range(2):
        remaining = settings.total_timeout_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise LocalVisionError("local vision request timed out")
        context_tokens = (
            _PRIMARY_CONTEXT_TOKENS if attempt == 0 else _FALLBACK_CONTEXT_TOKENS
        )
        payload = _descriptor_request_payload(
            encoded,
            settings,
            context_tokens=context_tokens,
        )
        response = None
        try:
            response = session.post(
                f"{settings.base_url}/api/chat",
                json=payload,
                timeout=min(settings.request_timeout_seconds, remaining),
            )
            if _response_is_out_of_memory(response) and attempt == 0:
                try:
                    release_model(settings, session=session)
                except LocalVisionError:
                    pass
                last_error = "local vision ran out of memory"
                continue
            response.raise_for_status()
            content = response.json()["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                last_error = "local vision returned an empty response"
                if attempt == 0:
                    continue
                break
            try:
                return _parse_descriptor(content)
            except ValueError as exc:
                # The parser already repairs fenced/explanatory JSON locally. A
                # second model call for a non-empty malformed result is slow and
                # usually repeats the same mistake, so fail with an actionable
                # error while preserving earlier per-material cache entries.
                last_error = str(exc)
                break
        except requests.Timeout as exc:
            raise LocalVisionError("local vision request timed out") from exc
        except requests.RequestException as exc:
            detail = str(getattr(response, "text", "") or "").strip()
            suffix = f": {detail[:300]}" if detail else ""
            raise LocalVisionError(
                f"local vision request failed: {exc}{suffix}"
            ) from exc
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            last_error = str(exc)
    raise LocalVisionError(
        f"local vision did not return valid descriptor JSON: {last_error}"
    )


def release_model(
    settings: LocalVisionSettings,
    *,
    session=requests,
) -> None:
    try:
        response = session.post(
            f"{settings.base_url}/api/generate",
            json={"model": settings.model_name, "keep_alive": 0},
            timeout=min(30.0, settings.request_timeout_seconds),
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise LocalVisionError(f"failed to release local vision model: {exc}") from exc


def configured_settings() -> LocalVisionSettings:
    return LocalVisionSettings.from_mapping(config.local_vision)
