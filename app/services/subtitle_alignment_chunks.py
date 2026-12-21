from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Sequence


CHUNK_ALGORITHM_VERSION = "1"


@dataclass(frozen=True)
class AudioChunk:
    index: int
    start: float
    end: float
    context_start: float
    context_end: float
    cache_id: str


@dataclass(frozen=True)
class TimedToken:
    text: str
    start: float
    end: float
    probability: float | None = None


@dataclass(frozen=True)
class ChunkTranscription:
    chunk: AudioChunk
    tokens: tuple[TimedToken, ...]
    failure_reason: str = ""
    cache_hit: bool = False


def _validate_inputs(
    audio_sha256: str,
    audio_duration: float,
    speech_ranges: Sequence[tuple[float, float]],
    *,
    min_seconds: float,
    target_max_seconds: float,
    hard_max_seconds: float,
    overlap_seconds: float,
) -> tuple[tuple[float, float], ...]:
    if not str(audio_sha256):
        raise ValueError("audio hash is required")
    if not math.isfinite(audio_duration) or audio_duration <= 0:
        raise ValueError("audio duration must be finite and positive")
    limits = (min_seconds, target_max_seconds, hard_max_seconds, overlap_seconds)
    if not all(math.isfinite(value) for value in limits):
        raise ValueError("chunk settings must be finite")
    if not (0 < min_seconds <= target_max_seconds <= hard_max_seconds):
        raise ValueError("invalid chunk duration settings")
    if overlap_seconds < 0:
        raise ValueError("chunk overlap cannot be negative")

    validated: list[tuple[float, float]] = []
    previous_end = 0.0
    for raw_start, raw_end in speech_ranges:
        start = float(raw_start)
        end = float(raw_end)
        if not (
            math.isfinite(start)
            and math.isfinite(end)
            and 0 <= start < end <= audio_duration
            and start >= previous_end
        ):
            raise ValueError("invalid speech range")
        validated.append((start, end))
        previous_end = end
    return tuple(validated)


def _chunk_id(audio_sha256: str, start: float, end: float) -> str:
    identity = (
        f"{CHUNK_ALGORITHM_VERSION}|{audio_sha256}|"
        f"{round(start * 1000)}|{round(end * 1000)}"
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def plan_audio_chunks(
    audio_sha256: str,
    audio_duration: float,
    speech_ranges: Sequence[tuple[float, float]],
    *,
    min_seconds: float = 20.0,
    target_max_seconds: float = 45.0,
    hard_max_seconds: float = 60.0,
    overlap_seconds: float = 1.0,
) -> tuple[AudioChunk, ...]:
    ranges = _validate_inputs(
        audio_sha256,
        audio_duration,
        speech_ranges,
        min_seconds=min_seconds,
        target_max_seconds=target_max_seconds,
        hard_max_seconds=hard_max_seconds,
        overlap_seconds=overlap_seconds,
    )
    silence_midpoints = tuple(
        round((left[1] + right[0]) / 2.0, 3)
        for left, right in zip(ranges, ranges[1:])
        if right[0] > left[1]
    )

    boundaries = [0.0]
    cursor = 0.0
    while audio_duration - cursor > hard_max_seconds:
        lower = cursor + min_seconds
        preferred = cursor + target_max_seconds
        upper = min(cursor + hard_max_seconds, audio_duration - min_seconds)
        candidates = [
            value for value in silence_midpoints if lower <= value <= upper
        ]
        if candidates:
            boundary = min(candidates, key=lambda value: (abs(value - preferred), value))
        else:
            boundary = min(preferred, upper)
        boundary = round(boundary, 3)
        if boundary <= cursor:
            raise ValueError("unable to produce a positive audio chunk")
        boundaries.append(boundary)
        cursor = boundary
    boundaries.append(audio_duration)

    chunks = []
    for index, (start, end) in enumerate(zip(boundaries, boundaries[1:]), start=1):
        context_start = round(max(0.0, start - overlap_seconds), 3)
        context_end = min(audio_duration, round(end + overlap_seconds, 3))
        chunks.append(
            AudioChunk(
                index=index,
                start=start,
                end=end,
                context_start=context_start,
                context_end=context_end,
                cache_id=_chunk_id(audio_sha256, start, end),
            )
        )
    return tuple(chunks)
