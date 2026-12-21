from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from app.services.subtitle_alignment import AlignmentResult, _normalize_with_positions


TIMELINE_VERSION = 1
MIN_TIMELINE_ALIGNMENT_COVERAGE = 0.70
_PARAGRAPH_BREAK_RE = re.compile(r"\n\s*\n+")


class TimelineAlignmentRequired(ValueError):
    pass


@dataclass(frozen=True)
class SegmentBoundary:
    index: int
    title: str
    text: str


@dataclass(frozen=True)
class CaptionInterval:
    index: int
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class SegmentInterval:
    index: int
    title: str
    text: str
    start: float
    end: float
    caption_indexes: tuple[int, ...]


@dataclass(frozen=True)
class SegmentTimeline:
    version: int
    audio_sha256: str
    script_sha256: str
    audio_duration: float
    alignment_strategy: str
    coverage: float
    segments: tuple[SegmentInterval, ...]
    captions: tuple[CaptionInterval, ...]


def _derive_segments(script: str) -> tuple[SegmentBoundary, ...]:
    paragraphs = [part.strip() for part in _PARAGRAPH_BREAK_RE.split(script) if part.strip()]
    if not paragraphs and script.strip():
        paragraphs = [script.strip()]
    return tuple(
        SegmentBoundary(index=index, title=f"镜头{index}", text=text)
        for index, text in enumerate(paragraphs, start=1)
    )


def _ordered_spans(texts: Sequence[str], normalized_script: str) -> tuple[tuple[int, int], ...]:
    cursor = 0
    spans: list[tuple[int, int]] = []
    for text in texts:
        normalized, _ = _normalize_with_positions(text)
        if not normalized:
            raise TimelineAlignmentRequired("timeline text is empty after normalization")
        start = normalized_script.find(normalized, cursor)
        if start < 0:
            raise TimelineAlignmentRequired("timeline text does not preserve script order")
        end = start + len(normalized)
        spans.append((start, end))
        cursor = end
    if cursor != len(normalized_script):
        raise TimelineAlignmentRequired("timeline segments do not preserve the full script")
    return tuple(spans)


def _validate_alignment(alignment: AlignmentResult, audio_duration: float) -> None:
    accepted_strategies = {"asr_forced_alignment", "hybrid_chunk_alignment"}
    if alignment.report.strategy not in accepted_strategies:
        raise TimelineAlignmentRequired("precise alignment is required")
    if (
        alignment.report.strategy == "asr_forced_alignment"
        and alignment.report.coverage < MIN_TIMELINE_ALIGNMENT_COVERAGE
    ):
        raise TimelineAlignmentRequired(
            "alignment coverage is below the timeline quality threshold"
        )
    previous_end = 0.0
    for caption in alignment.captions:
        if not (
            math.isfinite(caption.start)
            and math.isfinite(caption.end)
            and 0 <= caption.start < caption.end <= audio_duration
        ):
            raise TimelineAlignmentRequired("caption timing is outside the audio")
        if caption.start < previous_end:
            raise TimelineAlignmentRequired("caption timing overlap is not allowed")
        previous_end = caption.end


def build_segment_timeline(
    script: str,
    segments: Sequence[SegmentBoundary],
    alignment: AlignmentResult,
    audio_duration: float,
    *,
    audio_sha256: str = "",
) -> SegmentTimeline:
    if not math.isfinite(audio_duration) or audio_duration <= 0:
        raise ValueError("audio duration must be finite and positive")
    _validate_alignment(alignment, audio_duration)
    boundaries = tuple(segments) or _derive_segments(script)
    if not boundaries:
        raise ValueError("script must contain at least one segment")

    normalized_script, _ = _normalize_with_positions(script)
    segment_spans = _ordered_spans(
        [segment.text for segment in boundaries], normalized_script
    )
    anchored_captions = tuple(
        caption
        for caption in alignment.captions
        if _normalize_with_positions(caption.text)[0]
    )
    if not anchored_captions:
        raise TimelineAlignmentRequired("timeline requires a text caption anchor")
    caption_spans = _ordered_spans(
        [caption.text for caption in anchored_captions], normalized_script
    )
    captions = tuple(
        CaptionInterval(index, caption.text, caption.start, caption.end)
        for index, caption in enumerate(anchored_captions, start=1)
    )

    caption_indexes_by_segment: list[list[int]] = [[] for _ in boundaries]
    for caption_index, (caption_start, caption_end) in enumerate(
        caption_spans, start=1
    ):
        overlaps = [
            max(0, min(caption_end, segment_end) - max(caption_start, segment_start))
            for segment_start, segment_end in segment_spans
        ]
        best = max(range(len(overlaps)), key=overlaps.__getitem__)
        if overlaps[best] <= 0:
            raise TimelineAlignmentRequired("caption cannot be assigned to a segment")
        caption_indexes_by_segment[best].append(caption_index)

    if any(not indexes for indexes in caption_indexes_by_segment):
        raise TimelineAlignmentRequired("each segment requires an audio caption anchor")
    starts = [0.0]
    starts.extend(
        captions[indexes[0] - 1].start
        for indexes in caption_indexes_by_segment[1:]
    )
    ends = starts[1:] + [audio_duration]
    timeline_segments = tuple(
        SegmentInterval(
            segment.index,
            segment.title,
            segment.text,
            start,
            end,
            tuple(indexes),
        )
        for segment, start, end, indexes in zip(
            boundaries, starts, ends, caption_indexes_by_segment
        )
    )
    if any(item.end <= item.start for item in timeline_segments):
        raise TimelineAlignmentRequired("segment timing must be monotonic")

    return SegmentTimeline(
        version=TIMELINE_VERSION,
        audio_sha256=str(audio_sha256),
        script_sha256=hashlib.sha256(script.encode("utf-8")).hexdigest(),
        audio_duration=float(audio_duration),
        alignment_strategy=alignment.report.strategy,
        coverage=float(alignment.report.coverage),
        segments=timeline_segments,
        captions=captions,
    )


def _timeline_from_dict(payload: dict) -> SegmentTimeline:
    if payload.get("version") != TIMELINE_VERSION:
        raise ValueError("unsupported segment timeline version")
    try:
        timeline = SegmentTimeline(
            version=int(payload["version"]),
            audio_sha256=str(payload["audio_sha256"]),
            script_sha256=str(payload["script_sha256"]),
            audio_duration=float(payload["audio_duration"]),
            alignment_strategy=str(payload["alignment_strategy"]),
            coverage=float(payload["coverage"]),
            segments=tuple(
                SegmentInterval(
                    int(item["index"]),
                    str(item["title"]),
                    str(item["text"]),
                    float(item["start"]),
                    float(item["end"]),
                    tuple(int(value) for value in item["caption_indexes"]),
                )
                for item in payload["segments"]
            ),
            captions=tuple(
                CaptionInterval(
                    int(item["index"]),
                    str(item["text"]),
                    float(item["start"]),
                    float(item["end"]),
                )
                for item in payload["captions"]
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid segment timeline") from exc
    _validate_timeline(timeline)
    return timeline


def _validate_timeline(timeline: SegmentTimeline) -> None:
    if not timeline.segments or not timeline.captions:
        raise ValueError("segment timeline cannot be empty")
    if not math.isfinite(timeline.audio_duration) or timeline.audio_duration <= 0:
        raise ValueError("invalid segment timeline duration")
    previous_end = 0.0
    for segment in timeline.segments:
        if segment.start != previous_end or not segment.start < segment.end:
            raise ValueError("invalid segment timeline boundaries")
        previous_end = segment.end
    if not math.isclose(previous_end, timeline.audio_duration, abs_tol=0.001):
        raise ValueError("segment timeline does not cover the audio")


def write_timeline_file(target: Path, timeline: SegmentTimeline) -> Path:
    _validate_timeline(timeline)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = dataclasses.asdict(timeline)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, target)
        temp_path = None
        return target
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def read_timeline_file(
    target: Path,
    *,
    expected_audio_sha256: str,
    expected_script_sha256: str,
) -> SegmentTimeline:
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid segment timeline file") from exc
    if not isinstance(payload, dict):
        raise ValueError("invalid segment timeline file")
    timeline = _timeline_from_dict(payload)
    if (
        timeline.audio_sha256 != expected_audio_sha256
        or timeline.script_sha256 != expected_script_sha256
    ):
        raise ValueError("stale segment timeline")
    return timeline
