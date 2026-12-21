import difflib
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import time
import unicodedata
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from opencc import OpenCC

from app.services import local_inference_lock
from app.services import subtitle
from app.services import voice
from app.services.subtitle_alignment_chunks import (
    ChunkTranscription,
    TimedToken,
    plan_audio_chunks,
)
from app.config import config
from app.utils import utils


_IGNORED_CHAR_RE = re.compile(r"[\s，,。.!！?？;；:：、…—\-_'‘’\"“”]+")
_CAPTION_BREAK_RE = re.compile(r"[^，,。.!！?？;；:：、…\n]+")
_SILENCE_EVENT_RE = re.compile(
    r"silence_(start|end):\s*(-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
ALIGNMENT_ALGORITHM_VERSION = "5"
_TRADITIONAL_TO_SIMPLIFIED = OpenCC("t2s")


@dataclass(frozen=True)
class AlignmentSettings:
    mode: str = "smart"
    model_size: str = "base"
    device: str = "cuda"
    compute_type: str = "int8_float16"
    max_seconds_per_audio_minute: float = 10.0
    min_alignment_coverage: float = 0.75
    model_ready_timeout_seconds: float = 120.0
    queue_timeout_seconds: float = 600.0
    chunk_min_seconds: float = 20.0
    chunk_target_max_seconds: float = 45.0
    chunk_hard_max_seconds: float = 60.0
    chunk_overlap_seconds: float = 1.0
    min_hybrid_coverage: float = 0.35

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> "AlignmentSettings":
        mode = str(values.get("mode", "smart") or "smart").strip().lower()
        mode = mode if mode in {"smart", "off"} else "smart"

        try:
            budget = float(values.get("max_seconds_per_audio_minute", 10.0))
        except (TypeError, ValueError):
            budget = 10.0
        try:
            coverage = float(values.get("min_alignment_coverage", 0.75))
        except (TypeError, ValueError):
            coverage = 0.75
        try:
            ready_timeout = float(values.get("model_ready_timeout_seconds", 120.0))
        except (TypeError, ValueError):
            ready_timeout = 120.0
        try:
            queue_timeout = float(values.get("queue_timeout_seconds", 600.0))
        except (TypeError, ValueError):
            queue_timeout = 600.0
        try:
            chunk_min = float(values.get("chunk_min_seconds", 20.0))
            chunk_target = float(values.get("chunk_target_max_seconds", 45.0))
            chunk_hard = float(values.get("chunk_hard_max_seconds", 60.0))
            chunk_overlap = float(values.get("chunk_overlap_seconds", 1.0))
        except (TypeError, ValueError):
            chunk_min, chunk_target, chunk_hard, chunk_overlap = 20.0, 45.0, 60.0, 1.0
        if not (0 < chunk_min <= chunk_target <= chunk_hard):
            chunk_min, chunk_target, chunk_hard = 20.0, 45.0, 60.0
        if not (0 <= chunk_overlap <= 1.0):
            chunk_overlap = 1.0
        try:
            hybrid_coverage = float(values.get("min_hybrid_coverage", 0.35))
        except (TypeError, ValueError):
            hybrid_coverage = 0.35

        return cls(
            mode=mode,
            model_size=str(values.get("model_size", "base") or "base").strip(),
            device=str(values.get("device", "cuda") or "cuda").strip(),
            compute_type=str(
                values.get("compute_type", "int8_float16") or "int8_float16"
            ).strip(),
            max_seconds_per_audio_minute=budget if budget > 0 else 10.0,
            min_alignment_coverage=coverage if 0 < coverage <= 1 else 0.75,
            model_ready_timeout_seconds=(
                ready_timeout if ready_timeout > 0 else 120.0
            ),
            queue_timeout_seconds=queue_timeout if queue_timeout > 0 else 600.0,
            chunk_min_seconds=chunk_min,
            chunk_target_max_seconds=chunk_target,
            chunk_hard_max_seconds=chunk_hard,
            chunk_overlap_seconds=chunk_overlap,
            min_hybrid_coverage=(
                hybrid_coverage
                if 0 < hybrid_coverage < (coverage if 0 < coverage <= 1 else 0.75)
                else 0.35
            ),
        )


@dataclass(frozen=True)
class AlignedCaption:
    text: str
    start: float
    end: float
    source: str


@dataclass(frozen=True)
class AlignmentReport:
    strategy: str
    elapsed_seconds: float
    coverage: float
    cache_hit: bool
    fallback_reason: str = ""
    total_chunks: int = 0
    precise_chunks: int = 0
    hybrid_chunks: int = 0
    estimated_chunks: int = 0
    estimated_ranges: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class AlignmentResult:
    captions: tuple[AlignedCaption, ...]
    report: AlignmentReport


@dataclass(frozen=True)
class ChunkProgress:
    current: int
    total: int
    cache_hits: int
    precise: int
    hybrid: int
    estimated: int
    resumed: bool


@dataclass(frozen=True)
class TimedCharacter:
    text: str
    start: float
    end: float


def _normalize_with_positions(text: str) -> tuple[str, tuple[int, ...]]:
    chars: list[str] = []
    positions: list[int] = []
    for index, original_char in enumerate(text or ""):
        # Whisper commonly emits Traditional Chinese even when the supplied
        # script uses Simplified Chinese.  Canonicalize each source character
        # independently so the normalized text can be compared without losing
        # the original-character position used to construct caption anchors.
        canonical = _TRADITIONAL_TO_SIMPLIFIED.convert(original_char)
        for char in unicodedata.normalize("NFKC", canonical):
            if _IGNORED_CHAR_RE.fullmatch(char):
                continue
            folded = char.casefold()
            chars.extend(folded)
            positions.extend([index] * len(folded))
    return "".join(chars), tuple(positions)


def build_caption_texts(
    script: str,
    short_subtitles: bool,
    max_chinese_chars: int = 9,
) -> tuple[str, ...]:
    if short_subtitles:
        formatted = subtitle.format_short_voiceover_subtitles(
            script, max_chinese_chars=max_chinese_chars
        )
        parts = [line.strip() for line in formatted.splitlines() if line.strip()]
    else:
        parts = [
            part.strip()
            for part in _CAPTION_BREAK_RE.findall(script or "")
            if part.strip()
        ]

    captions: list[str] = []
    leading_punctuation = ""
    for part in parts:
        if _normalize_with_positions(part)[0]:
            captions.append(f"{leading_punctuation}{part}")
            leading_punctuation = ""
        elif captions:
            captions[-1] = f"{captions[-1]}{part}"
        else:
            leading_punctuation += part
    if leading_punctuation and captions:
        captions[-1] = f"{captions[-1]}{leading_punctuation}"
    return tuple(captions)


def _expand_valid_tokens_to_timed_characters(
    tokens: Sequence[TimedToken], audio_duration: float
) -> tuple[TimedCharacter, ...]:
    if not math.isfinite(audio_duration) or audio_duration <= 0:
        return ()

    characters: list[TimedCharacter] = []
    previous_end = 0.0
    for token in tokens:
        if not (
            math.isfinite(token.start)
            and math.isfinite(token.end)
            and token.start >= 0
            and token.end > token.start
            and token.start < audio_duration
            and token.start >= previous_end
        ):
            continue
        end = min(token.end, audio_duration)
        if end <= token.start:
            continue
        normalized, _ = _normalize_with_positions(token.text)
        if not normalized:
            continue
        step = (end - token.start) / len(normalized)
        for offset, char in enumerate(normalized):
            characters.append(
                TimedCharacter(
                    text=char,
                    start=token.start + step * offset,
                    end=end if offset == len(normalized) - 1 else token.start + step * (offset + 1),
                )
            )
        previous_end = end
    return tuple(characters)


def _map_matching_blocks_to_script(
    matching_blocks: Sequence[difflib.Match],
    script_positions: Sequence[int],
    timed_characters: Sequence[TimedCharacter],
) -> dict[int, tuple[float, float]]:
    anchors: dict[int, tuple[float, float]] = {}
    for block in matching_blocks:
        for offset in range(block.size):
            script_index = script_positions[block.a + offset]
            timed = timed_characters[block.b + offset]
            previous = anchors.get(script_index)
            if previous is None:
                anchors[script_index] = (timed.start, timed.end)
            else:
                anchors[script_index] = (
                    min(previous[0], timed.start),
                    max(previous[1], timed.end),
                )
    return anchors


def _caption_script_spans(
    caption_texts: Sequence[str], script: str
) -> tuple[tuple[int, int], ...]:
    normalized_script, script_positions = _normalize_with_positions(script)
    cursor = 0
    spans: list[tuple[int, int]] = []
    for caption in caption_texts:
        normalized_caption, _ = _normalize_with_positions(caption)
        if not normalized_caption:
            return ()
        start = normalized_script.find(normalized_caption, cursor)
        if start < 0:
            return ()
        end = start + len(normalized_caption)
        spans.append((script_positions[start], script_positions[end - 1]))
        cursor = end
    return tuple(spans)


def _time_caption_spans(
    caption_texts: Sequence[str],
    script: str,
    anchors: Mapping[int, tuple[float, float]],
    audio_duration: float,
    *,
    lower_bound: float = 0.0,
    upper_bound: float | None = None,
) -> tuple[AlignedCaption, ...]:
    script_spans = _caption_script_spans(caption_texts, script)
    if len(script_spans) != len(caption_texts):
        return ()

    timings: list[tuple[float, float] | None] = []
    for span_start, span_end in script_spans:
        matched = [
            timing
            for char_index, timing in anchors.items()
            if span_start <= char_index <= span_end
        ]
        timings.append(
            (min(item[0] for item in matched), max(item[1] for item in matched))
            if matched
            else None
        )

    index = 0
    while index < len(timings):
        if timings[index] is not None:
            index += 1
            continue
        group_start = index
        while index < len(timings) and timings[index] is None:
            index += 1
        group_end = index
        left = timings[group_start - 1][1] if group_start > 0 else lower_bound
        right = (
            timings[group_end][0]
            if group_end < len(timings)
            else (audio_duration if upper_bound is None else upper_bound)
        )
        if right <= left:
            return ()
        weights = [
            max(1, len(_normalize_with_positions(caption_texts[item])[0]))
            for item in range(group_start, group_end)
        ]
        total_weight = sum(weights)
        cursor = left
        for item, weight in zip(range(group_start, group_end), weights):
            end = right if item == group_end - 1 else cursor + (right - left) * weight / total_weight
            timings[item] = (cursor, end)
            cursor = end
            total_weight -= weight
            left = cursor

    return tuple(
        AlignedCaption(text=text, start=timing[0], end=timing[1], source="asr")
        for text, timing in zip(caption_texts, timings)
        if timing is not None
    )


def _validate_and_clamp_captions(
    captions: Sequence[AlignedCaption], audio_duration: float
) -> tuple[AlignedCaption, ...]:
    validated: list[AlignedCaption] = []
    previous_end = 0.0
    for caption in captions:
        if not (math.isfinite(caption.start) and math.isfinite(caption.end)):
            return ()
        start = max(0.0, previous_end, caption.start)
        end = min(audio_duration, caption.end)
        if end <= start:
            return ()
        validated.append(
            AlignedCaption(caption.text, start, end, caption.source)
        )
        previous_end = end
    return tuple(validated)


def align_script_tokens(
    script: str,
    caption_texts: Sequence[str],
    tokens: Sequence[TimedToken],
    audio_duration: float,
    min_coverage: float,
) -> AlignmentResult | None:
    normalized_script, script_positions = _normalize_with_positions(script)
    if not normalized_script or not caption_texts:
        return None
    timed_characters = _expand_valid_tokens_to_timed_characters(
        tokens, audio_duration
    )
    if not timed_characters:
        return None
    normalized_asr = "".join(item.text for item in timed_characters)
    matcher = difflib.SequenceMatcher(
        None, normalized_script, normalized_asr, autojunk=False
    )
    matching_blocks = matcher.get_matching_blocks()
    matched_character_count = sum(block.size for block in matching_blocks)
    coverage = matched_character_count / len(normalized_script)
    if coverage < min_coverage:
        return None

    anchors = _map_matching_blocks_to_script(
        matching_blocks, script_positions, timed_characters
    )
    captions = _time_caption_spans(
        caption_texts, script, anchors, audio_duration
    )
    validated = _validate_and_clamp_captions(captions, audio_duration)
    if len(validated) != len(caption_texts):
        return None
    return AlignmentResult(
        captions=validated,
        report=AlignmentReport(
            strategy="asr_forced_alignment",
            elapsed_seconds=0.0,
            coverage=coverage,
            cache_hit=False,
        ),
    )


def _speech_ranges_from_silencedetect(
    output: str, audio_duration: float
) -> tuple[tuple[float, float], ...]:
    if not math.isfinite(audio_duration) or audio_duration <= 0:
        return ()

    silences: list[tuple[float, float]] = []
    silence_start: float | None = None
    for event, raw_value in _SILENCE_EVENT_RE.findall(output or ""):
        value = min(audio_duration, max(0.0, float(raw_value)))
        if event.lower() == "start":
            silence_start = value
        elif silence_start is not None:
            if value > silence_start:
                silences.append((silence_start, value))
            silence_start = None
    if silence_start is not None and silence_start < audio_duration:
        silences.append((silence_start, audio_duration))

    if not silences:
        return ((0.0, audio_duration),)

    merged: list[list[float]] = []
    for start, end in sorted(silences):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    speech: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in merged:
        if start > cursor:
            speech.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < audio_duration:
        speech.append((cursor, audio_duration))
    return tuple(item for item in speech if item[1] > item[0])


def _detect_speech_ranges(
    audio_file: str | os.PathLike[str],
    audio_duration: float,
    timeout_seconds: float,
) -> tuple[tuple[float, float], ...]:
    completed = subprocess.run(
        [
            utils.get_ffmpeg_binary(),
            "-hide_banner",
            "-i",
            os.fspath(audio_file),
            "-af",
            "silencedetect=noise=-35dB:d=0.3",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        timeout=max(0.1, timeout_seconds),
        check=False,
    )
    return _speech_ranges_from_silencedetect(completed.stderr, audio_duration)


def _active_offset_to_time(
    ranges: Sequence[tuple[float, float]], offset: float
) -> tuple[int, float]:
    remaining = max(0.0, offset)
    for index, (start, end) in enumerate(ranges):
        duration = end - start
        if remaining <= duration or index == len(ranges) - 1:
            return index, min(end, start + remaining)
        remaining -= duration
    return len(ranges) - 1, ranges[-1][1]


def _weighted_fallback_captions(
    caption_texts: Sequence[str],
    speech_ranges: Sequence[tuple[float, float]],
    audio_duration: float,
) -> tuple[AlignedCaption, ...]:
    if not caption_texts:
        return ()
    ranges = tuple(
        (max(0.0, start), min(audio_duration, end))
        for start, end in speech_ranges
        if math.isfinite(start)
        and math.isfinite(end)
        and end > start
        and start < audio_duration
    )
    if not ranges:
        ranges = ((0.0, audio_duration),)

    weights = [max(1, len(_normalize_with_positions(text)[0])) for text in caption_texts]
    total_weight = sum(weights)
    active_duration = sum(end - start for start, end in ranges)
    def allocate(*, snap_to_pauses: bool) -> tuple[AlignedCaption, ...]:
        starts = [ranges[0][0]]
        ends: list[float] = []
        cumulative_weight = 0
        for weight in weights[:-1]:
            cumulative_weight += weight
            range_index, point = _active_offset_to_time(
                ranges, active_duration * cumulative_weight / total_weight
            )
            current_end = ranges[range_index][1]
            if (
                snap_to_pauses
                and range_index + 1 < len(ranges)
                and current_end - point <= 0.15
            ):
                ends.append(current_end)
                starts.append(ranges[range_index + 1][0])
            else:
                ends.append(point)
                starts.append(point)
        ends.append(ranges[-1][1])
        return _validate_and_clamp_captions(
            tuple(
                AlignedCaption(text, start, end, "fallback")
                for text, start, end in zip(caption_texts, starts, ends)
            ),
            audio_duration,
        )

    captions = allocate(snap_to_pauses=True)
    if len(captions) == len(caption_texts):
        return captions
    return allocate(snap_to_pauses=False)


def fallback_align(
    audio_file: str | os.PathLike[str],
    caption_texts: Sequence[str],
    audio_duration: float,
    reason: str,
    timeout_seconds: float = 2.0,
) -> AlignmentResult:
    try:
        speech_ranges = _detect_speech_ranges(
            audio_file, audio_duration, timeout_seconds
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        speech_ranges = ()
    captions = _weighted_fallback_captions(
        caption_texts, speech_ranges, audio_duration
    )
    return AlignmentResult(
        captions=captions,
        report=AlignmentReport(
            strategy="pause_weighted_fallback",
            elapsed_seconds=0.0,
            coverage=0.0,
            cache_hit=False,
            fallback_reason=reason,
        ),
    )


def _tokens_in_primary_chunk(
    transcription: ChunkTranscription, *, is_last: bool
) -> tuple[TimedToken, ...]:
    chunk = transcription.chunk
    accepted = []
    seen = set()
    for token in transcription.tokens:
        midpoint = (token.start + token.end) / 2.0
        inside = chunk.start <= midpoint < chunk.end
        if is_last:
            inside = chunk.start <= midpoint <= chunk.end
        identity = (token.text, round(token.start, 3), round(token.end, 3))
        if inside and identity not in seen:
            accepted.append(token)
            seen.add(identity)
    return tuple(accepted)


def _local_alignment(
    caption_texts: Sequence[str],
    tokens: Sequence[TimedToken],
    chunk_start: float,
    chunk_end: float,
    audio_duration: float,
) -> tuple[tuple[AlignedCaption, ...], float]:
    local_script = "".join(caption_texts)
    normalized_script, script_positions = _normalize_with_positions(local_script)
    timed_characters = _expand_valid_tokens_to_timed_characters(
        tokens, audio_duration
    )
    if not normalized_script or not timed_characters:
        return (), 0.0
    matcher = difflib.SequenceMatcher(
        None,
        normalized_script,
        "".join(item.text for item in timed_characters),
        autojunk=False,
    )
    blocks = matcher.get_matching_blocks()
    matched = sum(block.size for block in blocks)
    coverage = matched / len(normalized_script)
    anchors = _map_matching_blocks_to_script(
        blocks, script_positions, timed_characters
    )
    captions = _time_caption_spans(
        caption_texts,
        local_script,
        anchors,
        audio_duration,
        lower_bound=chunk_start,
        upper_bound=chunk_end,
    )
    bounded = tuple(
        AlignedCaption(
            caption.text,
            max(chunk_start, caption.start),
            min(chunk_end, caption.end),
            caption.source,
        )
        for caption in captions
        if min(chunk_end, caption.end) > max(chunk_start, caption.start)
    )
    return bounded, coverage


def align_chunked_script(
    script: str,
    caption_texts: Sequence[str],
    transcriptions: Sequence[ChunkTranscription],
    audio_duration: float,
    *,
    precise_threshold: float = 0.72,
    hybrid_threshold: float = 0.35,
) -> AlignmentResult:
    if not (
        math.isfinite(audio_duration)
        and audio_duration > 0
        and 0 <= hybrid_threshold <= precise_threshold <= 1
    ):
        raise ValueError("invalid chunk alignment settings")
    ordered = tuple(sorted(transcriptions, key=lambda item: item.chunk.index))
    if not ordered or not caption_texts:
        raise ValueError("chunk alignment requires captions and transcriptions")
    previous_end = 0.0
    for item in ordered:
        chunk = item.chunk
        if not (
            0 <= chunk.start < chunk.end <= audio_duration
            and chunk.start >= previous_end
        ):
            raise ValueError("invalid chunk sequence")
        previous_end = chunk.end

    primary_tokens = tuple(
        token
        for index, transcription in enumerate(ordered)
        for token in _tokens_in_primary_chunk(
            transcription, is_last=index == len(ordered) - 1
        )
    )
    global_result = align_script_tokens(
        script,
        caption_texts,
        primary_tokens,
        audio_duration,
        precise_threshold,
    )
    if global_result is not None:
        return AlignmentResult(
            captions=tuple(
                dataclasses.replace(caption, source="precise")
                for caption in global_result.captions
            ),
            report=AlignmentReport(
                strategy="hybrid_chunk_alignment",
                elapsed_seconds=0.0,
                coverage=global_result.report.coverage,
                cache_hit=all(item.cache_hit for item in ordered),
                total_chunks=len(ordered),
                precise_chunks=len(ordered),
            ),
        )

    coarse = _weighted_fallback_captions(
        caption_texts, ((0.0, audio_duration),), audio_duration
    )
    if len(coarse) != len(caption_texts):
        raise ValueError("unable to build a safe coarse subtitle timeline")
    grouped: list[list[str]] = [[] for _ in ordered]
    for caption in coarse:
        midpoint = (caption.start + caption.end) / 2.0
        group_index = next(
            (
                index
                for index, item in enumerate(ordered)
                if item.chunk.start <= midpoint < item.chunk.end
            ),
            len(ordered) - 1,
        )
        grouped[group_index].append(caption.text)

    result_captions: list[AlignedCaption] = []
    precise_count = 0
    hybrid_count = 0
    estimated_count = 0
    estimated_ranges: list[tuple[float, float]] = []
    matched_weight = 0.0
    total_weight = 0
    for index, (transcription, local_texts) in enumerate(zip(ordered, grouped)):
        chunk = transcription.chunk
        tokens = _tokens_in_primary_chunk(
            transcription, is_last=index == len(ordered) - 1
        )
        aligned, coverage = _local_alignment(
            local_texts,
            tokens,
            chunk.start,
            chunk.end,
            audio_duration,
        )
        local_weight = sum(
            len(_normalize_with_positions(text)[0]) for text in local_texts
        )
        total_weight += local_weight
        matched_weight += coverage * local_weight
        if coverage >= precise_threshold and len(aligned) == len(local_texts):
            quality = "precise"
            precise_count += 1
        elif coverage >= hybrid_threshold and len(aligned) == len(local_texts):
            quality = "hybrid"
            hybrid_count += 1
        else:
            quality = "estimated"
            estimated_count += 1
            estimated_ranges.append((chunk.start, chunk.end))
            aligned = _weighted_fallback_captions(
                local_texts,
                ((chunk.start, chunk.end),),
                audio_duration,
            )
        result_captions.extend(
            dataclasses.replace(caption, source=quality) for caption in aligned
        )

    validated = _validate_and_clamp_captions(result_captions, audio_duration)
    if len(validated) != len(caption_texts):
        raise ValueError("hybrid subtitle timeline is structurally unsafe")
    return AlignmentResult(
        captions=validated,
        report=AlignmentReport(
            strategy="hybrid_chunk_alignment",
            elapsed_seconds=0.0,
            coverage=matched_weight / total_weight if total_weight else 0.0,
            cache_hit=all(item.cache_hit for item in ordered),
            fallback_reason="partial_estimation" if estimated_count else "",
            total_chunks=len(ordered),
            precise_chunks=precise_count,
            hybrid_chunks=hybrid_count,
            estimated_chunks=estimated_count,
            estimated_ranges=tuple(estimated_ranges),
        ),
    )
def alignment_cache_key(
    audio_file: str | os.PathLike[str],
    script: str,
    settings: AlignmentSettings,
    short_subtitles: bool,
    max_chinese_chars: int,
) -> str:
    audio_hash = hashlib.sha256(Path(audio_file).read_bytes()).hexdigest()
    payload = {
        "version": ALIGNMENT_ALGORITHM_VERSION,
        "audio_sha256": audio_hash,
        "script_sha256": hashlib.sha256(
            script.encode("utf-8")
        ).hexdigest(),
        "model": settings.model_size,
        "device": settings.device,
        "compute_type": settings.compute_type,
        "min_alignment_coverage": settings.min_alignment_coverage,
        "min_hybrid_coverage": settings.min_hybrid_coverage,
        "chunk_min_seconds": settings.chunk_min_seconds,
        "chunk_target_max_seconds": settings.chunk_target_max_seconds,
        "chunk_hard_max_seconds": settings.chunk_hard_max_seconds,
        "chunk_overlap_seconds": settings.chunk_overlap_seconds,
        "short_subtitles": short_subtitles,
        "max_chinese_chars": max_chinese_chars,
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _serialize_alignment_record(
    cache_key: str, result: AlignmentResult
) -> dict[str, object]:
    return {
        "cache_key": cache_key,
        "captions": [
            {
                "text": caption.text,
                "start": caption.start,
                "end": caption.end,
                "source": caption.source,
            }
            for caption in result.captions
        ],
        "report": {
            "strategy": result.report.strategy,
            "elapsed_seconds": result.report.elapsed_seconds,
            "coverage": result.report.coverage,
            "cache_hit": result.report.cache_hit,
            "fallback_reason": result.report.fallback_reason,
            "total_chunks": result.report.total_chunks,
            "precise_chunks": result.report.precise_chunks,
            "hybrid_chunks": result.report.hybrid_chunks,
            "estimated_chunks": result.report.estimated_chunks,
            "estimated_ranges": list(result.report.estimated_ranges),
        },
    }


def save_alignment_record(
    cache_file: Path,
    cache_key: str,
    result: AlignmentResult,
) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    payload = _serialize_alignment_record(cache_key, result)
    fd, temp_name = tempfile.mkstemp(
        prefix=".subtitle-alignment-", suffix=".tmp", dir=cache_file.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(
                payload,
                stream,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, cache_file)
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)


def load_cached_alignment(
    cache_file: Path,
    expected_key: str,
    *,
    expected_caption_texts: Sequence[str] | None = None,
    audio_duration: float | None = None,
    min_coverage: float | None = None,
) -> AlignmentResult | None:
    try:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        if set(payload) != {"cache_key", "captions", "report"}:
            return None
        if payload["cache_key"] != expected_key:
            return None
        report_data = payload["report"]
        required_report_fields = {
            "strategy",
            "elapsed_seconds",
            "coverage",
            "cache_hit",
            "fallback_reason",
        }
        if not required_report_fields.issubset(report_data):
            return None
        elapsed = float(report_data["elapsed_seconds"])
        coverage = float(report_data["coverage"])
        if not (
            math.isfinite(elapsed)
            and elapsed >= 0
            and math.isfinite(coverage)
            and 0 <= coverage <= 1
        ):
            return None
        if report_data["strategy"] not in {
            "asr_forced_alignment",
            "hybrid_chunk_alignment",
        }:
            return None
        if (
            report_data["strategy"] == "asr_forced_alignment"
            and min_coverage is not None
            and coverage < min_coverage
        ):
            return None
        captions: list[AlignedCaption] = []
        previous_end = 0.0
        for item in payload["captions"]:
            if set(item) != {"text", "start", "end", "source"}:
                return None
            start = float(item["start"])
            end = float(item["end"])
            if not (
                isinstance(item["text"], str)
                and isinstance(item["source"], str)
                and math.isfinite(start)
                and math.isfinite(end)
                and start >= previous_end
                and end > start
                and (audio_duration is None or end <= audio_duration)
            ):
                return None
            captions.append(
                AlignedCaption(item["text"], start, end, item["source"])
            )
            previous_end = end
        if not captions:
            return None
        if expected_caption_texts is not None and tuple(
            caption.text for caption in captions
        ) != tuple(expected_caption_texts):
            return None
        report = AlignmentReport(
            strategy=str(report_data["strategy"]),
            elapsed_seconds=elapsed,
            coverage=coverage,
            cache_hit=bool(report_data["cache_hit"]),
            fallback_reason=str(report_data["fallback_reason"]),
            total_chunks=int(report_data.get("total_chunks", 0)),
            precise_chunks=int(report_data.get("precise_chunks", 0)),
            hybrid_chunks=int(report_data.get("hybrid_chunks", 0)),
            estimated_chunks=int(report_data.get("estimated_chunks", 0)),
            estimated_ranges=tuple(
                (float(item[0]), float(item[1]))
                for item in report_data.get("estimated_ranges", ())
            ),
        )
        return AlignmentResult(tuple(captions), report)
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        return None


def write_srt(
    subtitle_file: str | os.PathLike[str],
    captions: Sequence[AlignedCaption],
) -> str:
    output_path = Path(subtitle_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    blocks = [
        utils.text_to_srt(index, caption.text, caption.start, caption.end)
        for index, caption in enumerate(captions, start=1)
    ]
    output_path.write_text("\n".join(blocks) + "\n", encoding="utf-8")
    return str(output_path)


def alignment_budget_seconds(
    audio_duration: float, settings: AlignmentSettings
) -> float:
    return max(
        0.25,
        audio_duration / 60.0 * settings.max_seconds_per_audio_minute,
    )


def _with_elapsed(
    result: AlignmentResult, elapsed_seconds: float
) -> AlignmentResult:
    return dataclasses.replace(
        result,
        report=dataclasses.replace(
            result.report,
            elapsed_seconds=max(0.0, elapsed_seconds),
        ),
    )


def prepare_fish_alignment() -> None:
    settings = AlignmentSettings.from_mapping(config.subtitle_alignment)
    if settings.mode == "smart":
        worker.prepare_async(settings)


def generate_fish_aligned_subtitle(
    audio_file: str,
    script: str,
    subtitle_file: str,
    short_subtitles: bool = False,
    progress_callback: Callable[[ChunkProgress], None] | None = None,
    retry_estimated_only: bool = False,
) -> AlignmentResult:
    settings = AlignmentSettings.from_mapping(config.subtitle_alignment)
    started = time.monotonic()
    audio_path = Path(audio_file).resolve()
    subtitle_path = Path(subtitle_file).resolve()
    if audio_path.parent != subtitle_path.parent:
        raise ValueError("audio and subtitle files must share the same task directory")
    if not audio_path.is_file():
        raise ValueError("audio file does not exist")

    duration = voice.get_audio_duration(os.fspath(audio_path))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("audio duration must be finite and positive")
    caption_texts = build_caption_texts(script, short_subtitles)
    if not caption_texts:
        raise ValueError("script does not contain any subtitle text")

    cache_file = subtitle_path.with_name("subtitle-alignment.json")
    cache_key = alignment_cache_key(
        audio_path,
        script,
        settings,
        short_subtitles,
        max_chinese_chars=9,
    )
    previous_cached = load_cached_alignment(
        cache_file,
        cache_key,
        expected_caption_texts=caption_texts,
        audio_duration=duration,
        min_coverage=settings.min_alignment_coverage,
    )
    cached = None if retry_estimated_only else previous_cached
    if cached is not None:
        result = dataclasses.replace(
            cached,
            report=dataclasses.replace(
                cached.report,
                elapsed_seconds=time.monotonic() - started,
                cache_hit=True,
            ),
        )
        write_srt(subtitle_path, result.captions)
        return result

    audio_sha256 = hashlib.sha256(audio_path.read_bytes()).hexdigest()
    try:
        speech_ranges = _detect_speech_ranges(audio_path, duration, 2.0)
    except (OSError, subprocess.SubprocessError, ValueError):
        speech_ranges = ()
    chunks = plan_audio_chunks(
        audio_sha256,
        duration,
        speech_ranges,
        min_seconds=settings.chunk_min_seconds,
        target_max_seconds=settings.chunk_target_max_seconds,
        hard_max_seconds=settings.chunk_hard_max_seconds,
        overlap_seconds=settings.chunk_overlap_seconds,
    )
    from app.services import task_artifacts

    fingerprint = [settings.model_size, settings.device, settings.compute_type]
    transcriptions = []
    cache_hits = 0
    resumed = False
    for current, chunk in enumerate(chunks, start=1):
        record = task_artifacts.read_subtitle_asr_chunk(
            audio_path.parent, chunk.cache_id
        )
        previously_estimated = bool(
            previous_cached
            and any(
                start < chunk.end and end > chunk.start
                for start, end in previous_cached.report.estimated_ranges
            )
        )
        reusable = bool(
            record
            and record["model_fingerprint"] == fingerprint
            and not (
                retry_estimated_only
                and (
                    previously_estimated
                    or record["failure_reason"]
                    or not record["tokens"]
                )
            )
        )
        if reusable:
            response = worker.WorkerResponse(
                tokens=tuple(
                    TimedToken(
                        item["text"],
                        item["start"],
                        item["end"],
                        item["probability"],
                    )
                    for item in record["tokens"]
                ),
                elapsed_seconds=record["elapsed_seconds"],
                failure_reason=record["failure_reason"],
            )
            cache_hits += 1
            resumed = True
        else:
            chunk_budget = alignment_budget_seconds(
                chunk.context_end - chunk.context_start, settings
            )
            try:
                with local_inference_lock.acquire(
                    "subtitle-alignment", settings.queue_timeout_seconds
                ):
                    response = worker.request_chunk_tokens(
                        os.fspath(audio_path),
                        chunk,
                        settings,
                        timeout_seconds=chunk_budget,
                        ready_timeout_seconds=settings.model_ready_timeout_seconds,
                        queue_timeout_seconds=settings.queue_timeout_seconds,
                    )
            except TimeoutError:
                response = worker.WorkerResponse(failure_reason="queue_timeout")
            except Exception as exc:
                response = worker.WorkerResponse(
                    failure_reason=f"asr_error:{type(exc).__name__}"
                )
            task_artifacts.write_subtitle_asr_chunk(
                audio_path.parent,
                chunk.cache_id,
                {
                    "index": chunk.index,
                    "start": chunk.start,
                    "end": chunk.end,
                    "context_start": chunk.context_start,
                    "context_end": chunk.context_end,
                    "model_fingerprint": fingerprint,
                    "tokens": [dataclasses.asdict(token) for token in response.tokens],
                    "elapsed_seconds": response.elapsed_seconds,
                    "failure_reason": response.failure_reason,
                },
            )
        transcriptions.append(
            ChunkTranscription(
                chunk,
                response.tokens,
                response.failure_reason,
                reusable,
            )
        )
        if progress_callback:
            progress_callback(
                ChunkProgress(current, len(chunks), cache_hits, 0, 0, 0, resumed)
            )

    result = align_chunked_script(
        script,
        caption_texts,
        transcriptions,
        duration,
        precise_threshold=settings.min_alignment_coverage,
        hybrid_threshold=settings.min_hybrid_coverage,
    )

    result = _with_elapsed(result, time.monotonic() - started)
    if progress_callback:
        progress_callback(
            ChunkProgress(
                len(chunks),
                len(chunks),
                cache_hits,
                result.report.precise_chunks,
                result.report.hybrid_chunks,
                result.report.estimated_chunks,
                resumed,
            )
        )
    write_srt(subtitle_path, result.captions)
    try:
        save_alignment_record(cache_file, cache_key, result)
    except (OSError, TypeError, ValueError):
        pass
    return result


# Imported after the data types and pure functions so the worker can import
# AlignmentSettings and TimedToken under Windows spawn without a module cycle.
from app.services import subtitle_alignment_worker as worker  # noqa: E402
