"""Global one-to-one matching between explicit narration segments and materials."""

from __future__ import annotations

import json
import hashlib
import math
import os
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

import requests

from app.services.local_vision import LocalVisionSettings
from app.services.material_assignment import maximum_weight_unique_assignment
from app.services.material_vision import MaterialAnalysis
from app.services.segmented_script import ScriptSegment, validate_material_count


class MaterialMatchError(ValueError):
    pass


class MaterialMatchingUnavailable(MaterialMatchError):
    """The local model could not be reached; cached analysis remains reusable."""


@dataclass(frozen=True)
class MaterialMatch:
    segment_index: int
    material_id: str
    confidence: float
    reason: str
    source: str = "filename_order"


@dataclass(frozen=True)
class MaterialMatchResult:
    matches: tuple[MaterialMatch, ...]
    unused_material_ids: tuple[str, ...]


MATCH_PROMPT_VERSION = "candidate-lines-v1"
_MATCH_BATCH_SIZE = 4
_CANDIDATE_WINDOW_SIZE = 50


def _matching_signature(
    segments: Sequence[ScriptSegment],
    analyses: Sequence[MaterialAnalysis],
    settings: LocalVisionSettings,
) -> str:
    payload = {
        "version": MATCH_PROMPT_VERSION,
        "model": settings.model_name,
        "segments": [
            {"index": item.index, "title": item.title, "text": item.text}
            for item in segments
        ],
        "materials": [item.material_id for item in analyses],
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _read_matching_checkpoint(path: Path | None, signature: str) -> dict[int, tuple[int, ...]]:
    if path is None or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != MATCH_PROMPT_VERSION or payload.get("signature") != signature:
            return {}
        rankings = payload.get("rankings")
        if not isinstance(rankings, dict):
            return {}
        return {
            int(segment): tuple(int(value) for value in candidates)
            for segment, candidates in rankings.items()
            if isinstance(candidates, list)
        }
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return {}


def _write_matching_checkpoint(
    path: Path | None,
    signature: str,
    rankings: dict[int, tuple[int, ...]],
) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    payload = {
        "version": MATCH_PROMPT_VERSION,
        "signature": signature,
        "rankings": {str(key): list(value) for key, value in sorted(rankings.items())},
    }
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _ranking_prompt(
    segments: Sequence[ScriptSegment],
    analyses: Sequence[MaterialAnalysis],
    material_indices: Sequence[int],
    *,
    retry: bool = False,
) -> str:
    segment_payload = [
        {"segment_index": item.index, "title": item.title, "narration": item.text}
        for item in segments
    ]
    material_payload = []
    for material_index in material_indices:
        item = analyses[material_index - 1]
        material_payload.append(
            {
                "material_index": material_index,
                "summary": item.descriptor.summary,
                "people": list(item.descriptor.people),
                "objects": list(item.descriptor.objects),
                "actions": list(item.descriptor.actions),
                "setting": item.descriptor.setting,
                "mood": item.descriptor.mood,
                "visible_text": list(item.descriptor.visible_text),
            }
        )
    retry_note = " This is a one-segment retry; return exactly one valid line." if retry else ""
    return (
        "Rank visible semantic relevance for each narration segment. Return one line per "
        "segment using exactly: segment: candidate1,candidate2,candidate3. Candidates are "
        "global material_index values, best first, at most three, without prose or JSON."
        + retry_note
        + "\nSEGMENTS="
        + json.dumps(segment_payload, ensure_ascii=False, separators=(",", ":"))
        + "\nMATERIALS="
        + json.dumps(material_payload, ensure_ascii=False, separators=(",", ":"))
    )


def _parse_ranking_lines(
    content: str,
    expected_segments: set[int],
    allowed_candidates: set[int],
) -> tuple[dict[int, tuple[int, ...]], set[int]]:
    parsed: dict[int, tuple[int, ...]] = {}
    if isinstance(content, str):
        for raw_line in content.splitlines():
            match = re.fullmatch(r"\s*(\d+)\s*:\s*(\d+(?:\s*,\s*\d+){0,2})\s*", raw_line)
            if match is None:
                continue
            segment_index = int(match.group(1))
            candidates = tuple(int(value.strip()) for value in match.group(2).split(","))
            if (
                segment_index not in expected_segments
                or segment_index in parsed
                or len(set(candidates)) != len(candidates)
                or any(candidate not in allowed_candidates for candidate in candidates)
            ):
                continue
            parsed[segment_index] = candidates
    return parsed, expected_segments - set(parsed)


def _request_rankings(
    segments: Sequence[ScriptSegment],
    analyses: Sequence[MaterialAnalysis],
    material_indices: Sequence[int],
    settings: LocalVisionSettings,
    *,
    retry: bool,
    remaining_seconds: float,
    session,
) -> tuple[dict[int, tuple[int, ...]], set[int]]:
    payload = {
        "model": settings.model_name,
        "stream": False,
        "keep_alive": settings.keep_alive,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 192},
        "messages": [
            {
                "role": "user",
                "content": _ranking_prompt(
                    segments,
                    analyses,
                    material_indices,
                    retry=retry,
                ),
            }
        ],
    }
    try:
        response = session.post(
            f"{settings.base_url}/api/chat",
            json=payload,
            timeout=min(settings.request_timeout_seconds, remaining_seconds),
        )
        response.raise_for_status()
        content = response.json()["message"]["content"]
    except requests.Timeout as exc:
        raise MaterialMatchingUnavailable(
            "本地模型匹配超时，可重试或改用文件顺序"
        ) from exc
    except requests.RequestException as exc:
        raise MaterialMatchingUnavailable(
            f"本地模型暂不可用，可重试或改用文件顺序: {exc}"
        ) from exc
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        content = ""
    return _parse_ranking_lines(
        content,
        {item.index for item in segments},
        set(material_indices),
    )


def _semantic_overlap_score(segment: ScriptSegment, analysis: MaterialAnalysis) -> int:
    narration = f"{segment.title} {segment.text}".lower()
    evidence = " ".join(
        (
            analysis.descriptor.summary,
            *analysis.descriptor.people,
            *analysis.descriptor.actions,
            analysis.descriptor.setting,
            *analysis.descriptor.objects,
            *analysis.descriptor.visible_text,
        )
    ).lower()
    latin_tokens = set(re.findall(r"[a-z0-9]+", narration))
    chinese_chars = set(re.findall(r"[\u4e00-\u9fff]", narration))
    overlap = sum(token in evidence for token in latin_tokens) + sum(
        char in evidence for char in chinese_chars
    )
    mood_bonus = 1 if analysis.descriptor.mood and analysis.descriptor.mood.lower() in narration else 0
    return min(999, overlap * 10 + mood_bonus)


def _build_match_result(
    segments: Sequence[ScriptSegment],
    analyses: Sequence[MaterialAnalysis],
    rankings: dict[int, tuple[int, ...]],
    manual_matches: Sequence[MaterialMatch],
) -> MaterialMatchResult:
    analysis_by_id = {item.material_id: index for index, item in enumerate(analyses, start=1)}
    segment_ids = {item.index for item in segments}
    manual_by_segment = {item.segment_index: item for item in manual_matches}
    if len(manual_by_segment) != len(manual_matches) or not set(manual_by_segment) <= segment_ids:
        raise MaterialMatchError("人工匹配包含重复或不存在的分镜")
    manual_material_indices = []
    for item in manual_matches:
        if item.material_id not in analysis_by_id:
            raise MaterialMatchError("人工匹配引用了不存在的素材")
        manual_material_indices.append(analysis_by_id[item.material_id])
    if len(set(manual_material_indices)) != len(manual_material_indices):
        raise MaterialMatchError("人工匹配不能重复使用素材")

    remaining_segments = [item for item in segments if item.index not in manual_by_segment]
    reserved = set(manual_material_indices)
    remaining_material_indices = [
        index for index in range(1, len(analyses) + 1) if index not in reserved
    ]
    assigned: dict[int, MaterialMatch] = {
        index: replace(match, source="manual") for index, match in manual_by_segment.items()
    }
    if remaining_segments:
        weights = []
        for segment in remaining_segments:
            ranked = rankings.get(segment.index, ())
            row = []
            for material_index in remaining_material_indices:
                try:
                    rank = ranked.index(material_index)
                except ValueError:
                    rank = -1
                rank_score = (1_000_000, 800_000, 600_000)[rank] if rank >= 0 else 0
                row.append(rank_score + _semantic_overlap_score(segment, analyses[material_index - 1]))
            weights.append(tuple(row))
        selected_columns = maximum_weight_unique_assignment(tuple(weights))
        for segment, selected_column in zip(remaining_segments, selected_columns):
            material_index = remaining_material_indices[selected_column]
            analysis = analyses[material_index - 1]
            ranked = rankings.get(segment.index, ())
            if ranked and material_index == ranked[0]:
                source, confidence = "ai_primary", 0.9
            elif material_index in ranked:
                source, confidence = "ai_secondary", 0.65
            else:
                source, confidence = "automatic_fill", 0.25
            summary = analysis.descriptor.summary.strip()
            assigned[segment.index] = MaterialMatch(
                segment_index=segment.index,
                material_id=analysis.material_id,
                confidence=confidence,
                reason=(summary[:120] if summary else "按稳定顺序补齐"),
                source=source,
            )

    matches = tuple(assigned[item.index] for item in segments)
    used = {item.material_id for item in matches}
    unused = tuple(item.material_id for item in analyses if item.material_id not in used)
    return MaterialMatchResult(matches=matches, unused_material_ids=unused)


def match_material_pool(
    segments: Sequence[ScriptSegment],
    analyses: Sequence[MaterialAnalysis],
    settings: LocalVisionSettings,
    *,
    checkpoint_path: Path | None = None,
    progress: Callable[[int, int], None] | None = None,
    manual_matches: Sequence[MaterialMatch] = (),
    session=requests,
) -> MaterialMatchResult:
    if not segments:
        raise MaterialMatchError("没有可匹配的分镜")
    if len(analyses) < len(segments):
        raise MaterialMatchError(f"素材不足，还缺少 {len(segments) - len(analyses)} 份")
    material_ids = [item.material_id for item in analyses]
    if len(set(material_ids)) != len(material_ids):
        raise MaterialMatchError("素材内容存在重复，无法建立完整的一一对应")

    signature = _matching_signature(segments, analyses, settings)
    rankings = _read_matching_checkpoint(checkpoint_path, signature)
    segment_batches = [segments[index : index + _MATCH_BATCH_SIZE] for index in range(0, len(segments), _MATCH_BATCH_SIZE)]
    windows = [
        tuple(range(start + 1, min(start + _CANDIDATE_WINDOW_SIZE, len(analyses)) + 1))
        for start in range(0, len(analyses), _CANDIDATE_WINDOW_SIZE)
    ]
    request_multiplier = len(windows) + (1 if len(windows) > 1 else 0)
    total_batches = len(segment_batches) * request_multiplier
    completed_batches = 0
    started = time.monotonic()

    for batch in segment_batches:
        missing_segments = [item for item in batch if item.index not in rankings]
        if not missing_segments:
            completed_batches += request_multiplier
            if progress:
                progress(completed_batches, total_batches)
            continue
        window_rankings: dict[int, list[int]] = {item.index: [] for item in missing_segments}
        for window in windows:
            remaining = settings.total_timeout_seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise MaterialMatchingUnavailable("本地模型匹配超时，可重试或改用文件顺序")
            parsed, invalid = _request_rankings(
                missing_segments,
                analyses,
                window,
                settings,
                retry=False,
                remaining_seconds=remaining,
                session=session,
            )
            for segment_index, candidates in parsed.items():
                window_rankings[segment_index].extend(candidates)
            for segment_index in invalid:
                retry_segment = next(item for item in missing_segments if item.index == segment_index)
                retried, _ = _request_rankings(
                    (retry_segment,),
                    analyses,
                    window,
                    settings,
                    retry=True,
                    remaining_seconds=remaining,
                    session=session,
                )
                window_rankings[segment_index].extend(retried.get(segment_index, ()))
            completed_batches += 1
            if progress:
                progress(completed_batches, total_batches)

        if len(windows) > 1:
            refinement_candidates = tuple(
                dict.fromkeys(
                    candidate
                    for item in missing_segments
                    for candidate in window_rankings[item.index]
                )
            )[:_CANDIDATE_WINDOW_SIZE]
            if refinement_candidates:
                remaining = settings.total_timeout_seconds - (time.monotonic() - started)
                refined, invalid = _request_rankings(
                    missing_segments,
                    analyses,
                    refinement_candidates,
                    settings,
                    retry=False,
                    remaining_seconds=remaining,
                    session=session,
                )
                for segment_index in invalid:
                    retry_segment = next(item for item in missing_segments if item.index == segment_index)
                    retried, _ = _request_rankings(
                        (retry_segment,),
                        analyses,
                        refinement_candidates,
                        settings,
                        retry=True,
                        remaining_seconds=remaining,
                        session=session,
                    )
                    if segment_index in retried:
                        refined[segment_index] = retried[segment_index]
                for item in missing_segments:
                    rankings[item.index] = refined.get(item.index, ())
            else:
                for item in missing_segments:
                    rankings[item.index] = ()
            completed_batches += 1
            if progress:
                progress(completed_batches, total_batches)
        else:
            for item in missing_segments:
                rankings[item.index] = tuple(dict.fromkeys(window_rankings[item.index]))[:3]
        _write_matching_checkpoint(checkpoint_path, signature, rankings)

    return _build_match_result(segments, analyses, rankings, manual_matches)


def _match_schema(material_count: int) -> dict:
    return {
        "type": "object",
        "properties": {
            "material_order": {
                "type": "array",
                "minItems": material_count,
                "maxItems": material_count,
                "items": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": material_count,
                },
            },
            "confidences": {
                "type": "array",
                "minItems": material_count,
                "maxItems": material_count,
                "items": {"type": "number", "minimum": 0, "maximum": 1},
            },
        },
        "required": ["material_order", "confidences"],
        "additionalProperties": False,
    }


def _prompt_payloads(
    segments: Sequence[ScriptSegment],
    analyses: Sequence[MaterialAnalysis],
) -> tuple[str, str]:
    segment_payload = [
        {"segment_index": item.index, "title": item.title, "narration": item.text}
        for item in segments
    ]
    material_payload = [
        {
            "material_index": index,
            "summary": item.descriptor.summary,
            "objects": list(item.descriptor.objects),
            "people": list(item.descriptor.people),
            "setting": item.descriptor.setting,
            "actions": list(item.descriptor.actions),
            "mood": item.descriptor.mood,
            "visible_text": list(item.descriptor.visible_text),
        }
        for index, item in enumerate(analyses, start=1)
    ]
    return (
        json.dumps(segment_payload, ensure_ascii=False, separators=(",", ":")),
        json.dumps(material_payload, ensure_ascii=False, separators=(",", ":")),
    )


def _prompt(
    segments: Sequence[ScriptSegment],
    analyses: Sequence[MaterialAnalysis],
) -> str:
    segment_payload, material_payload = _prompt_payloads(segments, analyses)
    return (
        "Match all narration segments to all visual materials as one global one-to-one "
        "assignment. Return material_order so position 1 is the material_index for the "
        "first segment, position 2 for the second segment, and so on. Use each integer "
        "exactly once. Prefer literal visible evidence and chronology; do not invent image "
        "content. Return one 0..1 confidence per position. Return concise JSON matching "
        "the schema.\nSEGMENTS="
        + segment_payload
        + "\nMATERIALS="
        + material_payload
    )


def _plain_order_prompt(
    segments: Sequence[ScriptSegment],
    analyses: Sequence[MaterialAnalysis],
) -> str:
    segment_payload, material_payload = _prompt_payloads(segments, analyses)
    count = len(segments)
    return (
        "Match all narration segments to all visual materials as one global one-to-one "
        "assignment. Return ONLY exactly "
        f"{count} material_index integers in segment order, comma-separated (example: "
        "3,1,2). Do not return JSON, brackets, words, markdown, or explanations. Use every "
        f"integer from 1 through {count} exactly once. Prefer literal visible evidence and "
        "chronology; do not invent image content.\nSEGMENTS="
        + segment_payload
        + "\nMATERIALS="
        + material_payload
    )


def _load_json_object(content: str) -> dict:
    """Decode a JSON object even when a local model wraps it in brief prose."""
    if not isinstance(content, str):
        raise ValueError("not valid JSON")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for offset, character in enumerate(content):
            if character != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(content[offset:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                return candidate
        raise ValueError("not valid JSON")
    if not isinstance(payload, dict):
        raise ValueError("unexpected top-level value")
    return payload


def _parse_compact_matches(
    content: str,
    *,
    segments: Sequence[ScriptSegment],
    analyses: Sequence[MaterialAnalysis],
) -> tuple[MaterialMatch, ...]:
    payload = _load_json_object(content)

    # Accept the former response shape during upgrades and for already-running
    # local model requests. New requests always use the compact ordinal format.
    if set(payload) == {"matches"}:
        return _parse_matches(
            content,
            expected_segments={item.index for item in segments},
            expected_materials={item.material_id for item in analyses},
        )
    if set(payload) != {"material_order", "confidences"}:
        raise ValueError("unexpected top-level fields")

    order = payload["material_order"]
    confidences = payload["confidences"]
    count = len(segments)
    if not isinstance(order, list) or not isinstance(confidences, list):
        raise ValueError("匹配结果不是完整的一一对应")
    if len(order) != count or len(confidences) != count:
        raise ValueError("匹配结果不是完整的一一对应")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in order):
        raise ValueError("匹配结果不是完整的一一对应")
    if set(order) != set(range(1, count + 1)):
        raise ValueError("匹配结果不是完整的一一对应")

    parsed_confidences: list[float] = []
    for value in confidences:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("invalid confidence")
        confidence = float(value)
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("invalid confidence")
        parsed_confidences.append(confidence)

    matches = []
    for segment, material_index, confidence in zip(
        segments, order, parsed_confidences
    ):
        analysis = analyses[material_index - 1]
        summary = analysis.descriptor.summary.strip()
        matches.append(
            MaterialMatch(
                segment_index=segment.index,
                material_id=analysis.material_id,
                confidence=confidence,
                reason=(f"画面语义匹配：{summary[:60]}" if summary else "本地模型语义匹配"),
            )
        )
    return tuple(matches)


def _parse_plain_order(
    content: str,
    *,
    segments: Sequence[ScriptSegment],
    analyses: Sequence[MaterialAnalysis],
) -> tuple[MaterialMatch, ...]:
    if not isinstance(content, str) or re.fullmatch(
        r"\s*\d+(?:\s*,\s*\d+)*\s*", content
    ) is None:
        raise ValueError("匹配结果不是有效的素材序号")
    order = [int(value.strip()) for value in content.split(",")]
    count = len(segments)
    if len(order) != count or set(order) != set(range(1, count + 1)):
        raise ValueError("匹配结果不是完整的一一对应")

    matches = []
    for segment, material_index in zip(segments, order):
        analysis = analyses[material_index - 1]
        summary = analysis.descriptor.summary.strip()
        matches.append(
            MaterialMatch(
                segment_index=segment.index,
                material_id=analysis.material_id,
                confidence=0.5,
                reason=(
                    f"画面语义匹配（简化返回）：{summary[:60]}"
                    if summary
                    else "本地模型语义匹配（简化返回）"
                ),
            )
        )
    return tuple(matches)


def _parse_matches(
    content: str,
    *,
    expected_segments: set[int],
    expected_materials: set[str],
) -> tuple[MaterialMatch, ...]:
    payload = _load_json_object(content)
    if not isinstance(payload, dict) or set(payload) != {"matches"}:
        raise ValueError("unexpected top-level fields")
    rows = payload["matches"]
    if not isinstance(rows, list):
        raise ValueError("matches must be a list")
    parsed: list[MaterialMatch] = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "segment_index", "material_id", "confidence", "reason"
        }:
            raise ValueError("invalid match fields")
        segment_index = row["segment_index"]
        material_id = row["material_id"]
        confidence = row["confidence"]
        reason = row["reason"]
        if isinstance(segment_index, bool) or not isinstance(segment_index, int):
            raise ValueError("invalid segment index")
        if not isinstance(material_id, str) or not isinstance(reason, str):
            raise ValueError("invalid match text")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("invalid confidence")
        confidence = float(confidence)
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("invalid confidence")
        parsed.append(MaterialMatch(segment_index, material_id, confidence, reason.strip()))
    if (
        {item.segment_index for item in parsed} != expected_segments
        or {item.material_id for item in parsed} != expected_materials
        or len(parsed) != len(expected_segments)
    ):
        raise ValueError("匹配结果不是完整的一一对应")
    return tuple(sorted(parsed, key=lambda item: item.segment_index))


def match_materials_to_segments(
    segments: Sequence[ScriptSegment],
    analyses: Sequence[MaterialAnalysis],
    settings: LocalVisionSettings,
    *,
    session=requests,
) -> tuple[MaterialMatch, ...]:
    validate_material_count(segments, len(analyses))
    material_ids = [item.material_id for item in analyses]
    if len(set(material_ids)) != len(material_ids):
        raise MaterialMatchError("素材内容存在重复，无法建立完整的一一对应")
    base_prompt = _prompt(segments, analyses)
    schema = _match_schema(len(analyses))
    started = time.monotonic()
    last_error = ""
    incomplete_error = ""
    for attempt in range(3):
        remaining = settings.total_timeout_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise MaterialMatchError("本地画面匹配超时")
        plain_order_fallback = attempt == 2
        prompt = (
            _plain_order_prompt(segments, analyses)
            if plain_order_fallback
            else base_prompt
        )
        if attempt == 1:
            prompt += "\nReturn ONLY valid JSON. No markdown fences or explanation."
        try:
            request_payload = {
                "model": settings.model_name,
                "stream": False,
                "keep_alive": settings.keep_alive,
                "think": False,
                "options": {
                    "temperature": 0,
                    "num_ctx": 8192,
                    "num_predict": (
                        min(128, max(32, len(segments) * 4))
                        if plain_order_fallback
                        else min(512, max(128, len(segments) * 10 + 64))
                    ),
                },
                "messages": [{"role": "user", "content": prompt}],
            }
            if not plain_order_fallback:
                request_payload["format"] = schema
            response = session.post(
                f"{settings.base_url}/api/chat",
                json=request_payload,
                timeout=min(settings.request_timeout_seconds, remaining),
            )
            response.raise_for_status()
            content = response.json()["message"]["content"]
            if plain_order_fallback:
                return _parse_plain_order(
                    content,
                    segments=segments,
                    analyses=analyses,
                )
            return _parse_compact_matches(
                content,
                segments=segments,
                analyses=analyses,
            )
        except requests.Timeout as exc:
            raise MaterialMatchError("本地画面匹配超时") from exc
        except requests.RequestException as exc:
            raise MaterialMatchError(f"本地画面匹配请求失败: {exc}") from exc
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            last_error = str(exc)
            if "完整的一一对应" in last_error:
                incomplete_error = last_error
    if incomplete_error:
        raise MaterialMatchError(f"本地模型未返回完整的一一对应: {incomplete_error}")
    raise MaterialMatchError(f"本地模型未返回有效的匹配结果: {last_error}")


def swap_matches(
    matches: Sequence[MaterialMatch],
    first_segment: int,
    second_segment: int,
) -> tuple[MaterialMatch, ...]:
    if first_segment == second_segment:
        return tuple(matches)
    by_segment = {item.segment_index: item for item in matches}
    if len(by_segment) != len(matches) or first_segment not in by_segment or second_segment not in by_segment:
        raise MaterialMatchError("无法交换：分镜编号不存在或匹配结果重复")
    first = by_segment[first_segment]
    second = by_segment[second_segment]
    by_segment[first_segment] = replace(
        second,
        segment_index=first_segment,
        reason=f"手动交换：{second.reason}",
        source="manual",
    )
    by_segment[second_segment] = replace(
        first,
        segment_index=second_segment,
        reason=f"手动交换：{first.reason}",
        source="manual",
    )
    return tuple(by_segment[index] for index in sorted(by_segment))
