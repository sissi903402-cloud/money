import hashlib
import json
import re
from dataclasses import dataclass

from app.services import subtitle
from app.services.segmented_script import ScriptSegment


MATERIAL_MATCH_MODES = ("approx_45", "subtitle_line", "paragraph", "auto")
MATERIAL_SEARCH_SCENES = {
    "daily_life": ("真实生活", "real life daily routine"),
    "commute": ("通勤路上", "commuting street subway bus walking"),
    "office": ("电脑工作", "office worker laptop desk"),
    "meeting": ("会议讨论", "business meeting discussion"),
    "street_interview": ("街头采访感", "street interview handheld"),
    "home": ("居家室内", "cozy home interior"),
    "family": ("家庭日常", "family daily life home"),
    "coffee_shop": ("咖啡店日常", "coffee shop cafe lifestyle"),
    "store": ("门店服务", "retail store customer service"),
    "warehouse": ("电商仓库", "warehouse packing ecommerce"),
    "healthcare": ("医疗健康环境", "healthcare clinic doctor patient"),
    "school": ("学校课堂", "school classroom students"),
    "station": ("机场/车站", "airport train station travel"),
    "mall": ("高端商场", "shopping mall luxury retail"),
    "nature": ("自然户外", "nature outdoor landscape"),
    "beach": ("海边度假", "beach vacation seaside"),
    "rain": ("雨天氛围", "rainy day city window"),
}
MATERIAL_VISUAL_STYLES = {
    "real_life": ("真实随拍", "real life natural"),
    "handheld": ("手机随拍感", "handheld phone footage vertical"),
    "ugc": ("UGC 真实感", "ugc creator style authentic"),
    "documentary": ("纪录片感", "documentary realistic"),
    "cinematic": ("电影感", "cinematic shallow depth of field"),
    "premium_ad": ("高级广告感", "premium commercial clean"),
    "warm_soft": ("温暖柔光", "warm soft light"),
    "cool_tech": ("冷色科技感", "cool technology blue light"),
    "fast_short": ("快节奏短视频", "dynamic fast paced short video"),
    "slow_healing": ("慢节奏治愈", "slow calm healing peaceful"),
    "close_up": ("近景特写", "close up detail shot"),
    "first_person": ("第一视角", "first person point of view"),
    "top_down": ("俯拍/桌面视角", "top down desk view"),
}
MATERIAL_LEGACY_SEARCH_STYLES = {
    "real_life": ("真实生活", "real life"),
    "business": ("商务办公", "business"),
    "urban": ("城市街景", "urban"),
    "warm_home": ("温暖居家", "warm home"),
    "tech": ("科技感", "technology"),
    "nature": ("自然户外", "nature"),
}
MATERIAL_SEARCH_STYLES = MATERIAL_VISUAL_STYLES
MATERIAL_SEARCH_MOODS = {
    "neutral": ("自然中性", ""),
    "anxious": ("焦虑压迫", "anxious stressful tense"),
    "lonely": ("孤独迷茫", "lonely confused emotional"),
    "warm": ("温馨治愈", "warm cozy healing"),
    "professional": ("专业可信", "professional trustworthy"),
    "premium": ("高端精致", "premium elegant refined"),
    "energetic": ("年轻活力", "young energetic happy"),
    "humorous": ("轻松幽默", "light funny casual"),
    "inspiring": ("励志成长", "inspiring growth motivation"),
}
MATERIAL_ASSET_TYPES = {
    "auto": ("系统判断", ""),
    "video": ("视频素材", "video"),
    "image": ("图片素材", "photo"),
    "mixed": ("视频或图片", "video or photo"),
}
SEGMENT_ENGLISH_HINTS = (
    ("不开心", "unhappy emotional person"),
    ("难过", "sad emotional person"),
    ("开心", "happy smiling person"),
    ("老人", "elderly person wisdom"),
    ("百岁", "elderly person wisdom"),
    ("人生", "life reflection"),
    ("通透", "peaceful wise person"),
    ("岁月", "time passing"),
    ("时间", "time passing"),
    ("关系", "relationship distance"),
    ("他人", "other people relationship"),
    ("自己", "self care personal life"),
    ("计较", "argument conflict"),
    ("喝杯", "drinking tea relaxing"),
    ("茶", "tea cup relaxing"),
    ("认真听", "listening carefully"),
    ("建议", "advice conversation"),
)

_CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_PARAGRAPH_RE = re.compile(r"\n\s*\n+")
_SENTENCE_RE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]?")
_LINE_BREAK_RE = re.compile(r"(?:\\r\\n|\\n|\\r|\r\n|\r|\n)")
_SHOT_BREAK_CHARS = "。！？!?；;，,、"


@dataclass(frozen=True)
class MaterialSegment:
    index: int
    text: str
    summary: str
    title: str = ""


@dataclass(frozen=True)
class MaterialPoolStatus:
    segment_count: int
    material_count: int
    selected_count: int
    unused_count: int
    missing_count: int
    ready: bool


def summarize_material_pool(
    segment_count: int,
    material_count: int,
) -> MaterialPoolStatus:
    segments = int(segment_count)
    materials = int(material_count)
    if not 1 <= segments <= 200:
        raise ValueError("segment_count must be between 1 and 200")
    if materials < 0:
        raise ValueError("material_count cannot be negative")
    return MaterialPoolStatus(
        segment_count=segments,
        material_count=materials,
        selected_count=min(segments, materials),
        unused_count=max(0, materials - segments),
        missing_count=max(0, segments - materials),
        ready=materials >= segments,
    )


def canonical_segment_signature(
    segments: tuple[ScriptSegment, ...] | list[ScriptSegment],
) -> str:
    payload = [
        {
            "index": int(segment.index),
            "title": str(segment.title).strip(),
            "text": str(segment.text).strip(),
        }
        for segment in segments
    ]
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def from_script_segments(
    segments: tuple[ScriptSegment, ...] | list[ScriptSegment],
) -> list[MaterialSegment]:
    """Adapt authoritative user segments without re-splitting their text."""
    return [
        MaterialSegment(
            index=segment.index,
            text=segment.text,
            summary=_summarize(segment.text),
            title=segment.title,
        )
        for segment in segments
    ]


def count_chinese_chars(text: str) -> int:
    return len(_CHINESE_CHAR_RE.findall(text or ""))


def estimate_material_review_level(segment_count: int) -> str:
    if segment_count >= 16:
        return "long"
    if segment_count >= 9:
        return "medium"
    return "normal"


def resolve_batch_shot_count(
    *,
    material_source: str,
    uploaded_material_count: int,
    requested_shot_count: int,
) -> int:
    del material_source, uploaded_material_count
    count = int(requested_shot_count)
    if not 1 <= count <= 200:
        raise ValueError("requested_shot_count must be between 1 and 200")
    return count


def split_script_for_materials(
    script: str,
    mode: str = "approx_45",
    target_chinese_chars: int = 45,
    shot_count: int | None = None,
) -> list[MaterialSegment]:
    normalized_mode = mode if mode in MATERIAL_MATCH_MODES else "approx_45"
    text = (script or "").strip()
    if not text:
        return []

    if normalized_mode == "auto":
        normalized_mode = _choose_auto_mode(text)

    if normalized_mode == "subtitle_line":
        raw_segments = [
            line.strip()
            for line in subtitle.format_short_voiceover_subtitles(text).splitlines()
            if line.strip()
        ]
    elif normalized_mode == "paragraph":
        raw_segments = _split_paragraphs(text)
    else:
        raw_segments = _split_by_specified_shot_count(text, shot_count)

    return [
        MaterialSegment(
            index=index,
            text=segment,
            summary=_summarize(segment),
            title=_make_shot_title(segment, index),
        )
        for index, segment in enumerate(raw_segments, start=1)
        if segment
    ]


def build_default_keyword(
    segment: MaterialSegment,
    *,
    scene: str = "daily_life",
    visual_style: str = "real_life",
    mood: str = "neutral",
    style: str = "real_life",
    asset_type: str = "auto",
) -> dict[str, str]:
    if (
        style != "real_life"
        and scene == "daily_life"
        and visual_style == "real_life"
        and mood == "neutral"
    ):
        style_cn, style_en = MATERIAL_LEGACY_SEARCH_STYLES.get(
            style, MATERIAL_LEGACY_SEARCH_STYLES["real_life"]
        )
        asset_cn, asset_en = MATERIAL_ASSET_TYPES.get(
            asset_type, MATERIAL_ASSET_TYPES["auto"]
        )
        cn_parts = [segment.summary, style_cn]
        if asset_cn and asset_type != "auto":
            cn_parts.append(asset_cn)
        english_parts = [style_en]
        if asset_en:
            english_parts.append(asset_en)
        english_parts.append("scene")
        return {
            "cn": "，".join(part for part in cn_parts if part).strip(),
            "en_hint": " ".join(part for part in english_parts if part).strip(),
        }
    scene_cn, scene_en = MATERIAL_SEARCH_SCENES.get(
        scene, MATERIAL_SEARCH_SCENES["daily_life"]
    )
    visual_cn, visual_en = MATERIAL_VISUAL_STYLES.get(
        visual_style, MATERIAL_VISUAL_STYLES["real_life"]
    )
    mood_cn, mood_en = MATERIAL_SEARCH_MOODS.get(
        mood, MATERIAL_SEARCH_MOODS["neutral"]
    )
    asset_cn, asset_en = MATERIAL_ASSET_TYPES.get(
        asset_type, MATERIAL_ASSET_TYPES["auto"]
    )

    cn_parts = [segment.summary, scene_cn, visual_cn]
    if mood != "neutral":
        cn_parts.append(mood_cn)
    if asset_cn and asset_type != "auto":
        cn_parts.append(asset_cn)

    segment_en = _segment_specific_english_hint(segment)
    english_parts = [segment_en, scene_en, visual_en, mood_en]
    if asset_en:
        english_parts.append(asset_en)
    english_parts.append("scene")
    return {
        "cn": "，".join(part for part in cn_parts if part).strip(),
        "en_hint": " ".join(part for part in english_parts if part).strip(),
    }


def build_segment_search_terms(
    segments: list[MaterialSegment],
    *,
    scene: str = "daily_life",
    visual_style: str = "real_life",
    mood: str = "neutral",
    asset_type: str = "auto",
    overrides: dict[int, str] | None = None,
) -> list[str]:
    terms: list[str] = []
    overrides = overrides or {}
    for segment in segments:
        override = str(overrides.get(segment.index, "")).strip()
        if override:
            terms.append(override)
            continue
        keyword = build_default_keyword(
            segment,
            scene=scene,
            visual_style=visual_style,
            mood=mood,
            asset_type=asset_type,
        )
        terms.append(keyword["en_hint"].strip())
    return terms


def _segment_specific_english_hint(segment: MaterialSegment) -> str:
    source = f"{segment.text}{segment.summary}"
    hits = []
    for needle, english in SEGMENT_ENGLISH_HINTS:
        if needle in source and english not in hits:
            hits.append(english)
    if hits:
        return " ".join(hits[:3])
    english_words = re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", source)
    return " ".join(english_words[:5])


def collect_custom_search_terms(
    segments: list[MaterialSegment],
    overrides: dict[int, str],
) -> list[str]:
    terms: list[str] = []
    for segment in segments:
        override = str(overrides.get(segment.index, "")).strip()
        if override:
            terms.append(override)
    return terms


def _choose_auto_mode(script: str) -> str:
    paragraphs = _split_paragraphs(script)
    if len(paragraphs) >= 2:
        average_chars = sum(count_chinese_chars(item) for item in paragraphs) / len(
            paragraphs
        )
        if average_chars <= 90:
            return "paragraph"
    return "approx_45"


def _split_paragraphs(script: str) -> list[str]:
    return [
        paragraph.strip()
        for paragraph in _PARAGRAPH_RE.split(script)
        if paragraph.strip()
    ]


def _split_approximately_by_sentences(
    script: str, target_chinese_chars: int
) -> list[str]:
    target = max(1, int(target_chinese_chars or 45))
    segments: list[str] = []

    for paragraph in _split_paragraphs(script):
        current = ""
        for sentence in _split_sentences(paragraph):
            sentence_chars = count_chinese_chars(sentence)
            current_chars = count_chinese_chars(current)
            if current and current_chars + sentence_chars > target:
                segments.append(current.strip())
                current = sentence
            else:
                current = f"{current}{sentence}".strip()

            if count_chinese_chars(current) > target * 2:
                parts = _soft_split_long_text(current, target)
                segments.extend(parts[:-1])
                current = parts[-1] if parts else ""

        if current:
            segments.append(current.strip())

    return segments


def clean_voiceover_script_for_shots(script: str) -> str:
    return _LINE_BREAK_RE.sub("", script or "").strip()


def _split_by_specified_shot_count(
    script: str,
    shot_count: int | None,
) -> list[str]:
    cleaned = clean_voiceover_script_for_shots(script)
    if not cleaned:
        return []

    desired_count = max(1, int(shot_count or 1))
    desired_count = min(desired_count, len(cleaned))
    if desired_count == 1:
        return [cleaned]

    boundaries = _choose_shot_boundaries(cleaned, desired_count)
    segments = []
    start = 0
    for boundary in boundaries:
        segment = cleaned[start:boundary]
        if segment:
            segments.append(segment)
        start = boundary
    if start < len(cleaned):
        segments.append(cleaned[start:])

    if len(segments) != desired_count or "".join(segments) != cleaned:
        segments = _split_by_even_character_count(cleaned, desired_count)
    if "".join(segments) != cleaned:
        raise ValueError("shot split conservation check failed")
    return segments


def _choose_shot_boundaries(text: str, shot_count: int) -> list[int]:
    target_step = len(text) / shot_count
    candidate_boundaries = _natural_boundaries(text)
    boundaries: list[int] = []
    previous = 0

    for shot_index in range(1, shot_count):
        ideal = round(target_step * shot_index)
        remaining_boundaries = shot_count - shot_index - 1
        min_boundary = previous + 1
        max_boundary = len(text) - remaining_boundaries - 1
        available_candidates = [
            boundary
            for boundary in candidate_boundaries
            if min_boundary <= boundary <= max_boundary
        ]
        if available_candidates:
            boundary = min(
                available_candidates,
                key=lambda value: (
                    abs(value - ideal),
                    0 if text[value - 1] in "。！？!?；;" else 1,
                    value,
                ),
            )
        else:
            boundary = max(min_boundary, min(max_boundary, ideal))
        boundaries.append(boundary)
        previous = boundary

    return boundaries


def _natural_boundaries(text: str) -> list[int]:
    return [
        index + 1
        for index, char in enumerate(text[:-1])
        if char in _SHOT_BREAK_CHARS
    ]


def _split_by_even_character_count(text: str, shot_count: int) -> list[str]:
    segments = []
    start = 0
    for shot_index in range(1, shot_count + 1):
        remaining_segments = shot_count - shot_index + 1
        remaining_chars = len(text) - start
        length = max(1, remaining_chars // remaining_segments)
        end = start + length
        if shot_index == shot_count:
            end = len(text)
        segments.append(text[start:end])
        start = end
    return segments


def _split_sentences(paragraph: str) -> list[str]:
    sentences = [match.group(0).strip() for match in _SENTENCE_RE.finditer(paragraph)]
    return sentences or [paragraph.strip()]


def _soft_split_long_text(text: str, target_chinese_chars: int) -> list[str]:
    parts: list[str] = []
    current = ""
    chars = 0
    for char in text:
        current += char
        if _CHINESE_CHAR_RE.match(char):
            chars += 1
        if chars >= target_chinese_chars and not _is_bad_break(text, len(current)):
            parts.append(current.strip())
            current = ""
            chars = 0
    if current.strip():
        parts.append(current.strip())
    return parts


def _is_bad_break(full_text: str, next_index: int) -> bool:
    if next_index >= len(full_text):
        return False
    return full_text[next_index] == "的"


def _summarize(text: str, max_chars: int = 28) -> str:
    compact = re.sub(r"\s+", "", text)
    if len(compact) <= max_chars:
        return compact
    return f"{compact[:max_chars]}..."


def _make_shot_title(text: str, index: int) -> str:
    compact = re.sub(r"\s+", "", text).strip("。！？!?；;，,、：:")
    if not compact:
        return f"镜头{index}"
    if len(compact) <= 12:
        return compact
    return f"{compact[:12]}..."
