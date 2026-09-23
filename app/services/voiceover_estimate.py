import math
import re
from dataclasses import dataclass


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_EN_WORD_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?%?")
_PUNCTUATION_RE = re.compile(r"[，。！？、；：,.!?;:]")
_TIME_CODE_RE = re.compile(
    r"^\s*(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?(?:\s*[-–—~至到]\s*(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?)?"
)
_SHOT_LINE_RE = re.compile(r"^\s*(?:第?\s*\d+\s*[镜幕场]|镜头|分镜|画面|场景|标题|时长|时间码|运镜|转场|提示)")
_SPOKEN_LABEL_RE = re.compile(r"(?:口播文本|口播|旁白|台词)\s*[:：]\s*(.+)$")


@dataclass(frozen=True)
class VoiceoverEstimate:
    spoken_text: str
    character_count: int
    min_seconds: int
    max_seconds: int


def estimate_voiceover_text(
    text: str,
    *,
    voice_rate: float | None = None,
    reference_audio_seconds: float | None = None,
) -> VoiceoverEstimate:
    spoken_text = extract_spoken_text(text)
    character_count = estimate_spoken_character_count(spoken_text)
    if not spoken_text or character_count <= 0:
        return VoiceoverEstimate("", 0, 0, 0)

    if reference_audio_seconds and reference_audio_seconds > 0:
        seconds = float(reference_audio_seconds)
        return VoiceoverEstimate(
            spoken_text,
            character_count,
            max(1, math.floor(seconds * 0.95)),
            max(1, math.ceil(seconds * 1.05)),
        )

    seconds = _estimate_spoken_seconds(spoken_text, character_count, voice_rate)
    return VoiceoverEstimate(
        spoken_text,
        character_count,
        max(1, math.floor(seconds * 0.88)),
        max(1, math.ceil(seconds * 1.18)),
    )


def extract_spoken_text(text: str) -> str:
    spoken_parts = []
    for raw_line in str(text or "").replace("\\r", "\n").replace("\\n", "\n").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _TIME_CODE_RE.match(line):
            continue
        spoken_match = _SPOKEN_LABEL_RE.search(line)
        if spoken_match:
            spoken_parts.append(spoken_match.group(1).strip())
            continue
        if _SHOT_LINE_RE.match(line):
            continue
        spoken_parts.append(line)
    return re.sub(r"\s+", " ", "".join(spoken_parts)).strip()


def estimate_spoken_character_count(text: str) -> int:
    normalized = str(text or "")
    cjk_count = len(_CJK_RE.findall(normalized))
    number_units = sum(_estimate_number_units(match.group(0)) for match in _NUMBER_RE.finditer(normalized))
    without_numbers = _NUMBER_RE.sub(" ", normalized)
    english_units = sum(_estimate_english_units(match.group(0)) for match in _EN_WORD_RE.finditer(without_numbers))
    return cjk_count + number_units + english_units


def format_voiceover_estimate(estimate: VoiceoverEstimate) -> str:
    duration_text = _format_duration_range(estimate.min_seconds, estimate.max_seconds)
    return (
        f"口播字数：约 {estimate.character_count} 字\n"
        f"预计口播时长：约 {duration_text}"
    )


def _format_duration_range(min_seconds: int, max_seconds: int) -> str:
    min_seconds = max(0, int(min_seconds or 0))
    max_seconds = max(min_seconds, int(max_seconds or min_seconds))
    if max_seconds < 60:
        return f"{min_seconds}–{max_seconds} 秒"
    return f"{_format_minutes_seconds(min_seconds)}–{_format_minutes_seconds(max_seconds)}"


def _format_minutes_seconds(total_seconds: int) -> str:
    minutes, seconds = divmod(max(0, int(total_seconds or 0)), 60)
    if seconds == 0:
        return f"{minutes}分"
    return f"{minutes}分{seconds}秒"


def _estimate_spoken_seconds(
    spoken_text: str,
    character_count: int,
    voice_rate: float | None,
) -> float:
    punctuation_pause = len(_PUNCTUATION_RE.findall(spoken_text)) * 0.16
    base_seconds = character_count / 4.1 + punctuation_pause
    normalized_rate = max(float(voice_rate or 1.0), 0.1)
    return base_seconds / normalized_rate


def _estimate_number_units(token: str) -> int:
    token = token.strip()
    if not token:
        return 0
    has_percent = token.endswith("%")
    core = token[:-1] if has_percent else token
    digit_count = len(re.findall(r"\d", core))
    decimal_extra = 1 if "." in core else 0
    percent_extra = 3 if has_percent else 0
    return digit_count + decimal_extra + percent_extra


def _estimate_english_units(token: str) -> int:
    token = token.strip()
    if not token:
        return 0
    if token.isupper() and len(token) <= 6:
        return len(token)
    return max(1, len(token))
