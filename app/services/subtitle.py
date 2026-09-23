import json
import os.path
import re
from timeit import default_timer as timer

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None
from loguru import logger

from app.config import config
from app.utils import utils

model_size = config.whisper.get("model_size", "large-v3")
device = config.whisper.get("device", "cpu")
compute_type = config.whisper.get("compute_type", "int8")
initial_prompt = config.whisper.get("initial_prompt", "") or None
model = None

_SENTENCE_PUNCTUATION_RE = re.compile(r"[，,。.!！?？;；:：、…—\-]+")
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_PREFERRED_SHORT_BREAKS = (
    "但是",
    "然后",
    "所以",
    "因为",
    "如果",
    "比如",
    "当然",
    "同时",
    "而且",
    "或者",
    "以及",
    "并且",
    "可以",
    "需要",
    "希望",
)


def _han_count(text: str) -> int:
    return len(_HAN_RE.findall(text))


def _split_short_subtitle_sentence(sentence: str, max_chinese_chars: int) -> list[str]:
    sentence = sentence.strip()
    if not sentence:
        return []
    if _han_count(sentence) <= max_chinese_chars:
        return [sentence]

    parts = []
    remaining = sentence
    while remaining:
        if _han_count(remaining) <= max_chinese_chars:
            parts.append(remaining)
            break

        han_seen = 0
        hard_limit = len(remaining)
        for index, char in enumerate(remaining):
            if _HAN_RE.fullmatch(char):
                han_seen += 1
            if han_seen > max_chinese_chars:
                hard_limit = index
                break

        split_at = hard_limit
        for marker in _PREFERRED_SHORT_BREAKS:
            marker_index = remaining.rfind(marker, 0, hard_limit)
            if marker_index > 0:
                candidate = marker_index
                if _han_count(remaining[:candidate]) > 0:
                    split_at = candidate
                    break

        if split_at <= 0:
            split_at = hard_limit
        while split_at < len(remaining) and remaining[split_at] == "的":
            split_at += 1
        if split_at <= 0 or split_at >= len(remaining):
            split_at = hard_limit

        part = remaining[:split_at].strip()
        if part:
            parts.append(part)
        remaining = remaining[split_at:].strip()

    return parts


def format_short_voiceover_subtitles(script: str, max_chinese_chars: int = 9) -> str:
    """Format a voiceover script as short Chinese subtitle display lines."""
    if max_chinese_chars < 1:
        raise ValueError("max_chinese_chars must be greater than 0")

    paragraphs = re.split(r"(\n\s*\n)", script or "")
    output_lines = []
    previous_was_break = False
    for paragraph in paragraphs:
        if not paragraph:
            continue
        if re.fullmatch(r"\n\s*\n", paragraph):
            if output_lines and not previous_was_break:
                output_lines.append("")
                previous_was_break = True
            continue

        normalized = _SENTENCE_PUNCTUATION_RE.sub("。", paragraph)
        sentences = [item.strip() for item in normalized.split("。") if item.strip()]
        for sentence in sentences:
            output_lines.extend(
                _split_short_subtitle_sentence(sentence, max_chinese_chars)
            )
            previous_was_break = False

    return "\n".join(output_lines).strip()


def _parse_srt_timestamp(timestamp: str) -> float:
    hours, minutes, rest = timestamp.split(":")
    seconds, milliseconds = rest.split(",")
    return (
        int(hours) * 3600
        + int(minutes) * 60
        + int(seconds)
        + int(milliseconds) / 1000
    )


def _format_srt_timestamp(seconds: float) -> str:
    milliseconds_total = max(0, int(round(seconds * 1000)))
    milliseconds = milliseconds_total % 1000
    total_seconds = milliseconds_total // 1000
    second = total_seconds % 60
    total_minutes = total_seconds // 60
    minute = total_minutes % 60
    hour = total_minutes // 60
    return f"{hour:02d}:{minute:02d}:{second:02d},{milliseconds:03d}"


def _split_srt_time_range(time_range: str) -> tuple[float, float]:
    start_text, end_text = [part.strip() for part in time_range.split("-->", 1)]
    return _parse_srt_timestamp(start_text), _parse_srt_timestamp(end_text)


def reflow_srt_with_short_voiceover_subtitles(
    subtitle_file: str, max_chinese_chars: int = 9
) -> str:
    """Rewrite an existing SRT so each display line follows the short subtitle rule."""
    subtitle_items = file_to_subtitles(subtitle_file)
    if not subtitle_items:
        return subtitle_file

    rewritten_blocks = []
    next_index = 1
    for _, time_range, text in subtitle_items:
        short_lines = [
            line
            for line in format_short_voiceover_subtitles(
                text, max_chinese_chars=max_chinese_chars
            ).splitlines()
            if line.strip()
        ]
        if not short_lines:
            continue

        start_seconds, end_seconds = _split_srt_time_range(time_range)
        duration = max(0.0, end_seconds - start_seconds)
        segment_duration = duration / len(short_lines) if duration else 0.0
        for offset, line in enumerate(short_lines):
            segment_start = start_seconds + segment_duration * offset
            segment_end = (
                end_seconds
                if offset == len(short_lines) - 1
                else start_seconds + segment_duration * (offset + 1)
            )
            rewritten_blocks.append(
                utils.text_to_srt(
                    next_index,
                    line,
                    segment_start,
                    segment_end,
                )
            )
            next_index += 1

    if not rewritten_blocks:
        return subtitle_file

    with open(subtitle_file, "w", encoding="utf-8") as file:
        file.write("\n".join(rewritten_blocks) + "\n")
    return subtitle_file


def create(audio_file, subtitle_file: str = ""):
    global model
    if WhisperModel is None:
        logger.warning("faster_whisper not available, skipping whisper subtitle generation")
        return ""
    if not model:
        model_path = f"{utils.root_dir()}/models/whisper-{model_size}"
        model_bin_file = f"{model_path}/model.bin"
        if not os.path.isdir(model_path) or not os.path.isfile(model_bin_file):
            model_path = model_size

        logger.info(
            f"loading model: {model_path}, device: {device}, compute_type: {compute_type}"
        )
        try:
            model = WhisperModel(
                model_size_or_path=model_path, device=device, compute_type=compute_type
            )
        except Exception as e:
            logger.error(
                f"failed to load model: {e} \n\n"
                f"********************************************\n"
                f"this may be caused by network issue. \n"
                f"please download the model manually and put it in the 'models' folder. \n"
                f"see [README.md FAQ](https://github.com/harry0703/MoneyPrinterTurbo) for more details.\n"
                f"********************************************\n\n"
            )
            return None

    logger.info(f"start, output file: {subtitle_file}")
    if not subtitle_file:
        subtitle_file = f"{audio_file}.srt"

    segments, info = model.transcribe(
        audio_file,
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
        **({"initial_prompt": initial_prompt} if initial_prompt else {}),
    )

    logger.info(
        f"detected language: '{info.language}', probability: {info.language_probability:.2f}"
    )

    start = timer()
    subtitles = []

    def recognized(seg_text, seg_start, seg_end):
        seg_text = seg_text.strip()
        if not seg_text:
            return

        msg = "[%.2fs -> %.2fs] %s" % (seg_start, seg_end, seg_text)
        logger.debug(msg)

        subtitles.append(
            {"msg": seg_text, "start_time": seg_start, "end_time": seg_end}
        )

    for segment in segments:
        words_idx = 0
        words_len = len(segment.words)

        seg_start = 0
        seg_end = 0
        seg_text = ""

        if segment.words:
            is_segmented = False
            for word in segment.words:
                if not is_segmented:
                    seg_start = word.start
                    is_segmented = True

                seg_end = word.end
                # If it contains punctuation, then break the sentence.
                seg_text += word.word

                if utils.str_contains_punctuation(word.word):
                    # remove last char
                    seg_text = seg_text[:-1]
                    if not seg_text:
                        continue

                    recognized(seg_text, seg_start, seg_end)

                    is_segmented = False
                    seg_text = ""

                if words_idx == 0 and segment.start < word.start:
                    seg_start = word.start
                if words_idx == (words_len - 1) and segment.end > word.end:
                    seg_end = word.end
                words_idx += 1

        if not seg_text:
            continue

        recognized(seg_text, seg_start, seg_end)

    end = timer()

    diff = end - start
    logger.info(f"complete, elapsed: {diff:.2f} s")

    idx = 1
    lines = []
    for subtitle in subtitles:
        text = subtitle.get("msg")
        if text:
            lines.append(
                utils.text_to_srt(
                    idx, text, subtitle.get("start_time"), subtitle.get("end_time")
                )
            )
            idx += 1

    sub = "\n".join(lines) + "\n"
    with open(subtitle_file, "w", encoding="utf-8") as f:
        f.write(sub)
    logger.info(f"subtitle file created: {subtitle_file}")


def file_to_subtitles(filename):
    if not filename or not os.path.isfile(filename):
        return []

    times_texts = []
    current_times = None
    current_text = ""
    index = 0
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            times = re.findall("([0-9]*:[0-9]*:[0-9]*,[0-9]*)", line)
            if times:
                current_times = line
            elif line.strip() == "" and current_times:
                index += 1
                times_texts.append((index, current_times.strip(), current_text.strip()))
                current_times, current_text = None, ""
            elif current_times:
                current_text += line

    # Flush the final block. SRT files whose last subtitle is not followed by a
    # trailing blank line never hit the blank-line branch above, so without this
    # the last subtitle would be silently dropped.
    if current_times:
        index += 1
        times_texts.append((index, current_times.strip(), current_text.strip()))
    return times_texts


def levenshtein_distance(s1, s2):
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def similarity(a, b):
    distance = levenshtein_distance(a.lower(), b.lower())
    max_length = max(len(a), len(b))
    return 1 - (distance / max_length)


def correct(subtitle_file, video_script):
    subtitle_items = file_to_subtitles(subtitle_file)
    normalized_script = utils.normalize_script_for_subtitle_matching(video_script)
    script_lines = utils.split_string_by_punctuations(normalized_script)

    corrected = False
    new_subtitle_items = []
    script_index = 0
    subtitle_index = 0

    while script_index < len(script_lines) and subtitle_index < len(subtitle_items):
        script_line = script_lines[script_index].strip()
        subtitle_line = subtitle_items[subtitle_index][2].strip()

        if script_line == subtitle_line:
            new_subtitle_items.append(subtitle_items[subtitle_index])
            script_index += 1
            subtitle_index += 1
        else:
            combined_subtitle = subtitle_line
            start_time = subtitle_items[subtitle_index][1].split(" --> ")[0]
            end_time = subtitle_items[subtitle_index][1].split(" --> ")[1]
            next_subtitle_index = subtitle_index + 1

            while next_subtitle_index < len(subtitle_items):
                next_subtitle = subtitle_items[next_subtitle_index][2].strip()
                if similarity(
                    script_line, combined_subtitle + " " + next_subtitle
                ) > similarity(script_line, combined_subtitle):
                    combined_subtitle += " " + next_subtitle
                    end_time = subtitle_items[next_subtitle_index][1].split(" --> ")[1]
                    next_subtitle_index += 1
                else:
                    break

            if similarity(script_line, combined_subtitle) > 0.8:
                logger.warning(
                    f"Merged/Corrected - Script: {script_line}, Subtitle: {combined_subtitle}"
                )
                new_subtitle_items.append(
                    (
                        len(new_subtitle_items) + 1,
                        f"{start_time} --> {end_time}",
                        script_line,
                    )
                )
                corrected = True
            else:
                logger.warning(
                    f"Mismatch - Script: {script_line}, Subtitle: {combined_subtitle}"
                )
                new_subtitle_items.append(
                    (
                        len(new_subtitle_items) + 1,
                        f"{start_time} --> {end_time}",
                        script_line,
                    )
                )
                corrected = True

            script_index += 1
            subtitle_index = next_subtitle_index

    # Process the remaining lines of the script.
    while script_index < len(script_lines):
        logger.warning(f"Extra script line: {script_lines[script_index]}")
        if subtitle_index < len(subtitle_items):
            new_subtitle_items.append(
                (
                    len(new_subtitle_items) + 1,
                    subtitle_items[subtitle_index][1],
                    script_lines[script_index],
                )
            )
            subtitle_index += 1
        else:
            new_subtitle_items.append(
                (
                    len(new_subtitle_items) + 1,
                    "00:00:00,000 --> 00:00:00,000",
                    script_lines[script_index],
                )
            )
        script_index += 1
        corrected = True

    if corrected:
        with open(subtitle_file, "w", encoding="utf-8") as fd:
            for i, item in enumerate(new_subtitle_items):
                fd.write(f"{i + 1}\n{item[1]}\n{item[2]}\n\n")
        logger.info("Subtitle corrected")
    else:
        logger.success("Subtitle is correct")


if __name__ == "__main__":
    task_id = "c12fd1e6-4b0a-4d65-a075-c87abe35a072"
    task_dir = utils.task_dir(task_id)
    subtitle_file = f"{task_dir}/subtitle.srt"
    audio_file = f"{task_dir}/audio.mp3"

    subtitles = file_to_subtitles(subtitle_file)
    print(subtitles)

    script_file = f"{task_dir}/script.json"
    with open(script_file, "r") as f:
        script_content = f.read()
    s = json.loads(script_content)
    script = s.get("script")

    correct(subtitle_file, script)

    subtitle_file = f"{task_dir}/subtitle-test.srt"
    create(audio_file, subtitle_file)
