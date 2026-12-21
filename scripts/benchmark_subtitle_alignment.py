import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import config  # noqa: E402
from app.services import subtitle_alignment  # noqa: E402


def _load_task(task_dir: Path) -> tuple[Path, str, bool]:
    audio_file = task_dir / "audio.mp3"
    script_file = task_dir / "script.json"
    missing = [
        name
        for name, candidate in (
            ("audio.mp3", audio_file),
            ("script.json", script_file),
        )
        if not candidate.is_file()
    ]
    if missing:
        raise ValueError(
            "task directory must contain audio.mp3 and script.json; missing: "
            + ", ".join(missing)
        )
    try:
        task_data = json.loads(script_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read script.json: {exc}") from exc
    script = task_data.get("script") or task_data.get("params", {}).get(
        "video_script"
    )
    if not isinstance(script, str) or not script.strip():
        raise ValueError("script.json does not contain a non-empty script")
    short_subtitles = bool(
        task_data.get("params", {}).get("short_voiceover_subtitles", False)
    )
    return audio_file, script, short_subtitles


def _wait_until_ready(settings, timeout_seconds: float) -> bool:
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    while time.monotonic() <= deadline:
        if subtitle_alignment.worker.is_ready(settings):
            return True
        time.sleep(0.05)
    return False


def _timing_checkpoints(result, audio_duration: float) -> list[dict]:
    captions = tuple(result.captions)
    if not captions:
        return []
    points = []
    seen = set()
    for position, index in zip(
        ("start", "middle", "end"),
        (0, len(captions) // 2, len(captions) - 1),
    ):
        if index in seen:
            continue
        seen.add(index)
        caption = captions[index]
        points.append(
            {
                "position": position,
                "caption_index": index + 1,
                "text": caption.text,
                "start": caption.start,
                "end": caption.end,
                "audio_progress": (
                    caption.start / audio_duration if audio_duration > 0 else 0.0
                ),
            }
        )
    return points


def _result_record(
    result,
    total_seconds: float,
    asr_seconds: float,
    audio_duration: float,
    observed_asr_coverage: float | None = None,
) -> dict:
    # The coordinator emits this strategy only after its configured coverage
    # gate succeeds, so the report must not re-apply a different hard-coded
    # threshold and mislabel a valid local configuration.
    precise = result.report.strategy == "asr_forced_alignment"
    return {
        "strategy": result.report.strategy,
        "asr_seconds": asr_seconds,
        "total_seconds": total_seconds,
        "coverage": result.report.coverage,
        "observed_asr_coverage": (
            result.report.coverage
            if observed_asr_coverage is None
            else observed_asr_coverage
        ),
        "cache_hit": result.report.cache_hit,
        "fallback_reason": result.report.fallback_reason,
        "alignment_state": "precise" if precise else "alignment_required",
        "timing_checkpoints": _timing_checkpoints(result, audio_duration),
    }


def run_benchmark(
    task_dir: str | Path,
    *,
    readiness_timeout: float = 30.0,
) -> dict:
    source_dir = Path(task_dir).resolve()
    source_audio, script, short_subtitles = _load_task(source_dir)
    settings = subtitle_alignment.AlignmentSettings.from_mapping(
        config.subtitle_alignment
    )
    subtitle_alignment.prepare_fish_alignment()
    model_ready = _wait_until_ready(settings, readiness_timeout)

    with tempfile.TemporaryDirectory(prefix="money-subtitle-benchmark-") as temp:
        benchmark_dir = Path(temp)
        audio_file = benchmark_dir / "audio.mp3"
        subtitle_file = benchmark_dir / "subtitle.srt"
        shutil.copy2(source_audio, audio_file)
        audio_duration = subtitle_alignment.voice.get_audio_duration(
            str(audio_file)
        )

        measured_asr_seconds = 0.0
        measured_response = None
        original_request = subtitle_alignment.worker.request_tokens

        def measured_request(*args, **kwargs):
            nonlocal measured_asr_seconds, measured_response
            response = original_request(*args, **kwargs)
            measured_asr_seconds = response.elapsed_seconds
            measured_response = response
            return response

        subtitle_alignment.worker.request_tokens = measured_request
        try:
            started = time.monotonic()
            uncached = subtitle_alignment.generate_fish_aligned_subtitle(
                str(audio_file),
                script,
                str(subtitle_file),
                short_subtitles=short_subtitles,
            )
            uncached_total = time.monotonic() - started
            uncached_response = measured_response

            if uncached.report.strategy == "asr_forced_alignment":
                started = time.monotonic()
                cached = subtitle_alignment.generate_fish_aligned_subtitle(
                    str(audio_file),
                    script,
                    str(subtitle_file),
                    short_subtitles=short_subtitles,
                )
                cached_total = time.monotonic() - started
            else:
                cached = None
                cached_total = 0.0
        finally:
            subtitle_alignment.worker.request_tokens = original_request

    observed_coverage = None
    if uncached_response is not None and uncached_response.tokens:
        diagnostic = subtitle_alignment.align_script_tokens(
            script,
            subtitle_alignment.build_caption_texts(script, short_subtitles),
            uncached_response.tokens,
            audio_duration,
            0.0,
        )
        if diagnostic is not None:
            observed_coverage = diagnostic.report.coverage

    return {
        "audio_duration": audio_duration,
        "model_ready": model_ready,
        "uncached": _result_record(
            uncached,
            uncached_total,
            measured_asr_seconds,
            audio_duration,
            observed_asr_coverage=observed_coverage,
        ),
        "cached": (
            _result_record(cached, cached_total, 0.0, audio_duration)
            if cached is not None
            else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark Fish Audio subtitle alignment without modifying the source task."
    )
    parser.add_argument("--task-dir", required=True, type=Path)
    parser.add_argument("--readiness-timeout", type=float, default=30.0)
    args = parser.parse_args()
    try:
        report = run_benchmark(
            args.task_dir,
            readiness_timeout=args.readiness_timeout,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
