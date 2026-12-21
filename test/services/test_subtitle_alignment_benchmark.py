import json
from pathlib import Path
from unittest.mock import Mock

from scripts import benchmark_subtitle_alignment as benchmark

from app.services import subtitle_alignment
from app.services.subtitle_alignment import (
    AlignedCaption,
    AlignmentReport,
    AlignmentResult,
)


def _result(*, cache_hit: bool) -> AlignmentResult:
    return AlignmentResult(
        captions=(
            AlignedCaption("开头", 0.1, 0.6, "asr"),
            AlignedCaption("中段", 0.8, 1.2, "asr"),
            AlignedCaption("结尾", 1.5, 1.9, "asr"),
        ),
        report=AlignmentReport(
            strategy="asr_forced_alignment",
            elapsed_seconds=0.2,
            coverage=1.0,
            cache_hit=cache_hit,
        ),
    )


def test_benchmark_uses_temporary_copy_and_reports_uncached_and_cached_runs(
    tmp_path, monkeypatch
):
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "audio.mp3").write_bytes(b"audio")
    (task_dir / "script.json").write_text(
        json.dumps({"script": "原文。"}, ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        subtitle_alignment, "prepare_fish_alignment", Mock()
    )
    monkeypatch.setattr(
        subtitle_alignment.worker, "is_ready", lambda settings: True
    )
    monkeypatch.setattr(
        subtitle_alignment.voice, "get_audio_duration", lambda _: 2.0
    )
    generated_paths = []

    def fake_generate(audio_file, script, subtitle_file, short_subtitles=False):
        generated_paths.append((Path(audio_file), Path(subtitle_file)))
        return _result(cache_hit=len(generated_paths) == 2)

    monkeypatch.setattr(
        subtitle_alignment,
        "generate_fish_aligned_subtitle",
        fake_generate,
    )

    report = benchmark.run_benchmark(task_dir, readiness_timeout=0.1)

    assert report["model_ready"] is True
    assert report["audio_duration"] == 2.0
    assert report["uncached"]["strategy"] == "asr_forced_alignment"
    assert [
        item["position"] for item in report["uncached"]["timing_checkpoints"]
    ] == ["start", "middle", "end"]
    assert report["uncached"]["alignment_state"] == "precise"
    assert report["cached"]["cache_hit"] is True
    assert len(generated_paths) == 2
    assert all(audio.parent != task_dir for audio, _ in generated_paths)
    assert not (task_dir / "subtitle-alignment.json").exists()


def test_benchmark_rejects_task_without_required_files(tmp_path):
    try:
        benchmark.run_benchmark(tmp_path, readiness_timeout=0.1)
    except ValueError as exc:
        assert "audio.mp3" in str(exc)
        assert "script.json" in str(exc)
    else:
        raise AssertionError("missing task files should be rejected")


def test_result_record_surfaces_fallback_reason_and_alignment_required():
    result = AlignmentResult(
        captions=(AlignedCaption("原文", 0.0, 2.0, "fallback"),),
        report=AlignmentReport(
            strategy="pause_weighted_fallback",
            elapsed_seconds=3.0,
            coverage=0.0,
            cache_hit=False,
            fallback_reason="asr_timeout",
        ),
    )

    record = benchmark._result_record(
        result,
        total_seconds=3.1,
        asr_seconds=3.0,
        audio_duration=2.0,
    )

    assert record["fallback_reason"] == "asr_timeout"
    assert record["alignment_state"] == "alignment_required"
    assert record["timing_checkpoints"][0]["position"] == "start"
