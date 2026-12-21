import hashlib

import pytest

from app.services import segment_timeline
from app.services.subtitle_alignment import (
    AlignedCaption,
    AlignmentReport,
    AlignmentResult,
)


def _alignment(*captions, coverage=0.96, strategy="asr_forced_alignment"):
    return AlignmentResult(
        captions=tuple(captions),
        report=AlignmentReport(strategy, 0.2, coverage, False),
    )


def test_timeline_preserves_segment_text_and_uses_audio_anchored_boundaries():
    """Rewording text or averaging equal durations would desync authored shots."""
    script = "第一段，保留标点。\n\n第二段也要完整。"
    segments = (
        segment_timeline.SegmentBoundary(1, "开场", "第一段，保留标点。"),
        segment_timeline.SegmentBoundary(2, "继续", "第二段也要完整。"),
    )
    alignment = _alignment(
        AlignedCaption("第一段", 0.20, 0.65, "asr"),
        AlignedCaption("保留标点", 0.70, 1.10, "asr"),
        AlignedCaption("第二段也要完整", 1.80, 2.70, "asr"),
    )

    timeline = segment_timeline.build_segment_timeline(
        script, segments, alignment, 3.0, audio_sha256="audio-hash"
    )

    assert [item.text for item in timeline.segments] == [
        "第一段，保留标点。",
        "第二段也要完整。",
    ]
    assert [(item.start, item.end) for item in timeline.segments] == [
        (0.0, 1.8),
        (1.8, 3.0),
    ]
    assert timeline.segments[0].caption_indexes == (1, 2)
    assert timeline.segments[1].caption_indexes == (3,)
    assert timeline.script_sha256 == hashlib.sha256(script.encode("utf-8")).hexdigest()


def test_timeline_derives_paragraph_segments_without_changing_text():
    script = "第一自然段。\n\n第二自然段。"
    alignment = _alignment(
        AlignedCaption("第一自然段", 0.1, 0.9, "asr"),
        AlignedCaption("第二自然段", 1.2, 2.0, "asr"),
    )

    timeline = segment_timeline.build_segment_timeline(
        script, (), alignment, 2.2, audio_sha256="audio"
    )

    assert [item.text for item in timeline.segments] == ["第一自然段。", "第二自然段。"]


def test_timeline_accepts_structurally_safe_hybrid_alignment():
    script = "第一段。\n\n第二段。"
    alignment = _alignment(
        AlignedCaption("第一段。", 0.0, 0.9, "asr"),
        AlignedCaption("第二段。", 0.9, 2.0, "estimated"),
        coverage=0.48,
        strategy="hybrid_chunk_alignment",
    )

    timeline = segment_timeline.build_segment_timeline(
        script, (), alignment, 2.0, audio_sha256="audio"
    )

    assert timeline.alignment_strategy == "hybrid_chunk_alignment"
    assert [(item.start, item.end) for item in timeline.segments] == [
        (0.0, 0.9),
        (0.9, 2.0),
    ]


def test_timeline_rejects_hybrid_caption_outside_audio():
    alignment = _alignment(
        AlignedCaption("文案", 0.0, 2.1, "estimated"),
        coverage=0.0,
        strategy="hybrid_chunk_alignment",
    )

    with pytest.raises(segment_timeline.TimelineAlignmentRequired, match="outside"):
        segment_timeline.build_segment_timeline(
            "文案", (), alignment, 2.0, audio_sha256="audio"
        )


def test_timeline_ignores_punctuation_only_caption_anchors():
    alignment = _alignment(
        AlignedCaption("他说", 0.0, 0.5, "asr"),
        AlignedCaption("“", 0.5, 0.6, "estimated"),
        AlignedCaption("你好", 0.6, 1.2, "asr"),
        AlignedCaption("。”", 1.2, 1.4, "estimated"),
        strategy="hybrid_chunk_alignment",
    )

    timeline = segment_timeline.build_segment_timeline(
        "他说：“你好。”", (), alignment, 1.5, audio_sha256="audio"
    )

    assert [item.text for item in timeline.captions] == ["他说", "你好"]


@pytest.mark.parametrize(
    ("alignment", "message"),
    [
        (
            _alignment(AlignedCaption("文案", 0.0, 1.0, "fallback"), coverage=0.0, strategy="pause_weighted_fallback"),
            "precise alignment",
        ),
        (
            _alignment(AlignedCaption("文案", 0.0, 1.0, "asr"), coverage=0.4),
            "coverage",
        ),
        (
            _alignment(
                AlignedCaption("第一", 0.5, 1.0, "asr"),
                AlignedCaption("第二", 0.8, 1.4, "asr"),
            ),
            "overlap",
        ),
    ],
)
def test_timeline_rejects_estimated_low_coverage_or_overlapping_alignment(
    alignment, message
):
    with pytest.raises(segment_timeline.TimelineAlignmentRequired, match=message):
        segment_timeline.build_segment_timeline(
            "第一第二" if len(alignment.captions) == 2 else "文案",
            (),
            alignment,
            2.0,
            audio_sha256="audio",
        )


def test_persisted_timeline_rejects_stale_audio_or_script_hash(tmp_path):
    timeline = segment_timeline.build_segment_timeline(
        "原文。",
        (),
        _alignment(AlignedCaption("原文", 0.1, 0.9, "asr")),
        1.0,
        audio_sha256="audio-one",
    )
    target = tmp_path / "segment-timeline.json"
    segment_timeline.write_timeline_file(target, timeline)

    restored = segment_timeline.read_timeline_file(
        target,
        expected_audio_sha256="audio-one",
        expected_script_sha256=timeline.script_sha256,
    )
    assert restored == timeline
    with pytest.raises(ValueError, match="stale"):
        segment_timeline.read_timeline_file(
            target,
            expected_audio_sha256="audio-two",
            expected_script_sha256=timeline.script_sha256,
        )

