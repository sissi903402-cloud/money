import math

import pytest

from app.services.subtitle_alignment_chunks import plan_audio_chunks


def _assert_complete_monotonic(chunks, duration):
    assert chunks[0].start == 0.0
    assert chunks[-1].end == duration
    assert all(chunk.start < chunk.end for chunk in chunks)
    assert all(left.end == right.start for left, right in zip(chunks, chunks[1:]))


def test_planner_prefers_silence_between_20_and_45_seconds():
    chunks = plan_audio_chunks(
        "a" * 64,
        100.0,
        ((0.0, 30.0), (35.0, 70.0), (75.0, 100.0)),
    )

    _assert_complete_monotonic(chunks, 100.0)
    assert [chunk.end for chunk in chunks] == [32.5, 72.5, 100.0]


def test_planner_hard_splits_audio_without_pauses_at_60_seconds():
    chunks = plan_audio_chunks("b" * 64, 131.0, ((0.0, 131.0),))

    _assert_complete_monotonic(chunks, 131.0)
    assert len(chunks) >= 3
    assert max(chunk.end - chunk.start for chunk in chunks) <= 60.0
    assert min(chunk.end - chunk.start for chunk in chunks) >= 20.0


def test_planner_merges_tiny_tail_and_clamps_context():
    chunks = plan_audio_chunks(
        "c" * 64,
        88.0,
        ((0.0, 40.0), (42.0, 80.0), (82.0, 88.0)),
    )

    _assert_complete_monotonic(chunks, 88.0)
    assert all(chunk.end - chunk.start >= 20.0 for chunk in chunks)
    assert chunks[0].context_start == 0.0
    assert chunks[-1].context_end == 88.0
    assert all(chunk.start - chunk.context_start <= 1.0 for chunk in chunks)
    assert all(chunk.context_end - chunk.end <= 1.0 for chunk in chunks)


def test_planner_preserves_fractional_audio_duration_at_final_boundary():
    duration = 115.50999999999999

    chunks = plan_audio_chunks("9" * 64, duration, ())

    _assert_complete_monotonic(chunks, duration)
    assert chunks[-1].context_end == duration


def test_chunk_ids_are_stable_and_input_sensitive():
    first = plan_audio_chunks("d" * 64, 90.0, ((0.0, 90.0),))
    repeated = plan_audio_chunks("d" * 64, 90.0, ((0.0, 90.0),))
    other_audio = plan_audio_chunks("e" * 64, 90.0, ((0.0, 90.0),))
    other_bounds = plan_audio_chunks(
        "d" * 64,
        90.0,
        ((0.0, 30.0), (34.0, 90.0)),
    )

    assert [chunk.cache_id for chunk in first] == [
        chunk.cache_id for chunk in repeated
    ]
    assert [chunk.cache_id for chunk in first] != [
        chunk.cache_id for chunk in other_audio
    ]
    assert [chunk.cache_id for chunk in first] != [
        chunk.cache_id for chunk in other_bounds
    ]
    assert all(len(chunk.cache_id) == 64 for chunk in first)
    assert all(math.isfinite(chunk.start) and math.isfinite(chunk.end) for chunk in first)


@pytest.mark.parametrize(
    ("duration", "ranges"),
    [
        (0.0, ()),
        (float("nan"), ()),
        (30.0, ((20.0, 10.0),)),
        (30.0, ((-1.0, 10.0),)),
        (30.0, ((0.0, 31.0),)),
    ],
)
def test_planner_rejects_invalid_audio_or_speech_ranges(duration, ranges):
    with pytest.raises(ValueError):
        plan_audio_chunks("f" * 64, duration, ranges)
