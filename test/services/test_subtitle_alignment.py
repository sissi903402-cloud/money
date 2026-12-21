from unittest.mock import Mock

from app.services import subtitle_alignment
from app.services.subtitle_alignment import (
    AlignedCaption,
    AlignmentReport,
    AlignmentResult,
    AlignmentSettings,
    TimedToken,
)
from app.services.subtitle_alignment_worker import WorkerResponse
from app.services.subtitle_alignment_chunks import AudioChunk, ChunkTranscription


def _valid_result() -> AlignmentResult:
    return AlignmentResult(
        captions=(
            AlignedCaption("第一句", 0.1, 0.9, "asr"),
            AlignedCaption("第二句", 1.1, 2.0, "asr"),
        ),
        report=AlignmentReport("asr_forced_alignment", 0.2, 0.95, False),
    )


def test_settings_use_safe_defaults_for_old_config():
    settings = subtitle_alignment.AlignmentSettings.from_mapping({})

    assert settings.mode == "smart"
    assert settings.model_size == "base"
    assert settings.max_seconds_per_audio_minute == 10.0
    assert settings.min_alignment_coverage == 0.75
    assert settings.model_ready_timeout_seconds == 120.0
    assert settings.queue_timeout_seconds == 600.0


def test_chunk_and_hybrid_settings_are_configurable_with_safe_defaults():
    defaults = subtitle_alignment.AlignmentSettings.from_mapping({})
    assert (
        defaults.chunk_min_seconds,
        defaults.chunk_target_max_seconds,
        defaults.chunk_hard_max_seconds,
        defaults.chunk_overlap_seconds,
        defaults.min_hybrid_coverage,
    ) == (20.0, 45.0, 60.0, 1.0, 0.35)

    custom = subtitle_alignment.AlignmentSettings.from_mapping(
        {
            "chunk_min_seconds": 15,
            "chunk_target_max_seconds": 30,
            "chunk_hard_max_seconds": 50,
            "chunk_overlap_seconds": 0.5,
            "min_hybrid_coverage": 0.4,
        }
    )
    assert custom.chunk_target_max_seconds == 30.0
    assert custom.min_hybrid_coverage == 0.4


def test_settings_reject_invalid_numbers_by_restoring_defaults():
    settings = subtitle_alignment.AlignmentSettings.from_mapping(
        {
            "max_seconds_per_audio_minute": -1,
            "min_alignment_coverage": 2,
            "model_ready_timeout_seconds": 0,
            "queue_timeout_seconds": -1,
        }
    )

    assert settings.max_seconds_per_audio_minute == 10.0
    assert settings.min_alignment_coverage == 0.75
    assert settings.model_ready_timeout_seconds == 120.0
    assert settings.queue_timeout_seconds == 600.0


def test_aligns_mixed_script_to_tokens_without_replacing_script_text():
    script = "今天用 AI 做 2 条视频，效果不错！"
    captions = ("今天用 AI", "做 2 条视频", "效果不错")
    tokens = (
        TimedToken("今天用AI", 0.10, 0.90, 0.98),
        TimedToken("做两条视频", 1.10, 2.00, 0.87),
        TimedToken("效果不措", 2.20, 3.00, 0.74),
    )

    result = subtitle_alignment.align_script_tokens(
        script, captions, tokens, 3.20, 0.60
    )

    assert [cue.text for cue in result.captions] == list(captions)
    assert [cue.start for cue in result.captions] == sorted(
        cue.start for cue in result.captions
    )
    assert result.report.coverage >= 0.60


def test_casefold_expansion_keeps_one_source_position_per_normalized_character():
    normalized, positions = subtitle_alignment._normalize_with_positions(
        "Straße"
    )

    assert normalized == "strasse"
    assert len(positions) == len(normalized)
    assert positions[-2:] == (4, 5)


def test_aligns_traditional_chinese_asr_to_simplified_script():
    script = "这是钱学森回国之后的样子。"
    captions = ("这是钱学森", "回国之后的样子")
    tokens = (
        TimedToken("這是錢學森", 0.0, 1.2, 0.98),
        TimedToken("回國之後的樣子", 1.3, 2.8, 0.98),
    )

    result = subtitle_alignment.align_script_tokens(
        script, captions, tokens, 3.0, 0.90
    )

    assert result is not None
    assert [caption.text for caption in result.captions] == list(captions)
    assert result.report.coverage >= 0.90


def test_unmatched_middle_caption_is_interpolated_between_real_anchors():
    result = subtitle_alignment.align_script_tokens(
        "开头。这里漏读。结尾。",
        ("开头", "这里漏读", "结尾"),
        (TimedToken("开头", 0.2, 0.8), TimedToken("结尾", 2.2, 2.8)),
        3.0,
        0.30,
    )

    assert result is not None
    assert result.captions[0].end <= result.captions[1].start
    assert result.captions[1].end <= result.captions[2].start


def test_short_caption_boundaries_follow_anchors_not_equal_quarters():
    script = "第一句话很短，然后第二句话明显更长一些。"
    captions = subtitle_alignment.build_caption_texts(script, True)

    result = subtitle_alignment.align_script_tokens(
        script,
        captions,
        (
            TimedToken("第一句话很短", 0.0, 0.7),
            TimedToken("然后", 1.8, 2.1),
            TimedToken("第二句话明显更长一些", 2.1, 4.0),
        ),
        4.1,
        0.70,
    )

    assert result is not None
    assert result.captions[0].end < 1.5


def test_caption_builder_merges_standalone_closing_quote_into_spoken_caption():
    script = "他说：\n“你把资料给我。\n”\n老板点头。"

    captions = subtitle_alignment.build_caption_texts(script, False)

    assert captions == ("他说", "“你把资料给我”", "老板点头")
    assert all(
        subtitle_alignment._normalize_with_positions(caption)[0]
        for caption in captions
    )


def test_empty_and_low_coverage_tokens_are_rejected():
    assert (
        subtitle_alignment.align_script_tokens(
            "完整口播文案", ("完整口播文案",), (), 2.0, 0.75
        )
        is None
    )
    assert (
        subtitle_alignment.align_script_tokens(
            "完整口播文案",
            ("完整口播文案",),
            (TimedToken("完全不同", 0.0, 1.0),),
            2.0,
            0.75,
        )
        is None
    )


def test_invalid_and_repeated_tokens_never_create_an_unsafe_timeline():
    result = subtitle_alignment.align_script_tokens(
        "好好生活，安全时间。",
        ("好好生活", "安全时间"),
        (
            TimedToken("坏", float("nan"), 0.1),
            TimedToken("好好生活", 0.1, 1.0),
            TimedToken("好", 0.5, 0.7),
            TimedToken("越界", 3.5, 4.5),
            TimedToken("安全时间", 1.4, 2.8),
        ),
        3.0,
        0.70,
    )

    assert result is not None
    assert all(cue.start >= 0 and cue.end <= 3.0 for cue in result.captions)
    assert all(cue.start < cue.end for cue in result.captions)
    assert result.captions[0].end <= result.captions[1].start


def test_fallback_uses_detected_speech_ranges_and_text_weights(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        subtitle_alignment,
        "_detect_speech_ranges",
        lambda *_: ((0.20, 0.90), (1.60, 3.80)),
    )

    result = subtitle_alignment.fallback_align(
        tmp_path / "audio.mp3",
        ("短句", "这一句明显更长"),
        4.0,
        "model_not_ready",
    )

    assert result.captions[0].start == 0.20
    assert result.captions[1].start >= 1.60
    assert result.captions[1].end <= 4.0
    assert result.report.fallback_reason == "model_not_ready"


def test_fallback_retries_without_pause_snapping_when_a_cue_collapses():
    captions = subtitle_alignment._weighted_fallback_captions(
        ("a", "b", "c" * 28),
        ((0.0, 0.2), (0.7, 2.7)),
        3.0,
    )

    assert [caption.text for caption in captions] == ["a", "b", "c" * 28]
    assert all(caption.start < caption.end for caption in captions)


def test_decode_failure_falls_back_to_full_duration(tmp_path, monkeypatch):
    def raise_decode_error(*_):
        raise OSError("cannot decode")

    monkeypatch.setattr(
        subtitle_alignment, "_detect_speech_ranges", raise_decode_error
    )

    result = subtitle_alignment.fallback_align(
        tmp_path / "broken.mp3",
        ("第一句", "第二句"),
        2.0,
        "decode_failed",
    )

    assert len(result.captions) == 2
    assert result.captions[-1].end == 2.0


def test_silencedetect_parser_handles_pauses_and_all_silent_audio():
    parsed = subtitle_alignment._speech_ranges_from_silencedetect(
        "silence_start: 0.9\nsilence_end: 1.6 | silence_duration: 0.7\n",
        4.0,
    )
    all_silent = subtitle_alignment._speech_ranges_from_silencedetect(
        "silence_start: 0.0\n", 4.0
    )

    assert parsed == ((0.0, 0.9), (1.6, 4.0))
    assert all_silent == ()


def test_corrupt_cache_is_ignored_and_atomic_save_leaves_no_temp_file(tmp_path):
    cache_file = tmp_path / "subtitle-alignment.json"
    cache_file.write_text("{broken", encoding="utf-8")

    assert subtitle_alignment.load_cached_alignment(cache_file, "expected-key") is None

    subtitle_alignment.save_alignment_record(
        cache_file, "expected-key", _valid_result()
    )
    loaded = subtitle_alignment.load_cached_alignment(cache_file, "expected-key")

    assert loaded == _valid_result()
    assert list(tmp_path.glob(".subtitle-alignment-*.tmp")) == []


def test_cache_rejects_non_finite_timing(tmp_path):
    cache_file = tmp_path / "subtitle-alignment.json"
    cache_file.write_text(
        '{"cache_key":"key","captions":[{"text":"坏",'
        '"start":NaN,"end":1.0,"source":"asr"}],'
        '"report":{"strategy":"asr_forced_alignment","elapsed_seconds":0.1,'
        '"coverage":1.0,"cache_hit":false,"fallback_reason":""}}',
        encoding="utf-8",
    )

    assert subtitle_alignment.load_cached_alignment(cache_file, "key") is None


def test_cache_key_changes_for_every_alignment_input(tmp_path, monkeypatch):
    audio_file = tmp_path / "audio.mp3"
    audio_file.write_bytes(b"one")
    settings = AlignmentSettings()

    def key(**overrides):
        return subtitle_alignment.alignment_cache_key(
            audio_file,
            overrides.get("script", "原文"),
            overrides.get("settings", settings),
            overrides.get("short", False),
            overrides.get("max_chars", 9),
        )

    original = key()
    variants = {
        key(script="另一段原文"),
        key(settings=AlignmentSettings(model_size="small")),
        key(settings=AlignmentSettings(device="cpu")),
        key(settings=AlignmentSettings(compute_type="float16")),
        key(settings=AlignmentSettings(chunk_target_max_seconds=30.0)),
        key(settings=AlignmentSettings(min_hybrid_coverage=0.4)),
        key(short=True),
        key(max_chars=8),
    }
    audio_file.write_bytes(b"two")
    variants.add(key())
    audio_file.write_bytes(b"one")
    monkeypatch.setattr(subtitle_alignment, "ALIGNMENT_ALGORITHM_VERSION", "v-next")
    variants.add(key())

    assert len(variants) == 10
    assert original not in variants


def test_cache_key_preserves_exact_confirmed_script(tmp_path):
    audio_file = tmp_path / "audio.mp3"
    audio_file.write_bytes(b"audio")
    settings = AlignmentSettings()

    punctuated = subtitle_alignment.alignment_cache_key(
        audio_file, "AI，测试。", settings, False, 9
    )
    normalized_only = subtitle_alignment.alignment_cache_key(
        audio_file, "ai测试。", settings, False, 9
    )

    assert punctuated != normalized_only


def test_write_srt_preserves_caption_order_and_utf8(tmp_path):
    subtitle_file = tmp_path / "subtitle.srt"

    result_path = subtitle_alignment.write_srt(
        subtitle_file, _valid_result().captions
    )

    content = subtitle_file.read_text(encoding="utf-8")
    assert result_path == str(subtitle_file)
    assert content.index("第一句") < content.index("第二句")
    assert "00:00:00,100 --> 00:00:00,900" in content


def test_coordinator_uses_ready_worker_and_writes_script_text(
    tmp_path, monkeypatch
):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(
        subtitle_alignment.voice, "get_audio_duration", lambda _: 3.0
    )
    monkeypatch.setattr(
        subtitle_alignment.worker,
        "request_chunk_tokens",
        lambda *args, **kwargs: WorkerResponse(
            tokens=(TimedToken("原文口播", 0.1, 2.8, 0.95),),
            elapsed_seconds=0.2,
        ),
    )

    result = subtitle_alignment.generate_fish_aligned_subtitle(
        str(audio), "原文口播。", str(tmp_path / "subtitle.srt")
    )

    assert result.report.strategy == "hybrid_chunk_alignment"
    assert result.report.precise_chunks == 1
    assert result.report.elapsed_seconds >= 0
    assert "原文口播" in (tmp_path / "subtitle.srt").read_text(encoding="utf-8")


def test_coordinator_enforces_scaled_timeout(tmp_path, monkeypatch):
    captured = []
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(
        subtitle_alignment.voice, "get_audio_duration", lambda _: 120.0
    )
    monkeypatch.setattr(
        subtitle_alignment, "_detect_speech_ranges", lambda *_: ((0.0, 120.0),)
    )

    def fake_request(*args, **kwargs):
        captured.append(
            (kwargs["timeout_seconds"], kwargs["queue_timeout_seconds"])
        )
        return WorkerResponse(failure_reason="asr_timeout")

    monkeypatch.setattr(
        subtitle_alignment.worker, "request_chunk_tokens", fake_request
    )

    subtitle_alignment.generate_fish_aligned_subtitle(
        str(audio), "文案", str(tmp_path / "subtitle.srt")
    )

    expected_budget = subtitle_alignment.alignment_budget_seconds(
        47.0,
        AlignmentSettings.from_mapping(subtitle_alignment.config.subtitle_alignment),
    )
    assert captured
    assert all(timeout <= expected_budget for timeout, _ in captured)
    assert all(queue_timeout == 600.0 for _, queue_timeout in captured)


def test_coordinator_cache_hit_skips_worker(tmp_path, monkeypatch):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(
        subtitle_alignment.voice, "get_audio_duration", lambda _: 2.1
    )
    settings = AlignmentSettings.from_mapping(
        subtitle_alignment.config.subtitle_alignment
    )
    key = subtitle_alignment.alignment_cache_key(
        audio, "第一句。第二句。", settings, False, 9
    )
    subtitle_alignment.save_alignment_record(
        tmp_path / "subtitle-alignment.json", key, _valid_result()
    )
    request = Mock(side_effect=AssertionError("worker must not run"))
    monkeypatch.setattr(subtitle_alignment.worker, "request_chunk_tokens", request)

    result = subtitle_alignment.generate_fish_aligned_subtitle(
        str(audio), "第一句。第二句。", str(tmp_path / "subtitle.srt")
    )

    assert result.report.cache_hit is True
    request.assert_not_called()


def test_coordinator_rejects_cache_outside_current_duration_or_quality(
    tmp_path, monkeypatch
):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(
        subtitle_alignment.voice, "get_audio_duration", lambda _: 2.0
    )
    settings = AlignmentSettings()
    key = subtitle_alignment.alignment_cache_key(
        audio, "第一句。第二句。", settings, False, 9
    )
    stale = AlignmentResult(
        captions=(AlignedCaption("旧文案", 0.0, 50.0, "asr"),),
        report=AlignmentReport("asr_forced_alignment", 0.2, 0.5, False),
    )
    subtitle_alignment.save_alignment_record(
        tmp_path / "subtitle-alignment.json", key, stale
    )
    request = Mock(
        return_value=WorkerResponse(
            tokens=(TimedToken("第一句第二句", 0.1, 1.9),),
            elapsed_seconds=0.2,
        )
    )
    monkeypatch.setattr(subtitle_alignment.worker, "request_chunk_tokens", request)

    result = subtitle_alignment.generate_fish_aligned_subtitle(
        str(audio), "第一句。第二句。", str(tmp_path / "subtitle.srt")
    )

    assert result.report.cache_hit is False
    assert [caption.text for caption in result.captions] == ["第一句", "第二句"]
    assert result.captions[-1].end <= 2.0
    request.assert_called_once()


def test_transient_fallback_is_retried_when_model_becomes_ready(
    tmp_path, monkeypatch
):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(
        subtitle_alignment.voice, "get_audio_duration", lambda _: 2.0
    )
    monkeypatch.setattr(
        subtitle_alignment, "_detect_speech_ranges", lambda *_: ((0.0, 2.0),)
    )
    responses = iter(
        (
            WorkerResponse(failure_reason="model_not_ready"),
            WorkerResponse(tokens=(TimedToken("原文", 0.1, 1.8),)),
        )
    )
    request = Mock(side_effect=lambda *args, **kwargs: next(responses))
    monkeypatch.setattr(subtitle_alignment.worker, "request_chunk_tokens", request)

    first = subtitle_alignment.generate_fish_aligned_subtitle(
        str(audio), "原文。", str(tmp_path / "subtitle.srt")
    )
    second = subtitle_alignment.generate_fish_aligned_subtitle(
        str(audio),
        "原文。",
        str(tmp_path / "subtitle.srt"),
        retry_estimated_only=True,
    )

    assert first.report.strategy == "hybrid_chunk_alignment"
    assert first.report.estimated_chunks == 1
    assert second.report.strategy == "hybrid_chunk_alignment"
    assert second.report.precise_chunks == 1
    assert request.call_count == 2


def test_low_coverage_and_worker_exception_both_fall_back(
    tmp_path, monkeypatch
):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(
        subtitle_alignment.voice, "get_audio_duration", lambda _: 2.0
    )
    monkeypatch.setattr(
        subtitle_alignment, "_detect_speech_ranges", lambda *_: ((0.0, 2.0),)
    )

    monkeypatch.setattr(
        subtitle_alignment.worker,
        "request_chunk_tokens",
        lambda *args, **kwargs: WorkerResponse(
            tokens=(TimedToken("完全不同", 0.1, 1.8),)
        ),
    )
    low_coverage = subtitle_alignment.generate_fish_aligned_subtitle(
        str(audio), "确认原文。", str(tmp_path / "subtitle.srt")
    )

    monkeypatch.setattr(
        subtitle_alignment.worker,
        "request_chunk_tokens",
        Mock(side_effect=RuntimeError("worker crashed")),
    )
    crashed = subtitle_alignment.generate_fish_aligned_subtitle(
        str(audio),
        "确认原文。",
        str(tmp_path / "subtitle.srt"),
        retry_estimated_only=True,
    )

    assert low_coverage.report.fallback_reason == "partial_estimation"
    assert crashed.report.fallback_reason == "partial_estimation"
    assert low_coverage.report.estimated_chunks == 1
    assert crashed.report.estimated_chunks == 1
    assert (tmp_path / "subtitle.srt").is_file()


def test_coordinator_rejects_audio_outside_subtitle_task_directory(
    tmp_path, monkeypatch
):
    audio_dir = tmp_path / "audio"
    subtitle_dir = tmp_path / "subtitle"
    audio_dir.mkdir()
    subtitle_dir.mkdir()
    audio = audio_dir / "audio.mp3"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(
        subtitle_alignment.voice, "get_audio_duration", lambda _: 1.0
    )

    try:
        subtitle_alignment.generate_fish_aligned_subtitle(
            str(audio), "原文", str(subtitle_dir / "subtitle.srt")
        )
    except ValueError as exc:
        assert "same task directory" in str(exc)
    else:
        raise AssertionError("outside audio path should be rejected")


def test_budget_is_ten_seconds_per_audio_minute_and_cache_is_reused(
    tmp_path, monkeypatch
):
    assert (
        subtitle_alignment.alignment_budget_seconds(60.0, AlignmentSettings())
        == 10.0
    )
    assert (
        subtitle_alignment.alignment_budget_seconds(120.0, AlignmentSettings())
        == 20.0
    )

    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(
        subtitle_alignment.voice, "get_audio_duration", lambda _: 60.0
    )
    request = Mock(
        return_value=WorkerResponse(
            tokens=(TimedToken("原文", 0.1, 59.0),), elapsed_seconds=0.3
        )
    )
    monkeypatch.setattr(subtitle_alignment.worker, "request_chunk_tokens", request)

    first = subtitle_alignment.generate_fish_aligned_subtitle(
        str(audio), "原文。", str(tmp_path / "subtitle.srt")
    )
    second = subtitle_alignment.generate_fish_aligned_subtitle(
        str(audio), "原文。", str(tmp_path / "subtitle.srt")
    )

    assert first.report.cache_hit is False
    assert second.report.cache_hit is True
    request.assert_called_once()


def _chunk(index, start, end):
    return AudioChunk(index, start, end, start, end, f"{index:x}" * 64)


def _single_chunk_result(token_text, *, precise=0.7, hybrid=0.5):
    return subtitle_alignment.align_chunked_script(
        "abcdefghij",
        ("abcdefghij",),
        (
            ChunkTranscription(
                _chunk(1, 0.0, 10.0),
                (TimedToken(token_text, 1.0, 8.0),),
            ),
        ),
        10.0,
        precise_threshold=precise,
        hybrid_threshold=hybrid,
    )


def test_chunk_quality_uses_exact_precise_and_hybrid_thresholds():
    precise = _single_chunk_result("abcdefg")
    hybrid = _single_chunk_result("abcde")
    estimated = _single_chunk_result("abcd")

    assert (
        precise.report.precise_chunks,
        precise.report.hybrid_chunks,
        precise.report.estimated_chunks,
    ) == (1, 0, 0)
    assert (
        hybrid.report.precise_chunks,
        hybrid.report.hybrid_chunks,
        hybrid.report.estimated_chunks,
    ) == (0, 1, 0)
    assert (
        estimated.report.precise_chunks,
        estimated.report.hybrid_chunks,
        estimated.report.estimated_chunks,
    ) == (0, 0, 1)


def test_failed_middle_chunk_only_estimates_its_local_range():
    captions = ("甲乙", "丙丁", "戊己")
    result = subtitle_alignment.align_chunked_script(
        "甲乙丙丁戊己",
        captions,
        (
            ChunkTranscription(_chunk(1, 0.0, 10.0), (TimedToken("甲乙", 1.0, 8.0),)),
            ChunkTranscription(_chunk(2, 10.0, 20.0), (), "asr_timeout"),
            ChunkTranscription(_chunk(3, 20.0, 30.0), (TimedToken("戊己", 21.0, 28.0),)),
        ),
        30.0,
    )

    assert [caption.text for caption in result.captions] == list(captions)
    assert [caption.source for caption in result.captions] == [
        "precise",
        "estimated",
        "precise",
    ]
    assert result.report.estimated_ranges == ((10.0, 20.0),)


def test_overlapping_chunk_tokens_are_deduplicated_monotonically():
    result = subtitle_alignment.align_chunked_script(
        "你好世界",
        ("你好", "世界"),
        (
            ChunkTranscription(
                AudioChunk(1, 0.0, 10.0, 0.0, 11.0, "a" * 64),
                (TimedToken("你好", 1.0, 4.0), TimedToken("世界", 10.2, 10.8)),
            ),
            ChunkTranscription(
                AudioChunk(2, 10.0, 20.0, 9.0, 20.0, "b" * 64),
                (TimedToken("世界", 10.2, 13.0),),
            ),
        ),
        20.0,
    )

    assert result.report.precise_chunks == 2
    assert all(
        left.end <= right.start
        for left, right in zip(result.captions, result.captions[1:])
    )


def test_chunk_alignment_recovers_globally_when_a_boundary_collapses():
    captions = ("甲乙", "丙丁", "戊己", "庚辛")
    result = subtitle_alignment.align_chunked_script(
        "甲乙丙丁戊己庚辛",
        captions,
        (
            ChunkTranscription(
                _chunk(1, 0.0, 10.0),
                (TimedToken("甲乙", 9.5, 10.3),),
            ),
            ChunkTranscription(
                _chunk(2, 10.0, 20.0),
                (
                    TimedToken("丙丁", 10.4, 12.0),
                    TimedToken("戊己", 13.0, 15.0),
                    TimedToken("庚辛", 16.0, 18.0),
                ),
            ),
        ),
        20.0,
    )

    assert result.report.estimated_chunks == 0
    assert result.captions[1].start == 10.4
    assert [caption.text for caption in result.captions] == list(captions)


def test_all_estimated_chunks_preserve_confirmed_text_and_audio_bounds():
    captions = ("确认文案一", "确认文案二")
    result = subtitle_alignment.align_chunked_script(
        "确认文案一确认文案二",
        captions,
        (
            ChunkTranscription(_chunk(1, 0.0, 10.0), (), "model_unavailable"),
            ChunkTranscription(_chunk(2, 10.0, 20.0), (), "model_unavailable"),
        ),
        20.0,
    )

    assert tuple(caption.text for caption in result.captions) == captions
    assert all(caption.source == "estimated" for caption in result.captions)
    assert result.captions[0].start == 0.0
    assert result.captions[-1].end == 20.0
    assert result.report.strategy == "hybrid_chunk_alignment"


def test_chunk_coordinator_checkpoints_each_chunk_and_reuses_raw_tokens(
    tmp_path, monkeypatch
):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"stable-audio")
    subtitle_file = tmp_path / "subtitle.srt"
    monkeypatch.setattr(subtitle_alignment.voice, "get_audio_duration", lambda _: 90.0)
    monkeypatch.setattr(
        subtitle_alignment,
        "_detect_speech_ranges",
        lambda *_args, **_kwargs: ((0.0, 90.0),),
    )
    calls = []

    def recognize(_audio, chunk, _settings, **_kwargs):
        calls.append(chunk.index)
        text = "甲乙" if chunk.index == 1 else "丙丁"
        return WorkerResponse(tokens=(TimedToken(text, chunk.start + 1, chunk.end - 1),))

    monkeypatch.setattr(subtitle_alignment.worker, "request_chunk_tokens", recognize)
    progress = []
    first = subtitle_alignment.generate_fish_aligned_subtitle(
        str(audio),
        "甲乙。丙丁。",
        str(subtitle_file),
        progress_callback=progress.append,
    )
    (tmp_path / "subtitle-alignment.json").unlink()
    calls.clear()
    second = subtitle_alignment.generate_fish_aligned_subtitle(
        str(audio),
        "甲乙。新的丙丁。",
        str(subtitle_file),
    )

    assert first.report.total_chunks == 2
    assert [item.current for item in progress[:2]] == [1, 2]
    assert progress[-1].precise == first.report.precise_chunks
    assert progress[-1].hybrid == first.report.hybrid_chunks
    assert progress[-1].estimated == first.report.estimated_chunks
    assert calls == []
    assert second.report.cache_hit is True


def test_retry_estimated_only_skips_successful_chunk_cache(tmp_path, monkeypatch):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"retry-audio")
    subtitle_file = tmp_path / "subtitle.srt"
    monkeypatch.setattr(subtitle_alignment.voice, "get_audio_duration", lambda _: 90.0)
    monkeypatch.setattr(
        subtitle_alignment,
        "_detect_speech_ranges",
        lambda *_args, **_kwargs: ((0.0, 90.0),),
    )
    attempts = []

    def recognize(_audio, chunk, _settings, **_kwargs):
        attempts.append(chunk.index)
        if chunk.index == 1:
            return WorkerResponse(
                tokens=(TimedToken("甲乙", chunk.start + 1, chunk.end - 1),)
            )
        return WorkerResponse(failure_reason="asr_timeout")

    monkeypatch.setattr(subtitle_alignment.worker, "request_chunk_tokens", recognize)
    subtitle_alignment.generate_fish_aligned_subtitle(
        str(audio), "甲乙。丙丁。", str(subtitle_file)
    )
    attempts.clear()

    subtitle_alignment.generate_fish_aligned_subtitle(
        str(audio),
        "甲乙。丙丁。",
        str(subtitle_file),
        retry_estimated_only=True,
    )

    assert attempts == [2]
