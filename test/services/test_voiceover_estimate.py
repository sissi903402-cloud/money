from app.services import voiceover_estimate


def test_extract_spoken_text_ignores_titles_visual_notes_and_timecodes():
    text = """
    标题：今天一定要知道的事
    00:00-00:03 开场
    镜头1：人物走进办公室
    画面提示：城市街道，快节奏剪辑
    口播文本：今天这件事，你越早知道越好。
    分镜说明：切到手机屏幕
    口播：因为它会直接影响你的选择。
    """

    estimate = voiceover_estimate.estimate_voiceover_text(text)

    assert estimate.spoken_text == "今天这件事，你越早知道越好。因为它会直接影响你的选择。"
    assert estimate.character_count == 24


def test_estimate_counts_numbers_and_english_by_reading_units():
    estimate = voiceover_estimate.estimate_voiceover_text(
        "AI 生成 3 条 video，成功率 80%。",
        voice_rate=1.0,
    )

    assert estimate.character_count == 19
    assert estimate.min_seconds >= 3
    assert estimate.max_seconds >= estimate.min_seconds
    assert voiceover_estimate.format_voiceover_estimate(estimate).splitlines() == [
        "口播字数：约 19 字",
        f"预计口播时长：约 {estimate.min_seconds}–{estimate.max_seconds} 秒",
    ]


def test_voice_rate_shortens_estimated_duration_range():
    normal = voiceover_estimate.estimate_voiceover_text("这是一个正常语速的测试文案。", voice_rate=1.0)
    fast = voiceover_estimate.estimate_voiceover_text("这是一个正常语速的测试文案。", voice_rate=1.5)

    assert fast.max_seconds < normal.max_seconds


def test_format_uses_minutes_and_seconds_for_long_duration():
    estimate = voiceover_estimate.VoiceoverEstimate(
        spoken_text="很长的口播",
        character_count=917,
        min_seconds=282,
        max_seconds=340,
    )

    assert voiceover_estimate.format_voiceover_estimate(estimate).splitlines() == [
        "口播字数：约 917 字",
        "预计口播时长：约 4分42秒–5分40秒",
    ]


def test_format_keeps_seconds_for_short_duration():
    estimate = voiceover_estimate.VoiceoverEstimate(
        spoken_text="短口播",
        character_count=20,
        min_seconds=8,
        max_seconds=12,
    )

    assert voiceover_estimate.format_voiceover_estimate(estimate).splitlines()[1] == (
        "预计口播时长：约 8–12 秒"
    )
