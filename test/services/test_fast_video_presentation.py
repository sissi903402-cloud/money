from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageChops

from app.models.schema import VideoParams
from app.services import fast_video, fast_video_pipeline, task


ROOT_DIR = Path(__file__).parent.parent.parent
FONT_DIR = ROOT_DIR / "resource" / "fonts"


def _render_font_sample(font_name):
    source = BytesIO()
    Image.new("RGB", (540, 960), "#333333").save(source, format="PNG")
    rendered = fast_video.render_subtitle_preview_frame(
        source.getvalue(),
        "字体选择验证 ABC",
        fast_video.SubtitleStyle(
            font_file=str(FONT_DIR / font_name),
            font_size=60,
            color="#FFFF00",
            stroke_width=0,
            canvas_height=1920,
        ),
    )
    return Image.open(BytesIO(rendered)).convert("RGB")


def test_plain_subtitle_background_uses_the_selected_opaque_color():
    style = fast_video.SubtitleStyle(background="#123456")

    subtitle_filter = fast_video._subtitle_filter("captions.srt", style)

    assert "BorderStyle=3" in subtitle_filter
    assert "BackColour=&H00563412" in subtitle_filter


def test_plain_subtitle_background_keeps_visible_padding_when_text_stroke_is_zero():
    style = fast_video.SubtitleStyle(background="#000000", stroke_width=0)

    subtitle_filter = fast_video._subtitle_filter("captions.srt", style)

    assert "BorderStyle=3" in subtitle_filter
    assert "Outline=4" in subtitle_filter


def test_no_subtitle_background_keeps_text_and_outline_only():
    style = fast_video.SubtitleStyle(
        color="#ABCDEF",
        background="",
        stroke_color="#102030",
        stroke_width=3.0,
    )

    subtitle_filter = fast_video._subtitle_filter("captions.srt", style)

    assert "PrimaryColour=&H00EFCDAB" in subtitle_filter
    assert "OutlineColour=&H00302010" in subtitle_filter
    assert "BorderStyle=1" in subtitle_filter
    assert "BackColour=" not in subtitle_filter


def test_balanced_subtitles_preserve_the_configured_style_and_position():
    params = VideoParams(
        video_subject="测试",
        font_name="",
        font_size=72,
        text_fore_color="#ABCDEF",
        text_background_color="#123456",
        stroke_color="#102030",
        stroke_width=3.0,
        subtitle_position="custom",
        custom_position=37.5,
    )

    style = fast_video_pipeline._subtitle_style(params, canvas_height=1920)

    assert style.font_size == 72
    assert style.color == "#ABCDEF"
    assert style.background == "#123456"
    assert style.stroke_color == "#102030"
    assert style.stroke_width == 3.0
    assert style.position == "custom"
    assert style.custom_position == 37.5


def test_balanced_renderer_uses_the_selected_font_family():
    yahei = _render_font_sample("MicrosoftYaHeiNormal.ttc")
    heiti = _render_font_sample("STHeitiMedium.ttc")

    assert ImageChops.difference(yahei, heiti).getbbox() is not None


def test_balanced_renderer_preserves_the_selected_bold_face():
    regular = _render_font_sample("MicrosoftYaHeiNormal.ttc")
    bold = _render_font_sample("MicrosoftYaHeiBold.ttc")

    assert ImageChops.difference(regular, bold).getbbox() is not None


def test_rounded_subtitle_background_is_eligible_for_balanced_rendering():
    params = VideoParams(
        video_subject="测试",
        video_source="local",
        video_generation_mode="balanced",
        subtitle_enabled=True,
        text_background_color="#000000",
        rounded_subtitle_background=True,
        video_transition_mode=None,
        video_clip_speed=1.0,
        video_count=1,
    )
    timeline = SimpleNamespace(
        alignment_strategy="asr_forced_alignment",
        segments=[SimpleNamespace(start=0.0, end=2.0)],
    )

    eligible, reason = task.is_balanced_pipeline_eligible(
        params, ["shot.png"], timeline
    )

    assert eligible is True
    assert reason == "eligible"


def test_balanced_style_carries_rounded_background_setting():
    params = VideoParams(
        video_subject="测试",
        text_background_color="#123456",
        rounded_subtitle_background=True,
    )

    style = fast_video_pipeline._subtitle_style(params, canvas_height=1920)

    assert style.rounded_background is True
    assert style.canvas_width == 1080


def test_balanced_rounded_preview_has_transparent_corners_and_translucent_fill():
    source = BytesIO()
    Image.new("RGB", (540, 960), (60, 60, 60)).save(source, format="PNG")
    rendered = fast_video.render_subtitle_preview_frame(
        source.getvalue(),
        "圆角字幕",
        fast_video.SubtitleStyle(
            font_file=str(FONT_DIR / "MicrosoftYaHeiBold.ttc"),
            font_size=60,
            color="#FFFFFF",
            background="#0000FF",
            rounded_background=True,
            stroke_width=0,
            canvas_width=1080,
            canvas_height=1920,
        ),
    )
    pixels = Image.open(BytesIO(rendered)).convert("RGB")
    blue_mask = []
    for y in range(pixels.height):
        for x in range(pixels.width):
            red, green, blue = pixels.getpixel((x, y))
            if blue > red + 35 and blue > green + 35:
                blue_mask.append((x, y, blue))

    assert blue_mask
    xs = [item[0] for item in blue_mask]
    ys = [item[1] for item in blue_mask]
    left, top, bottom = min(xs), min(ys), max(ys)
    corner = pixels.getpixel((left, top))
    middle_edge = pixels.getpixel((left, (top + bottom) // 2))
    assert corner == (60, 60, 60)
    assert middle_edge[2] > middle_edge[0] + 35
    assert max(item[2] for item in blue_mask) < 250


def test_balanced_rounded_preview_keeps_fallback_text_inside_background():
    source = BytesIO()
    Image.new("RGB", (540, 960), (60, 60, 60)).save(source, format="PNG")
    rendered = fast_video.render_subtitle_preview_frame(
        source.getvalue(),
        "圆角字幕",
        fast_video.SubtitleStyle(
            font_file="missing-font-file.ttf",
            font_size=60,
            color="#FFFFFF",
            background="#0000FF",
            rounded_background=True,
            stroke_width=0,
            canvas_width=1080,
            canvas_height=1920,
        ),
    )
    pixels = Image.open(BytesIO(rendered)).convert("RGB")
    blue_points = []
    white_points = []
    for y in range(pixels.height):
        for x in range(pixels.width):
            red, green, blue = pixels.getpixel((x, y))
            if blue > red + 30 and blue > green + 30:
                blue_points.append((x, y))
            if min(red, green, blue) > 190 and max(red, green, blue) - min(red, green, blue) < 25:
                white_points.append((x, y))

    assert blue_points and white_points
    background_bounds = (
        min(x for x, _ in blue_points),
        min(y for _, y in blue_points),
        max(x for x, _ in blue_points),
        max(y for _, y in blue_points),
    )
    text_bounds = (
        min(x for x, _ in white_points),
        min(y for _, y in white_points),
        max(x for x, _ in white_points),
        max(y for _, y in white_points),
    )
    assert background_bounds[0] < text_bounds[0] < text_bounds[2] < background_bounds[2]
    assert background_bounds[1] < text_bounds[1] < text_bounds[3] < background_bounds[3]


@pytest.mark.parametrize(
    "subtitle_text",
    [
        "not an srt file",
        "1\n00:00:02,000 --> 00:00:01,000\n倒序时间\n",
    ],
)
def test_rounded_subtitle_rejects_invalid_cues(tmp_path, subtitle_text):
    subtitle_file = tmp_path / "invalid.srt"
    subtitle_file.write_text(subtitle_text, encoding="utf-8")

    with pytest.raises(fast_video.FastVideoEncodeError) as raised:
        fast_video._rounded_subtitle_ass(
            str(subtitle_file),
            str(tmp_path / "rounded.ass"),
            fast_video.SubtitleStyle(background="#000000", rounded_background=True),
        )

    assert raised.value.reason_code == "rounded_subtitle_invalid"


def test_rounded_subtitle_wraps_english_at_word_boundaries():
    style = fast_video.SubtitleStyle(
        font_file=str(FONT_DIR / "MicrosoftYaHeiBold.ttc"),
        font_size=60,
        canvas_width=500,
    )

    wrapped = fast_video._wrap_subtitle_text("descenders are visible", style)

    assert wrapped == "descenders\nare visible"


def test_rounded_subtitle_normalizes_markup_and_literal_ass_escapes():
    normalized = fast_video._normalize_subtitle_text(
        r"<i>A\NB</i> &amp; <b>C</b>"
    )
    encoded = fast_video._ass_text(normalized)

    assert normalized == r"A\NB & C"
    assert r"\N" not in encoded
    assert "<i>" not in encoded


def test_rounded_subtitle_preparation_failure_is_typed_and_cleans_partial_file(
    tmp_path, monkeypatch
):
    media = fast_video.MediaInfo(
        codec="h264",
        width=270,
        height=480,
        fps=10,
        duration=1,
        pixel_format="yuv420p",
        time_base="1/90000",
    )
    monkeypatch.setattr(fast_video, "probe_media", lambda path: media)

    def fail_after_partial_write(subtitle_file, output_file, style):
        Path(output_file).write_text("partial", encoding="utf-8")
        raise OSError("disk write failed")

    monkeypatch.setattr(fast_video, "_rounded_subtitle_ass", fail_after_partial_write)

    with pytest.raises(fast_video.FastVideoEncodeError) as raised:
        fast_video.compose_final_video(
            str(tmp_path / "source.mp4"),
            str(tmp_path / "voice.wav"),
            str(tmp_path / "captions.srt"),
            str(tmp_path / "final.mp4"),
            style=fast_video.SubtitleStyle(
                background="#000000", rounded_background=True
            ),
            codec="libx264",
            voice_volume=1,
        )

    assert raised.value.reason_code == "rounded_subtitle_prepare_failed"
    assert not list(tmp_path.glob("*.rounded.ass"))


def test_balanced_final_video_renders_rounded_background(tmp_path):
    ffmpeg = fast_video.utils.get_ffmpeg_binary()
    video_file = tmp_path / "source.mp4"
    audio_file = tmp_path / "voice.wav"
    subtitle_file = tmp_path / "captions.srt"
    output_file = tmp_path / "final.mp4"
    frame_file = tmp_path / "frame.png"
    commands = [
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#3c3c3c:s=270x480:r=10:d=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            "90000",
            str(video_file),
        ],
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            str(audio_file),
        ],
    ]
    for command in commands:
        result = fast_video._run(command, timeout=30)
        assert result.returncode == 0, result.stderr
    subtitle_file.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n圆角字幕\n",
        encoding="utf-8",
    )

    fast_video.compose_final_video(
        str(video_file),
        str(audio_file),
        str(subtitle_file),
        str(output_file),
        style=fast_video.SubtitleStyle(
            font_file=str(FONT_DIR / "MicrosoftYaHeiBold.ttc"),
            font_size=30,
            color="#FFFFFF",
            background="#0000FF",
            rounded_background=True,
            stroke_width=0,
            canvas_width=270,
            canvas_height=480,
        ),
        codec="libx264",
        voice_volume=1,
    )
    extracted = fast_video._run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            "0.5",
            "-i",
            str(output_file),
            "-frames:v",
            "1",
            str(frame_file),
        ],
        timeout=30,
    )

    assert extracted.returncode == 0, extracted.stderr
    pixels = Image.open(frame_file).convert("RGB")
    assert any(
        blue > red + 25 and blue > green + 25
        for red, green, blue in pixels.getdata()
    )
    assert not list(tmp_path.glob("*.rounded.ass"))


def test_image_segment_normalizes_full_range_jpeg_to_yuv420p(tmp_path):
    source_file = tmp_path / "full-range.jpg"
    output_file = tmp_path / "segment.mp4"
    Image.new("RGB", (90, 160), "#9c6438").save(source_file, format="JPEG")
    spec = fast_video.SegmentRenderSpec(
        source_path=str(source_file),
        duration=0.5,
        width=270,
        height=480,
        fps=10,
        fit_mode="contain",
        background_mode="black",
        position="center",
        motion="zoom_in",
        zoom_strength="maximum",
        codec="libx264",
    )

    artifact = fast_video.render_image_segment(spec, str(output_file))

    assert artifact.media.pixel_format == "yuv420p"
    assert output_file.is_file()


def test_image_zoom_is_centered_and_spans_the_whole_shot():
    spec = fast_video.SegmentRenderSpec(
        source_path="shot.png",
        duration=10.0,
        width=1080,
        height=1920,
        fps=30,
        motion="zoom_in",
        zoom_strength="noticeable",
    )

    video_filter = fast_video._video_filter(spec)

    assert "scale=3240:5760:flags=lanczos" in video_filter
    assert "0.1" in video_filter
    assert "if(lt(on\\,9)" in video_filter
    assert "x='(iw-iw/zoom)/2'" in video_filter
    assert "y='(ih-ih/zoom)/2'" in video_filter
    assert "random" not in video_filter


def test_contain_zoom_stays_inside_the_original_arbitrary_aspect_viewport():
    spec = fast_video.SegmentRenderSpec(
        source_path="shot.png",
        duration=10.0,
        width=1080,
        height=1920,
        fps=30,
        fit_mode="contain",
        background_mode="black",
        position="center",
        motion="zoom_in",
        zoom_strength="noticeable",
    )

    video_filter = fast_video._video_filter(
        spec,
        source_width=1500,
        source_height=1000,
    )

    # 3:2 is only a fixture: the renderer must derive and preserve whatever
    # viewport the source ratio produces.  Here that viewport is 1080x720,
    # centered at y=600 on a 1080x1920 canvas.
    assert "s=1080x720" in video_filter
    assert "overlay=x=0:y=600" in video_filter
    assert "s=1080x1920" not in video_filter


def test_contain_viewport_is_derived_for_square_and_portrait_sources():
    spec = fast_video.SegmentRenderSpec(
        source_path="shot.png",
        duration=5.0,
        width=1080,
        height=1920,
        fit_mode="contain",
        position="center",
    )

    assert fast_video._fit_viewport(spec, 1000, 1000) == (0, 420, 1080, 1080)
    assert fast_video._fit_viewport(spec, 1000, 1500) == (0, 150, 1080, 1620)


def test_zoom_strength_presets_have_exact_visible_end_scales():
    noticeable_spec = fast_video.SegmentRenderSpec(
        source_path="shot.png",
        duration=3.0,
        width=1080,
        height=1920,
        fps=30,
        motion="zoom_in",
        zoom_strength="noticeable",
    )
    strong_spec = fast_video.SegmentRenderSpec(
        source_path="shot.png",
        duration=3.0,
        width=1080,
        height=1920,
        fps=30,
        motion="zoom_in",
        zoom_strength="strong",
    )
    maximum_spec = fast_video.SegmentRenderSpec(
        source_path="shot.png",
        duration=3.0,
        width=1080,
        height=1920,
        fps=30,
        motion="zoom_in",
        zoom_strength="maximum",
    )

    noticeable_filter = fast_video._video_filter(noticeable_spec)
    strong_filter = fast_video._video_filter(strong_spec)
    maximum_filter = fast_video._video_filter(maximum_spec)

    assert "1+0.1*" in noticeable_filter
    assert "1+0.15*" in strong_filter
    assert "1+0.2*" in maximum_filter


def test_zoom_uses_short_startup_ramp_then_keeps_moving_into_the_cut():
    spec = fast_video.SegmentRenderSpec(
        source_path="shot.png",
        duration=1.0,
        width=1080,
        height=1920,
        fps=30,
        motion="zoom_in",
        zoom_strength="noticeable",
    )

    video_filter = fast_video._video_filter(spec)

    assert "zoompan=" in video_filter
    assert "1+0.1*" in video_filter
    assert "if(lt(on\\,9)" in video_filter
    assert "3-2*" not in video_filter


def test_custom_subtitle_below_center_is_anchored_from_the_bottom():
    style = fast_video.SubtitleStyle(
        position="custom",
        custom_position=82,
        canvas_height=1920,
    )

    subtitle_filter = fast_video._subtitle_filter("captions.srt", style)

    assert "Alignment=2" in subtitle_filter
    assert "MarginV=52" in subtitle_filter


def test_custom_subtitle_above_center_is_anchored_from_the_top():
    style = fast_video.SubtitleStyle(
        position="custom",
        custom_position=18,
        canvas_height=1920,
    )

    subtitle_filter = fast_video._subtitle_filter("captions.srt", style)

    assert "Alignment=8" in subtitle_filter
    assert "MarginV=52" in subtitle_filter


def test_balanced_pipeline_version_invalidates_old_motion_segments():
    assert fast_video.PIPELINE_VERSION == "balanced-v6"
