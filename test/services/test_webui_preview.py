from webui import preview
import ast
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from app.models.schema import VideoAspect, VideoFitMode, VideoParams
from app.services import fast_video, fast_video_pipeline
from app.services.segment_timeline import SegmentInterval, SegmentTimeline


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"
FONT_PATH = ROOT_DIR / "resource" / "fonts" / "MicrosoftYaHeiNormal.ttc"
LOCAL_IMAGE_PATH = ROOT_DIR / "test" / "resources" / "1.png"


class NamedBytesIO(BytesIO):
    def __init__(self, payload: bytes, name: str):
        super().__init__(payload)
        self.name = name


def _png_upload(name="01-effect.png", color=(180, 40, 30)):
    output = BytesIO()
    Image.new("RGB", (640, 360), color).save(output, format="PNG")
    return NamedBytesIO(output.getvalue(), name)


def _preview_params(**overrides):
    values = {
        "video_subject": "preview",
        "video_script": "真正的字幕效果",
        "video_aspect": VideoAspect.portrait,
        "video_fit_mode": VideoFitMode.contain,
        "video_generation_mode": "balanced",
        "visual_background_mode": "black",
        "visual_position": "center",
        "subtitle_enabled": True,
        "subtitle_position": "bottom",
        "font_name": FONT_PATH.name,
        "font_size": 60,
        "text_fore_color": "#FFFFFF",
        "stroke_color": "#000000",
        "stroke_width": 2,
        "text_background_color": "#0000FF",
        "rounded_subtitle_background": True,
    }
    values.update(overrides)
    return VideoParams(**values)


def _start_complete_video_app(**session_state):
    app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
    app.session_state["ui_language"] = "zh"
    app.session_state["complete_video_entry_mode"] = "single"
    app.session_state["complete_video_mode"] = "upload"
    app.session_state["subtitle_enabled_checkbox"] = True
    for key, value in session_state.items():
        app.session_state[key] = value
    return app.run()


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, url, *, headers, params, timeout):
        self.calls.append(
            {
                "url": url,
                "headers": headers,
                "params": params,
                "timeout": timeout,
            }
        )
        return FakeResponse(self.payload)


class FakeImageResponse:
    def __init__(self, content: bytes):
        self.content = content

    def raise_for_status(self):
        return None


class FakeImageSession:
    def __init__(self, content: bytes):
        self.content = content

    def get(self, url, *, timeout):
        return FakeImageResponse(self.content)


def test_local_first_frame_preview_renders_uploaded_image_with_current_canvas():
    result = preview.render_local_first_frame_preview(
        uploaded_files=[_png_upload()],
        persisted_materials=[],
        params=_preview_params(subtitle_enabled=False),
        subtitle_text="",
        font_path=str(FONT_PATH),
    )

    rendered = Image.open(BytesIO(result["image_bytes"]))

    assert result["source_name"] == "01-effect.png"
    assert rendered.size == (270, 480)
    assert rendered.getpixel((135, 0)) == (0, 0, 0)
    assert rendered.getpixel((135, 240)) == (180, 40, 30)


def test_local_first_frame_preview_reopens_persisted_material(tmp_path):
    material_path = tmp_path / "02-saved.png"
    material_path.write_bytes(_png_upload().getvalue())

    result = preview.render_local_first_frame_preview(
        uploaded_files=[],
        persisted_materials=[{"provider": "local", "url": str(material_path)}],
        params=_preview_params(subtitle_enabled=False),
        subtitle_text="",
        font_path=str(FONT_PATH),
    )

    assert result["source_name"] == "02-saved.png"
    assert Image.open(BytesIO(result["image_bytes"])).size == (270, 480)


def test_local_first_frame_preview_draws_configured_subtitle_style():
    upload = _png_upload(color=(60, 60, 60))
    without_subtitle = preview.render_local_first_frame_preview(
        uploaded_files=[upload],
        persisted_materials=[],
        params=_preview_params(subtitle_enabled=False),
        subtitle_text="",
        font_path=str(FONT_PATH),
    )
    upload.seek(0)
    with_subtitle = preview.render_local_first_frame_preview(
        uploaded_files=[upload],
        persisted_materials=[],
        params=_preview_params(),
        subtitle_text="真正的字幕效果",
        font_path=str(FONT_PATH),
    )

    baseline = np.asarray(Image.open(BytesIO(without_subtitle["image_bytes"])))
    rendered = np.asarray(Image.open(BytesIO(with_subtitle["image_bytes"])))
    bottom_third = rendered[320:, :, :]

    assert np.count_nonzero(rendered != baseline) > 500
    blue_background_pixels = bottom_third[:, :, 2].astype(int) > (
        bottom_third[:, :, 0].astype(int) + 30
    )
    assert np.count_nonzero(blue_background_pixels) > 100


def test_balanced_first_frame_preview_preserves_final_canvas_subtitle_scale():
    text = "所以别总觉得告别是老了以后的事"
    params = _preview_params(
        rounded_subtitle_background=False,
        subtitle_position="custom",
        custom_position=82,
    )
    upload = _png_upload(color=(60, 60, 60))
    actual = preview.render_local_first_frame_preview(
        uploaded_files=[upload],
        persisted_materials=[],
        params=params,
        subtitle_text=text,
        font_path=str(FONT_PATH),
    )
    upload.seek(0)
    baseline = preview.render_local_first_frame_preview(
        uploaded_files=[upload],
        persisted_materials=[],
        params=_preview_params(subtitle_enabled=False),
        subtitle_text="",
        font_path=str(FONT_PATH),
    )
    style = fast_video_pipeline._subtitle_style(params, canvas_height=1920)
    expected = fast_video.render_subtitle_preview_frame(
        baseline["image_bytes"], text, style
    )

    assert actual["subtitle_renderer"] == "balanced"
    assert actual["image_bytes"] == expected

    baseline_pixels = np.asarray(Image.open(BytesIO(baseline["image_bytes"])))
    actual_pixels = np.asarray(Image.open(BytesIO(actual["image_bytes"])))
    changed_rows = np.flatnonzero(np.any(actual_pixels != baseline_pixels, axis=(1, 2)))
    assert changed_rows[-1] - changed_rows[0] < 100


def test_balanced_rounded_first_frame_preview_matches_final_renderer():
    text = "圆角半透明字幕背景"
    params = _preview_params(rounded_subtitle_background=True)
    upload = _png_upload(color=(60, 60, 60))
    actual = preview.render_local_first_frame_preview(
        uploaded_files=[upload],
        persisted_materials=[],
        params=params,
        subtitle_text=text,
        font_path=str(FONT_PATH),
    )
    upload.seek(0)
    baseline = preview.render_local_first_frame_preview(
        uploaded_files=[upload],
        persisted_materials=[],
        params=_preview_params(subtitle_enabled=False),
        subtitle_text="",
        font_path=str(FONT_PATH),
    )
    style = fast_video_pipeline._subtitle_style(params, canvas_height=1920)
    expected = fast_video.render_subtitle_preview_frame(
        baseline["image_bytes"], text, style
    )

    assert actual["subtitle_renderer"] == "balanced"
    assert actual["image_bytes"] == expected


@pytest.mark.parametrize("text", ["圆角字幕", "圆角字幕\n第二行文字"])
def test_balanced_rounded_text_scale_matches_compatibility_renderer(text):
    params = _preview_params(
        rounded_subtitle_background=True,
        stroke_width=0,
    )
    source = Image.new("RGB", (270, 480), (60, 60, 60))
    compatibility = preview._draw_subtitle_preview(
        source, params, text, str(FONT_PATH)
    )
    source_bytes = BytesIO()
    source.save(source_bytes, format="PNG")
    balanced = Image.open(
        BytesIO(
            fast_video.render_subtitle_preview_frame(
                source_bytes.getvalue(),
                text,
                fast_video_pipeline._subtitle_style(params, canvas_height=1920),
            )
        )
    ).convert("RGB")

    def white_bounds(image):
        points = []
        for y in range(image.height):
            for x in range(image.width):
                red, green, blue = image.getpixel((x, y))[:3]
                if min(red, green, blue) > 190 and max(red, green, blue) - min(
                    red, green, blue
                ) < 25:
                    points.append((x, y))
        return (
            min(x for x, _ in points),
            min(y for _, y in points),
            max(x for x, _ in points),
            max(y for _, y in points),
        )

    expected = white_bounds(compatibility)
    actual = white_bounds(balanced)
    assert abs((actual[2] - actual[0]) - (expected[2] - expected[0])) <= 3
    assert abs((actual[3] - actual[1]) - (expected[3] - expected[1])) <= 3


def test_remote_first_frame_preview_renders_downloaded_pexels_thumbnail():
    upload = _png_upload(color=(30, 80, 120))

    result = preview.render_remote_first_frame_preview(
        image_url="https://images.example.test/preview.png",
        source_name="Pexels 预览",
        params=_preview_params(rounded_subtitle_background=False),
        subtitle_text="批量任务字幕",
        font_path=str(FONT_PATH),
        session=FakeImageSession(upload.getvalue()),
    )

    assert result["source_name"] == "Pexels 预览"
    assert result["subtitle_renderer"] == "balanced"
    assert Image.open(BytesIO(result["image_bytes"])).size == (270, 480)


def test_uploaded_voiceover_txt_populates_the_editable_script_box():
    app = _start_complete_video_app()

    app.file_uploader(key="complete_video_script_file").upload(
        "voiceover.txt",
        "上传以后直接进入口播文案框。".encode("utf-8"),
        "text/plain",
    ).run()

    assert app.text_area(key="video_script").value == "上传以后直接进入口播文案框。"


def test_preview_strategy_prefers_local_materials_for_upload_and_mixed_modes():
    assert preview.select_first_frame_preview_strategy(
        mode="upload", video_source="local", has_local_materials=True
    ) == "local"
    assert preview.select_first_frame_preview_strategy(
        mode="mixed", video_source="pexels", has_local_materials=True
    ) == "local"
    assert preview.select_first_frame_preview_strategy(
        mode="mixed", video_source="pexels_image", has_local_materials=False
    ) == "pexels_image"


def test_subtitle_style_preview_changes_when_current_font_color_changes():
    white_preview = preview.render_subtitle_style_preview(
        params=_preview_params(
            text_fore_color="#FFFFFF",
            text_background_color=False,
        ),
        subtitle_text="字幕效果预览",
        font_path=str(FONT_PATH),
    )
    red_preview = preview.render_subtitle_style_preview(
        params=_preview_params(
            text_fore_color="#FF0000",
            text_background_color=False,
        ),
        subtitle_text="字幕效果预览",
        font_path=str(FONT_PATH),
    )

    white_pixels = np.asarray(Image.open(BytesIO(white_preview)))
    red_pixels = np.asarray(Image.open(BytesIO(red_preview)))

    assert white_pixels.shape == (480, 270, 3)
    assert np.count_nonzero(white_pixels != red_pixels) > 100


@pytest.mark.parametrize(
    "background,rounded,font_path",
    [
        ("#0000FF", True, FONT_PATH),
        (False, True, Path("missing-font-file.ttf")),
    ],
)
def test_balanced_subtitle_style_preview_matches_final_renderer(
    background, rounded, font_path
):
    text = "圆角半透明字幕背景"
    params = _preview_params(
        video_generation_mode="balanced",
        text_background_color=background,
        rounded_subtitle_background=rounded,
        font_name=font_path.name,
    )
    source = BytesIO()
    Image.new("RGB", (270, 480), "#30343B").save(source, format="PNG")
    style = fast_video_pipeline._subtitle_style(params, canvas_height=1920)
    expected = fast_video.render_subtitle_preview_frame(
        source.getvalue(), text, style
    )

    actual = preview.render_subtitle_style_preview(
        params=params,
        subtitle_text=text,
        font_path=str(font_path),
    )

    assert actual == expected


def test_subtitle_style_preview_signature_changes_with_generation_mode_and_style():
    text = "字幕效果预览"
    cases = [
        _preview_params(video_generation_mode="balanced"),
        _preview_params(video_generation_mode="compatibility"),
        _preview_params(rounded_subtitle_background=False),
        _preview_params(text_background_color="#123456"),
        _preview_params(font_name="MicrosoftYaHeiBold.ttc"),
        _preview_params(subtitle_position="top"),
    ]

    signatures = {
        preview.subtitle_style_preview_signature(params, text)
        for params in cases
    }

    assert len(signatures) == len(cases)


def test_subtitle_preview_wrap_is_limited_to_two_lines():
    wrapped = preview.wrap_subtitle_preview_text(
        "这是一个非常非常长的字幕内容需要限制成两行方便预览",
        font_path=str(FONT_PATH),
        font_size=36,
        max_width=90,
        max_lines=2,
    )

    lines = wrapped.splitlines()
    assert len(lines) == 2
    assert lines[-1].endswith("…")


def test_timeline_preview_points_select_start_middle_and_end_segments():
    segments = tuple(
        SegmentInterval(
            index=index,
            title=f"镜头{index}",
            text=f"第{index}段",
            start=float(index - 1),
            end=float(index),
            caption_indexes=(index,),
        )
        for index in range(1, 6)
    )
    timeline = SegmentTimeline(
        version=1,
        audio_sha256="audio",
        script_sha256="script",
        audio_duration=5.0,
        alignment_strategy="asr_forced_alignment",
        coverage=1.0,
        segments=segments,
        captions=(),
    )

    points = preview.timeline_preview_points(timeline)

    assert [item["position"] for item in points] == ["start", "middle", "end"]
    assert [item["segment_index"] for item in points] == [1, 3, 5]
    assert [item["timestamp"] for item in points] == [0.0, 2.0, 4.0]


def test_upload_mode_first_frame_button_completes_preview_check():
    app = _start_complete_video_app()
    app.file_uploader(key="local_video_materials_uploader").upload(
        LOCAL_IMAGE_PATH.name,
        LOCAL_IMAGE_PATH.read_bytes(),
        "image/png",
    ).run()

    app.button(key="preview_effect_frames_button").click().run()

    assert app.session_state["complete_video_preview_ready"] is True
    assert app.session_state["local_effect_preview"]["source_name"] == "1.png"
    assert not any(
        "效果预览第一版先支持 Pexels" in str(item.value)
        for item in app.warning
    )


def test_saved_local_material_is_visually_previewed_after_rerun():
    app = _start_complete_video_app(
        local_video_materials=[
            {"provider": "local", "url": str(LOCAL_IMAGE_PATH), "duration": 0}
        ]
    )

    assert any(
        "1. 1.png" in getattr(item, "captions", [])
        for item in app.image
    )


def test_subtitle_settings_show_visual_style_preview():
    app = _start_complete_video_app()
    app.text_area(key="video_script").set_value("字幕效果预览").run()

    assert any(
        "字幕效果预览" in getattr(item, "captions", [])
        for item in app.image
    )


def test_subtitle_settings_offer_font_upload_and_explicit_preview_refresh():
    app = _start_complete_video_app()

    assert "subtitle_font_uploader" in {item.key for item in app.file_uploader}
    assert "refresh_subtitle_preview_button" in {item.key for item in app.button}

    app.button(key="refresh_subtitle_preview_button").click().run()

    assert app.session_state["subtitle_preview_applied"] is True
    assert any("预览已更新" in str(item.value) for item in app.success)


def test_single_task_balanced_mode_is_applied_before_subtitle_preview():
    app = _start_complete_video_app(
        video_generation_mode_single_select_zh="balanced"
    )
    app.text_area(key="video_script").set_value("字幕效果预览").run()
    app.button(key="refresh_subtitle_preview_button").click().run()
    state = app.session_state.filtered_state
    params = VideoParams(
        video_subject="preview",
        video_generation_mode="balanced",
        subtitle_enabled=True,
        video_aspect=state["video_aspect_export_select_zh"],
        font_name=state["font_name_select_zh"],
        font_size=state["font_size_slider"],
        subtitle_position=state["subtitle_position_select_zh"],
        custom_position=state.get("custom_position_input", 70),
        text_fore_color=state["font_color_picker"],
        stroke_color=state["stroke_color_picker"],
        stroke_width=state["stroke_width_slider"],
        text_background_color=(
            state["subtitle_background_color_picker"]
            if state["subtitle_background_enabled_checkbox"]
            else False
        ),
        rounded_subtitle_background=bool(
            state["rounded_subtitle_background_checkbox"]
            and state["subtitle_background_enabled_checkbox"]
        ),
    )

    expected = preview.subtitle_style_preview_signature(
        params, "字幕效果预览"
    )

    assert app.session_state["subtitle_preview_signature"] == expected

    app.selectbox(
        key="video_generation_mode_single_select_zh"
    ).set_value("compatibility").run()

    assert any(
        "字幕设置已变化" in str(item.value) for item in app.info
    )


def test_short_subtitle_settings_do_not_render_the_entire_script_as_code():
    app = _start_complete_video_app()
    app.text_area(key="video_script").set_value(
        "第一句很长的文案。第二句也很长。第三句继续很长。"
    ).run()
    app.checkbox(key="short_voiceover_subtitles_checkbox").check().run()

    assert "短字幕预览" not in {item.label for item in app.expander}


def test_material_segment_board_is_collapsed_and_has_row_limit_control():
    app = _start_complete_video_app()
    app.file_uploader(key="local_video_materials_uploader").upload(
        LOCAL_IMAGE_PATH.name,
        LOCAL_IMAGE_PATH.read_bytes(),
        "image/png",
    ).run()

    board = next(item for item in app.expander if "分段素材表" in item.label)
    assert board.proto.expanded is False
    assert "material_segment_row_limit" in {item.key for item in app.selectbox}


def test_build_preview_query_prefers_first_keyword():
    query = preview.build_preview_query(
        video_terms="red bean tea, office wellness",
        video_subject="fallback subject",
        video_script="fallback script",
    )

    assert query == "red bean tea"


def test_effect_preview_cards_are_inside_collapsed_expander():
    tree = ast.parse(WEBUI_MAIN.read_text(encoding="utf-8"))
    render_preview_cards = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_render_preview_cards"
    )

    expander_calls = [
        node
        for node in ast.walk(render_preview_cards)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "expander"
    ]

    assert expander_calls, "_render_preview_cards should render previews in an expander"
    assert any(
        keyword.arg == "expanded"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is False
        for call in expander_calls
        for keyword in call.keywords
    )


def test_pexels_effect_preview_uses_the_final_subtitle_frame_renderer():
    source = WEBUI_MAIN.read_text(encoding="utf-8")
    render_controls = source.split("def _render_effect_preview_controls", 1)[
        1
    ].split("\ndef ", 1)[0]

    assert "render_remote_first_frame_preview" in render_controls


def test_local_material_preview_is_collapsed_before_export():
    tree = ast.parse(WEBUI_MAIN.read_text(encoding="utf-8"))
    render_preview = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_render_local_material_preview"
    )

    expander_calls = [
        node
        for node in ast.walk(render_preview)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "expander"
    ]

    assert expander_calls
    assert any(
        keyword.arg == "expanded"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is True
        for call in expander_calls
        for keyword in call.keywords
    )


def test_build_preview_query_falls_back_to_script_words():
    query = preview.build_preview_query(
        video_terms="",
        video_subject="",
        video_script="red bean barley tea helps busy office workers feel light",
    )

    assert query == "red bean barley tea helps busy office"


def test_fetch_pexels_preview_items_sends_auth_and_normalizes_cards():
    session = FakeSession(
        {
            "videos": [
                {
                    "id": 123,
                    "url": "https://www.pexels.com/video/123/",
                    "image": "https://images.pexels.com/videos/123/fallback.jpeg",
                    "duration": 12,
                    "user": {"name": "Creator"},
                    "video_pictures": [
                        {"picture": ""},
                        {"picture": "https://images.pexels.com/videos/123/frame.jpeg"},
                    ],
                }
            ]
        }
    )

    cards = preview.fetch_pexels_preview_items(
        "tea",
        api_key="secret-key",
        orientation="portrait",
        limit=4,
        session=session,
    )

    assert session.calls == [
        {
            "url": "https://api.pexels.com/videos/search",
            "headers": {"Authorization": "secret-key"},
            "params": {"query": "tea", "orientation": "portrait", "per_page": 4},
            "timeout": 15,
        }
    ]
    assert cards == [
        {
            "id": "123",
            "image_url": "https://images.pexels.com/videos/123/frame.jpeg",
            "page_url": "https://www.pexels.com/video/123/",
            "duration": 12,
            "creator": "Creator",
        }
    ]


def test_fetch_pexels_preview_items_supports_square_orientation():
    session = FakeSession({"videos": []})

    preview.fetch_pexels_preview_items(
        "office",
        api_key="secret-key",
        orientation="square",
        limit=2,
        session=session,
    )

    assert session.calls[0]["params"] == {
        "query": "office",
        "orientation": "square",
        "per_page": 2,
    }


def test_fetch_pexels_image_preview_items_sends_auth_and_normalizes_cards():
    session = FakeSession(
        {
            "photos": [
                {
                    "id": 456,
                    "url": "https://www.pexels.com/photo/456/",
                    "src": {
                        "medium": "https://images.pexels.com/photos/456/medium.jpeg",
                        "large": "https://images.pexels.com/photos/456/large.jpeg",
                    },
                    "photographer": "Photo Creator",
                }
            ]
        }
    )

    cards = preview.fetch_pexels_image_preview_items(
        "office",
        api_key="secret-key",
        orientation="portrait",
        limit=3,
        session=session,
    )

    assert session.calls == [
        {
            "url": "https://api.pexels.com/v1/search",
            "headers": {"Authorization": "secret-key"},
            "params": {"query": "office", "orientation": "portrait", "per_page": 3},
            "timeout": 15,
        }
    ]
    assert cards == [
        {
            "id": "456",
            "image_url": "https://images.pexels.com/photos/456/large.jpeg",
            "page_url": "https://www.pexels.com/photo/456/",
            "duration": None,
            "creator": "Photo Creator",
        }
    ]


def test_fetch_pexels_image_preview_items_supports_square_orientation():
    session = FakeSession({"photos": []})

    preview.fetch_pexels_image_preview_items(
        "office",
        api_key="secret-key",
        orientation="square",
        limit=2,
        session=session,
    )

    assert session.calls[0]["params"] == {
        "query": "office",
        "orientation": "square",
        "per_page": 2,
    }
