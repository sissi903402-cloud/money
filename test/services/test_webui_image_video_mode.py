from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"
WORKFLOW_LABELS = {
    "ordinary": "普通视频制作",
    "storyboard": "脚本分镜制作",
    "image_video": "图生视频",
}


def _start_main(**session_state):
    """Start the top-level WebUI with a pre-existing browser session."""
    app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
    app.session_state["ui_language"] = "en"
    for key, value in session_state.items():
        app.session_state[key] = value
    return app.run()


def test_image_video_is_a_standalone_workflow_before_the_ordinary_form():
    """Image-to-video must not mount the ordinary text-to-video controls."""
    app = _start_main()
    workflow = app.radio(key="creation_workflow_mode")

    assert list(workflow.options) == [
        "普通视频制作",
        "脚本分镜制作",
        "图生视频",
    ]

    workflow.set_value("image_video").run()

    assert [str(item.value) for item in app.exception] == []
    assert app.session_state["creation_workflow_mode"] == "image_video"
    assert any(item.value == "图片转视频" for item in app.subheader)
    assert not any(
        str(getattr(item, "key", "")).startswith("video_subject")
        for item in app.text_area
    )


@pytest.mark.parametrize(
    ("legacy_mode", "expected_widget_key"),
    [
        ("普通视频制作", "video_subject"),
        ("脚本分镜制作", "sb_source"),
    ],
)
def test_legacy_chinese_workflow_session_value_still_renders(
    legacy_mode, expected_widget_key
):
    """Sessions saved before stable workflow IDs must remain usable."""
    app = _start_main(creation_workflow_mode=legacy_mode)

    assert [str(item.value) for item in app.exception] == []
    assert any(
        str(getattr(item, "key", "")).startswith(expected_widget_key)
        for item in app.get("text_area")
    )
