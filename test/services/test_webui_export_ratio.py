from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.config import config


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"


def _widget_by_key(elements, key):
    return next(
        item
        for item in elements
        if str(getattr(item, "key", "")) == key
        or str(getattr(item, "key", "")).startswith(f"{key}_")
    )


def test_preview_export_selects_the_final_video_ratio():
    test_app_config = dict(config.app, video_source="local")
    test_ui_config = dict(config.ui, language="zh", video_aspect_local="9:16")

    with (
        patch.object(config, "app", test_app_config),
        patch.object(config, "ui", test_ui_config),
        patch.object(config, "try_save_config", return_value=True),
    ):
        app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
        app.session_state["ui_language"] = "zh"
        app.run()

        ratio = _widget_by_key(app.selectbox, "video_aspect_export_select")
        assert tuple(option.rsplit(" ", 1)[-1] for option in ratio.options) == (
            "9:16",
            "16:9",
            "1:1",
        )
        ratio.set_value("1:1").run()

    assert [str(item.value) for item in app.exception] == []
    assert test_ui_config["video_aspect_local"] == "1:1"


def test_canvas_controls_are_rendered_before_the_workflow_tabs():
    source = WEBUI_MAIN.read_text(encoding="utf-8")
    workspace = source.split("def _render_complete_video_workspace", 1)[1].split(
        "\ndef ", 1
    )[0]
    export_controls = source.split("def _render_export_settings_controls", 1)[
        1
    ].split("\ndef ", 1)[0]

    assert workspace.index("_render_complete_video_canvas_controls(params)") < (
        workspace.index("st.tabs")
    )
    assert "_render_export_video_aspect_control(params)" not in export_controls
