from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.config import config
from app.services import batch_pipeline, voice


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"


def widget(elements, key):
    return next(
        item
        for item in elements
        if str(getattr(item, "key", "")) == key
        or str(getattr(item, "key", "")).startswith(f"{key}_")
    )


def open_settings(tmp_path, *, active=0):
    voice_name = "zh-CN-XiaoxiaoNeural-Female"
    app_config = dict(
        config.app,
        data_root=str(tmp_path / "old"),
        historical_data_roots=[],
        auto_clean_completed_tasks=False,
    )
    ui_config = dict(config.ui, language="zh", voice_name=voice_name)
    patches = (
        patch.object(config, "app", app_config),
        patch.object(config, "ui", ui_config),
        patch.object(config, "try_save_config", return_value=True),
        patch.object(config, "save_config"),
        patch.object(voice, "get_all_azure_voices", return_value=[voice_name]),
        patch.object(batch_pipeline, "ensure_started"),
        patch.object(batch_pipeline, "active_batch_count", return_value=active),
    )
    for item in patches:
        item.start()
    app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
    app.session_state["ui_language"] = "zh"
    app.run()
    widget(app.button, "open_settings_dialog_button").click().run()
    return app, app_config, patches


def test_settings_show_current_path_free_space_and_auto_clean_default_off(tmp_path):
    app, app_config, patches = open_settings(tmp_path)
    try:
        assert widget(app.text_input, "data_root_path").value == str(
            (tmp_path / "old").resolve()
        )
        assert any("GB" in str(item.value) for item in app.caption)
        assert widget(app.checkbox, "auto_clean_completed_tasks").value is False
    finally:
        for item in reversed(patches):
            item.stop()


def test_saving_new_root_keeps_old_root_registered(tmp_path):
    app, app_config, patches = open_settings(tmp_path)
    try:
        new_root = tmp_path / "new"
        widget(app.text_input, "data_root_path").set_value(str(new_root)).run()
        widget(app.button, "save_data_root").click().run()
        assert not list(app.exception)
        assert app_config["data_root"] == str(new_root.resolve())
        assert str((tmp_path / "old").resolve()) in app_config[
            "historical_data_roots"
        ]
    finally:
        for item in reversed(patches):
            item.stop()


def test_root_switch_is_disabled_while_batch_runs(tmp_path):
    app, app_config, patches = open_settings(tmp_path, active=1)
    try:
        assert widget(app.button, "save_data_root").disabled is True
    finally:
        for item in reversed(patches):
            item.stop()
