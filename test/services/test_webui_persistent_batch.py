from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.config import config
from app.models.schema import VideoParams
from app.services import batch_pipeline, voice
from webui.batch_workspace import BatchDraftTask, UploadPayload, build_draft_task


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"


def _widget_by_key(elements, key):
    return next(
        item
        for item in elements
        if str(getattr(item, "key", "")) == key
        or str(getattr(item, "key", "")).startswith(f"{key}_")
    )


def test_form_adapter_accepts_plain_values_without_streamlit_state():
    draft = build_draft_task(
        index=1,
        params=VideoParams(video_subject="demo", video_script="hello"),
        segments=[{"index": 1, "title": "one", "text": "hello"}],
        uploads=[{"name": "1.png", "content": b"png"}],
        match_strategy="filename_order",
    )

    assert isinstance(draft, BatchDraftTask)
    assert draft.segments[0].text == "hello"
    assert draft.uploads == (UploadPayload(name="1.png", content=b"png"),)


def test_batch_workspace_offers_durable_actions_and_incomplete_decision(tmp_path):
    voice_name = "zh-CN-XiaoxiaoNeural-Female"
    app_config = dict(config.app, data_root=str(tmp_path), video_source="local")
    ui_config = dict(
        config.ui,
        language="zh",
        voice_mode="tts",
        tts_server="azure-tts-v1",
        voice_name=voice_name,
    )
    with (
        patch.object(config, "app", app_config),
        patch.object(config, "ui", ui_config),
        patch.object(config, "try_save_config", return_value=True),
        patch.object(voice, "get_all_azure_voices", return_value=[voice_name]),
        patch.object(batch_pipeline, "ensure_started"),
        patch.object(batch_pipeline, "start_batch") as start_batch,
    ):
        app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
        app.session_state["ui_language"] = "zh"
        app.session_state["complete_video_entry_mode"] = "batch"
        app.run()
        _widget_by_key(app.selectbox, "batch_task_count_select").set_value(1)
        _widget_by_key(app.button, "create_batch_task_cards_button").click().run()

        keys = {str(item.key) for item in app.button}
        assert {
            "save_pending_batch_button",
            "analyze_all_batch_button",
            "analyze_and_generate_batch_button",
        } <= keys

        _widget_by_key(app.button, "analyze_and_generate_batch_button").click().run()
        keys = {str(item.key) for item in app.button}
        assert {"adjust_incomplete_batch", "skip_incomplete_batch"} <= keys
        _widget_by_key(app.button, "adjust_incomplete_batch").click().run()
        assert app.session_state["batch_expanded_task_index"] == 1
        start_batch.assert_not_called()
