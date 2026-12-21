from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.config import config
from app.services import voice


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"
LOCAL_IMAGE_PATH = ROOT_DIR / "test" / "resources" / "1.png"


def _widget_by_key(elements, key):
    return next(
        item
        for item in elements
        if str(getattr(item, "key", "")) == key
        or str(getattr(item, "key", "")).startswith(f"{key}_")
    )


def test_automatic_local_segments_are_confirmed_displayed_and_submitted():
    voice_name = "zh-CN-XiaoxiaoNeural-Female"
    test_app_config = dict(config.app, video_source="local")
    test_ui_config = dict(
        config.ui,
        language="zh",
        voice_mode="tts",
        tts_server="azure-tts-v1",
        voice_name=voice_name,
    )

    with (
        patch.object(config, "app", test_app_config),
        patch.object(config, "ui", test_ui_config),
        patch.object(config, "try_save_config", return_value=True),
        patch.object(voice, "get_all_azure_voices", return_value=[voice_name]),
        patch("app.services.webui_task.submit_generation"),
    ):
        app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
        app.session_state["ui_language"] = "zh"
        app.session_state["complete_video_entry_mode"] = "batch"
        app.run()
        _widget_by_key(app.selectbox, "batch_task_count_select").set_value(1)
        _widget_by_key(app.button, "create_batch_task_cards_button").click().run()
        _widget_by_key(app.selectbox, "batch_material_source_select").set_value(
            "grouped_upload"
        ).run()
        _widget_by_key(app.number_input, "batch_task_1_shot_count").set_value(1)
        _widget_by_key(app.text_area, "batch_task_1_script").set_value(
            "自动分镜也必须保存到最终任务。"
        )
        _widget_by_key(app.file_uploader, "batch_task_1_materials").upload(
            LOCAL_IMAGE_PATH.name,
            LOCAL_IMAGE_PATH.read_bytes(),
            "image/png",
        ).run()
        _widget_by_key(
            app.radio, "batch_task_1_material_match_strategy"
        ).set_value("filename_order").run()
        _widget_by_key(
            app.button, "batch_task_1_confirm_filename_order"
        ).click().run()

        metric_labels = {str(item.label) for item in app.metric}
        assert {
            "实际分镜数",
            "已上传素材数",
            "已选用素材数",
            "未使用素材数",
            "AI 第一候选",
            "低置信度分配",
            "自动补齐",
            "待人工复核",
        } <= metric_labels

        _widget_by_key(
            app.button, "batch_generate_ready_tasks_button"
        ).click().run()
        queued = app.session_state["batch_voiceover_queue_entries"]
        assert len(queued) == 1
        params = queued[0]["params"]
        assert len(params.script_segments) == 1
        assert params.script_segments[0].text == "自动分镜也必须保存到最终任务。"
        assert params.video_script == "自动分镜也必须保存到最终任务。"
        assert params.material_match_strategy == "filename_order"


def test_too_many_requested_shots_for_text_never_becomes_ready():
    voice_name = "zh-CN-XiaoxiaoNeural-Female"
    test_app_config = dict(config.app, video_source="pexels")
    test_ui_config = dict(
        config.ui,
        language="zh",
        voice_mode="tts",
        tts_server="azure-tts-v1",
        voice_name=voice_name,
    )

    with (
        patch.object(config, "app", test_app_config),
        patch.object(config, "ui", test_ui_config),
        patch.object(config, "try_save_config", return_value=True),
        patch.object(voice, "get_all_azure_voices", return_value=[voice_name]),
    ):
        app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
        app.session_state["ui_language"] = "zh"
        app.session_state["complete_video_entry_mode"] = "batch"
        app.run()
        _widget_by_key(app.selectbox, "batch_task_count_select").set_value(1)
        _widget_by_key(app.button, "create_batch_task_cards_button").click().run()
        _widget_by_key(app.number_input, "batch_task_1_shot_count").set_value(5)
        _widget_by_key(app.text_area, "batch_task_1_script").set_value("短").run()

        summary = next(
            table.value
            for table in app.dataframe
            if "预计素材段" in table.value.columns
        )
        assert summary["预计素材段"].tolist() == [1]
        assert summary["状态"].tolist() == ["待配置"]
        assert any("不能生成请求的 5 个分镜" in str(item.value) for item in app.error)
