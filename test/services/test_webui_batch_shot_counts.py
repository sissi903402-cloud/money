from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.config import config
from app.services import material_plan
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


def test_batch_pexels_tasks_keep_independent_shot_counts_in_summary():
    test_app_config = dict(config.app, video_source="pexels")
    test_ui_config = dict(
        config.ui,
        language="en",
        voice_mode="tts",
        tts_server="azure-tts-v1",
        voice_name="en-US-JennyNeural-Female",
    )

    with (
        patch.object(config, "app", test_app_config),
        patch.object(config, "ui", test_ui_config),
        patch.object(config, "try_save_config", return_value=True),
        patch.object(
            voice,
            "get_all_azure_voices",
            return_value=["en-US-JennyNeural-Female"],
        ),
    ):
        app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
        app.session_state["ui_language"] = "en"
        app.session_state["complete_video_entry_mode"] = "batch"
        app.run()

        _widget_by_key(app.selectbox, "batch_task_count_select").set_value(2)
        _widget_by_key(app.button, "create_batch_task_cards_button").click().run()

        _widget_by_key(app.number_input, "batch_task_1_shot_count").set_value(3)
        _widget_by_key(app.number_input, "batch_task_2_shot_count").set_value(7)
        _widget_by_key(app.text_area, "batch_task_1_script").set_value(
            "第一条任务需要拆成三个连续分镜画面。"
        )
        _widget_by_key(app.text_area, "batch_task_2_script").set_value(
            "第二条任务需要拆成七个连续分镜画面，并保持完整口播顺序。"
        )
        app.run()

        summary = next(
            table.value
            for table in app.dataframe
            if "预计素材段" in table.value.columns
        )
        assert summary["预计素材段"].tolist() == [3, 7]


def test_grouped_upload_keeps_requested_shot_count_and_blocks_short_pool():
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
        _widget_by_key(app.number_input, "batch_task_1_shot_count").set_value(3)
        _widget_by_key(app.text_area, "batch_task_1_script").set_value(
            "第一段内容。第二段内容。第三段内容。"
        )
        _widget_by_key(app.file_uploader, "batch_task_1_materials").upload(
            LOCAL_IMAGE_PATH.name,
            LOCAL_IMAGE_PATH.read_bytes(),
            "image/png",
        ).run()

        summary = next(
            table.value
            for table in app.dataframe
            if "预计素材段" in table.value.columns
        )
        assert summary["预计素材段"].tolist() == [3]
        assert summary["状态"].tolist() == ["待配置"]
        analyze = _widget_by_key(app.button, "batch_task_1_analyze_materials")
        assert analyze.disabled is True
        assert any("还缺少 2" in str(item.value) for item in app.warning)


def test_grouped_upload_preserves_more_than_sixty_requested_shots_with_warning():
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
        _widget_by_key(app.number_input, "batch_task_1_shot_count").set_value(61)
        _widget_by_key(app.text_area, "batch_task_1_script").set_value("内容" * 80).run()

        summary = next(
            table.value
            for table in app.dataframe
            if "预计素材段" in table.value.columns
        )
        assert summary["预计素材段"].tolist() == [61]
        assert any("60" in str(item.value) for item in app.warning)


def test_batch_tasks_submit_with_their_individually_selected_voices():
    first_voice = "en-US-JennyNeural-Female"
    second_voice = "en-US-GuyNeural-Male"
    test_app_config = dict(
        config.app,
        video_source="pexels",
        pexels_api_keys="test-pexels-key",
    )
    test_ui_config = dict(
        config.ui,
        language="en",
        voice_mode="tts",
        tts_server="azure-tts-v1",
        voice_name=first_voice,
    )

    with (
        patch.object(config, "app", test_app_config),
        patch.object(config, "ui", test_ui_config),
        patch.object(config, "try_save_config", return_value=True),
        patch.object(
            voice,
            "get_all_azure_voices",
            return_value=[first_voice, second_voice],
        ),
        patch("app.services.webui_task.submit_generation"),
    ):
        app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
        app.session_state["ui_language"] = "en"
        app.session_state["complete_video_entry_mode"] = "batch"
        app.run()

        _widget_by_key(app.selectbox, "batch_task_count_select").set_value(2)
        _widget_by_key(app.button, "create_batch_task_cards_button").click().run()

        _widget_by_key(app.text_area, "batch_task_1_script").set_value(
            "First task narration with enough content for several scenes."
        )
        _widget_by_key(app.text_area, "batch_task_2_script").set_value(
            "Second task narration with enough content for several scenes."
        )
        _widget_by_key(app.selectbox, "batch_task_1_voice_name").set_value(
            first_voice
        )
        _widget_by_key(app.selectbox, "batch_task_2_voice_name").set_value(
            second_voice
        )
        app.run()

        _widget_by_key(app.button, "batch_generate_ready_tasks_button").click().run()

        queue_entries = app.session_state["batch_voiceover_queue_entries"]
        assert [entry["params"].voice_name for entry in queue_entries] == [
            first_voice,
            second_voice,
        ]


def test_batch_preview_uses_selected_task_script_and_enables_full_voiceover_preview():
    voice_name = "zh-CN-XiaoxiaoNeural-Female"
    test_app_config = dict(config.app, video_source="pexels")
    test_ui_config = dict(
        config.ui,
        language="zh",
        subtitle_enabled=True,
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

        _widget_by_key(app.selectbox, "batch_task_count_select").set_value(2)
        _widget_by_key(app.button, "create_batch_task_cards_button").click().run()
        _widget_by_key(app.text_area, "batch_task_1_script").set_value(
            "第一条任务的字幕预览内容。"
        )
        _widget_by_key(app.text_area, "batch_task_2_script").set_value(
            "第二条任务使用完全不同的字幕内容。"
        ).run()

        preview_keys = {str(item.key) for item in app.selectbox}
        assert any(
            key == "batch_preview_task_select"
            or key.startswith("batch_preview_task_select_")
            for key in preview_keys
        )

        preview_selector = _widget_by_key(
            app.selectbox, "batch_preview_task_select"
        )
        preview_selector.set_value(2).run()
        full_preview = _widget_by_key(
            app.button, "generate_full_voiceover_preview_button"
        )
        assert full_preview.disabled is False

        _widget_by_key(app.button, "refresh_subtitle_preview_button").click().run()
        second_signature = app.session_state["subtitle_preview_signature"]

        _widget_by_key(app.selectbox, "batch_preview_task_select").set_value(1).run()
        _widget_by_key(app.button, "refresh_subtitle_preview_button").click().run()
        first_signature = app.session_state["subtitle_preview_signature"]

        assert first_signature != second_signature


def test_batch_selected_task_can_render_a_local_first_frame_preview():
    voice_name = "zh-CN-XiaoxiaoNeural-Female"
    test_app_config = dict(config.app, video_source="local")
    test_ui_config = dict(
        config.ui,
        language="zh",
        subtitle_enabled=True,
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
        _widget_by_key(app.selectbox, "batch_material_source_select").set_value(
            "grouped_upload"
        ).run()
        _widget_by_key(app.text_area, "batch_task_1_script").set_value(
            "第一条批量任务首帧字幕。"
        )
        _widget_by_key(app.file_uploader, "batch_task_1_materials").upload(
            LOCAL_IMAGE_PATH.name,
            LOCAL_IMAGE_PATH.read_bytes(),
            "image/png",
        ).run()
        _widget_by_key(app.button, "batch_first_frame_preview_button").click().run()

    preview_state = app.session_state["batch_first_frame_preview"]
    assert preview_state["task_index"] == 1
    assert preview_state["image_bytes"]


def test_batch_task_txt_upload_populates_only_its_editable_script():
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
        _widget_by_key(app.selectbox, "batch_task_count_select").set_value(2)
        _widget_by_key(app.button, "create_batch_task_cards_button").click().run()
        _widget_by_key(app.text_area, "batch_task_2_script").set_value(
            "任务二原有文案不应被覆盖。"
        ).run()

        uploaded_script = "任务一通过 TXT 自动读取的口播文案。"
        _widget_by_key(app.file_uploader, "batch_task_1_script_file").upload(
            "task-1.txt",
            uploaded_script.encode("gb18030"),
            "text/plain",
        ).run()

        assert (
            _widget_by_key(app.text_area, "batch_task_1_script").value
            == uploaded_script
        )
        assert (
            _widget_by_key(app.text_area, "batch_task_2_script").value
            == "任务二原有文案不应被覆盖。"
        )

        edited_script = "任务一上传后的手动修改内容。"
        _widget_by_key(app.text_area, "batch_task_1_script").set_value(
            edited_script
        ).run()
        assert (
            _widget_by_key(app.text_area, "batch_task_1_script").value
            == edited_script
        )


def test_batch_page_survives_a_stale_material_plan_module_during_hot_reload():
    original_resolver = material_plan.resolve_batch_shot_count
    del material_plan.resolve_batch_shot_count
    test_app_config = dict(config.app, video_source="pexels")
    test_ui_config = dict(
        config.ui,
        language="en",
        voice_mode="tts",
        tts_server="azure-tts-v1",
        voice_name="en-US-JennyNeural-Female",
    )

    try:
        with (
            patch.object(config, "app", test_app_config),
            patch.object(config, "ui", test_ui_config),
            patch.object(config, "try_save_config", return_value=True),
            patch.object(
                voice,
                "get_all_azure_voices",
                return_value=["en-US-JennyNeural-Female"],
            ),
        ):
            app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
            app.session_state["ui_language"] = "en"
            app.session_state["complete_video_entry_mode"] = "batch"
            app.run()

            _widget_by_key(app.selectbox, "batch_task_count_select").set_value(3)
            _widget_by_key(app.button, "create_batch_task_cards_button").click().run()

            assert [str(item.value) for item in app.exception] == []
            task_labels = [str(item.label) for item in app.expander]
            assert task_labels[-3:] == ["任务 1", "任务 2", "任务 3"]
    finally:
        material_plan.resolve_batch_shot_count = original_resolver


def test_batch_queue_exposes_pause_resume_and_independent_regeneration():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "def _pause_batch_queue_entry" in source
    assert "def _resume_batch_queue_entry" in source
    assert "const.TASK_STATE_PAUSED" in source
    assert "task_artifacts.write_task_request" in source
    assert "_queue_task_restore(task_id)" in source
    assert 'entry["status"] = "paused"' in source
