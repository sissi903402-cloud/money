from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"


def _start_main(**session_state):
    app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
    app.session_state["ui_language"] = "en"
    for key, value in session_state.items():
        app.session_state[key] = value
    return app.run()


def test_top_level_workflows_include_local_project_import():
    app = _start_main()
    workflow = app.radio(key="creation_workflow_mode")

    assert list(workflow.options) == ["完整视频生成", "项目批量制作", "AI 视频生成"]
    assert "storyboard" not in workflow.options


def test_image_video_is_a_standalone_workflow():
    app = _start_main()
    app.radio(key="creation_workflow_mode").set_value("image_video").run()

    assert [str(item.value) for item in app.exception] == []
    assert app.session_state["creation_workflow_mode"] == "image_video"


def test_old_storyboard_panel_route_is_removed():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "render_storyboard_panel" not in source


def test_complete_video_workbench_exposes_three_modes_and_four_steps():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "COMPLETE_VIDEO_MODE_LABELS" in source
    assert '"upload"' in source
    assert '"search"' in source
    assert '"mixed"' in source
    assert "_render_complete_video_workspace" in source
    assert "complete_video_script_tab" in source
    assert "complete_video_material_tab" in source
    assert "complete_video_audio_tab" in source
    assert "complete_video_export_tab" in source


def test_material_canvas_controls_are_grouped_for_readable_visual_workflow():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "MATERIAL_BACKGROUND_LABELS" in source
    assert "MATERIAL_POSITION_LABELS" in source
    assert "MATERIAL_IMAGE_MOTION_LABELS" in source
    assert "_render_material_canvas_controls" in source
    assert "_render_material_segment_board" in source
    assert "visual_background_mode" in source
    assert "visual_position" in source
    assert "image_motion_mode" in source
    assert "material_segment_board" in source


def test_material_timing_controls_use_image_and_video_neutral_wording():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "单个素材展示/截取时长（秒）" in source
    assert "素材播放速度" in source
    assert "同时生成成片数量" in source


def test_complete_video_uses_voiceover_script_workspace_instead_of_old_script_form():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "_render_voiceover_script_workspace" in source
    assert "_render_complete_video_workspace" in source
    complete_workspace = source.split("def _render_complete_video_workspace", 1)[1]
    complete_workspace = complete_workspace.split("def _render_application", 1)[0]
    assert "_render_script_settings" not in complete_workspace
    assert "_render_voiceover_script_workspace" in complete_workspace


def test_search_mode_does_not_mutate_match_checkbox_after_widget_creation():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    material_planning = source.split("def _render_material_planning_controls", 1)[1]
    material_planning = material_planning.split(
        "def _render_complete_video_workspace", 1
    )[0]
    assert 'st.session_state["match_materials_to_script"] = True' not in material_planning


@pytest.mark.parametrize("mode", ["upload", "search", "mixed"])
def test_complete_video_modes_render_without_streamlit_state_errors(mode):
    app = _start_main(complete_video_mode=mode, match_materials_to_script=False)

    assert [str(item.value) for item in app.exception] == []
