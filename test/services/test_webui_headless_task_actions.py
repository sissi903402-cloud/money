import sys
import ast
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from app.config import config
from app.models import const
from app.models.schema import VideoParams
from app.services import state as sm
from app.services import task_artifacts
from app.utils import utils

ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"


def test_task_control_kind_distinguishes_pause_request_and_resume_states():
    tree = ast.parse(WEBUI_MAIN.read_text(encoding="utf-8"))
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_normalize_task_state", "_task_control_kind"}
    ]
    namespace = {"const": const}
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
            str(WEBUI_MAIN),
            "exec",
        ),
        namespace,
    )

    control_kind = namespace["_task_control_kind"]
    assert control_kind({"state": const.TASK_STATE_PROCESSING}) == "pause"
    assert control_kind(
        {"state": const.TASK_STATE_PROCESSING, "pause_requested": True}
    ) == "pausing"
    assert control_kind({"state": const.TASK_STATE_PAUSED}) == "resume"
    assert control_kind({"state": const.TASK_STATE_FAILED}) == "resume"
    assert control_kind({"state": const.TASK_STATE_ALIGNMENT_REQUIRED}) == "resume"
    assert control_kind({"state": const.TASK_STATE_COMPLETE}) == "none"


def test_alignment_required_ui_offers_retry_and_explicit_estimated_confirmation():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "字幕待对齐" in source
    assert "精确对齐" in source
    assert "快速估算" in source
    assert "allow_estimated_timeline = True" in source
    assert "confirm_estimated_timeline_" in source
    assert "continue_estimated_timeline_" in source


def test_single_and_manager_controls_share_pause_resume_services():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "def _render_task_control_action" in source
    assert "webui_task.request_pause(task_id)" in source
    assert "webui_task.resume_generation(task_id)" in source
    assert "_render_task_control_action(task_id, task" in source
    assert "def _render_task_regenerate_action" in source
    assert '_render_task_regenerate_action(task_id, key_prefix="current")' in source


def test_failed_task_actions_separate_direct_retry_from_editing():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert '"继续生成"' in source
    assert "webui_task.retry_failed_generation(task_id)" in source
    assert "task_retry.MissingRetryInputs" in source
    assert 'label = "调整后生成"' in source
    assert '"、".join(exc.missing_inputs)' in source


def test_batch_failed_children_keep_durable_direct_retry_action():
    source = (ROOT_DIR / "webui" / "batch_task_manager.py").read_text(encoding="utf-8")

    assert '"继续此任务"' in source
    assert "batch_pipeline.retry_task(manifest.batch_id, child.task_id)" in source


def test_cleanup_warns_before_removing_one_click_retry_inputs():
    main_source = WEBUI_MAIN.read_text(encoding="utf-8")
    batch_source = (ROOT_DIR / "webui" / "batch_task_manager.py").read_text(
        encoding="utf-8"
    )

    warning = "清理后将无法复用原素材一键重新生成"
    assert "cleanup_plan.removes_retry_inputs" in main_source
    assert warning in main_source
    assert "plan.removes_retry_inputs" in batch_source
    assert warning in batch_source


def test_task_manager_uses_one_filter_and_badge_for_batches_and_tasks():
    main_source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "batch_task_manager.task_manager_counts" in main_source
    assert '"pending": "待生成"' in main_source
    assert '"running": "进行中"' in main_source
    assert "待生成 {counts['pending']}" in main_source
    assert "render_batch_task_manager(" in main_source
    assert "show_filter=False" in main_source


def test_batch_workspace_has_independent_live_progress_fragment():
    source = (ROOT_DIR / "webui" / "batch_workspace.py").read_text(encoding="utf-8")

    assert '@st.fragment(run_every="2s")' in source
    assert "def render_active_batch_status" in source
    assert "build_batch_task_rows" in source


@pytest.fixture
def headless_task_app(tmp_path, monkeypatch):
    # 使用独立任务目录避免读取或修改开发者的真实生成记录。测试文件只需要被
    # Streamlit 注册为媒体资源，不参与视频解码，因此无需在单元测试中调用
    # FFmpeg 生成素材，能够稳定覆盖无桌面服务器的 UI 分支。
    tasks_dir = tmp_path / "storage" / "tasks"
    task_dir = tasks_dir / "headless-test"
    task_dir.mkdir(parents=True)
    video_file = task_dir / "final-1.mp4"
    video_file.write_bytes(b"test video payload")

    monkeypatch.setitem(config.app, "data_root", str(tmp_path / "storage"))
    monkeypatch.setitem(config.app, "historical_data_roots", [])

    monkeypatch.setattr(
        utils,
        "task_dir",
        lambda sub_dir="": str(tasks_dir / sub_dir) if sub_dir else str(tasks_dir),
    )
    monkeypatch.setattr(sm.state, "get_all_tasks", lambda *_args, **_kwargs: ([], 0))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    # AppTest 会多次重新执行页面脚本；配置保存必须在整个测试生命周期内保持
    # 隔离，防止控件初始化意外写入开发者的 config.toml。
    with patch.object(config, "try_save_config", return_value=True):
        app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
        app.run()
        yield app, video_file


def _button_by_key_prefix(app, key_prefix):
    return next(button for button in app.button if str(button.key).startswith(key_prefix))


def test_headless_play_renders_and_closes_browser_preview(headless_task_app):
    app, video_file = headless_task_app

    _button_by_key_prefix(app, "play_task_all_headless-test").click()
    app.run()

    assert not app.exception
    assert app.session_state["task_preview_video_file"] == str(video_file.resolve())
    assert len(app.get("video")) == 1

    _button_by_key_prefix(app, "close_task_video_preview").click()
    app.run()

    assert "task_preview_video_file" not in app.session_state
    assert len(app.get("video")) == 0


def test_headless_open_folder_shows_host_mapped_path(headless_task_app):
    app, _ = headless_task_app

    _button_by_key_prefix(app, "open_task_all_headless-test").click()
    app.run()

    assert not app.exception
    assert any(
        "./storage/tasks/headless-test" in toast.value for toast in app.get("toast")
    )


def test_restart_history_offers_resume_for_checkpointed_task(tmp_path, monkeypatch):
    tasks_dir = tmp_path / "storage" / "tasks"
    task_id = "recoverable-task"
    task_dir = tasks_dir / task_id
    task_dir.mkdir(parents=True)
    monkeypatch.setitem(config.app, "data_root", str(tmp_path / "storage"))
    monkeypatch.setitem(config.app, "historical_data_roots", [])

    monkeypatch.setattr(
        task_artifacts.utils,
        "task_dir",
        lambda sub_dir="": str(tasks_dir / sub_dir) if sub_dir else str(tasks_dir),
    )
    task_artifacts.write_task_request(
        task_id, VideoParams(video_subject="recoverable task")
    )
    task_artifacts.write_pipeline_checkpoint(
        task_id,
        stage=const.PIPELINE_STAGE_SUBTITLE,
        artifacts={"video_script": "recoverable task"},
    )
    monkeypatch.setattr(
        utils,
        "task_dir",
        lambda sub_dir="": str(tasks_dir / sub_dir) if sub_dir else str(tasks_dir),
    )
    monkeypatch.setattr(sm.state, "get_all_tasks", lambda *_args, **_kwargs: ([], 0))

    with patch.object(config, "try_save_config", return_value=True):
        app = AppTest.from_file(str(WEBUI_MAIN), default_timeout=60)
        app.run()

    assert any(
        str(button.key).startswith(f"resume_task_all_{task_id}")
        for button in app.button
    )
