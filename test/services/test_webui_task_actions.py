import ast
import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.models import const
from app.models.schema import MaterialInfo, VideoParams
from app.services import task_artifacts, webui_task
from app.services.task_retry import RetryAction, RetryDecision


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"


def _main_functions(*names, namespace):
    tree = ast.parse(WEBUI_MAIN.read_text(encoding="utf-8"))
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in set(names)
    ]
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    exec(compile(module, str(WEBUI_MAIN), "exec"), namespace)
    return namespace


def test_subtitle_alignment_progress_has_human_readable_stage_and_position():
    namespace = _main_functions("_task_progress_text", namespace={"const": const})

    text = namespace["_task_progress_text"](
        {
            "progress": 42,
            "progress_stage": const.PIPELINE_STAGE_SUBTITLE,
            "progress_current": 3,
            "progress_total": 15,
            "progress_resumed": True,
        }
    )

    assert "正在对齐字幕" in text
    assert "3/15" in text
    assert "接着上次继续" in text


def test_alignment_status_shows_hybrid_quality_summary():
    artifacts = SimpleNamespace(
        read_pipeline_checkpoint=MagicMock(
            return_value={
                "artifacts": {
                    "timeline_mode": "hybrid",
                    "segment_timeline_path": "timeline.json",
                    "subtitle_alignment_summary": {
                        "precise": 11,
                        "hybrid": 3,
                        "estimated": 1,
                    },
                }
            }
        )
    )
    namespace = _main_functions(
        "_normalize_task_state",
        "_task_alignment_status",
        namespace={"const": const, "task_artifacts": artifacts},
    )

    label, mode, path = namespace["_task_alignment_status"]("task", {})

    assert label == "混合对齐 · 精确 11 段 · 混合 3 段 · 估算 1 段"
    assert mode == "hybrid"
    assert path == "timeline.json"


def test_historical_alignment_retry_only_retries_estimated_chunks():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "仅重试估算片段" in source
    assert "retry_estimated_alignment=True" in source


def test_regeneration_copies_source_inputs_without_mutating_source(tmp_path):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    material = source / "shot.mp4"
    audio = source / "voice.mp3"
    material.write_bytes(b"source-video")
    audio.write_bytes(b"source-audio")
    params = VideoParams(
        video_subject="editable",
        video_source="local",
        video_materials=[MaterialInfo(provider="local", url=str(material))],
        custom_audio_file=str(audio),
    )

    def task_dir(task_id=None):
        return str({"source": source, "target": target}.get(task_id, tmp_path))

    with patch.object(task_artifacts.utils, "task_dir", side_effect=task_dir):
        copied = webui_task.prepare_regeneration_params(
            "source",
            "target",
            params,
            {
                "video_materials": [str(material)],
                "custom_audio_file": str(audio),
            },
        )

    assert copied is not params
    assert copied.video_subject == "editable"
    assert Path(copied.video_materials[0].url).read_bytes() == b"source-video"
    assert Path(copied.custom_audio_file).read_bytes() == b"source-audio"
    assert material.read_bytes() == b"source-video"
    assert audio.read_bytes() == b"source-audio"
    assert Path(copied.video_materials[0].url).is_relative_to(target)


def test_regeneration_replacements_win_over_reusable_inputs(tmp_path):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    material = source / "old.mp4"
    audio = source / "old.mp3"
    material.write_bytes(b"old")
    audio.write_bytes(b"old")
    params = VideoParams(video_subject="edited", video_source="pexels")

    def task_dir(task_id=None):
        return str({"source": source, "target": target}.get(task_id, tmp_path))

    with patch.object(task_artifacts.utils, "task_dir", side_effect=task_dir):
        copied = webui_task.prepare_regeneration_params(
            "source",
            "target",
            params,
            {
                "video_materials": [str(material)],
                "custom_audio_file": str(audio),
            },
            replaced_fields={"video_materials", "custom_audio_file"},
        )

    assert copied.video_source == "pexels"
    assert not copied.video_materials
    assert not copied.custom_audio_file
    assert not (target / "reused-inputs").exists()


def test_retry_failed_generation_resumes_same_task_from_checkpoint():
    with (
        patch("app.services.task_retry.plan_failed_task_retry", return_value=RetryDecision(RetryAction.RESUME)),
        patch.object(webui_task, "resume_generation") as resume,
    ):
        result = webui_task.retry_failed_generation("failed")

    assert result == "failed"
    resume.assert_called_once_with("failed", paid_confirmation=None)


def test_retry_failed_generation_restarts_with_copied_inputs(tmp_path):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    material = source / "shot.mp4"
    material.write_bytes(b"source-video")
    params = VideoParams(
        video_subject="retry",
        video_source="local",
        video_materials=[MaterialInfo(provider="local", url=str(material))],
    )

    def task_dir(task_id=None):
        return str({"source": source, "target": target}.get(task_id, tmp_path))

    with (
        patch("app.services.task_retry.plan_failed_task_retry", return_value=RetryDecision(RetryAction.RESTART)),
        patch.object(task_artifacts, "read_task_request", return_value={"params": params, "stop_at": "video"}),
        patch.object(task_artifacts.utils, "task_dir", side_effect=task_dir),
        patch.object(webui_task, "submit_generation") as submit,
        patch.object(webui_task, "_new_retry_task_id", return_value="target"),
    ):
        result = webui_task.retry_failed_generation("source")

    assert result == "target"
    submitted = submit.call_args.args[1]
    assert Path(submitted.video_materials[0].url).read_bytes() == b"source-video"
    assert Path(submitted.video_materials[0].url).is_relative_to(target)
    assert submit.call_args.kwargs["source_task_id"] == "source"


def test_retry_failed_generation_reports_exact_missing_inputs():
    from app.services.task_retry import MissingRetryInputs

    decision = RetryDecision(
        RetryAction.NEEDS_INPUT,
        ("shot.mp4", "voice.wav"),
        "missing",
    )
    with patch("app.services.task_retry.plan_failed_task_retry", return_value=decision):
        with pytest.raises(MissingRetryInputs) as error:
            webui_task.retry_failed_generation("failed")

    assert error.value.missing_inputs == ("shot.mp4", "voice.wav")


def test_paid_retry_requires_fresh_confirmation(tmp_path):
    params = VideoParams(video_subject="paid", video_source="grok")
    with (
        patch("app.services.task_retry.plan_failed_task_retry", return_value=RetryDecision(RetryAction.RESTART)),
        patch.object(task_artifacts, "read_task_request", return_value={"params": params, "stop_at": "video"}),
    ):
        with pytest.raises(ValueError, match="confirmation"):
            webui_task.retry_failed_generation("source")


def test_duplicate_restart_click_returns_already_scheduled_target(tmp_path):
    params = VideoParams(video_subject="retry")
    webui_task._retry_targets_by_source["source"] = "existing-target"
    try:
        with (
            patch("app.services.task_retry.plan_failed_task_retry", return_value=RetryDecision(RetryAction.RESTART)),
            patch.object(webui_task, "is_task_scheduled", return_value=True),
            patch.object(task_artifacts, "read_task_request", return_value={"params": params, "stop_at": "video"}),
            patch.object(webui_task, "submit_generation") as submit,
        ):
            result = webui_task.retry_failed_generation("source")
    finally:
        webui_task._retry_targets_by_source.pop("source", None)

    assert result == "existing-target"
    submit.assert_not_called()


def test_restore_payload_prefers_full_request_and_keeps_source_context(tmp_path):
    tasks_root = tmp_path / "tasks"
    task_dir = tasks_root / "full-request"
    task_dir.mkdir(parents=True)
    params = VideoParams(
        video_subject="original",
        video_script="full script",
        font_size=66,
        voice_rate=1.15,
    )

    def task_path(task_id=None):
        return str(tasks_root / task_id) if task_id else str(tasks_root)

    with patch.object(task_artifacts.utils, "task_dir", side_effect=task_path):
        task_artifacts.write_task_request("full-request", params)
        namespace = _main_functions(
            "_safe_load_task_script",
            "_load_task_restore_payload",
            namespace={
                "VideoParams": VideoParams,
                "logger": MagicMock(),
                "os": os,
                "task_artifacts": task_artifacts,
                "utils": SimpleNamespace(task_dir=task_path),
            },
        )
        payload = namespace["_load_task_restore_payload"]("full-request")

    assert payload["source_task_id"] == "full-request"
    assert payload["params"]["video_script"] == "full script"
    assert payload["params"]["font_size"] == 66
    assert payload["params"]["voice_rate"] == 1.15


def test_restore_payload_still_supports_legacy_script_json(tmp_path):
    tasks_root = tmp_path / "tasks"
    task_dir = tasks_root / "legacy"
    task_dir.mkdir(parents=True)
    (task_dir / "script.json").write_text(
        json.dumps(
            {
                "script": "legacy script",
                "params": {"video_subject": "legacy subject"},
            }
        ),
        encoding="utf-8",
    )
    task_path = lambda task_id=None: str(tasks_root / task_id) if task_id else str(tasks_root)
    namespace = _main_functions(
        "_safe_load_task_script",
        "_load_task_restore_payload",
        namespace={
            "VideoParams": VideoParams,
            "json": json,
            "logger": MagicMock(),
            "os": os,
            "task_artifacts": task_artifacts,
            "utils": SimpleNamespace(task_dir=task_path),
        },
    )

    payload = namespace["_load_task_restore_payload"]("legacy")

    assert payload["source_task_id"] == "legacy"
    assert payload["params"]["video_script"] == "legacy script"


def test_applying_restore_only_loads_editor_and_records_regeneration_context():
    fake_st = SimpleNamespace(
        session_state={
            "task_restore_payload": {
                "task_id": "old",
                "source_task_id": "old",
                "params": {"video_subject": "editable"},
                "reusable_inputs": {"video_materials": ["old/shot.mp4"]},
            }
        }
    )
    apply_params = MagicMock()
    namespace = _main_functions(
        "_apply_pending_task_restore",
        namespace={
            "_apply_restored_params": apply_params,
            "logger": MagicMock(),
            "st": fake_st,
        },
    )

    assert namespace["_apply_pending_task_restore"]() is True
    apply_params.assert_called_once_with({"video_subject": "editable"})
    assert fake_st.session_state["regeneration_source_task_id"] == "old"
    assert fake_st.session_state["regeneration_reusable_inputs"] == {
        "video_materials": ["old/shot.mp4"]
    }
    assert "task_restore_payload" not in fake_st.session_state


def test_history_scan_filters_empty_recent_directories_before_applying_limit(tmp_path):
    tasks_root = tmp_path / "tasks"
    tasks_root.mkdir()
    real_task = tasks_root / "real-user-task"
    real_task.mkdir()
    (real_task / "script.json").write_text(
        json.dumps({"script": "真实任务", "params": {"video_subject": "旧任务"}}),
        encoding="utf-8",
    )
    (real_task / "final-1.mp4").write_bytes(b"video")
    old_time = time.time() - 3600
    os.utime(real_task, (old_time, old_time))

    for index in range(15):
        junk = tasks_root / f"test-empty-{index}"
        junk.mkdir()

    task_path = lambda task_id=None: str(tasks_root / task_id) if task_id else str(tasks_root)
    artifacts = SimpleNamespace(
        read_task_request=MagicMock(side_effect=FileNotFoundError),
        read_pipeline_checkpoint=MagicMock(side_effect=FileNotFoundError),
    )
    namespace = _main_functions(
        "_safe_load_task_script",
        "_find_final_task_video",
        "_scan_history_tasks",
        namespace={
            "_FINAL_VIDEO_PATTERN": re.compile(r"^final-(?P<index>\d+)\.mp4$"),
            "const": SimpleNamespace(
                PIPELINE_STAGE_SCRIPT="script",
                PIPELINE_STAGE_TERMS="terms",
                PIPELINE_STAGE_AUDIO="audio",
                PIPELINE_STAGE_SUBTITLE="subtitle",
                PIPELINE_STAGE_TIMELINE="timeline",
                PIPELINE_STAGE_MATERIALS="materials",
                PIPELINE_STAGE_VIDEO="video",
                TASK_STATE_COMPLETE=1,
                TASK_STATE_PAUSED=5,
            ),
            "datetime": __import__("datetime").datetime,
            "json": json,
            "logger": MagicMock(),
            "os": os,
            "task_artifacts": artifacts,
            "utils": SimpleNamespace(task_dir=task_path),
        },
    )

    tasks = namespace["_scan_history_tasks"](limit=10)

    assert [task["task_id"] for task in tasks] == ["real-user-task"]


def test_history_scan_reports_timeline_checkpoint_as_45_percent(tmp_path):
    tasks_root = tmp_path / "tasks"
    task = tasks_root / "timeline-task"
    task.mkdir(parents=True)
    (task / "script.json").write_text(
        json.dumps({"script": "口播", "params": {"video_subject": "时间轴任务"}}),
        encoding="utf-8",
    )
    (task / "task-request.json").write_text("{}", encoding="utf-8")
    (task / "pipeline-checkpoint.json").write_text("{}", encoding="utf-8")

    task_path = lambda task_id=None: str(tasks_root / task_id) if task_id else str(tasks_root)
    namespace = _main_functions(
        "_safe_load_task_script",
        "_find_final_task_video",
        "_scan_history_tasks",
        namespace={
            "_FINAL_VIDEO_PATTERN": re.compile(r"^final-(?P<index>\d+)\.mp4$"),
            "const": SimpleNamespace(
                PIPELINE_STAGE_SCRIPT="script",
                PIPELINE_STAGE_TERMS="terms",
                PIPELINE_STAGE_AUDIO="audio",
                PIPELINE_STAGE_SUBTITLE="subtitle",
                PIPELINE_STAGE_TIMELINE="timeline",
                PIPELINE_STAGE_MATERIALS="materials",
                PIPELINE_STAGE_VIDEO="video",
                TASK_STATE_COMPLETE=1,
                TASK_STATE_PAUSED=5,
            ),
            "datetime": __import__("datetime").datetime,
            "json": json,
            "logger": MagicMock(),
            "os": os,
            "task_artifacts": SimpleNamespace(
                read_task_request=MagicMock(return_value={"saved": True}),
                read_pipeline_checkpoint=MagicMock(return_value={"stage": "timeline"}),
            ),
            "utils": SimpleNamespace(task_dir=task_path),
        },
    )

    tasks = namespace["_scan_history_tasks"](limit=10)

    assert tasks[0]["state"] == 5
    assert tasks[0]["progress"] == 45
