from unittest.mock import patch

import pytest

from app.models import const
from app.services import task, task_artifacts
from app.services.state import MemoryState


def test_checkpoint_persists_fine_progress_and_pauses_at_boundary(tmp_path):
    state = MemoryState()
    state.update_task("task", state=const.TASK_STATE_PAUSE_REQUESTED, progress=50)

    with (
        patch.object(task.sm, "state", state),
        patch.object(task_artifacts.utils, "task_dir", return_value=str(tmp_path)),
    ):
        with pytest.raises(task.TaskPaused):
            task.checkpoint_or_pause(
                "task",
                stage=const.PIPELINE_STAGE_SEGMENTS,
                progress=68,
                current=2,
                total=5,
                resumed=True,
                artifacts={"completed_segment_indexes": [1, 2]},
            )
        saved = task_artifacts.read_pipeline_checkpoint("task")

    detail = saved["artifacts"]["progress_detail"]
    assert detail == {
        "stage": const.PIPELINE_STAGE_SEGMENTS,
        "current": 2,
        "total": 5,
        "resumed": True,
    }
    snapshot = state.get_task("task")
    assert snapshot["progress_current"] == 2
    assert snapshot["progress_total"] == 5
    assert snapshot["progress_resumed"] is True


def test_completed_single_stage_gets_meaningful_default_counter(tmp_path):
    state = MemoryState()
    state.update_task("task", state=const.TASK_STATE_PROCESSING, progress=20)
    with (
        patch.object(task.sm, "state", state),
        patch.object(task_artifacts.utils, "task_dir", return_value=str(tmp_path)),
    ):
        task.checkpoint_or_pause(
            "task",
            stage=const.PIPELINE_STAGE_AUDIO,
            progress=30,
            artifacts={"audio_file": "voice.mp3"},
        )
        saved = task_artifacts.read_pipeline_checkpoint("task")

    assert saved["artifacts"]["progress_detail"]["current"] == 1
    assert saved["artifacts"]["progress_detail"]["total"] == 1
