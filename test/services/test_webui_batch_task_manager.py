from datetime import datetime, timezone

from app.config import config
from app.models.batch import (
    BatchManifest,
    BatchMode,
    BatchPhase,
    BatchStatus,
    BatchTaskRecord,
    BatchTaskStatus,
)
from app.services import batch_store, storage_roots
from webui.batch_task_manager import (
    _load_editor,
    build_batch_task_rows,
    collect_batch_summaries,
    task_manager_counts,
)


def test_collect_batch_summaries_groups_pending_complete_failed_and_skipped(tmp_path):
    original = dict(config.app)
    root = tmp_path / "data"
    root.mkdir()
    config.app["data_root"] = str(root)
    config.app["historical_data_roots"] = []
    try:
        now = datetime.now(timezone.utc)
        manifest = BatchManifest(
            root_id=storage_roots.configured_roots()[0].root_id,
            batch_id="batch-1",
            title="batch",
            created_at=now,
            updated_at=now,
            mode=BatchMode.ANALYZE_AND_GENERATE,
            phase=BatchPhase.COMPLETE,
            status=BatchStatus.PARTIAL_FAILURE,
            tasks=[
                BatchTaskRecord(index=1, task_id="one", request_path="tasks/one/task-request.json", status=BatchTaskStatus.COMPLETE),
                BatchTaskRecord(index=2, task_id="two", request_path="tasks/two/task-request.json", status=BatchTaskStatus.GENERATION_FAILED),
                BatchTaskRecord(index=3, task_id="three", request_path="tasks/three/task-request.json", status=BatchTaskStatus.INCOMPLETE_SKIPPED),
            ],
        )
        batch_store.create_batch(manifest)

        summary = collect_batch_summaries()[0]

        assert summary.counts == (3, 1, 1, 1)
        assert summary.filter_key == "failed"
        assert summary.progress == 1.0
    finally:
        config.app.clear()
        config.app.update(original)


def test_load_editor_restores_persisted_materials_and_shared_inputs(tmp_path):
    original = dict(config.app)
    root = tmp_path / "data"
    root.mkdir()
    config.app["data_root"] = str(root)
    config.app["historical_data_roots"] = []
    try:
        from app.models.schema import ScriptSegmentParams, VideoParams
        from webui.batch_workspace import BatchDraftTask, UploadPayload

        manifest = batch_store.save_pending_batch(
            batch_id=None,
            title="saved",
            settings={"video_source": "local"},
            tasks=[
                BatchDraftTask(
                    index=1,
                    params=VideoParams(
                        video_subject="subject",
                        video_script="script",
                        voice_name="voice",
                        video_source="local",
                    ),
                    segments=(ScriptSegmentParams(index=1, title="shot", text="script"),),
                    uploads=(UploadPayload("one.jpg", b"image"),),
                    match_strategy="filename_order",
                )
            ],
            auto_clean=False,
        )

        class FakeSt:
            session_state = {"ui_language": "zh"}

        _load_editor(FakeSt, manifest.batch_id)

        restored = FakeSt.session_state["batch_task_1_persisted_uploads"]
        assert restored[0].name == "one.jpg"
        assert restored[0].content == b"image"
        assert FakeSt.session_state["batch_material_source_select_zh"] == "grouped_upload"
        assert FakeSt.session_state["batch_task_1_segment_mode"] == "explicit"
    finally:
        config.app.clear()
        config.app.update(original)


def test_review_pending_is_available_as_pending_work():
    assert collect_batch_summaries  # keep import exercised
    from webui.batch_task_manager import _filter_key

    assert _filter_key(BatchStatus.MATCH_REVIEW) == "pending"


def test_summary_includes_partial_child_progress(tmp_path):
    original = dict(config.app)
    root = tmp_path / "data"
    root.mkdir()
    config.app["data_root"] = str(root)
    config.app["historical_data_roots"] = []
    try:
        now = datetime.now(timezone.utc)
        manifest = BatchManifest(
            root_id=storage_roots.configured_roots()[0].root_id,
            batch_id="partial-progress",
            title="batch",
            created_at=now,
            updated_at=now,
            phase=BatchPhase.GENERATION,
            status=BatchStatus.GENERATING,
            tasks=[
                BatchTaskRecord(
                    index=1,
                    task_id="done",
                    request_path="tasks/done/task-request.json",
                    status=BatchTaskStatus.COMPLETE,
                    progress=1.0,
                ),
                BatchTaskRecord(
                    index=2,
                    task_id="working",
                    request_path="tasks/working/task-request.json",
                    status=BatchTaskStatus.GENERATING,
                    progress=0.5,
                ),
            ],
        )
        batch_store.create_batch(manifest)

        summary = collect_batch_summaries()[0]

        assert summary.progress == 0.75
        rows = build_batch_task_rows(summary.manifest)
        assert rows[1].percent == 50
        assert rows[1].status_label == "生成中"
    finally:
        config.app.clear()
        config.app.update(original)


def test_task_manager_counts_share_batch_filter_mapping():
    now = datetime.now(timezone.utc)
    pending = BatchManifest(
        root_id="root",
        batch_id="pending",
        title="pending",
        created_at=now,
        updated_at=now,
        status=BatchStatus.MATCH_REVIEW,
        phase=BatchPhase.REVIEW,
        tasks=[],
    )
    running = pending.model_copy(
        update={"batch_id": "running", "status": BatchStatus.PAUSED}
    )

    counts = task_manager_counts(
        [{"filter_key": "running"}, {"filter_key": "complete"}],
        [pending, running],
    )

    assert counts == {
        "all": 4,
        "pending": 1,
        "running": 2,
        "complete": 1,
        "failed": 0,
    }
