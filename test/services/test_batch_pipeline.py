from pathlib import Path
from dataclasses import dataclass
import threading

import pytest

from app.config import config
from app.models.batch import (
    BatchProgressDetail,
    BatchMode,
    BatchStatus,
    BatchTaskStatus,
)
from app.models.schema import ScriptSegmentParams, VideoParams
from app.services import batch_pipeline, batch_store, storage_roots
from webui.batch_workspace import BatchDraftTask, UploadPayload


@pytest.fixture(autouse=True)
def configured_root(tmp_path):
    original = dict(config.app)
    root = tmp_path / "data"
    root.mkdir()
    config.app["data_root"] = str(root)
    config.app["historical_data_roots"] = []
    try:
        yield root
    finally:
        config.app.clear()
        config.app.update(original)


def make_batch(count=3):
    drafts = []
    for index in range(1, count + 1):
        drafts.append(
            BatchDraftTask(
                index=index,
                params=VideoParams(
                    video_subject=f"task {index}",
                    video_script=f"script {index}",
                    video_source="local",
                    voice_name="zh-CN-XiaoxiaoNeural-Female",
                ),
                segments=(
                    ScriptSegmentParams(index=1, title="shot", text=f"script {index}"),
                ),
                uploads=(UploadPayload(f"{index}.jpg", f"image-{index}".encode()),),
                match_strategy="filename_order",
            )
        )
    return batch_store.save_pending_batch(
        batch_id=None,
        title="batch",
        settings={},
        tasks=drafts,
        auto_clean=False,
    )


def test_full_mode_finishes_all_analyses_before_first_generation():
    manifest = make_batch()
    events = []
    coordinator = batch_pipeline.PersistentBatchCoordinator(
        analysis_driver=lambda child: events.append(f"analyze:{child.index}"),
        generation_driver=lambda child: events.append(f"generate:{child.index}"),
        start_worker=False,
    )

    coordinator.start_batch(
        manifest.batch_id, BatchMode.ANALYZE_AND_GENERATE, skip_incomplete=True
    )
    coordinator.run_until_idle()

    assert events == [
        "analyze:1",
        "analyze:2",
        "analyze:3",
        "generate:1",
        "generate:2",
        "generate:3",
    ]
    assert batch_store.read_batch(manifest.batch_id).status == BatchStatus.COMPLETE


def test_second_analysis_failure_is_skipped_and_later_tasks_continue():
    manifest = make_batch(2)
    calls = {1: 0}

    def analyze(child):
        if child.index == 1:
            calls[1] += 1
            raise RuntimeError(f"failure {calls[1]}")

    coordinator = batch_pipeline.PersistentBatchCoordinator(
        analysis_driver=analyze,
        generation_driver=lambda child: None,
        start_worker=False,
    )
    coordinator.start_batch(
        manifest.batch_id, BatchMode.ANALYZE_AND_GENERATE, skip_incomplete=True
    )
    coordinator.run_until_idle()

    final = batch_store.read_batch(manifest.batch_id)
    assert final.tasks[0].status == BatchTaskStatus.ANALYSIS_FAILED
    assert final.tasks[0].analysis_attempts == 2
    assert final.tasks[1].status == BatchTaskStatus.COMPLETE
    assert final.status == BatchStatus.PARTIAL_FAILURE


def test_analyze_only_stops_for_review_without_generation():
    manifest = make_batch(1)
    generated = []
    coordinator = batch_pipeline.PersistentBatchCoordinator(
        analysis_driver=lambda child: None,
        generation_driver=lambda child: generated.append(child.task_id),
        start_worker=False,
    )

    coordinator.start_batch(
        manifest.batch_id, BatchMode.ANALYZE_ONLY, skip_incomplete=True
    )
    coordinator.run_until_idle()

    final = batch_store.read_batch(manifest.batch_id)
    assert final.status == BatchStatus.MATCH_REVIEW
    assert final.tasks[0].status == BatchTaskStatus.ANALYSIS_COMPLETE
    assert generated == []


def test_incomplete_requires_decision_or_is_skipped(configured_root):
    manifest = make_batch(1)
    Path(configured_root / manifest.tasks[0].material_paths[0]).unlink()
    coordinator = batch_pipeline.PersistentBatchCoordinator(start_worker=False)

    with pytest.raises(batch_pipeline.BatchPreflightError):
        coordinator.start_batch(
            manifest.batch_id, BatchMode.ANALYZE_ONLY, skip_incomplete=False
        )
    started = coordinator.start_batch(
        manifest.batch_id, BatchMode.ANALYZE_ONLY, skip_incomplete=True
    )
    assert started.tasks[0].status == BatchTaskStatus.INCOMPLETE_SKIPPED
    assert started.tasks[0].error is not None
    assert started.tasks[0].error.stage == "preflight"
    assert "素材" in started.tasks[0].error.message


def test_retry_failed_requeues_every_failed_task_in_one_action():
    manifest = make_batch(3)
    failed = [
        manifest.tasks[0].model_copy(
            update={
                "status": BatchTaskStatus.ANALYSIS_FAILED,
                "analysis_attempts": 2,
            }
        ),
        manifest.tasks[1].model_copy(
            update={
                "status": BatchTaskStatus.GENERATION_FAILED,
                "generation_attempts": 2,
            }
        ),
        manifest.tasks[2].model_copy(update={"status": BatchTaskStatus.COMPLETE}),
    ]
    manifest = batch_store.write_batch(
        manifest.model_copy(
            update={
                "status": BatchStatus.PARTIAL_FAILURE,
                "phase": batch_pipeline.BatchPhase.COMPLETE,
                "tasks": failed,
            }
        ),
        expected_revision=manifest.revision,
    )
    coordinator = batch_pipeline.PersistentBatchCoordinator(start_worker=False)

    retried = coordinator.retry_failed(manifest.batch_id)

    assert retried.phase == batch_pipeline.BatchPhase.ANALYSIS
    assert retried.status == BatchStatus.ANALYZING
    assert retried.tasks[0].status == BatchTaskStatus.ANALYSIS_QUEUED
    assert retried.tasks[0].analysis_attempts == 0
    assert retried.tasks[1].status == BatchTaskStatus.GENERATION_QUEUED
    assert retried.tasks[1].generation_attempts == 0
    assert retried.tasks[2].status == BatchTaskStatus.COMPLETE


def test_restart_accepts_final_created_before_manifest_update(configured_root, monkeypatch):
    manifest = make_batch(1)
    child = manifest.tasks[0].model_copy(
        update={"status": BatchTaskStatus.GENERATING, "generation_attempts": 1}
    )
    manifest = batch_store.write_batch(
        manifest.model_copy(
            update={
                "status": BatchStatus.GENERATING,
                "phase": batch_pipeline.BatchPhase.GENERATION,
                "tasks": [child],
            }
        ),
        expected_revision=manifest.revision,
    )
    final = configured_root / "tasks" / child.task_id / "final-1.mp4"
    final.write_bytes(b"valid-video-placeholder")
    monkeypatch.setattr(
        batch_pipeline.task_cleanup.fast_video, "probe_media", lambda path: object()
    )
    generated = []
    coordinator = batch_pipeline.PersistentBatchCoordinator(
        generation_driver=lambda item: generated.append(item.task_id), start_worker=False
    )

    reconciled = coordinator.reconcile_batch(manifest.batch_id)

    assert reconciled.tasks[0].status == BatchTaskStatus.COMPLETE
    assert reconciled.tasks[0].output_paths == [
        final.relative_to(configured_root).as_posix()
    ]
    assert generated == []


def test_pending_and_user_paused_batches_do_not_auto_start():
    pending = make_batch(1)
    paused = make_batch(1)
    paused = batch_store.write_batch(
        paused.model_copy(update={"status": BatchStatus.PAUSED, "user_paused": True}),
        expected_revision=paused.revision,
    )
    coordinator = batch_pipeline.PersistentBatchCoordinator(start_worker=False)

    coordinator.reconcile_all()

    assert batch_store.read_batch(pending.batch_id).status == BatchStatus.PENDING
    assert batch_store.read_batch(paused.batch_id).status == BatchStatus.PAUSED


def test_duplicate_start_batch_is_idempotent():
    manifest = make_batch(1)
    events = []
    coordinator = batch_pipeline.PersistentBatchCoordinator(
        analysis_driver=lambda child: events.append(child.task_id), start_worker=False
    )

    first = coordinator.start_batch(
        manifest.batch_id, BatchMode.ANALYZE_ONLY, skip_incomplete=True
    )
    second = coordinator.start_batch(
        manifest.batch_id, BatchMode.ANALYZE_ONLY, skip_incomplete=True
    )
    coordinator.run_until_idle()

    assert second.revision == first.revision
    assert events == [manifest.tasks[0].task_id]


def test_restart_requeues_interrupted_analysis_without_charging_attempt():
    manifest = make_batch(1)
    child = manifest.tasks[0].model_copy(
        update={"status": BatchTaskStatus.ANALYZING, "analysis_attempts": 1}
    )
    manifest = batch_store.write_batch(
        manifest.model_copy(
            update={
                "status": BatchStatus.ANALYZING,
                "phase": batch_pipeline.BatchPhase.ANALYSIS,
                "tasks": [child],
            }
        ),
        expected_revision=manifest.revision,
    )

    coordinator = batch_pipeline.PersistentBatchCoordinator(start_worker=False)
    reconciled = coordinator.reconcile_batch(manifest.batch_id)

    assert reconciled.tasks[0].status == BatchTaskStatus.ANALYSIS_QUEUED
    assert reconciled.tasks[0].analysis_attempts == 0


def test_auto_cleanup_runs_only_after_valid_final(configured_root, monkeypatch):
    manifest = make_batch(1)
    manifest = batch_store.write_batch(
        manifest.model_copy(update={"auto_clean": True}),
        expected_revision=manifest.revision,
    )
    monkeypatch.setattr(
        batch_pipeline.task_cleanup.fast_video, "probe_media", lambda path: object()
    )

    def generate(child):
        final = configured_root / "tasks" / child.task_id / "final-1.mp4"
        final.write_bytes(b"video")
        return type("Result", (), {"videos": (str(final),)})()

    coordinator = batch_pipeline.PersistentBatchCoordinator(
        analysis_driver=lambda child: None,
        generation_driver=generate,
        start_worker=False,
    )
    coordinator.start_batch(
        manifest.batch_id, BatchMode.ANALYZE_AND_GENERATE, skip_incomplete=True
    )
    coordinator.run_until_idle()

    final = batch_store.read_batch(manifest.batch_id)
    assert final.tasks[0].cleanup.completed is True
    assert not (configured_root / final.tasks[0].material_paths[0]).exists()
    assert (configured_root / "tasks" / final.tasks[0].task_id / "final-1.mp4").exists()


def test_four_child_acceptance_keeps_strict_phase_order_and_continues_failures(
    configured_root,
):
    manifest = make_batch(4)
    incomplete_material = configured_root / manifest.tasks[3].material_paths[0]
    incomplete_material.unlink()
    attempts = {2: 0, 3: 0}
    events = []

    def analyze(child):
        events.append(f"analyze:{child.index}")
        if child.index == 2:
            attempts[2] += 1
            if attempts[2] == 1:
                raise RuntimeError("retry once")
        if child.index == 3:
            attempts[3] += 1
            raise RuntimeError("always fails")

    def generate(child):
        events.append(f"generate:{child.index}")

    coordinator = batch_pipeline.PersistentBatchCoordinator(
        analysis_driver=analyze,
        generation_driver=generate,
        start_worker=False,
    )
    coordinator.start_batch(
        manifest.batch_id, BatchMode.ANALYZE_AND_GENERATE, skip_incomplete=True
    )
    coordinator.run_until_idle()

    final = batch_store.read_batch(manifest.batch_id)
    first_generation = next(i for i, event in enumerate(events) if event.startswith("generate"))
    assert all(event.startswith("analyze") for event in events[:first_generation])
    assert events[-2:] == ["generate:1", "generate:2"]
    assert final.tasks[1].status == BatchTaskStatus.COMPLETE
    assert final.tasks[2].status == BatchTaskStatus.ANALYSIS_FAILED
    assert final.tasks[2].analysis_attempts == 2
    assert final.tasks[3].status == BatchTaskStatus.INCOMPLETE_SKIPPED
    assert final.status == BatchStatus.PARTIAL_FAILURE


def test_restart_continues_without_repeating_completed_analysis():
    manifest = make_batch(2)
    events = []
    first = batch_pipeline.PersistentBatchCoordinator(
        analysis_driver=lambda child: events.append(f"analyze:{child.index}"),
        generation_driver=lambda child: events.append(f"generate:{child.index}"),
        start_worker=False,
    )
    first.start_batch(
        manifest.batch_id, BatchMode.ANALYZE_AND_GENERATE, skip_incomplete=True
    )
    assert first.process_next() is True

    second = batch_pipeline.PersistentBatchCoordinator(
        analysis_driver=lambda child: events.append(f"analyze:{child.index}"),
        generation_driver=lambda child: events.append(f"generate:{child.index}"),
        start_worker=False,
    )
    second.reconcile_batch(manifest.batch_id)
    second.run_until_idle()

    assert events == ["analyze:1", "analyze:2", "generate:1", "generate:2"]


def test_persisted_processing_checkpoint_is_paused_before_resume(monkeypatch):
    manifest = make_batch(1)
    child = manifest.tasks[0]
    calls = []
    snapshots = iter(
        [
            batch_pipeline.webui_task.TaskExecutionSnapshot(
                task_id=child.task_id,
                scheduled=False,
                running=False,
                state=batch_pipeline.const.TASK_STATE_PROCESSING,
                progress=50,
                videos=(),
                error=None,
                checkpoint_available=True,
            ),
            batch_pipeline.webui_task.TaskExecutionSnapshot(
                task_id=child.task_id,
                scheduled=False,
                running=False,
                state=batch_pipeline.const.TASK_STATE_COMPLETE,
                progress=100,
                videos=("final.mp4",),
                error=None,
                checkpoint_available=True,
            ),
        ]
    )
    monkeypatch.setattr(
        batch_pipeline.task_artifacts,
        "read_task_request",
        lambda task_id: {"params": VideoParams(video_subject="resume"), "stop_at": "video"},
    )
    monkeypatch.setattr(
        batch_pipeline.webui_task, "task_execution_snapshot", lambda task_id: next(snapshots)
    )
    monkeypatch.setattr(
        batch_pipeline.webui_task,
        "request_pause",
        lambda task_id: calls.append(("pause", task_id)),
    )
    monkeypatch.setattr(
        batch_pipeline.webui_task,
        "resume_generation",
        lambda task_id: calls.append(("resume", task_id)),
    )

    result = batch_pipeline.PersistentBatchCoordinator(
        start_worker=False
    )._generate_persisted(child)

    assert result.videos == ("final.mp4",)
    assert calls == [("pause", child.task_id), ("resume", child.task_id)]


def test_record_child_progress_persists_real_counts_and_ignores_terminal_state():
    manifest = make_batch(1)
    child = manifest.tasks[0].model_copy(update={"status": BatchTaskStatus.ANALYZING})
    batch_store.write_batch(
        manifest.model_copy(update={"tasks": [child]}),
        expected_revision=manifest.revision,
    )
    coordinator = batch_pipeline.PersistentBatchCoordinator(start_worker=False)
    detail = BatchProgressDetail(
        stage="analysis",
        label="画面分析",
        current=3,
        total=8,
        percent=38,
    )

    coordinator._record_child_progress(manifest.batch_id, child.task_id, detail)
    saved = batch_store.read_batch(manifest.batch_id)

    assert saved.tasks[0].progress == pytest.approx(0.38)
    assert saved.tasks[0].progress_detail.current == 3
    terminal = saved.tasks[0].model_copy(update={"status": BatchTaskStatus.COMPLETE})
    batch_store.write_batch(
        saved.model_copy(update={"tasks": [terminal]}),
        expected_revision=saved.revision,
    )
    coordinator._record_child_progress(
        manifest.batch_id,
        child.task_id,
        detail.model_copy(update={"current": 4, "percent": 50}),
    )

    assert batch_store.read_batch(manifest.batch_id).tasks[0].progress == pytest.approx(0.38)


def test_analysis_callback_is_connected_to_persisted_matching(monkeypatch):
    manifest = make_batch(1)
    child = manifest.tasks[0]
    request = batch_pipeline.task_artifacts.read_task_request(child.task_id)
    params = request["params"]
    params.material_match_strategy = "local_vision"
    batch_pipeline.task_artifacts.write_task_request(child.task_id, params)

    def match(paths, segments, *, cache_root, progress):
        progress(batch_pipeline.material_matching_workflow.MatchProgress("analysis", 1, 2, "one.jpg"))
        return type("Result", (), {"matches": (), "unused_material_ids": ()})()

    monkeypatch.setattr(
        batch_pipeline.material_matching_workflow,
        "match_persisted_materials",
        match,
    )
    coordinator = batch_pipeline.PersistentBatchCoordinator(start_worker=False)
    coordinator._analyze_persisted(manifest, child)

    saved = batch_store.read_batch(manifest.batch_id).tasks[0]
    assert saved.progress_detail.label == "画面分析"
    assert (saved.progress_detail.current, saved.progress_detail.total) == (1, 2)


def test_generation_poll_mirrors_task_snapshot_progress(monkeypatch):
    manifest = make_batch(1)
    child = manifest.tasks[0]
    snapshots = iter(
        [
            batch_pipeline.webui_task.TaskExecutionSnapshot(
                task_id=child.task_id,
                scheduled=True,
                running=True,
                state=batch_pipeline.const.TASK_STATE_PROCESSING,
                progress=72,
                videos=(),
                error=None,
                checkpoint_available=True,
                progress_stage="video",
                progress_label="视频合成",
                progress_current=3,
                progress_total=5,
            ),
            batch_pipeline.webui_task.TaskExecutionSnapshot(
                task_id=child.task_id,
                scheduled=False,
                running=False,
                state=batch_pipeline.const.TASK_STATE_COMPLETE,
                progress=100,
                videos=("final.mp4",),
                error=None,
                checkpoint_available=True,
            ),
        ]
    )
    monkeypatch.setattr(
        batch_pipeline.webui_task,
        "task_execution_snapshot",
        lambda task_id: next(snapshots),
    )
    monkeypatch.setattr(batch_pipeline.webui_task, "submit_generation", lambda *a, **k: None)
    monkeypatch.setattr(batch_pipeline.time, "sleep", lambda _: None)

    batch_pipeline.PersistentBatchCoordinator(start_worker=False)._generate_persisted(
        child, batch_id=manifest.batch_id
    )

    saved = batch_store.read_batch(manifest.batch_id).tasks[0]
    assert saved.progress == pytest.approx(0.72)
    assert saved.progress_detail.label == "视频合成"
    assert (saved.progress_detail.current, saved.progress_detail.total) == (3, 5)


def test_real_dataclass_match_result_is_serialized():
    manifest = make_batch(1)

    @dataclass(frozen=True)
    class Match:
        segment_index: int
        material_id: str
        confidence: float
        reason: str
        source: str

    result = type(
        "Result",
        (),
        {
            "matches": (Match(1, "hash", 1.0, "ok", "ai_primary"),),
            "unused_material_ids": (),
        },
    )()
    coordinator = batch_pipeline.PersistentBatchCoordinator(
        analysis_driver=lambda child: result,
        start_worker=False,
    )
    coordinator.start_batch(manifest.batch_id, BatchMode.ANALYZE_ONLY, skip_incomplete=True)
    coordinator.run_until_idle()

    child = batch_store.read_batch(manifest.batch_id).tasks[0]
    assert child.status == BatchTaskStatus.ANALYSIS_COMPLETE
    assert child.matches[0]["material_id"] == "hash"


def test_filename_order_generation_does_not_attach_display_matches(monkeypatch):
    manifest = make_batch(1)
    child = manifest.tasks[0].model_copy(
        update={"matches": [{"segment_index": 1, "material_id": "hash"}]}
    )
    captured = {}
    monkeypatch.setattr(
        batch_pipeline.task_artifacts,
        "read_task_request",
        lambda task_id: {"params": VideoParams(video_subject="x", material_match_strategy="filename_order")},
    )
    monkeypatch.setattr(
        batch_pipeline.webui_task,
        "submit_generation",
        lambda task_id, params, **kwargs: captured.update(params=params),
    )
    monkeypatch.setattr(
        batch_pipeline.webui_task,
        "task_execution_snapshot",
        lambda task_id: batch_pipeline.webui_task.TaskExecutionSnapshot(
            task_id, True, False, batch_pipeline.const.TASK_STATE_COMPLETE, 100,
            ("final.mp4",), None, False
        ),
    )

    batch_pipeline.PersistentBatchCoordinator(start_worker=False)._generate_persisted(child)

    assert captured["params"].material_matches == []


def test_resume_requeues_interrupted_paused_child_without_consuming_attempt():
    manifest = make_batch(1)
    child = manifest.tasks[0].model_copy(
        update={
            "status": BatchTaskStatus.PAUSED,
            "paused_from": BatchTaskStatus.ANALYZING,
            "analysis_attempts": 1,
        }
    )
    manifest = batch_store.write_batch(
        manifest.model_copy(
            update={
                "status": BatchStatus.PAUSED,
                "phase": batch_pipeline.BatchPhase.ANALYSIS,
                "user_paused": True,
                "tasks": [child],
            }
        ),
        expected_revision=manifest.revision,
    )
    coordinator = batch_pipeline.PersistentBatchCoordinator(start_worker=False)

    resumed = coordinator.resume_batch(manifest.batch_id)

    assert resumed.tasks[0].status == BatchTaskStatus.ANALYSIS_QUEUED
    assert resumed.tasks[0].analysis_attempts == 0


def test_review_batch_starts_generation_without_repeating_valid_analysis():
    manifest = make_batch(1)
    child = manifest.tasks[0].model_copy(
        update={
            "status": BatchTaskStatus.ANALYSIS_COMPLETE,
            "matches": [{"segment_index": 1, "material_id": "hash", "confidence": 1.0}],
            "matched_input_signature": manifest.tasks[0].input_signature,
        }
    )
    manifest = batch_store.write_batch(
        manifest.model_copy(
            update={
                "status": BatchStatus.MATCH_REVIEW,
                "phase": batch_pipeline.BatchPhase.REVIEW,
                "tasks": [child],
            }
        ),
        expected_revision=manifest.revision,
    )
    events = []
    coordinator = batch_pipeline.PersistentBatchCoordinator(
        analysis_driver=lambda item: events.append("analysis"),
        generation_driver=lambda item: events.append("generation"),
        start_worker=False,
    )

    coordinator.start_batch(manifest.batch_id, BatchMode.ANALYZE_AND_GENERATE, skip_incomplete=True)
    coordinator.run_until_idle()

    assert events == ["generation"]


def test_concurrent_starts_are_idempotent():
    manifest = make_batch(1)
    coordinator = batch_pipeline.PersistentBatchCoordinator(start_worker=False)
    barrier = threading.Barrier(2)
    errors = []

    def start():
        try:
            barrier.wait()
            coordinator.start_batch(manifest.batch_id, BatchMode.ANALYZE_ONLY, skip_incomplete=True)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=start) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []


def test_retry_with_missing_input_is_marked_incomplete(configured_root):
    manifest = make_batch(1)
    failed = manifest.tasks[0].model_copy(update={"status": BatchTaskStatus.ANALYSIS_FAILED})
    manifest = batch_store.write_batch(
        manifest.model_copy(update={"status": BatchStatus.FAILED, "tasks": [failed]}),
        expected_revision=manifest.revision,
    )
    (configured_root / failed.material_paths[0]).unlink()
    coordinator = batch_pipeline.PersistentBatchCoordinator(start_worker=False)

    retried = coordinator.retry_task(manifest.batch_id, failed.task_id)

    assert retried.tasks[0].status == BatchTaskStatus.INCOMPLETE_SKIPPED
    assert retried.tasks[0].error.stage == "preflight"


def test_persisted_error_message_redacts_credentials():
    manifest = make_batch(1)
    coordinator = batch_pipeline.PersistentBatchCoordinator(
        analysis_driver=lambda child: (_ for _ in ()).throw(
            RuntimeError("api_key=super-secret token: bearer-value")
        ),
        start_worker=False,
    )
    coordinator.start_batch(manifest.batch_id, BatchMode.ANALYZE_ONLY, skip_incomplete=True)
    coordinator.run_until_idle()

    message = batch_store.read_batch(manifest.batch_id).tasks[0].error.message
    assert "super-secret" not in message
    assert "bearer-value" not in message


def test_action_required_pauses_without_consuming_generation_attempt():
    manifest = make_batch(1)
    coordinator = batch_pipeline.PersistentBatchCoordinator(
        analysis_driver=lambda child: None,
        generation_driver=lambda child: (_ for _ in ()).throw(
            batch_pipeline.BatchActionRequired("needs adjustment")
        ),
        start_worker=False,
    )
    coordinator.start_batch(
        manifest.batch_id, BatchMode.ANALYZE_AND_GENERATE, skip_incomplete=True
    )
    coordinator.run_until_idle()

    final = batch_store.read_batch(manifest.batch_id)
    assert final.status == BatchStatus.PAUSED
    assert final.tasks[0].status == BatchTaskStatus.PAUSED
    assert final.tasks[0].generation_attempts == 0


def test_switching_root_keeps_old_batch_visible_and_new_batch_on_new_root(
    configured_root, tmp_path, monkeypatch
):
    old = make_batch(1)
    new_root = tmp_path / "new-data"
    monkeypatch.setattr(config, "save_config", lambda: None)

    storage_roots.set_current_root(new_root, active_batch_count=0)
    new = make_batch(1)

    assert (configured_root / "batches" / old.batch_id / "batch.json").is_file()
    assert (new_root / "batches" / new.batch_id / "batch.json").is_file()
    assert {item.batch_id for item in batch_store.discover_batches()} >= {
        old.batch_id,
        new.batch_id,
    }
