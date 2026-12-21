from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from app.config import config
from app.models.batch import (
    BatchProgressDetail,
    BatchManifest,
    BatchMode,
    BatchPhase,
    BatchStatus,
    BatchTaskRecord,
    BatchTaskStatus,
)
from app.services import batch_store, storage_roots
from app.models.schema import ScriptSegmentParams, VideoParams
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


def sample_manifest(batch_id="batch-1", status=BatchStatus.PENDING):
    now = datetime.now(timezone.utc)
    return BatchManifest(
        root_id=storage_roots.configured_roots()[0].root_id,
        batch_id=batch_id,
        title="测试批次",
        created_at=now,
        updated_at=now,
        mode=BatchMode.ANALYZE_AND_GENERATE,
        status=status,
        phase=BatchPhase.PENDING,
        tasks=[
            BatchTaskRecord(
                index=1,
                task_id="task-1",
                status=BatchTaskStatus.PENDING,
                request_path="tasks/task-1/task-request.json",
            ),
            BatchTaskRecord(
                index=2,
                task_id="task-2",
                status=BatchTaskStatus.ANALYSIS_COMPLETE,
                request_path="tasks/task-2/task-request.json",
                matches=[{"segment": 1, "material_id": "a"}],
            ),
        ],
    )


def test_batch_manifest_round_trips_all_child_states():
    saved = batch_store.create_batch(sample_manifest())
    assert batch_store.read_batch(saved.batch_id) == saved


def test_batch_manifest_round_trips_structured_progress():
    detail = BatchProgressDetail(
        stage="visual_analysis",
        label="画面分析",
        current=3,
        total=8,
        percent=38,
        message="正在分析第 4 个素材",
        updated_at=datetime.now(timezone.utc),
    )
    manifest = sample_manifest()
    manifest.tasks[0].progress = 0.38
    manifest.tasks[0].progress_detail = detail

    saved = batch_store.create_batch(manifest)
    restored = batch_store.read_batch(saved.batch_id)

    assert restored.tasks[0].progress == 0.38
    assert restored.tasks[0].progress_detail == detail


def test_legacy_batch_without_progress_detail_uses_defaults():
    payload = sample_manifest().model_dump(mode="json")
    for child in payload["tasks"]:
        child.pop("progress_detail", None)

    restored = BatchManifest.model_validate(payload)

    assert all(child.progress_detail is None for child in restored.tasks)


def test_atomic_write_preserves_previous_manifest_when_replace_fails():
    saved = batch_store.create_batch(sample_manifest())
    changed = saved.model_copy(update={"title": "changed"})

    with patch("app.services.batch_store.os.replace", side_effect=OSError("disk")):
        with pytest.raises(OSError, match="disk"):
            batch_store.write_batch(changed, expected_revision=saved.revision)

    assert batch_store.read_batch(saved.batch_id) == saved


def test_stale_revision_cannot_overwrite_newer_state():
    first = batch_store.create_batch(sample_manifest())
    latest = batch_store.write_batch(
        first.model_copy(update={"title": "latest"}),
        expected_revision=first.revision,
    )

    with pytest.raises(batch_store.BatchConflictError):
        batch_store.write_batch(
            first.model_copy(update={"title": "stale"}),
            expected_revision=first.revision,
        )
    assert batch_store.read_batch(first.batch_id) == latest


def test_discovery_reads_available_historical_roots_and_skips_bad_json(
    configured_root, tmp_path
):
    current_saved = batch_store.create_batch(sample_manifest("current"))
    historical = tmp_path / "historical"
    config.app["historical_data_roots"] = [str(historical)]
    old = sample_manifest("old").model_copy(
        update={"root_id": storage_roots.configured_roots()[1].root_id}
    )
    target = historical / "batches" / "old"
    target.mkdir(parents=True)
    (target / "batch.json").write_text(old.model_dump_json(indent=2), encoding="utf-8")
    bad = historical / "batches" / "bad"
    bad.mkdir()
    (bad / "batch.json").write_text("{bad", encoding="utf-8")

    assert {item.batch_id for item in batch_store.discover_batches()} == {
        current_saved.batch_id,
        old.batch_id,
    }


def test_manifest_rejects_duplicate_indexes_and_absolute_paths():
    manifest = sample_manifest().model_dump()
    manifest["tasks"][1]["index"] = 1
    with pytest.raises(ValueError):
        BatchManifest.model_validate(manifest)

    manifest = sample_manifest().model_dump()
    manifest["tasks"][0]["request_path"] = "C:/secret/request.json"
    with pytest.raises(ValueError):
        BatchManifest.model_validate(manifest)


def _draft(index: int, script: str, content: bytes = b"image") -> BatchDraftTask:
    return BatchDraftTask(
        index=index,
        params=VideoParams(
            video_subject=f"task {index}",
            video_script=script,
            video_source="local",
            voice_name="zh-CN-XiaoxiaoNeural-Female",
        ),
        segments=(ScriptSegmentParams(index=1, title="镜头", text=script),),
        uploads=(UploadPayload(name=f"{index}.jpg", content=content),),
        match_strategy="filename_order",
    )


def test_save_pending_batch_copies_uploads_and_writes_task_requests(configured_root):
    saved = batch_store.save_pending_batch(
        batch_id=None,
        title="batch",
        settings={},
        tasks=[_draft(1, "第一段")],
        auto_clean=False,
    )
    child = saved.tasks[0]
    assert child.status == BatchTaskStatus.PENDING
    assert (configured_root / child.material_paths[0]).read_bytes() == b"image"
    from app.services import task_artifacts

    request = task_artifacts.read_task_request(child.task_id)
    assert request["params"].video_source == "local"
    assert request["params"].script_segments[0].text == "第一段"


def test_pending_batch_round_trips_balanced_rounded_subtitle_settings(
    configured_root,
):
    base = _draft(1, "圆角字幕批量任务")
    params = base.params.model_copy(
        update={
            "video_generation_mode": "balanced",
            "text_background_color": "#123456",
            "rounded_subtitle_background": True,
        }
    )
    draft = BatchDraftTask(
        index=base.index,
        params=params,
        segments=base.segments,
        uploads=base.uploads,
        match_strategy=base.match_strategy,
    )

    saved = batch_store.save_pending_batch(
        batch_id=None,
        title="rounded subtitles",
        settings={},
        tasks=[draft],
        auto_clean=False,
    )
    restored = batch_store.load_batch_editor(saved.batch_id).tasks[0].params

    assert restored.video_generation_mode == "balanced"
    assert restored.text_background_color == "#123456"
    assert restored.rounded_subtitle_background is True


def test_editing_one_task_invalidates_only_that_tasks_match_and_generation(
    configured_root,
):
    saved = batch_store.save_pending_batch(
        batch_id=None,
        title="batch",
        settings={},
        tasks=[_draft(1, "one"), _draft(2, "two")],
        auto_clean=False,
    )
    completed = []
    for child in saved.tasks:
        completed.append(
            child.model_copy(
                update={
                    "status": BatchTaskStatus.COMPLETE,
                    "matches": [{"segment_index": 1}],
                    "output_paths": [f"tasks/{child.task_id}/final-1.mp4"],
                }
            )
        )
    saved = batch_store.write_batch(
        saved.model_copy(update={"tasks": completed}),
        expected_revision=saved.revision,
    )
    old_material = configured_root / saved.tasks[0].material_paths[0]
    assert old_material.read_bytes() == b"image"

    changed = batch_store.save_pending_batch(
        batch_id=saved.batch_id,
        title="batch",
        settings={},
        tasks=[_draft(1, "edited", b"new-image"), _draft(2, "two")],
        auto_clean=False,
    )

    assert changed.tasks[0].status == BatchTaskStatus.PENDING
    assert changed.tasks[0].matches == []
    assert changed.tasks[0].output_paths == []
    assert changed.tasks[0].task_id != saved.tasks[0].task_id
    assert old_material.read_bytes() == b"image"
    assert changed.tasks[1].status == BatchTaskStatus.COMPLETE
    assert changed.tasks[1].matches == [{"segment_index": 1}]


def test_manifest_settings_are_recursively_sanitized():
    saved = batch_store.save_pending_batch(
        batch_id=None,
        title="batch",
        settings={
            "provider": {"api_key": "secret", "model": "safe"},
            "paid_confirmation": True,
        },
        tasks=[_draft(1, "one")],
        auto_clean=False,
    )

    assert saved.settings == {"provider": {"model": "safe"}}


def test_preflight_blocks_batch_when_estimated_space_is_unavailable(monkeypatch):
    saved = batch_store.save_pending_batch(
        batch_id=None,
        title="batch",
        settings={},
        tasks=[_draft(1, "one")],
        auto_clean=False,
    )
    real = batch_store.shutil.disk_usage
    monkeypatch.setattr(
        batch_store.shutil,
        "disk_usage",
        lambda path: type("Usage", (), {"free": 1, "total": 2, "used": 1})(),
    )
    try:
        issues = batch_store.preflight(saved)
    finally:
        monkeypatch.setattr(batch_store.shutil, "disk_usage", real)

    assert "insufficient_storage" in {issue.code for issue in issues}


def test_preflight_reports_missing_and_changed_material():
    saved = batch_store.save_pending_batch(
        batch_id=None,
        title="batch",
        settings={},
        tasks=[_draft(1, "one")],
        auto_clean=False,
    )
    material = storage_roots.current_root() / saved.tasks[0].material_paths[0]
    material.write_bytes(b"changed")

    issues = batch_store.preflight(saved)

    assert {issue.code for issue in issues} == {"material_hash_mismatch"}
