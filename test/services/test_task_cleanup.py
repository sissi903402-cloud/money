import pytest

from app.config import config
from app.services import task_cleanup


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


@pytest.fixture
def task_tree(configured_root):
    root = configured_root / "tasks" / "task-1"
    uploads = root / "uploaded-materials"
    uploads.mkdir(parents=True)
    uploaded = uploads / "1.jpg"
    uploaded.write_bytes(b"upload")
    intermediate = root / "audio.mp3"
    intermediate.write_bytes(b"audio")
    final = root / "final-1.mp4"
    final.write_bytes(b"final")
    request = root / "task-request.json"
    request.write_text("{}", encoding="utf-8")
    selection = root / "material-selection.json"
    selection.write_text("{}", encoding="utf-8")
    thumbnail = root / "thumbnail.jpg"
    thumbnail.write_bytes(b"thumb")
    return root, uploaded, intermediate, final, request, selection, thumbnail


def test_clean_reclaimable_preserves_final_config_matches_and_thumbnail(task_tree):
    root, uploaded, intermediate, final, request, selection, thumbnail = task_tree

    result = task_cleanup.clean_reclaimable(task_cleanup.build_cleanup_plan("task-1"))

    assert result.deleted_bytes > 0
    assert final.exists()
    assert request.exists()
    assert selection.exists()
    assert thumbnail.exists()
    assert not uploaded.exists()
    assert not intermediate.exists()


def test_cleanup_rejects_parent_escape_and_symlink(task_tree, tmp_path):
    root = task_tree[0]
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"keep")
    plan = task_cleanup.CleanupPlan(
        task_id="task-1",
        task_root=root,
        entries=(task_cleanup.CleanupEntry(outside, outside.stat().st_size),),
        reclaimable_bytes=outside.stat().st_size,
    )

    with pytest.raises(task_cleanup.UnsafeCleanupPath):
        task_cleanup.clean_reclaimable(plan)
    assert outside.read_bytes() == b"keep"


def test_cleanup_rejects_symlinked_task_root(configured_root, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    keep = outside / "uploaded-materials" / "keep.bin"
    keep.parent.mkdir()
    keep.write_bytes(b"keep")
    tasks = configured_root / "tasks"
    tasks.mkdir()
    link = tasks / "linked-task"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are not available")

    with pytest.raises(task_cleanup.UnsafeCleanupPath):
        task_cleanup.build_cleanup_plan("linked-task")
    assert keep.exists()


def test_cleanup_does_not_delete_file_added_after_plan(task_tree):
    root = task_tree[0]
    plan = task_cleanup.build_cleanup_plan("task-1")
    late = root / "uploaded-materials" / "late.bin"
    late.write_bytes(b"late")

    task_cleanup.clean_reclaimable(plan)

    assert late.read_bytes() == b"late"


def test_validate_final_outputs_requires_probeable_nonempty_final(
    task_tree, monkeypatch
):
    root = task_tree[0]
    empty = root / "final-2.mp4"
    empty.write_bytes(b"")
    monkeypatch.setattr(task_cleanup.fast_video, "probe_media", lambda path: object())
    assert task_cleanup.validate_final_outputs("task-1") == (root / "final-1.mp4",)

    monkeypatch.setattr(
        task_cleanup.fast_video,
        "probe_media",
        lambda path: (_ for _ in ()).throw(ValueError("bad")),
    )
    assert task_cleanup.validate_final_outputs("task-1") == ()


def test_storage_usage_separates_final_and_reclaimable(task_tree, configured_root):
    usage = {item.category: item for item in task_cleanup.storage_usage(configured_root)}
    assert usage["task_reclaimable"].bytes > 0
    assert usage["finals"].bytes == len(b"final")
    assert {"video_cache", "image_cache", "material_search_cache", "vision_cache", "temp"} <= set(usage)


def test_cleanup_plan_marks_when_retry_inputs_will_be_removed(task_tree):
    plan = task_cleanup.build_cleanup_plan("task-1")

    assert plan.removes_retry_inputs is True


def test_intermediate_only_cleanup_does_not_claim_retry_inputs(configured_root):
    root = configured_root / "tasks" / "intermediate-only"
    root.mkdir(parents=True)
    (root / "audio.mp3").write_bytes(b"audio")
    (root / "task-request.json").write_text("{}", encoding="utf-8")

    plan = task_cleanup.build_cleanup_plan("intermediate-only")

    assert plan.removes_retry_inputs is False
