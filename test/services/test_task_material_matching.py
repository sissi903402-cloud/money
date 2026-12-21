import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest

from app.models.schema import (
    MaterialInfo,
    MaterialMatchParams,
    ScriptSegmentParams,
    VideoParams,
)
from app.services import task, task_artifacts


def _material_pool(root: Path, count: int):
    upload_root = root / "uploaded-materials"
    upload_root.mkdir(parents=True)
    materials = []
    hashes = []
    for index in range(1, count + 1):
        path = upload_root / f"{index:03d}.jpg"
        payload = f"material-{index}".encode()
        path.write_bytes(payload)
        materials.append(MaterialInfo(provider="local", url=str(path)))
        hashes.append(hashlib.sha256(payload).hexdigest())
    return materials, hashes


def _params(materials, hashes, segment_count, *, strategy="local_vision"):
    return VideoParams(
        video_subject="匹配测试",
        video_source="local",
        video_materials=materials,
        script_segments=[
            ScriptSegmentParams(index=index, title=f"镜头{index}", text=f"第{index}段")
            for index in range(1, segment_count + 1)
        ],
        material_matches=[
            MaterialMatchParams(
                segment_index=index,
                material_id=hashes[index - 1],
                confidence=0.9,
                reason="测试",
                source="ai_primary",
            )
            for index in range(1, segment_count + 1)
        ] if strategy == "local_vision" else [],
        material_match_strategy=strategy,
    )


def test_selected_thirty_matches_reorder_a_forty_seven_material_pool(tmp_path):
    materials, hashes = _material_pool(tmp_path, 47)
    params = _params(materials, hashes, 30)
    params.material_matches = list(reversed(params.material_matches))

    with (
        patch.object(task.utils, "task_dir", return_value=str(tmp_path)),
        patch.object(task_artifacts.utils, "task_dir", return_value=str(tmp_path)),
    ):
        selected = task.order_task_local_materials("task-1", params)
        report = task_artifacts.read_material_selection("task-1")

    assert len(selected) == 30
    assert [Path(item.url).name for item in selected] == [f"{index:03d}.jpg" for index in range(1, 31)]
    assert report["selected_material_ids"] == hashes[:30]
    assert report["unused_material_ids"] == hashes[30:]
    assert report["source_counts"] == {"ai_primary": 30}
    assert len(report["canonical_segment_signature"]) == 64


@pytest.mark.parametrize("failure", ["unknown", "duplicate", "missing"])
def test_invalid_selected_subset_fails_before_encoding(tmp_path, failure):
    materials, hashes = _material_pool(tmp_path, 3)
    params = _params(materials, hashes, 2)
    if failure == "unknown":
        params.material_matches[0].material_id = "f" * 64
    elif failure == "duplicate":
        params.material_matches[1].material_id = params.material_matches[0].material_id
    else:
        params.material_matches.pop()

    with patch.object(task.utils, "task_dir", return_value=str(tmp_path)):
        with pytest.raises(ValueError):
            task.order_task_local_materials("task-1", params)


def test_filename_order_selects_first_segments_and_reports_surplus(tmp_path):
    materials, hashes = _material_pool(tmp_path, 5)
    params = _params(materials, hashes, 3, strategy="filename_order")

    with (
        patch.object(task.utils, "task_dir", return_value=str(tmp_path)),
        patch.object(task_artifacts.utils, "task_dir", return_value=str(tmp_path)),
    ):
        selected = task.order_task_local_materials("task-1", params)
        report = task_artifacts.read_material_selection("task-1")

    assert [Path(item.url).name for item in selected] == ["001.jpg", "002.jpg", "003.jpg"]
    assert report["selected_material_ids"] == hashes[:3]
    assert report["unused_material_ids"] == hashes[3:]
    assert report["source_counts"] == {"filename_order": 3}
