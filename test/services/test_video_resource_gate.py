import pytest

from app.services import video_resource_gate


def test_local_vision_waits_for_the_same_heavy_gpu_slot_as_video_encoding(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(video_resource_gate, "_LOCK_ROOT", tmp_path)

    with video_resource_gate.acquire_video_encoder("video-task", 0.1):
        with pytest.raises(TimeoutError, match="local vision"):
            with video_resource_gate.acquire_local_vision("analysis-task", 0.01):
                pass
