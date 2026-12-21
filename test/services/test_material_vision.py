from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from PIL import Image

from app.services import material_vision
from app.services.local_vision import LocalVisionError, LocalVisionSettings, VisualDescriptor


def _image(path: Path, color=(20, 40, 60)) -> None:
    Image.new("RGB", (80, 50), color).save(path)


def _descriptor(summary="画面") -> VisualDescriptor:
    return VisualDescriptor(summary, ("物体",), (), "室内", ("静止",), "平静", ())


def test_direct_image_analysis_builds_jpeg_and_caches(tmp_path):
    source = tmp_path / "one.png"
    _image(source)
    describe = Mock(return_value=_descriptor())
    settings = LocalVisionSettings.from_mapping({})

    first = material_vision.analyze_material(source, settings, tmp_path / "cache", describe=describe)
    second = material_vision.analyze_material(source, settings, tmp_path / "cache", describe=describe)

    assert first.material_id == second.material_id
    assert first.descriptor.summary == "画面"
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert describe.call_count == 1
    with Image.open(BytesIO(describe.call_args.args[0])) as sheet:
        assert sheet.format == "JPEG"
        assert sheet.width <= material_vision.MAX_CONTACT_SHEET_WIDTH


def test_video_samples_five_representative_positions(tmp_path):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    clip = Mock(duration=10.0)
    clip.get_frame.side_effect = lambda timestamp: np.full(
        (20, 30, 3), int(timestamp * 10), dtype=np.uint8
    )
    clip.__enter__ = Mock(return_value=clip)
    clip.__exit__ = Mock(return_value=False)

    with patch.object(material_vision, "VideoFileClip", return_value=clip):
        data = material_vision.build_material_contact_sheet(source, frame_count=5)

    assert clip.get_frame.call_count == 5
    timestamps = [call.args[0] for call in clip.get_frame.call_args_list]
    assert timestamps == sorted(timestamps)
    assert timestamps[0] == pytest.approx(0.0)
    assert timestamps[-1] < 10.0
    with Image.open(BytesIO(data)) as sheet:
        assert sheet.width > sheet.height


def test_short_video_deduplicates_rounded_timestamps(tmp_path):
    source = tmp_path / "tiny.mp4"
    source.write_bytes(b"video")
    clip = Mock(duration=0.001)
    clip.get_frame.return_value = np.zeros((10, 10, 3), dtype=np.uint8)
    clip.__enter__ = Mock(return_value=clip)
    clip.__exit__ = Mock(return_value=False)

    with patch.object(material_vision, "VideoFileClip", return_value=clip):
        material_vision.build_material_contact_sheet(source, frame_count=5)

    assert clip.get_frame.call_count == 1


def test_corrupt_media_names_exact_file(tmp_path):
    source = tmp_path / "broken.mp4"
    source.write_bytes(b"broken")
    with patch.object(material_vision, "VideoFileClip", side_effect=OSError("decode")):
        with pytest.raises(material_vision.MaterialVisionError, match="broken.mp4"):
            material_vision.build_material_contact_sheet(source)


def test_cache_invalidates_for_content_model_frame_count_and_prompt(tmp_path, monkeypatch):
    source = tmp_path / "one.png"
    _image(source)
    describe = Mock(return_value=_descriptor())
    cache = tmp_path / "cache"
    default = LocalVisionSettings.from_mapping({})

    material_vision.analyze_material(source, default, cache, describe=describe)
    _image(source, (90, 80, 70))
    material_vision.analyze_material(source, default, cache, describe=describe)
    material_vision.analyze_material(
        source,
        LocalVisionSettings.from_mapping({"model_name": "another"}),
        cache,
        describe=describe,
    )
    material_vision.analyze_material(
        source,
        LocalVisionSettings.from_mapping({"frame_count": 3}),
        cache,
        describe=describe,
    )
    monkeypatch.setattr(material_vision, "DESCRIPTOR_PROMPT_VERSION", "changed")
    material_vision.analyze_material(source, default, cache, describe=describe)

    assert describe.call_count == 5


def test_analysis_error_names_the_exact_failed_material(tmp_path):
    source = tmp_path / "problem-image.png"
    _image(source)
    describe = Mock(side_effect=LocalVisionError("CUDA out of memory"))

    with pytest.raises(
        material_vision.MaterialVisionError,
        match=r"problem-image\.png.*CUDA out of memory",
    ):
        material_vision.analyze_material(
            source,
            LocalVisionSettings.from_mapping({}),
            tmp_path / "cache",
            describe=describe,
        )

