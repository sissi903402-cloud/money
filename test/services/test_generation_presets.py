import json
from pathlib import Path

import pytest

from app.services import generation_presets


@pytest.fixture()
def preset_root(tmp_path, monkeypatch):
    monkeypatch.setattr(
        generation_presets.storage_roots, "current_root", lambda: tmp_path
    )
    return tmp_path


def test_create_list_and_get_preset(preset_root):
    saved = generation_presets.save_preset("字幕清晰", {"font_size": 72})

    assert saved.name == "字幕清晰"
    assert generation_presets.get_preset("字幕清晰").params["font_size"] == 72
    assert [item.name for item in generation_presets.list_presets()] == ["字幕清晰"]


def test_duplicate_requires_explicit_overwrite_and_is_case_insensitive(preset_root):
    generation_presets.save_preset("Daily", {"font_size": 60})

    with pytest.raises(generation_presets.PresetConflictError):
        generation_presets.save_preset("daily", {"font_size": 70})

    updated = generation_presets.save_preset(
        "daily", {"font_size": 70}, overwrite=True
    )
    assert updated.name == "Daily"
    assert updated.params["font_size"] == 70


@pytest.mark.parametrize("name", ["", "   ", "bad/name", "bad:name", "bad*name", "name."])
def test_invalid_names_are_rejected(preset_root, name):
    with pytest.raises(generation_presets.InvalidPresetNameError):
        generation_presets.save_preset(name, {"font_size": 60})


def test_rename_delete_and_default_fallback(preset_root):
    generation_presets.save_preset("A", {"font_size": 60})
    generation_presets.set_default_name("A")
    renamed = generation_presets.rename_preset("A", "B")

    assert renamed.name == "B"
    assert generation_presets.get_default_name() == "B"

    generation_presets.delete_preset("B")
    assert generation_presets.get_default_name() is None
    assert generation_presets.list_presets() == ()


def test_corrupt_entry_and_metadata_do_not_hide_valid_presets(preset_root):
    generation_presets.save_preset("Valid", {"font_size": 60})
    store = Path(preset_root) / "presets" / "generation"
    (store / "broken.json").write_text("{", encoding="utf-8")
    (store / "metadata.json").write_text("{", encoding="utf-8")

    assert [item.name for item in generation_presets.list_presets()] == ["Valid"]
    assert generation_presets.get_default_name() is None


def test_overwrite_uses_atomic_replace(preset_root, monkeypatch):
    generation_presets.save_preset("A", {"font_size": 60})
    calls = []
    original = generation_presets.os.replace

    def record_replace(source, target):
        calls.append((Path(source), Path(target)))
        return original(source, target)

    monkeypatch.setattr(generation_presets.os, "replace", record_replace)
    generation_presets.save_preset("A", {"font_size": 66}, overwrite=True)

    assert calls
    assert calls[-1][0].suffix == ".tmp"
    assert calls[-1][1].suffix == ".json"


def test_default_must_reference_existing_preset(preset_root):
    with pytest.raises(generation_presets.PresetNotFoundError):
        generation_presets.set_default_name("Missing")


def test_projection_keeps_reusable_settings_and_drops_task_inputs():
    projected = generation_presets.project_preset_params(
        {
            "video_subject": "private subject",
            "video_script": "private script",
            "video_terms": ["private"],
            "video_materials": [{"provider": "local", "url": "C:/clip.mp4"}],
            "material_matches": [{"segment_index": 1}],
            "custom_audio_file": "C:/voice.mp3",
            "bgm_file": "C:/music.mp3",
            "font_size": 72,
            "voice_rate": 1.25,
            "subtitle_enabled": True,
            "nested": {"api_key": "secret"},
        }
    )

    assert projected["font_size"] == 72
    assert projected["voice_rate"] == 1.25
    assert projected["subtitle_enabled"] is True
    for key in (
        "video_subject",
        "video_script",
        "video_terms",
        "video_materials",
        "material_matches",
        "custom_audio_file",
        "bgm_file",
        "nested",
    ):
        assert key not in projected

