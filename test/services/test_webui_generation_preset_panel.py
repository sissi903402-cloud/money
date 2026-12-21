import pytest

from app.models.schema import VideoParams
from app.services import generation_presets
from webui import generation_preset_panel


@pytest.fixture()
def preset_root(tmp_path, monkeypatch):
    monkeypatch.setattr(
        generation_presets.storage_roots, "current_root", lambda: tmp_path
    )
    return tmp_path


def test_control_changes_alone_do_not_save(preset_root):
    params = VideoParams(video_subject="", font_size=80)

    assert generation_preset_panel.list_named_presets() == ()
    assert generation_presets.list_presets() == ()
    assert params.font_size == 80


def test_save_apply_update_and_save_as_are_explicit(preset_root):
    params = VideoParams(video_subject="", font_size=60)
    generation_preset_panel.save_named_preset("A", params)
    generation_preset_panel.save_named_preset("B", params.model_copy(update={"font_size": 70}))

    with pytest.raises(generation_presets.PresetConflictError):
        generation_preset_panel.save_named_preset("A", params)

    generation_preset_panel.save_named_preset(
        "A", params.model_copy(update={"font_size": 88}), overwrite=True
    )
    state = {}
    generation_preset_panel.queue_preset_application("A", "single", state)

    assert state["named_generation_preset_payload"]["font_size"] == 88
    assert state["named_generation_preset_context"] == "single"
    assert [item.name for item in generation_preset_panel.list_named_presets()] == [
        "A",
        "B",
    ]


def test_rename_delete_and_default_management(preset_root):
    generation_preset_panel.save_named_preset(
        "Old", VideoParams(video_subject="", font_size=60)
    )
    generation_preset_panel.rename_named_preset("Old", "New")
    generation_preset_panel.set_default_named_preset("New")

    assert generation_presets.get_default_name() == "New"

    generation_preset_panel.delete_named_preset("New")
    assert generation_presets.get_default_name() is None


def test_missing_or_corrupt_preset_cannot_be_queued(preset_root):
    with pytest.raises(generation_presets.PresetNotFoundError):
        generation_preset_panel.queue_preset_application("Missing", "batch", {})


def test_startup_precedence_and_apply_once(preset_root):
    generation_preset_panel.save_named_preset(
        "Default", VideoParams(video_subject="", font_size=66)
    )
    generation_preset_panel.set_default_named_preset("Default")

    fresh = {}
    source, payload = generation_preset_panel.take_startup_preset(fresh)
    assert source == "default"
    assert payload["font_size"] == 66
    assert generation_preset_panel.take_startup_preset(fresh) == (None, None)

    explicit = {
        "named_generation_preset_payload": {"font_size": 70},
        "settings_preset_payload": {"font_size": 80},
    }
    assert generation_preset_panel.take_startup_preset(explicit) == (
        "named",
        {"font_size": 70},
    )
    assert "settings_preset_payload" not in explicit

    restored = {
        "named_generation_preset_payload": {"font_size": 70},
        "settings_preset_payload": {"font_size": 80},
    }
    assert generation_preset_panel.take_startup_preset(
        restored, restore_pending=True
    ) == ("restore", None)
    assert "named_generation_preset_payload" not in restored
    assert "settings_preset_payload" not in restored


def test_json_import_never_creates_named_preset(preset_root):
    state = {"settings_preset_payload": {"font_size": 90}}

    source, payload = generation_preset_panel.take_startup_preset(state)

    assert source == "import"
    assert payload == {"font_size": 90}
    assert generation_presets.list_presets() == ()

