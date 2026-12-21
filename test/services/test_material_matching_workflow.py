from contextlib import contextmanager
from dataclasses import dataclass

from app.services import material_matching_workflow as workflow
from app.services.material_matcher import MaterialMatch, MaterialMatchResult
from app.services.material_vision import MaterialAnalysis
from app.services.segmented_script import ScriptSegment


@dataclass
class Settings:
    request_timeout_seconds: float = 2.0


@contextmanager
def acquired(*args, **kwargs):
    yield


def fake_analysis(path, settings, cache_root):
    return MaterialAnalysis(
        material_id=path.stem,
        material_path=str(path),
        content_sha256=path.stem,
        descriptor=None,
        cache_key=path.stem,
        cache_hit=False,
        elapsed_seconds=0,
    )


def test_match_persisted_materials_sorts_filename_and_reports_progress(
    tmp_path, monkeypatch
):
    path2 = tmp_path / "2.jpg"
    path1 = tmp_path / "1.jpg"
    path2.write_bytes(b"two")
    path1.write_bytes(b"one")
    segments = (ScriptSegment(1, "one", "hello"),)
    events = []
    monkeypatch.setattr(workflow.local_vision, "configured_settings", Settings)
    monkeypatch.setattr(workflow.local_vision, "check_local_vision", lambda s: type("H", (), {"service_available": True, "model_present": True, "error": "", "guidance": ""})())
    monkeypatch.setattr(workflow.local_vision, "release_model", lambda s: None)
    monkeypatch.setattr(workflow.video_resource_gate, "acquire_local_vision", acquired)
    monkeypatch.setattr(workflow.material_vision, "analyze_material", fake_analysis)
    monkeypatch.setattr(
        workflow.material_matcher,
        "match_material_pool",
        lambda segments, analyses, settings, **kwargs: MaterialMatchResult(
            matches=(MaterialMatch(1, analyses[0].material_id, 1.0, "ok"),),
            unused_material_ids=(analyses[1].material_id,),
        ),
    )

    result = workflow.match_persisted_materials(
        [path2, path1], segments, cache_root=tmp_path / "cache", progress=events.append
    )

    assert result.name_by_id[result.matches[0].material_id] == "1.jpg"
    assert events[-1].stage == "complete"
    assert result.unused_material_ids == ("2",)


def test_matching_reuses_analysis_and_match_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "1.jpg"
    path.write_bytes(b"one")
    segments = (ScriptSegment(1, "one", "hello"),)
    checkpoints = []
    monkeypatch.setattr(workflow.local_vision, "configured_settings", Settings)
    monkeypatch.setattr(workflow.local_vision, "check_local_vision", lambda s: type("H", (), {"service_available": True, "model_present": True, "error": "", "guidance": ""})())
    monkeypatch.setattr(workflow.local_vision, "release_model", lambda s: None)
    monkeypatch.setattr(workflow.video_resource_gate, "acquire_local_vision", acquired)
    monkeypatch.setattr(workflow.material_vision, "analyze_material", fake_analysis)

    def match(segments, analyses, settings, *, checkpoint_path, progress):
        checkpoints.append(checkpoint_path)
        return MaterialMatchResult(
            matches=(MaterialMatch(1, analyses[0].material_id, 1.0, "ok"),),
            unused_material_ids=(),
        )

    monkeypatch.setattr(workflow.material_matcher, "match_material_pool", match)

    first = workflow.match_persisted_materials([path], segments, cache_root=tmp_path / "cache")
    second = workflow.match_persisted_materials([path], segments, cache_root=tmp_path / "cache")

    assert second.signature == first.signature
    assert checkpoints[0] == checkpoints[1]
