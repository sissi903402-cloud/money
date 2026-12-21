from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
from types import SimpleNamespace
import pytest

from app.services import project_speed as speed, voice


def test_parallel_voice_is_single_flight_and_guarded(tmp_path, monkeypatch):
    speed.save(tmp_path / speed.OPTIONS, dict(reuse=False, parallel=True))
    params = SimpleNamespace(
        voice_name="fish_audio:test", voice_rate=1, custom_audio_file=None
    )

    def synthesize(**kwargs):
        (tmp_path / "audio.mp3").write_bytes(b"mock voice")
        return voice.restore_sub_maker({})

    submit = Mock(side_effect=synthesize)
    monkeypatch.setattr(voice, "tts", submit)
    monkeypatch.setattr(voice, "get_audio_duration", lambda path: 2.0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(speed.prepare_voice, tmp_path, params, "第一条", ahead=flag)
            for flag in (True, False)
        ]
        assert all(f.result()[1] == 2 for f in futures)
    assert submit.call_count == 1
    submit.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        speed.prepare_voice(tmp_path, params, "新稿")
    with pytest.raises(ValueError, match="阻止重复"):
        speed.prepare_voice(tmp_path, params, "新稿")
    assert submit.call_count == 2


def test_no_paid_lookahead_without_opt_in(tmp_path, monkeypatch):
    speed.save(tmp_path / speed.OPTIONS, dict(reuse=True, parallel=False))
    params = SimpleNamespace(
        voice_name="fish_audio:test", voice_rate=1, custom_audio_file=None
    )
    submit = Mock()
    monkeypatch.setattr(voice, "tts", submit)
    assert speed.prepare_voice(tmp_path, params, "文案", ahead=True) is None
    submit.assert_not_called()


def test_resource_backoff(tmp_path, monkeypatch):
    monkeypatch.setattr(speed, "free_memory", lambda: 0.5)
    assert not speed.resources_ready(tmp_path)


def test_project_url():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("webui/Main.py", default_timeout=60)
    app.query_params["mode"] = "projects"
    app.run()
    assert not app.exception
    assert app.radio(key="creation_workflow_mode").value == "project_import"
