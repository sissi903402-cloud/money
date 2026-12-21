import json
from unittest.mock import Mock

import pytest
import requests

from app.services import local_vision


class _Response:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status_code = status
        self.text = json.dumps(payload)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return self.payload


def _descriptor_payload():
    return {
        "summary": "A scientist standing beside a rocket model.",
        "objects": ["scientist", "rocket model"],
        "people": ["adult man"],
        "setting": "laboratory",
        "actions": ["standing", "presenting"],
        "mood": "serious",
        "visible_text": [],
    }


def test_settings_defaults_match_local_balanced_profile():
    settings = local_vision.LocalVisionSettings.from_mapping({})
    assert settings.base_url == "http://127.0.0.1:11434"
    assert settings.model_name == "qwen3-vl:2b"
    assert settings.frame_count == 5
    assert settings.total_timeout_seconds == 600.0
    assert settings.max_concurrent_requests == 1


def test_health_distinguishes_service_and_missing_model():
    session = Mock()
    session.get.side_effect = [
        _Response({"models": [{"name": "qwen3-vl:2b"}]}),
        _Response({"models": [{"name": "other:latest"}]}),
    ]
    settings = local_vision.LocalVisionSettings.from_mapping({})

    present = local_vision.check_local_vision(settings, session=session)
    missing = local_vision.check_local_vision(settings, session=session)

    assert present.service_available is True and present.model_present is True
    assert missing.service_available is True and missing.model_present is False
    assert "ollama pull qwen3-vl:2b" in missing.guidance


def test_describe_image_sends_base64_and_parses_strict_descriptor():
    session = Mock()
    session.post.return_value = _Response(
        {"message": {"content": json.dumps(_descriptor_payload())}}
    )

    result = local_vision.describe_image(
        b"image-bytes",
        local_vision.LocalVisionSettings.from_mapping({}),
        session=session,
    )

    payload = session.post.call_args.kwargs["json"]
    assert payload["model"] == "qwen3-vl:2b"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["options"] == {
        "temperature": 0,
        "num_ctx": 2048,
        "num_predict": 384,
    }
    assert payload["format"]["properties"]["objects"]["maxItems"] == 5
    assert payload["format"]["properties"]["summary"]["maxLength"] == 240
    assert payload["messages"][0]["images"] == ["aW1hZ2UtYnl0ZXM="]
    assert result.summary.startswith("A scientist")
    assert result.objects == ("scientist", "rocket model")


def test_fenced_json_is_repaired_locally_without_a_second_model_request():
    session = Mock()
    payload = _descriptor_payload()
    payload.pop("visible_text")
    payload["people"] = [{"name": "adult man", "description": "standing"}]
    payload["ignored_extra"] = "safe to ignore"
    session.post.return_value = _Response(
        {"message": {"content": f"Analysis follows:\n```json\n{json.dumps(payload)}\n```"}}
    )

    result = local_vision.describe_image(
        b"image",
        local_vision.LocalVisionSettings.from_mapping({}),
        session=session,
    )

    assert result.setting == "laboratory"
    assert result.people == ("adult man",)
    assert result.visible_text == ()
    assert session.post.call_count == 1


def test_oom_releases_model_and_retries_once_with_a_smaller_context():
    session = Mock()
    session.post.side_effect = [
        _Response({"error": "CUDA error: out of memory"}, status=500),
        _Response({"done": True}),
        _Response({"message": {"content": json.dumps(_descriptor_payload())}}),
    ]

    result = local_vision.describe_image(
        b"image",
        local_vision.LocalVisionSettings.from_mapping({}),
        session=session,
    )

    assert result.summary.startswith("A scientist")
    assert session.post.call_count == 3
    first_request = session.post.call_args_list[0].kwargs["json"]
    retry_request = session.post.call_args_list[2].kwargs["json"]
    assert first_request["options"]["num_ctx"] == 2048
    assert retry_request["options"]["num_ctx"] == 1536
    assert session.post.call_args_list[1].kwargs["json"]["keep_alive"] == 0


def test_empty_transient_response_retries_once_without_reanalyzing_more_than_needed():
    session = Mock()
    session.post.side_effect = [
        _Response({"message": {"content": ""}, "done": False}),
        _Response({"message": {"content": json.dumps(_descriptor_payload())}, "done": True}),
    ]

    result = local_vision.describe_image(
        b"image",
        local_vision.LocalVisionSettings.from_mapping({}),
        session=session,
    )

    assert result.setting == "laboratory"
    assert session.post.call_count == 2
    assert session.post.call_args_list[1].kwargs["json"]["options"]["num_ctx"] == 1536


def test_timeout_and_second_invalid_response_are_actionable():
    settings = local_vision.LocalVisionSettings.from_mapping(
        {"request_timeout_seconds": 0.01, "total_timeout_seconds": 0.02}
    )
    timeout_session = Mock()
    timeout_session.post.side_effect = requests.Timeout("slow")
    with pytest.raises(local_vision.LocalVisionError, match="timed out"):
        local_vision.describe_image(b"image", settings, session=timeout_session)

    invalid_session = Mock()
    invalid_session.post.return_value = _Response(
        {"message": {"content": "not-json"}}
    )
    with pytest.raises(local_vision.LocalVisionError, match="valid descriptor JSON"):
        local_vision.describe_image(b"image", settings, session=invalid_session)
    assert invalid_session.post.call_count == 1


def test_release_model_uses_keep_alive_zero():
    session = Mock()
    session.post.return_value = _Response({"done": True})
    settings = local_vision.LocalVisionSettings.from_mapping({})

    local_vision.release_model(settings, session=session)

    assert session.post.call_args.args[0].endswith("/api/generate")
    assert session.post.call_args.kwargs["json"] == {
        "model": "qwen3-vl:2b",
        "keep_alive": 0,
    }
