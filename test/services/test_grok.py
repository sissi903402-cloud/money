import base64
from contextlib import contextmanager
from unittest.mock import Mock, patch

import pytest
import requests

from app.config import config
from app.services import grok


def response(body):
    return Mock(status_code=200, json=Mock(return_value=body))


@contextmanager
def configured_grok():
    with patch.dict(
        config.app,
        {"grok_video_api_key": "secret", "grok_resolution": "720p"},
    ):
        yield


@contextmanager
def mocked_done_task(task_id):
    with (
        patch.object(
            grok.requests, "post", return_value=response({"request_id": task_id})
        ) as post,
        patch.object(
            grok.requests,
            "get",
            return_value=response(
                {
                    "status": "done",
                    "video": {
                        "url": "https://video.example/a.mp4",
                        "duration": 6,
                    },
                }
            ),
        ),
    ):
        yield post


def test_image_video_sends_data_uri_without_aspect_ratio(tmp_path):
    frame = tmp_path / "frame.png"
    frame.write_bytes(b"frame-bytes")

    with configured_grok(), mocked_done_task("img-1") as post:
        result = grok.generate_image_video(
            image_path=frame,
            image_mime_type="image/png",
            prompt="Slow push in",
            duration=7,
            resolution="720p",
        )

    payload = post.call_args.kwargs["json"]
    assert payload["model"] == "grok-imagine-video"
    assert payload["image"]["url"] == (
        "data:image/png;base64," + base64.b64encode(b"frame-bytes").decode()
    )
    assert "aspect_ratio" not in payload
    assert result.remote_task_id == "img-1"


def test_text_video_payload_remains_text_only():
    with configured_grok(), mocked_done_task("text-1") as post:
        grok.generate_videos("city", 5)

    assert "image" not in post.call_args.kwargs["json"]
    assert post.call_args.kwargs["json"]["aspect_ratio"] == "9:16"


def test_image_submission_callback_runs_once_before_first_poll(tmp_path):
    frame = tmp_path / "frame.png"
    frame.write_bytes(b"frame-bytes")
    events = []

    def poll(*args, **kwargs):
        events.append("poll")
        return response({"status": "failed"})

    with (
        configured_grok(),
        patch.object(grok.requests, "post", return_value=response({"request_id": "paid-1"})) as post,
        patch.object(grok.requests, "get", side_effect=poll),
    ):
        result = grok.generate_image_video(
            image_path=frame, image_mime_type="image/png", prompt="Move slowly",
            duration=4, resolution="720p",
            on_submitted=lambda task_id: events.append(task_id),
        )

    assert result is None
    assert events == ["paid-1", "poll"]
    assert post.call_count == 1


def test_submission_callback_failure_is_uncertain_without_poll_or_retry(tmp_path):
    frame = tmp_path / "frame.png"
    frame.write_bytes(b"frame-bytes")

    def fail_persistence(task_id):
        raise OSError("private callback details")

    with (
        configured_grok(),
        patch.object(grok.requests, "post", return_value=response({"request_id": "paid-1"})) as post,
        patch.object(grok.requests, "get") as get,
    ):
        with pytest.raises(grok.GrokUnconfirmedTaskError) as caught:
            grok.generate_image_video(
                image_path=frame, image_mime_type="image/png", prompt="Move slowly",
                duration=4, resolution="720p", on_submitted=fail_persistence,
            )

    assert caught.value.task_id == "paid-1"
    assert "private callback details" not in str(caught.value)
    assert post.call_count == 1 and get.call_count == 0


@pytest.mark.parametrize(
    ("image_path", "image_mime_type", "prompt", "duration", "resolution"),
    [
        ("missing.png", "image/png", "Slow push in", 7, "720p"),
        ("frame.png", "image/gif", "Slow push in", 7, "720p"),
        ("frame.png", "image/png", "Slow push in", 7, "1080p"),
        ("frame.png", "image/png", "   ", 7, "720p"),
        ("frame.png", "image/png", "Slow push in", 0, "720p"),
        ("frame.png", "image/png", "Slow push in", 16, "720p"),
    ],
)
def test_image_video_invalid_local_input_fails_before_post(
    tmp_path, image_path, image_mime_type, prompt, duration, resolution
):
    if image_path == "frame.png":
        (tmp_path / image_path).write_bytes(b"frame-bytes")

    with configured_grok(), patch.object(grok.requests, "post") as post:
        with pytest.raises(grok.GrokError):
            grok.generate_image_video(
                image_path=tmp_path / image_path,
                image_mime_type=image_mime_type,
                prompt=prompt,
                duration=duration,
                resolution=resolution,
            )

    post.assert_not_called()


def test_protocol():
    with patch.dict(config.app, {'grok_video_api_key': 'secret', 'grok_resolution': '720p'}), patch.object(grok.requests, 'post', return_value=response({'request_id': 'abc'})) as post, patch.object(grok.requests, 'get', side_effect=[response({'status':'pending'}),response({'status':'done','video':{'url':'https://video.example/a.mp4','duration':6}})]) as get, patch.object(grok.time, 'sleep'):
        result = grok.generate_videos('ordinary family', 6)
    assert post.call_args.args[0] == 'https://api.x.ai/v1/videos/generations'
    assert post.call_args.kwargs['json'] == {'model':'grok-imagine-video','prompt':'ordinary family','duration':6,'aspect_ratio':'9:16','resolution':'720p'}
    assert get.call_args.args[0] == 'https://api.x.ai/v1/videos/abc'
    assert result[0].provider == 'grok'
    assert result[0].source_info['asset_id'] == 'abc'

def test_uncertain_submission():
    with patch.dict(config.app, {'grok_video_api_key':'secret'}), patch.object(grok.requests,'post',side_effect=requests.Timeout('secret')) as post:
        with pytest.raises(grok.GrokUnconfirmedTaskError) as caught:
            grok.generate_videos('scene',6)
    assert post.call_count == 1
    assert 'secret' not in str(caught.value)

def test_invalid_resolution():
    with patch.dict(config.app, {'grok_video_api_key':'secret','grok_resolution':'1080p'}), patch.object(grok.requests,'post') as post:
        with pytest.raises(grok.GrokError):
            grok.generate_videos('scene',6)
    post.assert_not_called()

def test_moderation():
    with patch.dict(config.app, {'grok_video_api_key':'secret'}), patch.object(grok.requests,'post',return_value=response({'request_id':'abc'})), patch.object(grok.requests,'get',return_value=response({'status':'done','video':{'url':'https://video.example/a.mp4','respect_moderation':False}})):
        with pytest.raises(grok.GrokError):
            grok.generate_videos('scene',6)
