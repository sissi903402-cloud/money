from io import BytesIO
from decimal import Decimal
import json
from zipfile import ZipFile
from uuid import uuid4

import pytest
from PIL import Image

from app.models.image_video import GeneratedImageVideo, ImageVideoBatch, ImageVideoItem
from app.services import image_video
from app.services import grok


@pytest.fixture
def png_bytes():
    image = Image.new("RGB", (1, 1), "white")
    payload = BytesIO()
    image.save(payload, format="PNG")
    return payload.getvalue()


@pytest.fixture
def batch():
    return ImageVideoBatch(
        id="batch-a",
        provider_id="grok_legacy",
        resolution="720p",
        created_at="2026-09-15T00:00:00+00:00",
        items=[
            ImageVideoItem(
                id="row-a",
                original_name="first.png",
                input_path="inputs/row-a.png",
                image_sha256="a" * 64,
                image_mime_type="image/png",
                prompt="A cat walks through a sunny garden.",
                duration=5,
            ),
            ImageVideoItem(
                id="row-b",
                original_name="second.png",
                input_path="inputs/row-b.png",
                image_sha256="b" * 64,
                image_mime_type="image/png",
                prompt="A dog runs through a quiet forest.",
                duration=10,
            ),
        ],
    )


def test_upload_detects_png_and_uses_row_id(tmp_path, monkeypatch, png_bytes):
    """Changing a filename extension must not control the stored image format."""
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    item = image_video.save_uploaded_image(
        batch_id="batch-a", row_id="row-a",
        original_name="../../wrong.jpg", payload=png_bytes,
    )
    assert item.input_path == "inputs/row-a.png"
    assert item.image_mime_type == "image/png"


def test_fake_image_is_rejected_before_write(tmp_path, monkeypatch):
    """Accepting arbitrary bytes would create an unsafe batch directory."""
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    with pytest.raises(image_video.ImageVideoValidationError):
        image_video.save_uploaded_image(
            batch_id="batch-a", row_id="row-a",
            original_name="fake.png", payload=b"not-image",
        )
    assert not (tmp_path / "batch-a").exists()


def test_upload_rejects_batch_directory_symlink_escape(tmp_path, monkeypatch, png_bytes):
    """A batch directory symlink must not redirect an image write outside tasks root."""
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    external = tmp_path.parent / "external-image-video"
    external.mkdir()
    try:
        (tmp_path / "batch-a").symlink_to(external, target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are unavailable in this test environment")

    with pytest.raises(image_video.ImageVideoValidationError, match="路径"):
        image_video.save_uploaded_image(
            batch_id="batch-a", row_id="row-a",
            original_name="frame.png", payload=png_bytes,
        )

    assert not (external / "image-video" / "inputs" / "row-a.png").exists()


def test_persisted_batch_has_no_sensitive_or_absolute_data(tmp_path, monkeypatch, batch):
    """Serialized state must be portable and never serialize credentials or host paths."""
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    text = image_video.save_batch(batch).read_text(encoding="utf-8")
    assert "data:image" not in text and "Authorization" not in text
    assert str(tmp_path) not in text
    assert image_video.load_batch(batch.id) == batch


def test_signature_changes_when_content_or_order_changes(batch):
    """The confirmation signature must protect submitted contents and order."""
    original = image_video.batch_input_signature(batch)
    changed_prompt = batch.model_copy(
        update={
            "items": [
                batch.items[0].model_copy(update={"prompt": "Changed prompt."}),
                batch.items[1],
            ]
        }
    )
    reordered = batch.model_copy(update={"items": list(reversed(batch.items))})
    assert image_video.batch_input_signature(changed_prompt) != original
    assert image_video.batch_input_signature(reordered) != original


def test_preflight_reports_missing_key_image_and_prompt(tmp_path, monkeypatch, batch):
    """Submission preflight must stop incomplete work before any provider request."""
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    incomplete = batch.model_copy(
        update={"items": [batch.items[0].model_copy(update={"prompt": ""})]}
    )
    errors = image_video.validate_batch(incomplete, api_key_available=False)
    assert any("密钥" in error for error in errors)
    assert any("图片" in error for error in errors)
    assert any("提示词" in error for error in errors)


def test_persistence_rejects_path_escape(tmp_path, monkeypatch, batch):
    """A persisted relative path may never escape its own batch directory."""
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    escaped = batch.model_copy(
        update={"items": [batch.items[0].model_copy(update={"input_path": "../outside.png"})]}
    )
    with pytest.raises(image_video.ImageVideoValidationError, match="路径"):
        image_video.save_batch(escaped)


def test_generated_video_keeps_moderation_result():
    """A provider moderation rejection must remain representable in domain state."""
    generated = GeneratedImageVideo(
        provider_id="grok_legacy", remote_task_id="task-1", url="https://example.test/video.mp4",
        duration=5, respect_moderation=False,
    )
    assert generated.respect_moderation is False


@pytest.fixture
def saved_batch(tmp_path, monkeypatch, png_bytes):
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    rows = []
    for name in ("row-a", "row-b", "row-c"):
        row = image_video.save_uploaded_image(
            batch_id="batch-a", row_id=name, original_name=f"{name}.png", payload=png_bytes
        )
        row.prompt = f"Animate {name}"
        row.duration = 4
        rows.append(row)
    batch = ImageVideoBatch(id="batch-a", items=rows)
    batch.confirmation_signature = image_video.batch_input_signature(batch)
    image_video.save_batch(batch)
    return batch


class FakeProvider:
    provider_id = "grok_legacy"

    def __init__(self, side_effects=()):
        self.calls = []
        self.side_effects = list(side_effects)
        self.snapshots = []

    def generate(self, *, image_path, image_mime_type, prompt, duration, resolution, on_submitted=None):
        self.calls.append(image_path.stem)
        self.snapshots.append(image_video.load_batch("batch-a"))
        assert image_path.is_file() and image_mime_type == "image/png"
        assert prompt == f"Animate {image_path.stem}" and duration == 4
        assert resolution == "720p"
        if self.side_effects:
            result = self.side_effects.pop(0)
            if isinstance(result, Exception):
                raise result
            return result
        return GeneratedImageVideo(
            provider_id=self.provider_id, remote_task_id=f"remote-{image_path.stem}",
            url=f"https://video.example/{image_path.stem}.mp4?signature=secret", duration=4,
        )


@pytest.fixture
def downloads(monkeypatch):
    calls = []

    class Response:
        status_code = 200

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield b"test-mp4-payload"

        def close(self):
            pass

    def get(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    monkeypatch.setattr("requests.get", get)
    return calls


@pytest.mark.parametrize("resolution, expected", [("720p", "0.84"), ("480p", "0.60")])
def test_cost_is_rate_times_total_seconds(saved_batch, resolution, expected):
    saved_batch.resolution = resolution
    assert image_video.estimate_batch_cost(saved_batch) == Decimal(expected)


def test_provider_registry_rejects_unknown_provider():
    assert isinstance(image_video.get_provider("grok_legacy"), image_video.GrokLegacyImageVideoProvider)
    with pytest.raises(image_video.ImageVideoValidationError):
        image_video.get_provider("unknown")


@pytest.mark.parametrize("kind, expected", [
    ("GrokError", "ProviderRejected"),
    ("GrokUnconfirmedTaskError", "ProviderUncertain"),
    ("GrokDownloadError", "ProviderDownloadFailed"),
])
def test_grok_adapter_preserves_error_category_and_remote_id(monkeypatch, kind, expected, tmp_path):
    def fail(**kwargs):
        raise getattr(grok, kind)("provider failure", task_id="remote-a")

    monkeypatch.setattr(grok, "generate_image_video", fail)
    with pytest.raises(getattr(image_video, expected)) as caught:
        image_video.get_provider("grok_legacy").generate(
            image_path=tmp_path / "frame.png", image_mime_type="image/png", prompt="move",
            duration=4, resolution="720p",
        )
    assert caught.value.remote_task_id == "remote-a"


def test_batch_runs_rows_in_order_and_persists_each_success(saved_batch, downloads):
    provider = FakeProvider()
    result = image_video.run_batch(saved_batch.id, provider=provider)
    assert provider.calls == ["row-a", "row-b", "row-c"]
    assert provider.snapshots[0].items[0].status.value == "submitting"
    assert provider.snapshots[1].items[0].status.value == "succeeded"
    assert provider.snapshots[2].items[1].status.value == "succeeded"
    loaded = image_video.load_batch(saved_batch.id)
    assert loaded == result and result.status.value == "completed"
    assert [row.status.value for row in loaded.items] == ["succeeded"] * 3
    assert [row.output_path for row in loaded.items] == [f"outputs/row-{name}.mp4" for name in "abc"]
    assert len(downloads) == 3
    assert all(kwargs["allow_redirects"] is False for _, kwargs in downloads)
    assert "https://" not in image_video.save_batch(result).read_text(encoding="utf-8")


def test_deterministic_failure_continues_but_uncertain_stops(saved_batch):
    provider = FakeProvider([
        image_video.ProviderRejected("blocked"),
        image_video.ProviderUncertain("unknown", "remote-b"),
    ])
    result = image_video.run_batch(saved_batch.id, provider=provider)
    assert [row.status.value for row in result.items] == ["failed", "uncertain", "skipped"]
    assert result.items[1].remote_task_id == "remote-b"
    assert result.status.value == "stopped" and provider.calls == ["row-a", "row-b"]


def test_none_result_continues_to_next_row(saved_batch, downloads):
    provider = FakeProvider([None])
    result = image_video.run_batch(saved_batch.id, provider=provider)
    assert [row.status.value for row in result.items] == ["failed", "succeeded", "succeeded"]


def test_paid_download_failure_stops_without_resubmission_or_sensitive_error(saved_batch, monkeypatch):
    calls = []

    def fail(url, **kwargs):
        calls.append(url)
        raise OSError("https://video.example/?signature=secret Authorization Bearer secret")

    monkeypatch.setattr("requests.get", fail)
    provider = FakeProvider()
    result = image_video.run_batch(saved_batch.id, provider=provider)
    assert [row.status.value for row in result.items] == ["failed", "skipped", "skipped"]
    assert result.status.value == "stopped"
    assert result.items[0].remote_task_id == "remote-row-a"
    assert result.items[0].output_path is None
    assert len(calls) == 1 and provider.calls == ["row-a"]
    state = image_video.save_batch(result).read_text(encoding="utf-8")
    assert all(token not in state for token in ("https://", "Authorization", "Bearer", "secret"))
    image_video.run_batch(saved_batch.id, provider=provider)
    assert provider.calls == ["row-a"]


def test_adapter_download_failure_stops_with_remote_id(saved_batch):
    provider = FakeProvider([image_video.ProviderDownloadFailed("download failed", "remote-a")])
    result = image_video.run_batch(saved_batch.id, provider=provider)
    assert [row.status.value for row in result.items] == ["failed", "skipped", "skipped"]
    assert result.items[0].remote_task_id == "remote-a"


@pytest.mark.parametrize("problem", ["signature", "missing_image", "blank_prompt", "changed_image", "duplicate_id", "empty"])
def test_all_inputs_are_checked_before_any_paid_call(saved_batch, problem):
    directory = image_video.batch_directory(saved_batch.id)
    if problem == "signature":
        saved_batch.items[-1].duration = 5
    elif problem == "missing_image":
        (directory / saved_batch.items[-1].input_path).unlink()
    elif problem == "blank_prompt":
        saved_batch.items[-1].prompt = " "
        saved_batch.confirmation_signature = image_video.batch_input_signature(saved_batch)
    elif problem == "changed_image":
        (directory / saved_batch.items[-1].input_path).write_bytes(b"changed bytes")
    elif problem == "duplicate_id":
        saved_batch.items[-1].id = saved_batch.items[0].id
        saved_batch.confirmation_signature = image_video.batch_input_signature(saved_batch)
    else:
        saved_batch.items = []
        saved_batch.confirmation_signature = image_video.batch_input_signature(saved_batch)
    image_video.save_batch(saved_batch)
    provider = FakeProvider()
    with pytest.raises(image_video.ImageVideoValidationError):
        image_video.run_batch(saved_batch.id, provider=provider)
    assert provider.calls == []


def test_missing_credentials_block_real_provider_before_submission(saved_batch, monkeypatch):
    monkeypatch.setattr(grok, "get_api_key", lambda settings=None: "")
    with pytest.raises(image_video.ImageVideoValidationError, match="密钥"):
        image_video.run_batch(saved_batch.id)


def test_unexpected_provider_exception_is_uncertain_and_safe(saved_batch):
    result = image_video.run_batch(saved_batch.id, provider=FakeProvider([
        RuntimeError("Authorization Bearer secret data:image/png;base64,abc")
    ]))
    assert result.status.value == "stopped"
    assert [row.status.value for row in result.items] == ["uncertain", "skipped", "skipped"]
    assert "secret" not in image_video.save_batch(result).read_text(encoding="utf-8")


def test_zip_contains_only_successes_and_safe_manifest(saved_batch, downloads):
    result = image_video.run_batch(saved_batch.id, provider=FakeProvider([
        None, image_video.ProviderRejected("https://secret.example/?signature=secret")
    ]))
    with ZipFile(image_video.build_results_zip(result.id)) as archive:
        assert sorted(archive.namelist()) == ["manifest.json", "videos/row-c.mp4"]
        assert archive.read("videos/row-c.mp4") == b"test-mp4-payload"
        content = archive.read("manifest.json").decode()
        assert "https://" not in content and str(image_video.tasks_root()) not in content
        manifest = json.loads(content)
        assert [row["status"] for row in manifest["items"]] == ["failed", "failed", "succeeded"]
        assert manifest["items"][2]["output_path"] == "videos/row-c.mp4"


@pytest.mark.parametrize("url, moderation, expected", [
    ("http://video.example/a.mp4", True, ["failed", "skipped", "skipped"]),
    ("https://video.example/a.mp4", False, ["failed", "succeeded", "succeeded"]),
])
def test_unsafe_output_stops_but_moderation_rejection_continues(saved_batch, downloads, url, moderation, expected):
    provider = FakeProvider([GeneratedImageVideo(
        provider_id="grok_legacy", remote_task_id="remote-a", url=url,
        duration=4, respect_moderation=moderation,
    )])
    result = image_video.run_batch(saved_batch.id, provider=provider)
    assert [row.status.value for row in result.items] == expected
    assert result.items[0].remote_task_id == "remote-a"
    assert all(url != called for called, _ in downloads)


@pytest.mark.parametrize("problem", ["fake_image", "mime_mismatch"])
def test_preflight_decodes_confirmed_file_contents(saved_batch, downloads, problem):
    import hashlib

    item = saved_batch.items[-1]
    if problem == "fake_image":
        payload = b"this is not an image"
        (image_video.batch_directory(saved_batch.id) / item.input_path).write_bytes(payload)
        item.image_sha256 = hashlib.sha256(payload).hexdigest()
    else:
        item.image_mime_type = "image/jpeg"
    saved_batch.confirmation_signature = image_video.batch_input_signature(saved_batch)
    image_video.save_batch(saved_batch)
    provider = FakeProvider()
    with pytest.raises(image_video.ImageVideoValidationError, match="图片"):
        image_video.run_batch(saved_batch.id, provider=provider)
    assert provider.calls == []


def test_preexisting_remote_id_blocks_new_paid_submission(saved_batch, downloads):
    saved_batch.items[0].remote_task_id = "already-paid"
    image_video.save_batch(saved_batch)
    provider = FakeProvider()
    with pytest.raises(image_video.ImageVideoValidationError):
        image_video.run_batch(saved_batch.id, provider=provider)
    assert provider.calls == []


def test_download_rejects_external_partial_file_symlink(saved_batch, downloads, tmp_path):
    directory = image_video.batch_directory(saved_batch.id)
    outputs = directory / "outputs"
    outputs.mkdir()
    external = tmp_path / "external-video.mp4"
    external.write_bytes(b"preserve external file")
    partial = outputs / "row-a.mp4.part"
    try:
        partial.symlink_to(external)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symbolic-link creation privilege is unavailable")
        raise

    provider = FakeProvider()
    result = image_video.run_batch(saved_batch.id, provider=provider)

    assert external.read_bytes() == b"preserve external file"
    assert partial.is_symlink()
    assert not (outputs / "row-a.mp4").exists()
    assert [row.status.value for row in result.items] == ["failed", "skipped", "skipped"]
    assert result.items[0].remote_task_id == "remote-row-a"
    assert provider.calls == ["row-a"] and downloads == []


def test_download_rejects_temp_path_resolving_outside_output_directory(saved_batch, downloads, tmp_path, monkeypatch):
    """Exercise the path-containment guard even without OS symlink privileges."""
    directory = image_video.batch_directory(saved_batch.id)
    outputs = directory / "outputs"
    outputs.mkdir()
    partial = outputs / "row-a.mp4.part"
    partial.write_bytes(b"preserve existing partial")
    external = tmp_path / "external-video.mp4"
    external.write_bytes(b"preserve external file")
    path_type = type(partial)
    original_resolve = path_type.resolve

    def resolve(path, *args, **kwargs):
        if path == partial:
            return original_resolve(external, *args, **kwargs)
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "resolve", resolve)
    result = image_video.run_batch(saved_batch.id, provider=FakeProvider())

    assert [row.status.value for row in result.items] == ["failed", "skipped", "skipped"]
    assert external.read_bytes() == b"preserve external file"
    assert partial.read_bytes() == b"preserve existing partial"
    assert not (outputs / "row-a.mp4").exists()
    assert downloads == []


@pytest.fixture
def grok_http(monkeypatch):
    """Use the real Grok adapter with every HTTP boundary replaced locally."""
    from types import SimpleNamespace

    state = SimpleNamespace(
        posts=[], polls=[], snapshots=[], reply={"status": "failed"},
    )

    class Response:
        status_code = 200

        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    def post(url, **kwargs):
        state.posts.append(kwargs["json"])
        return Response({"request_id": f"paid-{len(state.posts)}"})

    def get(url, **kwargs):
        state.polls.append(url)
        state.snapshots.append(image_video.load_batch("batch-a"))
        return Response(state.reply)

    monkeypatch.setattr(grok, "get_api_key", lambda settings=None: "test-key")
    monkeypatch.setattr(grok.requests, "post", post)
    monkeypatch.setattr(grok.requests, "get", get)
    return state


def test_real_grok_adapter_persists_remote_id_before_each_poll(saved_batch, grok_http):
    result = image_video.run_batch(saved_batch.id)

    assert len(grok_http.posts) == 3
    assert [state.items[index].remote_task_id for index, state in enumerate(grok_http.snapshots)] == [
        "paid-1", "paid-2", "paid-3",
    ]
    assert [state.items[index].status.value for index, state in enumerate(grok_http.snapshots)] == [
        "polling", "polling", "polling",
    ]
    assert [row.remote_task_id for row in result.items] == ["paid-1", "paid-2", "paid-3"]
    assert [row.status.value for row in result.items] == ["failed"] * 3


def test_submitted_id_persistence_failure_stops_batch_without_poll(saved_batch, grok_http, monkeypatch):
    original_save = image_video.save_batch
    failed_writes = []

    def save(batch):
        if batch.items[0].status.value == "polling":
            failed_writes.append(batch.items[0].remote_task_id)
            raise OSError("private disk error")
        return original_save(batch)

    monkeypatch.setattr(image_video, "save_batch", save)
    result = image_video.run_batch(saved_batch.id)

    assert failed_writes == ["paid-1"]
    assert result.status.value == "stopped"
    assert [row.status.value for row in result.items] == ["uncertain", "skipped", "skipped"]
    assert image_video.load_batch(saved_batch.id).items[0].remote_task_id == "paid-1"
    assert "private disk error" not in result.items[0].error
    assert len(grok_http.posts) == 1 and grok_http.polls == []


@pytest.mark.parametrize("status", ["done", "completed"])
@pytest.mark.parametrize("video", [
    {}, {"url": None}, {"url": "not a URL"},
    {"url": "http://video.example/a.mp4"}, {"url": "https://"},
    {"url": "https://[invalid"},
])
def test_real_grok_bad_completed_url_stops_after_one_paid_submission(saved_batch, grok_http, status, video):
    saved_batch.items = saved_batch.items[:2]
    saved_batch.confirmation_signature = image_video.batch_input_signature(saved_batch)
    image_video.save_batch(saved_batch)
    grok_http.reply = {"status": status, "video": video}

    result = image_video.run_batch(saved_batch.id)

    assert len(grok_http.posts) == 1
    assert result.status.value == "stopped"
    assert result.items[0].status.value in {"failed", "uncertain"}
    assert result.items[0].remote_task_id == "paid-1"
    assert result.items[1].status.value == "skipped"
    assert len(grok_http.polls) == 1


@pytest.mark.parametrize("operation, filename", [
    ("write", "batch.json.tmp"), ("write", "batch.json"), ("read", "batch.json"),
])
def test_metadata_rejects_external_file_symlink(saved_batch, tmp_path, operation, filename):
    directory = image_video.batch_directory(saved_batch.id)
    external = tmp_path / "external-batch.json"
    original_content = saved_batch.model_dump_json()
    external.write_text(original_content, encoding="utf-8")
    link = directory / filename
    link.unlink(missing_ok=True)
    try:
        link.symlink_to(external)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symbolic-link creation privilege is unavailable")
        raise

    with pytest.raises(image_video.ImageVideoValidationError):
        if operation == "write":
            image_video.save_batch(saved_batch)
        else:
            image_video.load_batch(saved_batch.id)

    assert link.is_symlink()
    assert external.read_text(encoding="utf-8") == original_content


@pytest.mark.parametrize("operation, filename", [
    ("write", "batch.json.tmp"), ("write", "batch.json"), ("read", "batch.json"),
])
def test_metadata_rejects_paths_resolving_outside_batch(saved_batch, tmp_path, monkeypatch, operation, filename):
    directory = image_video.batch_directory(saved_batch.id)
    metadata = directory / filename
    external = tmp_path / "external-batch.json"
    original_content = saved_batch.model_dump_json()
    external.write_text(original_content, encoding="utf-8")
    path_type = type(metadata)
    original_resolve = path_type.resolve

    def resolve(path, *args, **kwargs):
        if path == metadata:
            return original_resolve(external, *args, **kwargs)
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "resolve", resolve)
    with pytest.raises(image_video.ImageVideoValidationError):
        if operation == "write":
            image_video.save_batch(saved_batch)
        else:
            image_video.load_batch(saved_batch.id)

    assert external.read_text(encoding="utf-8") == original_content


def test_discovery_returns_only_safe_ids_in_newest_created_order(tmp_path, monkeypatch):
    """Recovery must ignore corrupt, mismatched, oversized and escaping metadata."""
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    older_id, newer_id = str(uuid4()), str(uuid4())
    for batch_id, date in [(newer_id, "2026-09-16T00:00:00Z"), (older_id, "2026-09-15T00:00:00Z")]:
        image_video.save_batch(ImageVideoBatch(id=batch_id, created_at=date))
    invalid = {
        "not-a-uuid": ImageVideoBatch(id="not-a-uuid").model_dump_json(),
        str(uuid4()): "broken json",
        str(uuid4()): ImageVideoBatch(id=newer_id).model_dump_json(),
        str(uuid4()): " " * (1024 * 1024 + 1),
    }
    escape_id = str(uuid4())
    invalid[escape_id] = ImageVideoBatch(
        id=escape_id, items=[ImageVideoItem(id="row", input_path="../external.png")],
    ).model_dump_json()
    for batch_id, contents in invalid.items():
        path = tmp_path / batch_id / "image-video" / "batch.json"
        path.parent.mkdir(parents=True)
        path.write_text(contents, encoding="utf-8")

    assert image_video.discover_batch_ids() == [newer_id, older_id]


@pytest.mark.parametrize("target", ["directory", "metadata"])
def test_discovery_skips_resolved_path_escape(tmp_path, monkeypatch, target):
    """A junction or symlink must not make recovery read an external batch."""
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    batch_id = str(uuid4())
    metadata = image_video.save_batch(ImageVideoBatch(id=batch_id))
    redirected = metadata.parent if target == "directory" else metadata
    path_type = type(metadata)
    original_resolve = path_type.resolve
    outside = tmp_path.parent / "external-discovery"

    def resolve(path, *args, **kwargs):
        if path == redirected:
            return outside
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "resolve", resolve)
    assert image_video.discover_batch_ids() == []


def test_discovery_skips_unreadable_metadata_and_missing_root(tmp_path, monkeypatch):
    """An inaccessible batch or missing storage root must not crash a fresh UI."""
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    batch_id = str(uuid4())
    metadata = image_video.save_batch(ImageVideoBatch(id=batch_id))
    path_type = type(metadata)
    original_read = path_type.read_text

    def read(path, *args, **kwargs):
        if path == metadata:
            raise PermissionError("private unreadable path")
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "read_text", read)
    assert image_video.discover_batch_ids() == []
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path / "missing")
    assert image_video.discover_batch_ids() == []


def test_discovery_bounds_scanned_entries_and_returned_history(tmp_path, monkeypatch):
    """Large storage roots must not load every batch into a fresh UI."""
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    for _ in range(4):
        image_video.save_batch(ImageVideoBatch(id=str(uuid4())))
    original_load = image_video.load_batch
    loaded = []

    def load(batch_id):
        loaded.append(batch_id)
        return original_load(batch_id)

    monkeypatch.setattr(image_video, "load_batch", load)
    recovered = image_video.discover_batch_ids(limit=1, scan_limit=2)
    assert len(loaded) == 2
    assert len(recovered) == 1
    assert recovered[0] in loaded
