# Standalone Image-to-Video Workspace Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a standalone, provider-extensible image-to-video workspace that sequentially generates one legacy Grok MP4 for every image/prompt/duration row.

**Architecture:** Keep this feature outside `VideoParams` and the ordinary editing pipeline. Dedicated Pydantic models and a batch service persist safe relative paths and state, the existing Grok service gains a reusable image request, and a separate Streamlit panel submits batches through a background wrapper.

**Tech Stack:** Python, Pydantic, Pillow, Requests, Streamlit, pytest, `zipfile`, existing `InMemoryTaskManager`.

**Spec:** `docs/superpowers/specs/2026-09-14-image-to-video-workspace-design.md`

## Global Constraints

- Add a top-level “图生视频” mode; do not add image inputs to the ordinary video form.
- One row maps one decoded PNG/JPEG/WebP, one non-empty prompt, one 1–15 second duration, and one independent MP4.
- Use provider ID `grok_legacy` and model `grok-imagine-video`; keep provider selection extensible.
- Persist relative paths only; never persist keys, authorization headers, base64, or temporary remote URLs.
- Paid calls run sequentially. Deterministic rejection continues; uncertain state or paid-result download failure stops and skips remaining rows.
- Preserve the existing Grok text-to-video payload and all unrelated dirty-worktree changes.
- Do not add narration, subtitles, music, merging, references, end frames, editing, concurrency, retry, cancellation, or restart-time polling recovery.

---

### Task 1: Domain Model and Safe Persistence

**Files:**
- Create: `app/models/image_video.py`
- Create: `app/services/image_video.py`
- Create: `test/services/test_image_video.py`

**Interfaces:**
- Produces `ImageVideoItemStatus`, `ImageVideoBatchStatus`, `GeneratedImageVideo`, `ImageVideoItem`, and `ImageVideoBatch`.
- Produces `tasks_root() -> Path`, `batch_directory(batch_id: str) -> Path`, `save_uploaded_image(...) -> ImageVideoItem`, `save_batch(batch: ImageVideoBatch) -> Path`, `load_batch(batch_id: str) -> ImageVideoBatch`, `validate_batch(batch: ImageVideoBatch, *, api_key_available: bool) -> list[str]`, and `batch_input_signature(batch: ImageVideoBatch) -> str`.

- [ ] **Step 1: Write failing tests**

Create tests proving decoded format wins over filename, fake images are rejected before directories are created, JSON contains only relative paths, and signatures change with content/order:

```python
def test_upload_detects_png_and_uses_row_id(tmp_path, monkeypatch, png_bytes):
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    item = image_video.save_uploaded_image(
        batch_id="batch-a", row_id="row-a",
        original_name="../../wrong.jpg", payload=png_bytes,
    )
    assert item.input_path == "inputs/row-a.png"
    assert item.image_mime_type == "image/png"

def test_fake_image_is_rejected_before_write(tmp_path, monkeypatch):
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    with pytest.raises(image_video.ImageVideoValidationError):
        image_video.save_uploaded_image(
            batch_id="batch-a", row_id="row-a",
            original_name="fake.png", payload=b"not-image",
        )
    assert not (tmp_path / "batch-a").exists()

def test_persisted_batch_has_no_sensitive_or_absolute_data(tmp_path, monkeypatch, batch):
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    text = image_video.save_batch(batch).read_text(encoding="utf-8")
    assert "data:image" not in text and "Authorization" not in text
    assert str(tmp_path) not in text
    assert image_video.load_batch(batch.id) == batch

def test_signature_changes_when_order_changes(batch):
    original = image_video.batch_input_signature(batch)
    reordered = batch.model_copy(update={"items": list(reversed(batch.items))})
    assert image_video.batch_input_signature(reordered) != original
```

- [ ] **Step 2: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest test/services/test_image_video.py -q`

Expected: collection fails because the image-video modules do not exist.

- [ ] **Step 3: Implement exact models**

Use string enums with item states `draft`, `queued`, `submitting`, `polling`, `succeeded`, `failed`, `uncertain`, `skipped`; batch states `draft`, `queued`, `running`, `completed`, `stopped`, `failed`. `ImageVideoItem` fields are `id`, `original_name`, `input_path`, `image_sha256`, `image_mime_type`, `prompt`, `duration`, `status`, `remote_task_id`, `output_path`, `error`. `ImageVideoBatch` fields are `id`, `provider_id`, `resolution`, `created_at`, `status`, `confirmation_signature`, `items`. `GeneratedImageVideo` fields are `provider_id`, `remote_task_id`, `url`, `duration`.

- [ ] **Step 4: Implement storage and validation**

In `image_video.py`, decode with Pillow `Image.open(BytesIO(payload)).verify()` and map only `PNG`, `JPEG`, `WEBP`. Save as `storage/tasks/<batch-id>/image-video/inputs/<row-id>.<ext>`, hash bytes with SHA-256, and validate every resolved path remains inside the batch directory. Write `batch.json.tmp` then `os.replace`. Canonically hash provider, resolution, ordered IDs, image hashes, prompts, and durations. Return Chinese preflight errors for missing key/image/prompt, invalid provider/resolution/MIME/duration, and path escape.

- [ ] **Step 5: Run GREEN and commit**

Run: `.\.venv\Scripts\python.exe -m pytest test/services/test_image_video.py -q`

Expected: all Task 1 tests pass.

Commit only these files with message `feat: add image video batch domain`.

---

### Task 2: Legacy Grok Image-to-Video Request

**Files:**
- Modify: `app/services/grok.py`
- Modify: `test/services/test_grok.py`

**Interfaces:**
- Consumes `GeneratedImageVideo`.
- Produces `generate_image_video(*, image_path: Path, image_mime_type: str, prompt: str, duration: int, resolution: str) -> GeneratedImageVideo | None`.
- Preserves `generate_videos(...) -> list[MaterialInfo]` and its request JSON.

- [ ] **Step 1: Write failing protocol tests**

```python
def test_image_video_sends_data_uri_without_aspect_ratio(tmp_path):
    frame = tmp_path / "frame.png"
    frame.write_bytes(b"frame-bytes")
    with configured_grok(), mocked_done_task("img-1") as post:
        result = grok.generate_image_video(
            image_path=frame, image_mime_type="image/png",
            prompt="Slow push in", duration=7, resolution="720p",
        )
    payload = post.call_args.kwargs["json"]
    assert payload["model"] == "grok-imagine-video"
    assert payload["image"]["url"] == "data:image/png;base64," + base64.b64encode(b"frame-bytes").decode()
    assert "aspect_ratio" not in payload
    assert result.remote_task_id == "img-1"

def test_text_video_payload_remains_text_only():
    with configured_grok(), mocked_done_task("text-1") as post:
        grok.generate_videos("city", 5)
    assert "image" not in post.call_args.kwargs["json"]
    assert post.call_args.kwargs["json"]["aspect_ratio"] == "9:16"
```

Also test missing file, unsupported MIME/resolution, blank prompt, and duration outside 1–15 all fail before POST.

- [ ] **Step 2: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest test/services/test_grok.py -q`

Expected: image tests fail because `generate_image_video` is absent; old tests pass.

- [ ] **Step 3: Refactor and implement**

Extract `_submit_and_wait(payload, *, prompt, fallback_duration)` from the current POST/poll/moderation/result code. Never log `payload["image"]`. Keep `generate_videos()` building its current payload and converting the shared result to `MaterialInfo`. Add `generate_image_video()` that validates local inputs, reads bytes, builds `data:<mime>;base64,<payload>`, omits `aspect_ratio`, and calls the shared helper. Preserve `GrokUnconfirmedTaskError.task_id` semantics.

- [ ] **Step 4: Run GREEN and commit**

Run: `.\.venv\Scripts\python.exe -m pytest test/services/test_grok.py test/services/test_grok_material.py -q`

Expected: all tests pass.

Commit only `app/services/grok.py` and `test/services/test_grok.py` with message `feat: support legacy Grok image video requests`.

---

### Task 3: Provider Registry, Sequential Execution, Cost, and ZIP

**Files:**
- Modify: `app/services/image_video.py`
- Modify: `test/services/test_image_video.py`

**Interfaces:**
- Produces `ProviderRejected(message: str)`, `ProviderUncertain(message: str, remote_task_id: str = "")`, `ProviderDownloadFailed(message: str, remote_task_id: str)`, `ImageVideoProvider`, `GrokLegacyImageVideoProvider`, `get_provider(provider_id: str)`, `estimate_batch_cost(batch: ImageVideoBatch) -> Decimal`, `run_batch(batch_id: str, provider: ImageVideoProvider | None = None) -> ImageVideoBatch`, and `build_results_zip(batch_id: str) -> Path`.

- [ ] **Step 1: Write failing orchestration tests**

```python
def test_cost_is_rate_times_total_seconds(batch):
    assert image_video.estimate_batch_cost(batch) == Decimal("0.84")  # 12s at 720p

def test_batch_runs_rows_in_order_and_persists_each_success(saved_batch, fake_provider):
    image_video.run_batch(saved_batch.id, provider=fake_provider)
    assert fake_provider.calls == ["row-a", "row-b"]
    loaded = image_video.load_batch(saved_batch.id)
    assert [i.status.value for i in loaded.items] == ["succeeded", "succeeded"]

def test_deterministic_failure_continues_but_uncertain_stops(saved_batch, fake_provider):
    fake_provider.side_effects = [ProviderRejected("blocked"), ProviderUncertain("unknown", "remote-b")]
    result = image_video.run_batch(saved_batch.id, provider=fake_provider)
    assert [i.status.value for i in result.items] == ["failed", "uncertain", "skipped"]

def test_zip_contains_successes_and_safe_manifest(completed_batch):
    with ZipFile(image_video.build_results_zip(completed_batch.id)) as archive:
        assert sorted(archive.namelist()) == ["manifest.json", "videos/row-a.mp4"]
        manifest = archive.read("manifest.json").decode()
        assert "https://" not in manifest and str(image_video.tasks_root()) not in manifest
```

- [ ] **Step 2: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest test/services/test_image_video.py -q`

Expected: missing provider/execution functions fail.

- [ ] **Step 3: Implement provider and sequential state machine**

Define the provider protocol with keyword-only `estimate_cost(*, duration: int, resolution: str) -> Decimal` and `generate(*, image_path: Path, image_mime_type: str, prompt: str, duration: int, resolution: str) -> GeneratedImageVideo | None`. The Grok adapter uses rates `480p=Decimal("0.05")`, `720p=Decimal("0.07")` and calls `grok.generate_image_video`. Translate `GrokError`, `GrokUnconfirmedTaskError`, and `GrokDownloadError` into the three orchestration exceptions named above.

`run_batch()` must validate all rows and the confirmation signature before paid work; mark/save each transition; resolve input paths safely; download successful HTTPS output once to `outputs/<row-id>.mp4`; continue on deterministic `None`/rejection; stop on uncertain or paid download failure; preserve remote IDs; mark untouched rows skipped. Build ZIP from successful MP4 files and a relative-path-only manifest.

- [ ] **Step 4: Run GREEN and commit**

Run: `.\.venv\Scripts\python.exe -m pytest test/services/test_image_video.py test/services/test_grok.py -q`

Expected: all tests pass.

Commit only `app/services/image_video.py` and `test/services/test_image_video.py` with message `feat: orchestrate image video batches`.

---

### Task 4: Background Batch Wrapper

**Files:**
- Create: `app/services/image_video_task.py`
- Create: `test/services/test_image_video_task.py`

**Interfaces:**
- Produces `submit_batch(batch_id: str)`, `get_batch(batch_id: str)`, and `get_batch_logs(batch_id: str)`.

- [ ] **Step 1: Write failing tests**

```python
def test_submit_passes_only_batch_id_to_worker(monkeypatch):
    manager = ImmediateManager()
    monkeypatch.setattr(image_video_task, "_task_manager", manager)
    image_video_task.submit_batch("batch-a")
    assert manager.kwargs == {"batch_id": "batch-a"}

def test_unexpected_worker_error_persists_safe_failed_state(monkeypatch, draft_batch):
    def fail(_batch_id):
        raise RuntimeError("secret")
    monkeypatch.setattr(image_video_task.image_video, "run_batch", fail)
    result = image_video_task._run_batch(draft_batch.id)
    assert result.status.value == "failed"
    assert "secret" not in result.items[0].error
```

- [ ] **Step 2: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest test/services/test_image_video_task.py -q`

Expected: module import fails.

- [ ] **Step 3: Implement wrapper**

Use `InMemoryTaskManager(max_concurrent_tasks=1, max_queued_tasks=configured_limit)`. Pass only the batch ID to workers, reload frozen JSON in the worker, persist a safe generic failure, and keep at most 500 log lines for at most 20 recent batches using the thread-filtered pattern from `webui_task.py`.

- [ ] **Step 4: Run GREEN and commit**

Run: `.\.venv\Scripts\python.exe -m pytest test/services/test_image_video_task.py test/services/test_image_video.py -q`

Expected: all tests pass.

Commit the two Task 4 files with message `feat: run image video batches in background`.

---

### Task 5: Standalone Streamlit Panel

**Files:**
- Create: `webui/image_video_panel.py`
- Create: `test/services/test_image_video_panel.py`

**Interfaces:**
- Produces `render_image_video_panel()` and consumes the domain/persistence/task APIs above.

- [ ] **Step 1: Write failing AppTest cases**

Test a small harness that calls the panel directly:

```python
def test_rows_keep_stable_ids_when_reordered_and_deleted(app):
    app.run()
    first = app.session_state["image_video_rows"][0]["id"]
    button(app, "image_video_add_row").click().run()
    second = app.session_state["image_video_rows"][1]["id"]
    button(app, f"image_video_move_up_{second}").click().run()
    assert [r["id"] for r in app.session_state["image_video_rows"]] == [second, first]

def test_valid_rows_do_not_submit_without_both_confirmations(app, submit):
    configure_two_valid_rows(app)
    button(app, "image_video_generate_batch").click().run()
    submit.assert_not_called()
    confirm_send_and_charge(app)
    button(app, "image_video_generate_batch").click().run()
    submit.assert_called_once()

def test_editing_prompt_invalidates_charge_confirmation(app):
    configure_one_valid_row(app)
    confirm_send_and_charge(app)
    prompt_widget(app).set_value("changed motion").run()
    assert app.session_state["image_video_confirm_charge"] is False
```

Also assert persisted submission state contains no key, base64, or absolute path; mock all network work.

- [ ] **Step 2: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest test/services/test_image_video_panel.py -q`

Expected: panel module is absent.

- [ ] **Step 3: Implement row editor and submission**

Use only `image_video_`-prefixed session keys and stable UUID row IDs. Each card renders a single PNG/JPG/JPEG/WebP uploader, preview, prompt, 1–15 second control, and move/delete buttons. Global provider options are `{"grok_legacy": "Grok 旧版"}`; resolutions are 720p/480p. Show row count, total seconds, estimated cost, and final-bill notice.

On submit, allocate a batch UUID, validate/save every upload, build frozen ordered items, show every local error before background submission, require data-transfer and charge confirmations, write the current signature, save, and call `submit_batch(batch.id)`. Reload active batch state from disk, render safe status/remote ID, local `st.video`, per-file download, and ZIP download. Input changes clear confirmations.

- [ ] **Step 4: Run GREEN and commit**

Run: `.\.venv\Scripts\python.exe -m pytest test/services/test_image_video_panel.py test/services/test_image_video_task.py -q`

Expected: all tests pass without network access.

Commit the Task 5 files with message `feat: add image video batch panel`.

---

### Task 6: Top-Level Entry and Legacy Session Compatibility

**Files:**
- Modify: `webui/Main.py`
- Create: `test/services/test_webui_image_video_mode.py`

**Interfaces:**
- Consumes `render_image_video_panel()`.
- Produces stable workflow IDs `ordinary`, `storyboard`, `image_video` while accepting old Chinese session values.

- [ ] **Step 1: Write failing navigation tests**

```python
def test_workflow_has_standalone_image_video_option(app):
    app.run()
    assert widget(app.radio, "creation_workflow_mode").options == [
        "普通视频制作", "脚本分镜制作", "图生视频"
    ]

def test_image_video_mode_returns_before_ordinary_form(app):
    widget(app.radio, "creation_workflow_mode").set_value("图生视频").run()
    assert widget_exists(app, "image_video_add_row")
    assert not widget_exists(app, "generate_video_button")

@pytest.mark.parametrize("legacy", ["普通视频制作", "脚本分镜制作"])
def test_old_session_values_still_render(app, legacy):
    app.session_state["creation_workflow_mode"] = legacy
    app.run()
    assert not app.exception
```

- [ ] **Step 2: Run RED**

Run: `.\.venv\Scripts\python.exe -m pytest test/services/test_webui_image_video_mode.py -q`

Expected: the third option is absent.

- [ ] **Step 3: Add stable workflow routing**

Define `WORKFLOW_LABELS = {"ordinary": "普通视频制作", "storyboard": "脚本分镜制作", "image_video": "图生视频"}` and reverse-map old labels before rendering the existing radio with `format_func`. Render and return from the image-video panel before creating `VideoParams` or ordinary columns. Preserve the storyboard and ordinary branches.

- [ ] **Step 4: Run GREEN and commit**

Run: `.\.venv\Scripts\python.exe -m pytest test/services/test_webui_image_video_mode.py test/services/test_webui_grouped_select.py test/services/test_webui_grok.py test/services/test_storyboard_panel.py -q`

Expected: all affected modes pass.

Commit only `webui/Main.py` and the new test with message `feat: expose standalone image video workflow`.

---

### Task 7: Documentation and Full Verification

**Files:**
- Modify: `docs/grok-video.md`

**Interfaces:**
- Documents workflow, billing, privacy, sequential stopping, downloads, and recovery limits.

- [ ] **Step 1: Document the feature**

Add “独立图生视频工作区”: open 制作方式 → 图生视频; add one image/prompt row per clip; choose 1–15 seconds and 480p/720p; images/prompts go to xAI only after confirmations; uncertain state stops later charges; results download separately or as ZIP; refresh restores disk state but server restart does not resume polling.

- [ ] **Step 2: Run focused regression**

Run: `.\.venv\Scripts\python.exe -m pytest test/services/test_image_video.py test/services/test_image_video_task.py test/services/test_image_video_panel.py test/services/test_grok.py test/services/test_grok_material.py test/services/test_webui_image_video_mode.py test/services/test_webui_grok.py test/services/test_webui_grouped_select.py test/services/test_storyboard_panel.py -q`

Expected: zero failures.

- [ ] **Step 3: Run full service suite**

Run: `.\.venv\Scripts\python.exe -m pytest test/services -q`

Expected: zero failures. Prove any unrelated pre-existing failure also fails on the pre-feature commit before excluding it.

- [ ] **Step 4: Run no-charge browser smoke test**

Restart money, open `http://127.0.0.1:8501`, and verify: standalone mode renders; two rows retain pairings through add/reorder/delete; supported images preview; missing inputs and confirmations block locally; ordinary and storyboard modes still render. Do not check the charge box or submit an xAI request.

- [ ] **Step 5: Inspect persisted artifacts**

Search test batch JSON, manifests, logs, and ZIP contents for `Authorization`, `Bearer`, `data:image`, test API keys, and absolute input paths. Expected: none in persisted batch state or manifests.

- [ ] **Step 6: Commit docs and review final diff**

Commit only `docs/grok-video.md` with message `docs: explain image video workspace`. Run `git status --short`, inspect commits since design commit `975fa46`, and confirm no unrelated dirty file was staged or overwritten.
