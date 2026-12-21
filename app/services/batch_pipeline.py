"""Single-worker, two-phase coordinator for durable video batches."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, is_dataclass
import re
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from app.models import const
from app.models.batch import (
    BatchError,
    BatchManifest,
    BatchMode,
    BatchPhase,
    BatchProgressDetail,
    BatchStatus,
    BatchTaskRecord,
    BatchTaskStatus,
)
from app.models.schema import MaterialMatchParams
from app.services import (
    batch_store,
    material_matching_workflow,
    material_upload,
    storage_roots,
    task_artifacts,
    task_cleanup,
    webui_task,
)
from app.services.project_delivery import deliver
from app.services.segmented_script import ScriptSegment


class BatchPipelineError(RuntimeError):
    pass


class BatchPreflightError(BatchPipelineError):
    def __init__(self, issues):
        self.issues = tuple(issues)
        super().__init__(f"{len(self.issues)} 个任务资料不完整")


class BatchActionRequired(BatchPipelineError):
    pass


_SENSITIVE_ERROR_RE = re.compile(
    r"(?i)(api[_-]?key|token|password|secret|credential)\s*[:=]\s*[^\s,;]+"
)


def _safe_error_message(exc: Exception) -> str:
    return _SENSITIVE_ERROR_RE.sub(lambda match: f"{match.group(1)}=[REDACTED]", str(exc))


def _data_root(manifest: BatchManifest) -> Path:
    for root in storage_roots.configured_roots():
        if root.root_id == manifest.root_id:
            return root.path
    raise BatchPipelineError("批次的数据目录当前不可用")


class PersistentBatchCoordinator:
    def __init__(
        self,
        *,
        analysis_driver: Callable[[BatchTaskRecord], Any] | None = None,
        generation_driver: Callable[[BatchTaskRecord], Any] | None = None,
        start_worker: bool = True,
        poll_seconds: float = 0.25,
    ):
        self._analysis_driver = analysis_driver
        self._generation_driver = generation_driver
        self._poll_seconds = poll_seconds
        self._condition = threading.Condition()
        self._start_lock = threading.Lock()
        self._operation_lock = threading.RLock()
        self._worker: threading.Thread | None = None
        self._stop = False
        if start_worker:
            self.ensure_started()

    def ensure_started(self) -> None:
        with self._start_lock:
            if self._worker and self._worker.is_alive():
                return
            self.reconcile_all()
            self._stop = False
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="money-persistent-batches",
                daemon=True,
            )
            self._worker.start()

    def _wake(self) -> None:
        with self._condition:
            self._condition.notify_all()

    def _worker_loop(self) -> None:
        while not self._stop:
            try:
                worked = self.process_next()
            except (batch_store.BatchConflictError, OSError):
                worked = True
            if not worked:
                with self._condition:
                    self._condition.wait(timeout=1.0)

    def run_until_idle(self, max_steps: int = 1000) -> None:
        for _ in range(max_steps):
            if not self.process_next():
                return
        raise BatchPipelineError("batch coordinator did not become idle")

    def start_batch(
        self, batch_id: str, mode: BatchMode, *, skip_incomplete: bool
    ) -> BatchManifest:
        with self._operation_lock:
            return self._start_batch_unlocked(
                batch_id, mode, skip_incomplete=skip_incomplete
            )

    def _start_batch_unlocked(
        self, batch_id: str, mode: BatchMode, *, skip_incomplete: bool
    ) -> BatchManifest:
        manifest = batch_store.read_batch(batch_id)
        if manifest.status in {BatchStatus.ANALYZING, BatchStatus.GENERATING}:
            return manifest
        issues = batch_store.preflight(manifest)
        if issues and not skip_incomplete:
            raise BatchPreflightError(issues)
        invalid_ids = {issue.task_id for issue in issues}
        issues_by_task: dict[str, list[str]] = {}
        for issue in issues:
            issues_by_task.setdefault(issue.task_id, []).append(issue.message)
        tasks = []
        continuing_review = (
            manifest.status == BatchStatus.MATCH_REVIEW
            and mode == BatchMode.ANALYZE_AND_GENERATE
        )
        for child in manifest.tasks:
            if child.task_id in invalid_ids:
                tasks.append(
                    child.model_copy(
                        update={
                            "status": BatchTaskStatus.INCOMPLETE_SKIPPED,
                            "error": BatchError(
                                error_type="PreflightError",
                                message="；".join(issues_by_task[child.task_id]),
                                stage="preflight",
                                attempt=1,
                            ),
                        }
                    )
                )
            else:
                keep_analysis = (
                    continuing_review
                    and child.status == BatchTaskStatus.ANALYSIS_COMPLETE
                    and child.matched_input_signature == child.input_signature
                )
                tasks.append(
                    child.model_copy(
                        update={
                            "status": (
                                BatchTaskStatus.GENERATION_QUEUED
                                if keep_analysis
                                else BatchTaskStatus.ANALYSIS_QUEUED
                            ),
                            "analysis_attempts": (
                                child.analysis_attempts if keep_analysis else 0
                            ),
                            "generation_attempts": 0,
                            "error": None,
                            "progress": 0.0,
                        }
                    )
                )
        needs_analysis = any(
            item.status == BatchTaskStatus.ANALYSIS_QUEUED for item in tasks
        )
        phase = BatchPhase.ANALYSIS if needs_analysis else BatchPhase.GENERATION
        status = BatchStatus.ANALYZING if needs_analysis else BatchStatus.GENERATING
        started = batch_store.write_batch(
            manifest.model_copy(
                update={
                    "mode": mode,
                    "status": status,
                    "phase": phase,
                    "pause_requested": False,
                    "user_paused": False,
                    "tasks": tasks,
                }
            ),
            expected_revision=manifest.revision,
        )
        self._wake()
        return started

    def process_next(self) -> bool:
        # Heavy analysis/generation must not hold the command lock: pause and
        # resume actions need to remain available while a child is running.
        return self._process_next_unlocked()

    def _process_next_unlocked(self) -> bool:
        active = [
            item
            for item in reversed(batch_store.discover_batches())
            if item.status in {BatchStatus.ANALYZING, BatchStatus.GENERATING}
            and not item.user_paused
        ]
        if not active:
            return False
        manifest = active[0]
        if manifest.phase == BatchPhase.ANALYSIS:
            child = next(
                (
                    item
                    for item in manifest.tasks
                    if item.status == BatchTaskStatus.ANALYSIS_QUEUED
                ),
                None,
            )
            if child:
                if self._skip_if_preflight_failed(manifest, child):
                    return True
                self._run_analysis(manifest, child)
                return True
            self._finish_analysis_phase(manifest)
            return True
        if manifest.phase == BatchPhase.GENERATION:
            child = next(
                (
                    item
                    for item in manifest.tasks
                    if item.status == BatchTaskStatus.GENERATION_QUEUED
                ),
                None,
            )
            if child:
                if self._skip_if_preflight_failed(manifest, child):
                    return True
                self._run_generation(manifest, child)
                return True
            self._finish_generation_phase(manifest)
            return True
        return False

    def _skip_if_preflight_failed(
        self, manifest: BatchManifest, child: BatchTaskRecord
    ) -> bool:
        messages = [
            issue.message
            for issue in batch_store.preflight(manifest, task_id=child.task_id)
        ]
        if not messages:
            return False
        skipped = child.model_copy(
            update={
                "status": BatchTaskStatus.INCOMPLETE_SKIPPED,
                "error": BatchError(
                    error_type="PreflightError",
                    message="；".join(messages),
                    stage="preflight",
                    attempt=1,
                ),
            }
        )
        self._replace_child(manifest, skipped)
        return True

    @staticmethod
    def _replace_child(
        manifest: BatchManifest, changed: BatchTaskRecord, **manifest_updates
    ) -> BatchManifest:
        tasks = [changed if item.task_id == changed.task_id else item for item in manifest.tasks]
        return batch_store.write_batch(
            manifest.model_copy(update={"tasks": tasks, **manifest_updates}),
            expected_revision=manifest.revision,
        )

    def _record_child_progress(
        self,
        batch_id: str,
        task_id: str,
        detail: BatchProgressDetail,
    ) -> None:
        terminal = {
            BatchTaskStatus.ANALYSIS_COMPLETE,
            BatchTaskStatus.ANALYSIS_FAILED,
            BatchTaskStatus.COMPLETE,
            BatchTaskStatus.GENERATION_FAILED,
            BatchTaskStatus.INCOMPLETE_SKIPPED,
        }
        if detail.updated_at is None:
            detail = detail.model_copy(update={"updated_at": datetime.now(timezone.utc)})
        for _ in range(3):
            try:
                manifest = batch_store.read_batch(batch_id)
                current = next(
                    (item for item in manifest.tasks if item.task_id == task_id),
                    None,
                )
                if current is None or current.status in terminal:
                    return
                previous = current.progress_detail
                if (previous and previous.updated_at and previous.updated_at.tzinfo
                        and (datetime.now(timezone.utc) - previous.updated_at).total_seconds() < 10
                        and previous.model_dump(exclude={"updated_at"}) == detail.model_dump(exclude={"updated_at"})):
                    return
                changed = current.model_copy(
                    update={
                        "progress": detail.percent / 100,
                        "progress_detail": detail,
                    }
                )
                self._replace_child(manifest, changed)
                return
            except batch_store.BatchConflictError:
                continue
            except (OSError, ValueError) as exc:
                logger.warning(
                    f"failed to persist batch progress: batch_id={batch_id}, "
                    f"task_id={task_id}, error={exc}"
                )
                return
        logger.warning(
            f"discarded conflicting batch progress update: "
            f"batch_id={batch_id}, task_id={task_id}"
        )

    @staticmethod
    def _match_progress_detail(progress) -> BatchProgressDetail:
        labels = {
            "analysis": "画面分析",
            "matching": "匹配分镜",
            "complete": "分析完成",
            "preparing": "准备素材",
        }
        total = max(0, int(progress.total))
        current = max(0, min(total, int(progress.current))) if total else 0
        percent = 100 if progress.stage == "complete" else int(current * 100 / total) if total else 0
        filename = str(getattr(progress, "filename", "") or "")
        message = f"正在处理 {filename}" if filename else ""
        return BatchProgressDetail(
            stage=str(progress.stage),
            label=labels.get(str(progress.stage), str(progress.stage)),
            current=current,
            total=total,
            percent=percent,
            message=message,
        )

    def _sync_generation_progress(self, batch_id: str, task_id: str, snapshot) -> None:
        if snapshot.state != const.TASK_STATE_PROCESSING:
            return
        percent = max(0, min(100, int(snapshot.progress or 0)))
        self._record_child_progress(
            batch_id,
            task_id,
            BatchProgressDetail(
                stage=str(snapshot.progress_stage or "generation"),
                label=str(snapshot.progress_label or snapshot.progress_stage or "视频生成"),
                current=max(0, int(snapshot.progress_current or 0)),
                total=max(0, int(snapshot.progress_total or 0)),
                percent=percent,
                message="接着上次继续" if snapshot.progress_resumed else "",
            ),
        )

    def _run_analysis(self, manifest: BatchManifest, child: BatchTaskRecord) -> None:
        running = child.model_copy(
            update={
                "status": BatchTaskStatus.ANALYZING,
                "analysis_attempts": child.analysis_attempts + 1,
                "error": None,
            }
        )
        manifest = self._replace_child(manifest, running)
        try:
            result = (
                self._analysis_driver(running)
                if self._analysis_driver
                else self._analyze_persisted(manifest, running)
            )
            matches = running.matches
            unused = running.unused_material_ids
            if result is not None:
                matches = [
                    item.model_dump(mode="json")
                    if hasattr(item, "model_dump")
                    else asdict(item)
                    if is_dataclass(item)
                    else dict(item)
                    for item in result.matches
                ]
                unused = list(result.unused_material_ids)
            latest = batch_store.read_batch(manifest.batch_id)
            latest_running = next(
                item for item in latest.tasks if item.task_id == running.task_id
            )
            completed = latest_running.model_copy(
                update={
                    "status": BatchTaskStatus.ANALYSIS_COMPLETE,
                    "matches": matches,
                    "unused_material_ids": unused,
                    "matched_input_signature": running.input_signature,
                    "progress": 1.0,
                    "progress_detail": BatchProgressDetail(
                        stage="complete",
                        label="分析完成",
                        current=1,
                        total=1,
                        percent=100,
                        updated_at=datetime.now(timezone.utc),
                    ),
                    "error": None,
                }
            )
            if latest.user_paused:
                completed = completed.model_copy(
                    update={
                        "status": BatchTaskStatus.PAUSED,
                        "paused_from": BatchTaskStatus.ANALYSIS_COMPLETE,
                    }
                )
            self._replace_child(latest, completed)
        except Exception as exc:
            attempts = running.analysis_attempts
            failed = running.model_copy(
                update={
                    "status": (
                        BatchTaskStatus.ANALYSIS_QUEUED
                        if attempts < 2
                        else BatchTaskStatus.ANALYSIS_FAILED
                    ),
                    "error": BatchError(
                        error_type=type(exc).__name__,
                        message=_safe_error_message(exc),
                        stage="analysis",
                        attempt=attempts,
                    ),
                }
            )
            latest = batch_store.read_batch(manifest.batch_id)
            if latest.user_paused:
                failed = failed.model_copy(
                    update={
                        "status": BatchTaskStatus.PAUSED,
                        "paused_from": failed.status,
                        "analysis_attempts": max(0, attempts - 1),
                    }
                )
            self._replace_child(latest, failed)

    def _valid_final_outputs(self, manifest: BatchManifest, child: BatchTaskRecord):
        return task_cleanup.validate_final_outputs(child.task_id)

    def reconcile_batch(self, batch_id: str) -> BatchManifest:
        manifest = batch_store.read_batch(batch_id)
        if manifest.status == BatchStatus.PENDING or manifest.user_paused:
            return manifest
        changed = False
        tasks: list[BatchTaskRecord] = []
        root = _data_root(manifest)
        for child in manifest.tasks:
            updated = child
            if child.status == BatchTaskStatus.ANALYZING:
                if (
                    child.matches
                    and child.matched_input_signature == child.input_signature
                ):
                    updated = child.model_copy(
                        update={"status": BatchTaskStatus.ANALYSIS_COMPLETE}
                    )
                else:
                    updated = child.model_copy(
                        update={
                            "status": BatchTaskStatus.ANALYSIS_QUEUED,
                            "analysis_attempts": max(0, child.analysis_attempts - 1),
                        }
                    )
            elif child.status == BatchTaskStatus.GENERATING:
                finals = self._valid_final_outputs(manifest, child)
                if finals:
                    delivery = deliver(root, manifest, child, finals)
                    updated = child.model_copy(
                        update={
                            "status": BatchTaskStatus.COMPLETE,
                            "progress": 1.0,
                            "progress_detail": BatchProgressDetail(stage="complete", label=delivery, percent=100),
                            "output_paths": [
                                path.relative_to(root).as_posix() for path in finals
                            ],
                        }
                    )
                else:
                    snapshot = webui_task.task_execution_snapshot(child.task_id)
                    if not snapshot.scheduled and not snapshot.running:
                        updated = child.model_copy(
                            update={
                                "status": BatchTaskStatus.GENERATION_QUEUED,
                                "generation_attempts": max(
                                    0, child.generation_attempts - 1
                                ),
                            }
                        )
            elif child.status == BatchTaskStatus.PAUSE_REQUESTED:
                updated = child.model_copy(
                    update={
                        "status": BatchTaskStatus.PAUSED,
                        "paused_from": child.paused_from or BatchTaskStatus.PENDING,
                    }
                )
            changed = changed or updated != child
            tasks.append(updated)
        if changed:
            manifest = batch_store.write_batch(
                manifest.model_copy(update={"tasks": tasks}),
                expected_revision=manifest.revision,
            )
        self._wake()
        return manifest

    def reconcile_all(self) -> tuple[BatchManifest, ...]:
        reconciled = []
        for manifest in batch_store.discover_batches():
            if manifest.status == BatchStatus.PENDING or manifest.user_paused:
                reconciled.append(manifest)
                continue
            reconciled.append(self.reconcile_batch(manifest.batch_id))
        return tuple(reconciled)

    def _analyze_persisted(self, manifest, child):
        request = task_artifacts.read_task_request(child.task_id)
        params = request["params"]
        root = _data_root(manifest)
        paths = [root / item for item in child.material_paths]
        segments = tuple(
            ScriptSegment(item.index, item.title, item.text)
            for item in params.script_segments
        )
        if params.material_match_strategy == "filename_order":
            self._record_child_progress(
                manifest.batch_id,
                child.task_id,
                BatchProgressDetail(stage="preparing", label="准备素材", percent=0),
            )
            ordered = material_upload.sort_uploads_by_filename_number(paths)
            matches = tuple(
                MaterialMatchParams(
                    segment_index=segment.index,
                    material_id=child.material_hashes[path.relative_to(root).as_posix()],
                    confidence=1.0,
                    reason="按文件名序号",
                    source="filename_order",
                )
                for segment, path in zip(segments, ordered)
            )
            unused = tuple(
                child.material_hashes[path.relative_to(root).as_posix()]
                for path in ordered[len(segments) :]
            )
            return type("FilenameResult", (), {"matches": matches, "unused_material_ids": unused})()
        return material_matching_workflow.match_persisted_materials(
            paths,
            segments,
            cache_root=root / "cache" / "local-vision",
            progress=lambda event: self._record_child_progress(
                manifest.batch_id,
                child.task_id,
                self._match_progress_detail(event),
            ),
        )

    def _finish_analysis_phase(self, manifest: BatchManifest) -> None:
        if manifest.mode == BatchMode.ANALYZE_ONLY:
            batch_store.write_batch(
                manifest.model_copy(
                    update={
                        "status": BatchStatus.MATCH_REVIEW,
                        "phase": BatchPhase.REVIEW,
                    }
                ),
                expected_revision=manifest.revision,
            )
            return
        tasks = [
            item.model_copy(update={"status": BatchTaskStatus.GENERATION_QUEUED})
            if item.status == BatchTaskStatus.ANALYSIS_COMPLETE
            else item
            for item in manifest.tasks
        ]
        batch_store.write_batch(
            manifest.model_copy(
                update={
                    "tasks": tasks,
                    "status": BatchStatus.GENERATING,
                    "phase": BatchPhase.GENERATION,
                }
            ),
            expected_revision=manifest.revision,
        )

    def _run_generation(self, manifest: BatchManifest, child: BatchTaskRecord) -> None:
        running = child.model_copy(
            update={
                "status": BatchTaskStatus.GENERATING,
                "generation_attempts": child.generation_attempts + 1,
                "error": None,
            }
        )
        manifest = self._replace_child(manifest, running)
        try:
            result = (
                self._generation_driver(running)
                if self._generation_driver
                else self._generate_persisted(running, batch_id=manifest.batch_id)
            )
            root = _data_root(manifest)
            outputs = []
            for value in getattr(result, "videos", ()) or running.output_paths:
                path = Path(value)
                if path.is_absolute():
                    path = path.resolve().relative_to(root)
                outputs.append(path.as_posix())
            delivery = deliver(root, manifest, running, outputs)
            completed = running.model_copy(
                update={
                    "status": BatchTaskStatus.COMPLETE,
                    "progress": 1.0,
                    "progress_detail": BatchProgressDetail(
                        stage="complete",
                        label=delivery,
                        current=1,
                        total=1,
                        percent=100,
                        updated_at=datetime.now(timezone.utc),
                    ),
                    "output_paths": outputs,
                    "error": None,
                }
            )
            latest = batch_store.read_batch(manifest.batch_id)
            saved = self._replace_child(latest, completed)
            if saved.auto_clean:
                self._auto_clean_completed(saved, completed.task_id)
        except BatchActionRequired as exc:
            latest = batch_store.read_batch(manifest.batch_id)
            paused = running.model_copy(
                update={
                    "status": BatchTaskStatus.PAUSED,
                    "paused_from": BatchTaskStatus.GENERATION_QUEUED,
                    "generation_attempts": max(0, running.generation_attempts - 1),
                    "error": BatchError(
                        error_type=type(exc).__name__,
                        message=_safe_error_message(exc),
                        stage="generation",
                        attempt=max(1, running.generation_attempts),
                    ),
                }
            )
            self._replace_child(
                latest,
                paused,
                status=BatchStatus.PAUSED,
                user_paused=True,
                pause_requested=False,
            )
        except Exception as exc:
            attempts = running.generation_attempts
            failed = running.model_copy(
                update={
                    "status": (
                        BatchTaskStatus.GENERATION_QUEUED
                        if attempts < 2
                        else BatchTaskStatus.GENERATION_FAILED
                    ),
                    "error": BatchError(
                        error_type=type(exc).__name__,
                        message=_safe_error_message(exc),
                        stage="generation",
                        attempt=attempts,
                    ),
                }
            )
            latest = batch_store.read_batch(manifest.batch_id)
            if latest.user_paused:
                failed = failed.model_copy(
                    update={
                        "status": BatchTaskStatus.PAUSED,
                        "paused_from": failed.status,
                        "generation_attempts": max(0, attempts - 1),
                    }
                )
            self._replace_child(latest, failed)

    def _auto_clean_completed(self, manifest: BatchManifest, task_id: str) -> None:
        child = next(item for item in manifest.tasks if item.task_id == task_id)
        if not task_cleanup.validate_final_outputs(task_id):
            return
        try:
            result = task_cleanup.clean_reclaimable(
                task_cleanup.build_cleanup_plan(task_id)
            )
            cleanup = child.cleanup.model_copy(
                update={
                    "completed": not result.failed,
                    "deleted_count": result.deleted_count,
                    "deleted_bytes": result.deleted_bytes,
                    "cleaned_categories": ["uploads", "intermediates"],
                    "warning": "; ".join(result.failed) or None,
                    "completed_at": datetime.now(timezone.utc),
                }
            )
        except Exception as exc:
            cleanup = child.cleanup.model_copy(
                update={"warning": f"{type(exc).__name__}: {exc}"}
            )
        latest = batch_store.read_batch(manifest.batch_id)
        current = next(item for item in latest.tasks if item.task_id == task_id)
        self._replace_child(latest, current.model_copy(update={"cleanup": cleanup}))

    def _generate_persisted(
        self, child: BatchTaskRecord, *, batch_id: str | None = None
    ):
        request = task_artifacts.read_task_request(child.task_id)
        params = request["params"]
        params.material_matches = (
            []
            if params.material_match_strategy == "filename_order"
            else [MaterialMatchParams.model_validate(item) for item in child.matches]
        )
        snapshot = webui_task.task_execution_snapshot(child.task_id)
        if batch_id:
            self._sync_generation_progress(batch_id, child.task_id, snapshot)
        if snapshot.checkpoint_available and not snapshot.scheduled:
            if snapshot.state == const.TASK_STATE_PROCESSING:
                # The durable state can outlive the worker that owned it.  Move
                # the orphaned task to a resumable state before scheduling it.
                webui_task.request_pause(child.task_id)
            webui_task.resume_generation(child.task_id)
        else:
            webui_task.submit_generation(
                child.task_id,
                params,
                capture_logs=False,
                stop_at=request.get("stop_at", "video"),
                persist_request=True,
            )
        warmed = False
        while True:
            snapshot = webui_task.task_execution_snapshot(child.task_id)
            if batch_id:
                self._sync_generation_progress(batch_id, child.task_id, snapshot)
            if snapshot.state == const.TASK_STATE_COMPLETE or snapshot.videos:
                return snapshot
            if snapshot.state == const.TASK_STATE_FAILED:
                raise BatchPipelineError(snapshot.error or "视频生成失败")
            if snapshot.state in {
                const.TASK_STATE_PAUSED,
                const.TASK_STATE_ALIGNMENT_REQUIRED,
                const.TASK_STATE_GENERATION_BLOCKED,
            }:
                raise BatchActionRequired(snapshot.error or "视频生成需要人工处理")
            if (batch_id and not warmed and snapshot.state == const.TASK_STATE_PROCESSING
                    and int(snapshot.progress or 0) >= 50):
                warmed = True
                manifest = batch_store.read_batch(batch_id)
                if manifest.settings.get("project_dirs"):
                    from app.services.project_speed import warm_next
                    def prepare_next():
                        try:
                            warm_next(manifest, child, _data_root(manifest))
                        except Exception as exc:
                            logger.warning(f"下一条准备已停止: {type(exc).__name__}")
                    threading.Thread(target=prepare_next, name="money-next-project", daemon=True).start()
            time.sleep(self._poll_seconds)

    def _finish_generation_phase(self, manifest: BatchManifest) -> None:
        completed = sum(item.status == BatchTaskStatus.COMPLETE for item in manifest.tasks)
        failed = sum(
            item.status
            in {
                BatchTaskStatus.ANALYSIS_FAILED,
                BatchTaskStatus.GENERATION_FAILED,
                BatchTaskStatus.INCOMPLETE_SKIPPED,
            }
            for item in manifest.tasks
        )
        status = (
            BatchStatus.COMPLETE
            if completed and not failed
            else BatchStatus.PARTIAL_FAILURE
            if completed
            else BatchStatus.FAILED
        )
        batch_store.write_batch(
            manifest.model_copy(update={"status": status, "phase": BatchPhase.COMPLETE}),
            expected_revision=manifest.revision,
        )

    def request_pause(self, batch_id: str) -> BatchManifest:
        with self._operation_lock:
            return self._request_pause_unlocked(batch_id)

    def _request_pause_unlocked(self, batch_id: str) -> BatchManifest:
        manifest = batch_store.read_batch(batch_id)
        tasks = []
        for child in manifest.tasks:
            if child.status in {
                BatchTaskStatus.ANALYSIS_QUEUED,
                BatchTaskStatus.GENERATION_QUEUED,
            }:
                tasks.append(
                    child.model_copy(
                        update={
                            "status": BatchTaskStatus.PAUSED,
                            "paused_from": child.status,
                        }
                    )
                )
            elif child.status in {
                BatchTaskStatus.ANALYZING,
                BatchTaskStatus.GENERATING,
            }:
                if child.status == BatchTaskStatus.GENERATING:
                    webui_task.request_pause(child.task_id)
                tasks.append(
                    child.model_copy(
                        update={
                            "status": BatchTaskStatus.PAUSE_REQUESTED,
                            "paused_from": child.status,
                        }
                    )
                )
            else:
                tasks.append(child)
        return batch_store.write_batch(
            manifest.model_copy(
                update={
                    "tasks": tasks,
                    "status": BatchStatus.PAUSED,
                    "user_paused": True,
                    "pause_requested": True,
                }
            ),
            expected_revision=manifest.revision,
        )

    def resume_batch(self, batch_id: str) -> BatchManifest:
        with self._operation_lock:
            return self._resume_batch_unlocked(batch_id)

    def _resume_batch_unlocked(self, batch_id: str) -> BatchManifest:
        manifest = batch_store.read_batch(batch_id)
        tasks = []
        for item in manifest.tasks:
            if item.status not in {
                BatchTaskStatus.PAUSED,
                BatchTaskStatus.PAUSE_REQUESTED,
            }:
                tasks.append(item)
                continue
            restored = item.paused_from
            updates = {"paused_from": None}
            if restored == BatchTaskStatus.ANALYZING:
                restored = BatchTaskStatus.ANALYSIS_QUEUED
                updates["analysis_attempts"] = max(0, item.analysis_attempts - 1)
            elif restored == BatchTaskStatus.GENERATING:
                restored = BatchTaskStatus.GENERATION_QUEUED
                updates["generation_attempts"] = max(0, item.generation_attempts - 1)
            updates["status"] = restored or (
                BatchTaskStatus.ANALYSIS_QUEUED
                if manifest.phase == BatchPhase.ANALYSIS
                else BatchTaskStatus.GENERATION_QUEUED
            )
            tasks.append(item.model_copy(update=updates))
        resumed = batch_store.write_batch(
            manifest.model_copy(
                update={
                    "tasks": tasks,
                    "status": (
                        BatchStatus.ANALYZING
                        if manifest.phase == BatchPhase.ANALYSIS
                        else BatchStatus.GENERATING
                    ),
                    "user_paused": False,
                    "pause_requested": False,
                }
            ),
            expected_revision=manifest.revision,
        )
        self._wake()
        return resumed

    def retry_task(self, batch_id: str, task_id: str) -> BatchManifest:
        with self._operation_lock:
            return self._retry_task_unlocked(batch_id, task_id)

    def _retry_task_unlocked(self, batch_id: str, task_id: str) -> BatchManifest:
        manifest = batch_store.read_batch(batch_id)
        target = next(item for item in manifest.tasks if item.task_id == task_id)
        issues = [
            issue for issue in batch_store.preflight(manifest) if issue.task_id == task_id
        ]
        if issues:
            skipped = target.model_copy(
                update={
                    "status": BatchTaskStatus.INCOMPLETE_SKIPPED,
                    "error": BatchError(
                        error_type="PreflightError",
                        message="；".join(item.message for item in issues),
                        stage="preflight",
                        attempt=1,
                    ),
                }
            )
            return self._replace_child(manifest, skipped)
        analysis_retry = target.status == BatchTaskStatus.ANALYSIS_FAILED
        changed = target.model_copy(
            update={
                "status": (
                    BatchTaskStatus.ANALYSIS_QUEUED
                    if analysis_retry
                    else BatchTaskStatus.GENERATION_QUEUED
                ),
                "analysis_attempts": 0 if analysis_retry else target.analysis_attempts,
                "generation_attempts": 0 if not analysis_retry else target.generation_attempts,
                "error": None,
            }
        )
        phase = BatchPhase.ANALYSIS if analysis_retry else BatchPhase.GENERATION
        status = BatchStatus.ANALYZING if analysis_retry else BatchStatus.GENERATING
        retried = self._replace_child(manifest, changed, phase=phase, status=status)
        self._wake()
        return retried

    def retry_failed(self, batch_id: str) -> BatchManifest:
        with self._operation_lock:
            return self._retry_failed_unlocked(batch_id)

    def _retry_failed_unlocked(self, batch_id: str) -> BatchManifest:
        manifest = batch_store.read_batch(batch_id)
        has_analysis_failure = any(
            item.status == BatchTaskStatus.ANALYSIS_FAILED for item in manifest.tasks
        )
        changed = False
        tasks = []
        for item in manifest.tasks:
            if item.status == BatchTaskStatus.ANALYSIS_FAILED:
                changed = True
                tasks.append(
                    item.model_copy(
                        update={
                            "status": BatchTaskStatus.ANALYSIS_QUEUED,
                            "analysis_attempts": 0,
                            "error": None,
                        }
                    )
                )
            elif item.status == BatchTaskStatus.GENERATION_FAILED:
                changed = True
                tasks.append(
                    item.model_copy(
                        update={
                            "status": BatchTaskStatus.GENERATION_QUEUED,
                            "generation_attempts": 0,
                            "error": None,
                        }
                    )
                )
            else:
                tasks.append(item)
        if not changed:
            return manifest
        phase = (
            BatchPhase.ANALYSIS if has_analysis_failure else BatchPhase.GENERATION
        )
        status = (
            BatchStatus.ANALYZING if has_analysis_failure else BatchStatus.GENERATING
        )
        retried = batch_store.write_batch(
            manifest.model_copy(
                update={
                    "tasks": tasks,
                    "phase": phase,
                    "status": status,
                    "user_paused": False,
                    "pause_requested": False,
                }
            ),
            expected_revision=manifest.revision,
        )
        self._wake()
        return retried

    def active_batch_count(self) -> int:
        return sum(
            item.status in {BatchStatus.ANALYZING, BatchStatus.GENERATING}
            for item in batch_store.discover_batches()
        )


_coordinator_lock = threading.Lock()
_coordinator: PersistentBatchCoordinator | None = None


def coordinator() -> PersistentBatchCoordinator:
    global _coordinator
    with _coordinator_lock:
        if _coordinator is None:
            _coordinator = PersistentBatchCoordinator(start_worker=False)
        return _coordinator


def ensure_started() -> None:
    coordinator().ensure_started()


def start_batch(batch_id: str, mode: BatchMode, *, skip_incomplete: bool):
    return coordinator().start_batch(batch_id, mode, skip_incomplete=skip_incomplete)


def request_pause(batch_id: str):
    return coordinator().request_pause(batch_id)


def resume_batch(batch_id: str):
    return coordinator().resume_batch(batch_id)


def retry_task(batch_id: str, task_id: str):
    return coordinator().retry_task(batch_id, task_id)


def retry_failed(batch_id: str):
    return coordinator().retry_failed(batch_id)


def active_batch_count() -> int:
    return coordinator().active_batch_count()


def reconcile_all():
    return coordinator().reconcile_all()


def reconcile_batch(batch_id: str):
    return coordinator().reconcile_batch(batch_id)
