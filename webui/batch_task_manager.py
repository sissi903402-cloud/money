"""Task-manager presentation for persistent batches."""

from __future__ import annotations

from dataclasses import dataclass
import shutil
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Sequence
from uuid import uuid4

from app.models.batch import BatchManifest, BatchMode, BatchStatus, BatchTaskStatus
from app.services import batch_pipeline, batch_store, storage_roots, task_cleanup
from webui.batch_workspace import UploadPayload


@dataclass(frozen=True)
class BatchSummary:
    manifest: BatchManifest
    total: int
    complete: int
    failed: int
    skipped: int
    progress: float
    filter_key: str

    @property
    def counts(self):
        return self.total, self.complete, self.failed, self.skipped


@dataclass(frozen=True)
class BatchTaskRow:
    index: int
    task_id: str
    title: str
    status: BatchTaskStatus
    status_label: str
    stage_label: str
    percent: int
    current: int
    total: int
    message: str
    error: str
    updated_at: datetime | None


def _filter_key(status: BatchStatus) -> str:
    if status in {BatchStatus.PENDING, BatchStatus.MATCH_REVIEW}:
        return "pending"
    if status in {BatchStatus.ANALYZING, BatchStatus.GENERATING, BatchStatus.PAUSED}:
        return "running"
    if status == BatchStatus.COMPLETE:
        return "complete"
    return "failed"


_TASK_STATUS_LABELS = {
    BatchTaskStatus.DRAFT: "草稿",
    BatchTaskStatus.PENDING: "等待中",
    BatchTaskStatus.INCOMPLETE_SKIPPED: "资料不完整",
    BatchTaskStatus.ANALYSIS_QUEUED: "等待分析",
    BatchTaskStatus.ANALYZING: "分析中",
    BatchTaskStatus.ANALYSIS_COMPLETE: "分析完成",
    BatchTaskStatus.ANALYSIS_FAILED: "分析失败",
    BatchTaskStatus.GENERATION_QUEUED: "等待生成",
    BatchTaskStatus.GENERATING: "生成中",
    BatchTaskStatus.COMPLETE: "已完成",
    BatchTaskStatus.GENERATION_FAILED: "生成失败",
    BatchTaskStatus.PAUSE_REQUESTED: "正在暂停",
    BatchTaskStatus.PAUSED: "已暂停",
}


def build_batch_task_rows(manifest: BatchManifest) -> tuple[BatchTaskRow, ...]:
    rows = []
    for child in sorted(manifest.tasks, key=lambda item: item.index):
        detail = child.progress_detail
        rows.append(
            BatchTaskRow(
                index=child.index,
                task_id=child.task_id,
                title=child.title or f"任务 {child.index}",
                status=child.status,
                status_label=_TASK_STATUS_LABELS.get(child.status, child.status.value),
                stage_label=(detail.label if detail else ""),
                percent=(detail.percent if detail else round(child.progress * 100)),
                current=(detail.current if detail else 0),
                total=(detail.total if detail else 0),
                message=(detail.message if detail else ""),
                error=(child.error.message if child.error else ""),
                updated_at=(detail.updated_at if detail else None),
            )
        )
    return tuple(rows)


def task_manager_counts(
    tasks: Sequence[Mapping[str, Any]],
    batches: Sequence[BatchManifest | BatchSummary],
) -> dict[str, int]:
    counts = {key: 0 for key in ("all", "pending", "running", "complete", "failed")}
    for task in tasks:
        key = str(task.get("filter_key") or "")
        counts["all"] += 1
        if key in counts and key != "all":
            counts[key] += 1
    for item in batches:
        manifest = item.manifest if isinstance(item, BatchSummary) else item
        key = _filter_key(manifest.status)
        counts["all"] += 1
        counts[key] += 1
    return counts


def collect_batch_summaries(limit: int = 20) -> tuple[BatchSummary, ...]:
    summaries = []
    for manifest in batch_store.discover_batches()[:limit]:
        complete = sum(item.status == BatchTaskStatus.COMPLETE for item in manifest.tasks)
        failed = sum(
            item.status
            in {BatchTaskStatus.ANALYSIS_FAILED, BatchTaskStatus.GENERATION_FAILED}
            for item in manifest.tasks
        )
        skipped = sum(
            item.status == BatchTaskStatus.INCOMPLETE_SKIPPED for item in manifest.tasks
        )
        terminal_statuses = {
            BatchTaskStatus.COMPLETE,
            BatchTaskStatus.ANALYSIS_FAILED,
            BatchTaskStatus.GENERATION_FAILED,
            BatchTaskStatus.INCOMPLETE_SKIPPED,
        }
        work = sum(
            1.0 if item.status in terminal_statuses else float(item.progress)
            for item in manifest.tasks
        )
        summaries.append(
            BatchSummary(
                manifest=manifest,
                total=len(manifest.tasks),
                complete=complete,
                failed=failed,
                skipped=skipped,
                progress=work / max(1, len(manifest.tasks)),
                filter_key=_filter_key(manifest.status),
            )
        )
    return tuple(summaries)


def _load_editor(st, batch_id: str) -> None:
    payload = batch_store.load_batch_editor(batch_id)
    st.session_state["persistent_batch_id"] = batch_id
    st.session_state["complete_video_entry_mode"] = "batch"
    language = st.session_state.get("ui_language", "en")
    st.session_state[f"batch_material_source_select_{language}"] = "grouped_upload"
    if payload.tasks:
        first_params = payload.tasks[0].params
        st.session_state[f"video_generation_mode_batch_select_{language}"] = (
            first_params.video_generation_mode
        )
        st.session_state["subtitle_enabled_checkbox"] = bool(
            first_params.subtitle_enabled
        )
        st.session_state["persistent_batch_restored_params"] = (
            first_params.model_dump(mode="json", warnings=False)
        )
    st.session_state["batch_voiceover_task_cards"] = [
        {"index": item.index} for item in payload.tasks
    ]
    for item in payload.tasks:
        st.session_state[f"batch_task_{item.index}_script"] = item.params.video_script
        st.session_state[f"batch_task_{item.index}_explicit_segments"] = [
            segment.model_dump(mode="json") for segment in item.segments
        ]
        st.session_state[f"batch_task_{item.index}_material_match_strategy"] = (
            item.match_strategy
        )
        st.session_state[f"batch_task_{item.index}_segment_mode"] = "explicit"
        st.session_state[f"batch_task_{item.index}_persisted_uploads"] = [
            UploadPayload(path.name, path.read_bytes())
            for path in item.material_paths
            if path.is_file()
        ]
        st.session_state[f"batch_task_{item.index}_material_matches"] = list(
            item.matches
        )
        st.session_state[f"batch_task_{item.index}_unused_materials"] = list(
            item.unused_material_ids
        )
        st.session_state[
            f"batch_task_{item.index}_voice_name_{language}"
        ] = item.params.voice_name


def render_batch_task_manager(
    batches: Sequence[BatchSummary],
    *,
    selected: str = "all",
    show_filter: bool = True,
) -> None:
    import streamlit as st

    if not batches:
        return
    labels = {
        "all": "全部批次",
        "pending": "待生成",
        "running": "执行中",
        "complete": "已完成",
        "failed": "失败或部分失败",
    }
    if show_filter:
        st.subheader("批量任务")
        selected = st.segmented_control(
            "批次筛选",
            options=list(labels),
            format_func=labels.get,
            default="all",
            key="batch_manager_filter",
        ) or "all"
    visible = [item for item in batches if selected == "all" or item.filter_key == selected]
    for summary in visible:
        manifest = summary.manifest
        updated = manifest.updated_at.astimezone().strftime("%Y-%m-%d %H:%M")
        with st.expander(
            f"{manifest.title} · {manifest.status.value} · {updated}", expanded=False
        ):
            st.caption(
                f"共 {summary.total} · 完成 {summary.complete} · 失败 {summary.failed} · "
                f"跳过 {summary.skipped} · 当前阶段 {manifest.phase.value}"
            )
            st.progress(summary.progress)
            actions = st.columns(4)
            if manifest.status == BatchStatus.PENDING:
                if actions[0].button(
                    "开始生成", key=f"start_batch_{manifest.batch_id}", use_container_width=True
                ):
                    batch_pipeline.start_batch(
                        manifest.batch_id,
                        BatchMode.ANALYZE_AND_GENERATE,
                        skip_incomplete=True,
                    )
                if actions[1].button(
                    "调整", key=f"edit_batch_{manifest.batch_id}", use_container_width=True
                ):
                    _load_editor(st, manifest.batch_id)
                    st.rerun(scope="app")
            elif manifest.status == BatchStatus.MATCH_REVIEW:
                if actions[0].button(
                    "确认匹配并开始生成",
                    key=f"generate_reviewed_batch_{manifest.batch_id}",
                    use_container_width=True,
                ):
                    batch_pipeline.start_batch(
                        manifest.batch_id,
                        BatchMode.ANALYZE_AND_GENERATE,
                        skip_incomplete=True,
                    )
                if actions[1].button(
                    "调整", key=f"edit_review_batch_{manifest.batch_id}", use_container_width=True
                ):
                    _load_editor(st, manifest.batch_id)
                    st.rerun(scope="app")
            elif manifest.status in {BatchStatus.ANALYZING, BatchStatus.GENERATING}:
                if actions[0].button(
                    "暂停", key=f"pause_batch_{manifest.batch_id}", use_container_width=True
                ):
                    batch_pipeline.request_pause(manifest.batch_id)
            elif manifest.status == BatchStatus.PAUSED:
                if actions[0].button(
                    "继续", key=f"resume_batch_{manifest.batch_id}", use_container_width=True
                ):
                    batch_pipeline.resume_batch(manifest.batch_id)
            if manifest.status in {BatchStatus.FAILED, BatchStatus.PARTIAL_FAILURE}:
                if actions[0].button(
                    "重试全部失败任务",
                    key=f"retry_all_{manifest.batch_id}",
                    use_container_width=True,
                ):
                    batch_pipeline.retry_failed(manifest.batch_id)

            rows = {row.task_id: row for row in build_batch_task_rows(manifest)}
            for child in sorted(manifest.tasks, key=lambda item: item.index):
                row = rows[child.task_id]
                cleaned = " · 已清理" if child.cleanup.completed else ""
                stage = f" · {row.stage_label}" if row.stage_label else ""
                counts = (
                    f" · {row.current}/{row.total}" if row.total > 0 else ""
                )
                error = f" · {row.error}" if row.error else ""
                st.write(
                    f"{row.title} · {row.status_label}{stage}{counts}{cleaned}{error}"
                )
                st.progress(
                    row.percent / 100,
                    text=f"{row.percent}%" + (f" · {row.message}" if row.message else ""),
                )
                if child.status in {
                    BatchTaskStatus.ANALYSIS_FAILED,
                    BatchTaskStatus.GENERATION_FAILED,
                } and st.button(
                    "继续此任务",
                    key=f"retry_child_{child.task_id}",
                    use_container_width=True,
                ):
                    batch_pipeline.retry_task(manifest.batch_id, child.task_id)
                if child.status == BatchTaskStatus.COMPLETE and child.output_paths:
                    root = next(
                        (
                            item.path
                            for item in storage_roots.configured_roots()
                            if item.root_id == manifest.root_id
                        ),
                        None,
                    )
                    output = root / child.output_paths[0] if root else None
                    if output and output.is_file() and st.button(
                        "预览成片", key=f"preview_batch_child_{child.task_id}"
                    ):
                        st.video(str(output))

            if manifest.status in {
                BatchStatus.COMPLETE,
                BatchStatus.PARTIAL_FAILURE,
                BatchStatus.FAILED,
            }:
                plans = []
                for child in manifest.tasks:
                    try:
                        plans.append(task_cleanup.build_cleanup_plan(child.task_id))
                    except (FileNotFoundError, task_cleanup.UnsafeCleanupPath):
                        continue
                reclaimable = sum(plan.reclaimable_bytes for plan in plans)
                st.caption(f"可清理素材和中间文件：{reclaimable / (1024 ** 2):.1f} MB")
                if any(plan.removes_retry_inputs for plan in plans):
                    st.warning("清理后将无法复用原素材一键重新生成。")
                if st.button(
                    "只删除素材和中间文件",
                    key=f"clean_batch_{manifest.batch_id}",
                    disabled=not bool(plans),
                ):
                    for plan in plans:
                        task_cleanup.clean_reclaimable(plan)
                if st.button(
                    "删除整个批次",
                    key=f"delete_batch_{manifest.batch_id}",
                ):
                    st.session_state[f"delete_batch_nonce_{manifest.batch_id}"] = (
                        uuid4().hex
                    )
                if st.session_state.get(f"delete_batch_nonce_{manifest.batch_id}"):
                    st.warning("将删除批次中的任务、素材和最终成片，此操作无法撤销。")
                    if st.button(
                        "确认删除整个批次",
                        key=f"confirm_delete_batch_{manifest.batch_id}",
                    ):
                        for child in manifest.tasks:
                            try:
                                task_cleanup.delete_task_tree(child.task_id)
                            except (FileNotFoundError, task_cleanup.UnsafeCleanupPath):
                                pass
                        root = next(
                            (
                                item.path
                                for item in storage_roots.configured_roots()
                                if item.root_id == manifest.root_id
                            ),
                            None,
                        )
                        batch_dir = root / "batches" / manifest.batch_id if root else None
                        if batch_dir and batch_dir.is_dir():
                            resolved = batch_dir.resolve()
                            batches_root = (root / "batches").resolve()
                            if resolved.parent == batches_root:
                                shutil.rmtree(resolved)
                        st.session_state.pop(
                            f"delete_batch_nonce_{manifest.batch_id}", None
                        )
                        st.rerun(scope="app")
