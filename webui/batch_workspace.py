"""Streamlit-independent adapters for durable batch editing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import streamlit as st

from app.models.schema import ScriptSegmentParams, VideoParams


@dataclass(frozen=True)
class UploadPayload:
    name: str
    content: bytes

    @property
    def size(self):
        return len(self.content)


@dataclass(frozen=True)
class ProjectUpload:
    name: str
    path: Path

    @property
    def size(self):
        return self.path.stat().st_size

    @property
    def content(self):
        return self.path.read_bytes()


@dataclass(frozen=True)
class BatchDraftTask:
    index: int
    params: VideoParams
    segments: tuple[ScriptSegmentParams, ...]
    uploads: tuple[UploadPayload | ProjectUpload, ...]
    match_strategy: str


def build_draft_task(
    *,
    index: int,
    params: VideoParams | Mapping[str, Any],
    segments: Sequence[ScriptSegmentParams | Mapping[str, Any]],
    uploads: Sequence[UploadPayload | Mapping[str, Any]],
    match_strategy: str,
) -> BatchDraftTask:
    return BatchDraftTask(
        index=int(index),
        params=(
            params
            if isinstance(params, VideoParams)
            else VideoParams.model_validate(params)
        ),
        segments=tuple(
            item
            if isinstance(item, ScriptSegmentParams)
            else ScriptSegmentParams.model_validate(item)
            for item in segments
        ),
        uploads=tuple(
            item
            if isinstance(item, UploadPayload)
            else UploadPayload(
                name=str(item["name"]), content=bytes(item["content"])
            )
            for item in uploads
        ),
        match_strategy=str(match_strategy),
    )


@st.fragment(run_every="2s")
def render_active_batch_status(batch_id: str) -> None:
    from app.models.batch import BatchTaskStatus
    from app.services import batch_store
    from webui.batch_task_manager import build_batch_task_rows

    try:
        manifest = batch_store.read_batch(batch_id)
    except Exception:
        return
    completed = sum(
        item.status == BatchTaskStatus.COMPLETE for item in manifest.tasks
    )
    failed = sum("failed" in item.status.value for item in manifest.tasks)
    skipped = sum(
        item.status == BatchTaskStatus.INCOMPLETE_SKIPPED for item in manifest.tasks
    )
    work = sum(
        1.0
        if item.status
        in {
            BatchTaskStatus.COMPLETE,
            BatchTaskStatus.ANALYSIS_FAILED,
            BatchTaskStatus.GENERATION_FAILED,
            BatchTaskStatus.INCOMPLETE_SKIPPED,
        }
        else float(item.progress)
        for item in manifest.tasks
    )
    st.caption(
        f"批次状态：{manifest.status.value} · 阶段：{manifest.phase.value} · "
        f"完成 {completed} / 失败 {failed} / 跳过 {skipped}"
    )
    st.progress(
        work / max(1, len(manifest.tasks)),
        text=f"{round(work, 1)}/{len(manifest.tasks)}",
    )
    for row in build_batch_task_rows(manifest):
        stage = f" · {row.stage_label}" if row.stage_label else ""
        counts = f" · {row.current}/{row.total}" if row.total else ""
        error = f" · {row.error}" if row.error else ""
        st.write(f"{row.title} · {row.status_label}{stage}{counts}{error}")
        st.progress(row.percent / 100, text=f"{row.percent}%")
    if manifest.settings.get("project_dirs"):
        from app.services import project_speed,storage_roots
        root = next((r.path for r in storage_roots.configured_roots() if r.root_id==manifest.root_id),None)
        stats=[]
        for task in manifest.tasks:
            data=project_speed.read(root/"tasks"/task.task_id/project_speed.REPORT) if root else {}
            if data:
                stats.append({"项目":task.title,"配音":data.get("voice","—"),"配音秒数":data.get("voice_s"),
                    "字幕":data.get("subtitles","—"),"字幕秒数":data.get("subtitle_s"),
                    "复用镜头":str(data.get("reused",0))+"/"+str(data.get("shots","—")),
                    "合成秒数":data.get("render_s"),"导出秒数":data.get("export_s"),
                    "编码":data.get("encoder","—")})
        if stats:
            st.dataframe(stats,hide_index=True,width="stretch")
    if manifest.status.value == "review_pending":
        matches = [
            {
                "任务": child.index,
                "镜头": match.get("segment_index"),
                "素材": match.get("material_id", "")[:12],
                "置信度": match.get("confidence"),
                "来源": match.get("source"),
            }
            for child in manifest.tasks
            for match in child.matches
        ]
        if matches:
            st.dataframe(matches, use_container_width=True, hide_index=True)


def render_batch_workspace(
    params: VideoParams,
    *,
    drafts: Sequence[BatchDraftTask] = (),
    title: str = "",
) -> bool:
    """Render durable batch actions without advancing work from the UI thread."""
    from app.config import config
    from app.models.batch import BatchMode, BatchTaskStatus
    from app.services import batch_pipeline, batch_store, storage_roots

    batch_id = st.session_state.get("persistent_batch_id")
    settings = {
        "video_aspect": str(params.video_aspect or ""),
        "video_generation_mode": params.video_generation_mode,
        "subtitle_enabled": bool(params.subtitle_enabled),
        "video_source": str(params.video_source or ""),
    }

    def save_current():
        saved = batch_store.save_pending_batch(
            batch_id=batch_id,
            title=title or "批量口播",
            settings=settings,
            tasks=drafts,
            auto_clean=bool(config.app.get("auto_clean_completed_tasks", False)),
        )
        st.session_state["persistent_batch_id"] = saved.batch_id
        return saved

    columns = st.columns(3)
    save_clicked = columns[0].button(
        "保存为待生成批次",
        key="save_pending_batch_button",
        use_container_width=True,
        disabled=not bool(drafts),
    )
    analyze_clicked = columns[1].button(
        "分析并匹配全部任务",
        key="analyze_all_batch_button",
        use_container_width=True,
        disabled=not bool(drafts),
    )
    full_clicked = columns[2].button(
        "分析并匹配后批量生成",
        key="analyze_and_generate_batch_button",
        type="primary",
        use_container_width=True,
        disabled=not bool(drafts),
    )
    started = False
    if save_clicked or analyze_clicked or full_clicked:
        try:
            saved = save_current()
        except Exception as exc:
            st.error(f"批次保存失败：{exc}")
        else:
            st.success(
                f"批次 {saved.batch_id[:8]} 已保存到 {storage_roots.current_root()}"
            )
            if analyze_clicked or full_clicked:
                mode = (
                    BatchMode.ANALYZE_ONLY
                    if analyze_clicked
                    else BatchMode.ANALYZE_AND_GENERATE
                )
                issues = batch_store.preflight(saved)
                if issues:
                    st.session_state["batch_preflight_issues"] = [
                        {
                            "task_id": item.task_id,
                            "task_index": item.task_index,
                            "code": item.code,
                            "message": item.message,
                        }
                        for item in issues
                    ]
                    st.session_state["batch_pending_start_mode"] = mode.value
                else:
                    batch_pipeline.start_batch(
                        saved.batch_id, mode, skip_incomplete=False
                    )
                    st.session_state.pop("batch_preflight_issues", None)
                    st.session_state.pop("batch_pending_start_mode", None)
                    started = True

    issues = st.session_state.get("batch_preflight_issues", []) or []
    pending_mode = st.session_state.get("batch_pending_start_mode")
    if issues and pending_mode and st.session_state.get("persistent_batch_id"):
        st.warning("部分任务资料不完整，请先调整，或先处理其他可用任务。")
        for item in issues:
            st.caption(f"任务 {item['task_index']}：{item['message']}")
        decision = st.columns(2)
        if decision[0].button(
            "调整任务", key="adjust_incomplete_batch", use_container_width=True
        ):
            st.session_state["batch_expanded_task_index"] = int(
                issues[0]["task_index"]
            )
            st.session_state.pop("batch_preflight_issues", None)
            st.session_state.pop("batch_pending_start_mode", None)
        if decision[1].button(
            "先生成其他任务",
            key="skip_incomplete_batch",
            type="primary",
            use_container_width=True,
        ):
            batch_pipeline.start_batch(
                st.session_state["persistent_batch_id"],
                BatchMode(pending_mode),
                skip_incomplete=True,
            )
            st.session_state.pop("batch_preflight_issues", None)
            st.session_state.pop("batch_pending_start_mode", None)
            started = True

    batch_id = st.session_state.get("persistent_batch_id")
    if batch_id:
        render_active_batch_status(batch_id)
    return started
