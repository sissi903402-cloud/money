"""Standalone, explicitly confirmed image-to-video batch editor."""

import hashlib
import re
from uuid import uuid4

import streamlit as st

from app.models.image_video import ImageVideoBatch, ImageVideoItem, ImageVideoItemStatus
from app.services import grok, image_video, image_video_task


PROVIDER_OPTIONS = {"grok_legacy": "Grok 旧版"}
_STATUS_LABELS = {
    "draft": "草稿", "queued": "等待处理", "running": "正在生成",
    "submitting": "正在提交", "polling": "等待远程结果", "succeeded": "已完成",
    "failed": "失败", "uncertain": "状态不确定", "skipped": "已跳过",
    "completed": "批次已完成", "stopped": "批次已停止",
}


def _clear_confirmations():
    st.session_state["image_video_transfer_confirmed"] = False
    st.session_state["image_video_charge_confirmed"] = False


def _bulk_prompt_lines():
    text = st.session_state.get("ai_video_bulk_prompts", "")
    return [line.strip() for line in text.splitlines() if line.strip()]


def _edit_rows(action, row_id=None):
    rows = st.session_state["image_video_rows"]
    if action == "add":
        rows.append(str(uuid4()))
    else:
        index = rows.index(row_id)
        if action == "delete":
            rows.pop(index)
        else:
            target = index + (-1 if action == "up" else 1)
            if 0 <= target < len(rows):
                rows[index], rows[target] = rows[target], rows[index]
    _clear_confirmations()


def _submit(rows, provider_id, resolution):
    """Save decoded uploads and freeze the exact ordered inputs before queueing."""
    batch = ImageVideoBatch(id=str(uuid4()), provider_id=provider_id, resolution=resolution)
    errors = []
    for index, row in enumerate(rows, start=1):
        row_id, upload, prompt, duration = row
        item = ImageVideoItem(id=row_id, input_path=f"inputs/{row_id}.png", image_mime_type="image/png")
        if upload is not None:
            try:
                item = image_video.save_uploaded_image(
                    batch_id=batch.id, row_id=row_id,
                    original_name=upload.name, payload=upload.getvalue(),
                )
            except image_video.ImageVideoValidationError as exc:
                errors.append(f"第 {index} 行：{exc}")
            except OSError:
                errors.append(f"第 {index} 行：图片无法保存，请检查本地存储")
        item.prompt = prompt
        item.duration = duration
        batch.items.append(item)
    if not rows:
        errors.append("请至少添加一行任务")
    errors.extend(image_video.validate_batch(batch, api_key_available=grok.is_enabled()))
    if errors:
        for error in errors:
            st.error(error)
        return
    if not (st.session_state["image_video_transfer_confirmed"]
            and st.session_state["image_video_charge_confirmed"]):
        st.error("请先确认图片传输和预计费用")
        return
    signature = image_video.batch_input_signature(batch)
    if signature != st.session_state.get("image_video_input_signature"):
        st.session_state["image_video_clear_pending"] = True
        st.rerun()
    batch.confirmation_signature = signature
    try:
        image_video.save_batch(batch)
    except (OSError, image_video.ImageVideoValidationError):
        st.error("批次无法保存，请检查本地存储后重试")
        return
    # Reserve and consume consent before dispatch. A rerun cannot repeat a paid call.
    st.session_state.setdefault("image_video_batch_ids", []).append(batch.id)
    st.session_state["image_video_active_batch_id"] = batch.id
    st.session_state["image_video_clear_pending"] = True
    try:
        image_video_task.submit_batch(batch.id)
    except Exception:
        st.session_state.setdefault("image_video_dispatch_error_batch_ids", []).append(batch.id)
    st.rerun()


def _render_active_batch():
    batch_id = st.session_state.get("image_video_active_batch_id")
    if not batch_id:
        return
    st.subheader("生成进度与结果")
    history = st.session_state.setdefault("image_video_batch_ids", [])
    if batch_id not in history:
        history.append(batch_id)
    batch_id = st.selectbox("查看批次", history, key="image_video_active_batch_id")
    st.button("刷新进度", key="image_video_refresh")
    if batch_id in st.session_state.get("image_video_dispatch_error_batch_ids", []):
        st.warning("任务提交状态无法确认，请保留批次编号并检查进度，避免重复提交")
    try:
        batch = image_video_task.get_batch(batch_id)
    except (OSError, image_video.ImageVideoValidationError):
        st.error("暂时无法读取批次状态，请稍后刷新")
        return
    st.text(f"批次编号：{batch.id}")
    st.write(_STATUS_LABELS.get(batch.status.value, "未知状态"))
    directory = image_video.batch_directory(batch.id)
    has_results = False
    for index, item in enumerate(batch.items, start=1):
        st.write(f"第 {index} 行 · {_STATUS_LABELS.get(item.status.value, '未知状态')}")
        if item.remote_task_id:
            remote_id = str(item.remote_task_id)
            if re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", remote_id):
                st.text(f"远程任务编号：{remote_id}")
            else:
                st.text("远程任务编号格式异常，已隐藏")
        if item.status == ImageVideoItemStatus.uncertain:
            st.warning("远程任务状态不确定，已停止后续任务，请勿重复提交")
        elif item.error:
            st.warning("此行未完成，请保留远程任务编号；重复生成可能再次收费")
        if item.status == ImageVideoItemStatus.succeeded and item.output_path:
            # get_batch validates all stored paths before any local file is read.
            output = directory / item.output_path
            try:
                payload = output.read_bytes()
            except OSError:
                st.warning("本地视频暂时无法读取")
                continue
            st.video(payload, format="video/mp4")
            st.download_button(
                "下载此视频", payload, file_name=f"{item.id}.mp4", mime="video/mp4",
                key=f"image_video_download_{batch.id}_{item.id}",
            )
            has_results = True
    if has_results:
        try:
            archive = image_video.build_results_zip(batch.id)
            st.download_button(
                "下载全部已完成视频（ZIP）", archive.read_bytes(),
                file_name=f"image-video-{batch.id}.zip", mime="application/zip",
                key=f"image_video_zip_{batch.id}",
            )
        except (OSError, image_video.ImageVideoValidationError):
            st.warning("视频打包暂时失败，可先逐个下载")


def render_image_video_panel():
    """Render one-image-per-video rows without depending on the main WebUI."""
    if "image_video_batch_ids" not in st.session_state:
        st.session_state["image_video_batch_ids"] = image_video.discover_batch_ids()
    if not st.session_state.get("image_video_active_batch_id") and st.session_state["image_video_batch_ids"]:
        st.session_state["image_video_active_batch_id"] = st.session_state["image_video_batch_ids"][0]
    if "image_video_rows" not in st.session_state:
        st.session_state["image_video_rows"] = [str(uuid4())]
    if st.session_state.pop("image_video_clear_pending", False):
        _clear_confirmations()
    st.subheader("AI 视频生成")
    st.caption("只生成独立视频片段；配音、字幕、背景音乐和完整剪辑放在完整视频生成里处理。")
    provider_id = st.selectbox(
        "视频提供商", list(PROVIDER_OPTIONS), format_func=PROVIDER_OPTIONS.get,
        key="image_video_provider", on_change=_clear_confirmations,
    )
    resolution = st.selectbox(
        "分辨率", ["720p", "480p"], key="image_video_resolution", on_change=_clear_confirmations,
    )
    bulk_cols = st.columns(2)
    with bulk_cols[0]:
        bulk_uploads = st.file_uploader(
            "批量上传首帧图",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key="image_video_bulk_uploads",
            on_change=_clear_confirmations,
        )
    with bulk_cols[1]:
        st.text_area(
            "批量粘贴提示词",
            placeholder="一行一个提示词，按顺序匹配左侧图片",
            height=126,
            key="ai_video_bulk_prompts",
            on_change=_clear_confirmations,
        )
    prompt_lines = _bulk_prompt_lines()
    target_row_count = max(
        1,
        len(st.session_state["image_video_rows"]),
        len(bulk_uploads or []),
        len(prompt_lines),
    )
    while len(st.session_state["image_video_rows"]) < target_row_count:
        st.session_state["image_video_rows"].append(str(uuid4()))

    toolbar = st.columns([1, 1, 2])
    toolbar[0].button("添加一行", key="image_video_add_row", on_click=_edit_rows, args=("add",))
    toolbar[1].metric("待生成片段", target_row_count)
    rows = []
    row_ids = st.session_state["image_video_rows"]
    for index, row_id in enumerate(row_ids):
        with st.container(border=True):
            st.markdown(f"**片段 {index + 1}**")
            row_cols = st.columns([0.38, 0.62])
            with row_cols[0]:
                upload = st.file_uploader(
                    "首帧图", type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=False,
                    key=f"image_video_upload_{row_id}", on_change=_clear_confirmations,
                )
                if upload is None and bulk_uploads and index < len(bulk_uploads):
                    upload = bulk_uploads[index]
                    st.caption(f"使用批量图片：{upload.name}")
            if upload is not None:
                try:
                    row_cols[0].image(upload.getvalue(), width=220)
                except Exception:
                    st.error(f"第 {index + 1} 行：图片无法预览，请检查文件")
            with row_cols[1]:
                prompt_key = f"image_video_prompt_{row_id}"
                if (
                    not st.session_state.get(prompt_key)
                    and index < len(prompt_lines)
                ):
                    st.session_state[prompt_key] = prompt_lines[index]
                prompt = st.text_area(
                    "动作提示词", key=prompt_key, on_change=_clear_confirmations,
                )
                duration = st.number_input(
                    "视频时长（秒）", min_value=1, max_value=15, value=5, step=1,
                    key=f"image_video_duration_{row_id}", on_change=_clear_confirmations,
                )
                columns = st.columns(3)
                columns[0].button("上移", key=f"image_video_up_{row_id}", disabled=index == 0,
                                  on_click=_edit_rows, args=("up", row_id))
                columns[1].button("下移", key=f"image_video_down_{row_id}", disabled=index == len(row_ids) - 1,
                                  on_click=_edit_rows, args=("down", row_id))
                columns[2].button("删除", key=f"image_video_delete_{row_id}",
                                  on_click=_edit_rows, args=("delete", row_id))
            rows.append((row_id, upload, prompt, duration))
    draft = ImageVideoBatch(
        id="preview", provider_id=provider_id, resolution=resolution,
        items=[ImageVideoItem(
            id=row_id, prompt=prompt, duration=duration,
            image_sha256=hashlib.sha256(upload.getvalue()).hexdigest() if upload is not None else "",
        ) for row_id, upload, prompt, duration in rows],
    )
    signature = image_video.batch_input_signature(draft)
    if signature != st.session_state.get("image_video_input_signature"):
        _clear_confirmations()
        st.session_state["image_video_input_signature"] = signature
    summary = st.columns(3)
    summary[0].metric("任务数", len(rows))
    summary[1].metric("总时长（秒）", sum(item.duration for item in draft.items))
    summary[2].metric("预计费用（美元）", f"${image_video.estimate_batch_cost(draft):.2f}")
    st.caption("费用为估算，最终以服务商实际账单为准。")
    transfer = st.checkbox("我同意将图片和提示词发送给视频服务商", key="image_video_transfer_confirmed")
    charge = st.checkbox("我确认当前内容和预计费用，同意提交生成", key="image_video_charge_confirmed")
    if st.button("提交生成", key="image_video_submit", disabled=not (transfer and charge and rows)):
        _submit(rows, provider_id, resolution)
    _render_active_batch()
