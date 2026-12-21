"""Project import for local money users. Scanning never queues generation."""

from pathlib import Path
import hashlib
import re

import streamlit as st
from PIL import Image

from app.models.batch import BatchMode
from app.models.schema import VideoParams
from app.services import batch_pipeline, batch_store, generation_presets, task_artifacts
from app.services.project_import import scan, read_project
from webui.batch_workspace import (
    BatchDraftTask,
    ProjectUpload,
    render_active_batch_status,
)


def draft(index, project, preset, strategy):
    if read_project(project.folder) != project:
        raise ValueError(f"{project.title} 文件有变化，请重新扫描")
    uploads = []
    for number, path in enumerate(project.images, 1):
        with Image.open(path) as image:
            image.verify()
        uploads.append(ProjectUpload(f"{number:04d}{path.suffix.lower()}", path))
    settings = generation_presets.project_preset_params(preset.params)
    # The original grouped uploader joined narration at shot boundaries.
    script = "\n\n".join(s.text for s in project.segments)
    if script.replace("\n", "") != project.script.replace("\n", ""):
        script = project.script
    settings.update(
        video_subject=project.title,
        video_script=script,
        video_source="local",
        video_count=1,
        script_segments=list(project.segments),
        subtitle_enabled=True,
        match_materials_to_script=True,
        material_match_strategy=strategy,
        allow_estimated_timeline=False,
    )
    params = VideoParams.model_validate(settings)
    return BatchDraftTask(index, params, project.segments, tuple(uploads), strategy)


def default_dir(account):
    base = Path(r"F:\视频号\视频号带货") / account
    if account in ("财富认知读书", "阿言读书") and base.is_dir():
        dates = [
            p
            for p in base.iterdir()
            if p.is_dir() and re.fullmatch(r"\d{1,2}\.\d{1,2}", p.name)
        ]
        if dates:
            return str(max(dates, key=lambda p: p.stat().st_mtime))
    return ""


def history_template():
    with st.expander("从历史任务提取新模板"):
        task_id = st.text_input("历史任务 ID")
        name = st.text_input("新模板名称")
        if st.button("保存为新模板"):
            try:
                if not re.fullmatch(r"[a-zA-Z0-9_-]+", task_id) or not name.strip():
                    raise ValueError("请填写任务 ID 和新名称")
                request = task_artifacts.read_task_request(task_id)
                generation_presets.save_preset(name, request["params"])
                st.success("已保存配音和剪辑参数。外部文件及密钥不随模板复制。")
            except Exception as exc:
                st.error(str(exc))


def render():
    st.subheader("项目批量制作")
    from app.services import project_speed, storage_roots
    import shutil

    root_dir = storage_roots.current_root()
    memory = project_speed.free_memory()
    col1, col2, col3 = st.columns(3)
    col1.metric("可用内存", f"{memory:.1f} GB" if memory is not None else "自动管理")
    col2.metric("存储空间", f"{shutil.disk_usage(root_dir).free / 1024**3:.1f} GB")
    col3.metric(
        "视频编码", "GPU 优先", help="均衡模式会实测 NVIDIA 编码器，不可用时切回 CPU。"
    )
    history_template()
    presets = {p.name: p for p in generation_presets.list_presets()}
    if not presets:
        st.info("请先提取模板，或在完整视频生成中保存预设。")
        return
    names = sorted(presets, key=lambda n: (n not in ("阿言读书", "财富认知读书"), n))
    account = st.selectbox("账号 / 默认参数模板", names)
    cfg = presets[account].params
    st.caption(
        f"已套用 {account} · {cfg.get('video_aspect')} · 语速 {cfg.get('voice_rate')} · 字号 {cfg.get('font_size')} · 字幕位置 {cfg.get('custom_position')}%"
    )
    location = st.text_input(
        "日期总目录或单个项目目录",
        value=default_dir(account),
        key=f"project_path_{account}",
    )
    if st.button("扫描项目并套用配置", type="primary"):
        st.session_state.pop("money_scan", None)
        try:
            root = Path(location.strip().strip('"'))
            projects = scan(root)
            st.session_state.money_scan = (account, location, projects)
        except Exception as exc:
            st.error(str(exc))
    batch_key = "project_batch_" + account
    if not st.session_state.get(batch_key):
        batches = [
            b
            for b in batch_store.discover_batches()
            if b.settings.get("project_account") == account
        ]
        if batches:
            st.session_state[batch_key] = max(
                batches, key=lambda b: b.updated_at
            ).batch_id
    if st.session_state.get(batch_key):
        with st.expander("最近批次 · 进度与耗时", expanded=True):
            render_active_batch_status(st.session_state[batch_key])
    saved = st.session_state.get("money_scan")
    if not saved or saved[:2] != (account, location):
        return
    projects = saved[2]
    if not projects:
        st.info("未找到项目。请检查目录中有无二创文案.txt 和分镜头.txt。")
        return
    prefix = hashlib.sha256((account + location).encode()).hexdigest()[:16]
    ready = [p for p in projects if not p.issue]
    summary = st.columns(3)
    summary[0].metric("可制作", f"{len(ready)} 条")
    summary[1].metric("分镜图片", f"{sum(len(p.images) for p in ready)} 张")
    summary[2].metric("待检查", f"{len(projects) - len(ready)} 条")
    st.caption("默认按分镜编号配图，不调用视觉模型。已存在 MP4 的项目默认跳过。")
    select_all, clear_all, _ = st.columns([1, 1, 2])
    if select_all.button("全选可制作项目", width="stretch"):
        for item in ready:
            st.session_state["pick" + prefix + str(item.folder)] = True
    if clear_all.button("取消全选", width="stretch"):
        for item in ready:
            st.session_state["pick" + prefix + str(item.folder)] = False
    selected = []
    for p in projects:
        if p.issue:
            st.warning(f"{p.title} · {p.issue}")
            continue
        key = prefix + str(p.folder)
        exists = any(p.folder.glob("*.mp4")) or any(
            (p.folder / "最终成片").glob("*.mp4")
        )
        left, right = st.columns([3, 2])
        checked = left.checkbox(
            f"{p.title} · {len(p.images)} 镜" + (" · 已有视频" if exists else ""),
            value=not exists,
            key="pick" + key,
        )
        template = right.selectbox(
            f"{p.title} 参数",
            [account] + [n for n in names if n != account],
            key="cfg" + key,
            label_visibility="collapsed",
        )
        if checked:
            selected.append((p, presets[template]))
    if not selected:
        st.info("勾选需要制作的项目后即可生成。")
        return
    st.divider()
    st.markdown("#### 生成设置")
    reuse = st.checkbox(
        "复用匹配的配音、字幕时间轴和已渲染镜头",
        value=True,
        help="Fish 配音按文案、音色和语速匹配。旧任务未记录模型版本。换模型后想重新配音，请关闭此选项。镜头复用从新版生成的项目开始。",
    )
    parallel = False
    if len(selected) > 1:
        parallel = st.checkbox(
            "合成当前视频时提前为下一条配音",
            help="只提前一条，可能提前产生 Fish 配音费用。暂停时已提交的配音会继续。内存或磁盘不足时自动改为顺序处理。",
        )
    vision = st.checkbox("改用本地 AI 重新匹配全部画面（较慢）")
    strategy = "local_vision" if vision else "filename_order"
    st.caption(
        "会使用所选模板的配音服务，可能产生配音费用。质检通过后复制到各项目的「最终成片」目录。"
    )
    if st.button(f"开始生成 {len(selected)} 条视频", type="primary"):
        try:
            tasks = [draft(i, p, c, strategy) for i, (p, c) in enumerate(selected, 1)]
            dirs = [str(p.folder.resolve()) for p, _ in selected]
            settings = {
                "project_dirs": dirs,
                "reuse": reuse,
                "parallel": parallel,
                "project_account": account,
                "video_source": "local",
            }
            for prior in batch_store.discover_batches():
                if prior.status.value not in (
                    "complete",
                    "failed",
                    "partial_failure",
                ) and set(dirs).intersection(prior.settings.get("project_dirs", [])):
                    raise ValueError(
                        f"已有未结束的项目批次 {prior.batch_id[:8]}，请在任务管理中查看。"
                    )
            batch = batch_store.save_pending_batch(
                batch_id=None,
                title=f"{account} · {len(tasks)} 条",
                settings=settings,
                tasks=tasks,
                auto_clean=False,
            )
            st.session_state[batch_key] = batch.batch_id
            batch_pipeline.start_batch(
                batch.batch_id, BatchMode.ANALYZE_AND_GENERATE, skip_incomplete=False
            )
            st.session_state.pop("money_scan", None)
            st.rerun()
        except Exception as exc:
            st.error(f"请检查任务管理及项目配置。{exc}")
