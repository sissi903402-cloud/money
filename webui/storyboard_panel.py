"""Chinese, persistent storyboard workflow; external calls require explicit buttons."""
from uuid import uuid4
import threading

import streamlit as st

from app.services import storyboard as sb



_SUBMIT_LOCK = threading.Lock()


def _busy_task(project):
    from app.services import state as sm, task as tm
    ids = list(project.task_ids)
    if (sb.project_dir(project.id) / 'project.json').is_file():
        ids += sb.load_project(project.id).task_ids
    return next((task_id for task_id in dict.fromkeys(ids)
                 if tm.is_task_busy(sm.state.get_task(task_id))), None)


def _submit_project(project):
    from app.services import webui_task
    with _SUBMIT_LOCK:
        saved = sb.load_project(project.id)
        if _busy_task(saved):
            raise ValueError('此草稿正在生成，请等待当前任务结束')
        if saved.model_dump(exclude={'task_ids'}) != project.model_dump(exclude={'task_ids'}):
            raise ValueError('草稿已在其他页面更新，请重新打开后生成')
        params = sb.build_video_params(saved)
        task_id = str(uuid4())
        previous_ids = list(saved.task_ids)
        saved.task_ids.append(task_id)
        # Persist the reservation before the queue can start any paid work.
        sb.save_project(saved)
        try:
            webui_task.submit_generation(task_id=task_id, params=params)
        except Exception:
            saved.task_ids = previous_ids
            sb.save_project(saved)
            raise
        project.task_ids = saved.task_ids
        return task_id


def _activate(project):
    # Load on the next run, before any old widget is instantiated.
    st.session_state['sb_pending'] = project
    st.rerun()


def _save(project, message='已保存草稿'):
    sb.save_project(project)
    st.session_state['sb_project'] = project
    st.success(message)


def render_storyboard_panel():
    pending = st.session_state.pop('sb_pending', None)
    if pending is not None:
        for key in list(st.session_state):
            if key.startswith('sb_'):
                del st.session_state[key]
        st.session_state['sb_project'] = pending
    if 'sb_project' not in st.session_state:
        st.session_state['sb_project'] = sb.Project()
    p = st.session_state['sb_project']
    st.subheader('脚本分镜制作')
    st.caption('上传资料 → 编辑分镜 → 确认并导出制作包 → 回传 imagegen 图片 → 试听与成片。修改后请先保存所在表单，再确认方案。')
    try:
        _render_project(p)
    except Exception as exc:
        st.error(f'操作未完成：{exc}')


def _render_project(p):
    drafts = sb.list_projects()
    by_id = {item.id: item for item in drafts}
    with st.expander('草稿与历史任务', expanded=not p.shots):
        choice = st.selectbox('已保存的草稿', [''] + list(by_id),
                              format_func=lambda value: by_id[value].title + ' · ' + value[:8] if value else '选择草稿', key='sb_draft')
        cols = st.columns(3)
        if cols[0].button('打开草稿', key='sb_open', disabled=not choice):
            _activate(sb.load_project(choice))
        if cols[1].button('新建任务', key='sb_new'):
            _activate(sb.Project())
        if cols[2].button('复制当前草稿', key='sb_copy'):
            _activate(sb.copy_project(p))
        if p.task_ids:
            task = st.selectbox('历史成片任务', list(reversed(p.task_ids)), key='sb_history')
            if st.button('查看任务进度和结果', key='sb_show_history'):
                st.session_state['current_generation_task_id'] = task

    tabs = st.tabs(['1 · 资料与预设', '2 · 分镜与确认', '3 · 图片回传', '4 · 试听与成片'])
    with tabs[0]:
        with st.form('sb_source_form'):
            title = st.text_input('任务名称', p.title, key='sb_title')
            source = st.text_area('资料正文 / 故事脚本（可修改）', p.source_text, height=220, key='sb_source')
            if st.form_submit_button('保存资料', key='sb_save_source'):
                updated = sb.Project.model_validate({**p.model_dump(), 'title': title, 'source_text': source})
                _save(updated)
                _activate(updated)
        doc = st.file_uploader('导入 Word 正文和表格（.docx）', type=['docx'], key='sb_doc')
        if st.button('读取 Word 并替换资料正文', key='sb_read_doc', disabled=doc is None):
            p.source_text = sb.extract_docx(doc.getvalue())
            _save(p)
            _activate(p)
        refs = st.file_uploader('产品参考图（可多选）', type=['png', 'jpg', 'jpeg', 'webp'], accept_multiple_files=True, key='sb_refs')
        if st.button('保存产品参考图', key='sb_save_refs', disabled=not refs):
            for ref in refs:
                sb.save_reference(p, ref.name, ref.getvalue())
            _save(p)
            _activate(p)
        for key, label in list(p.references.items()):
            try:
                st.image(str(sb.reference_path(p, key)), caption=label, width=180)
            except Exception:
                st.warning(f'参考图“{label}”无法读取。请重新上传原图修复，或上传新图后重新绑定镜头。')
            bound_shots = [shot.id for shot in p.shots if key in shot.product_refs]
            if bound_shots:
                st.caption('已绑定镜头：' + '、'.join(bound_shots) + '。移除前请先在分镜中解除或更换绑定。')
            if st.button('移除此参考图', key=f'sb_remove_ref_{key}', disabled=bool(bound_shots)):
                p.references.pop(key)
                _save(p)
                _activate(p)
        presets = sb.list_presets()
        preset_map = {item.name: item for item in presets}
        picked = st.selectbox('复用预设', list(preset_map), key='sb_presets')
        if st.button('应用所选预设', key='sb_apply_preset'):
            p.preset = preset_map[picked].model_copy(deep=True)
            _save(p)
            _activate(p)
        with st.form('sb_preset_form'):
            name = st.text_input('预设名称（另存时使用）', p.preset.name)
            style = st.text_area('账号定位、人物与画面要求', p.preset.style, height=180)
            voice_name = st.text_input('Fish Audio 音色', p.preset.voice_name)
            rate = st.slider('语速', .7, 1.3, float(p.preset.voice_rate), .01)
            zoom = st.slider('画面慢放大', .04, .06, min(.06, max(.04, float(p.preset.zoom))), .01)
            font = st.text_input('字体文件名', p.preset.font_name)
            size = st.number_input('字幕字号', 20, 120, int(p.preset.font_size))
            position = st.slider('字幕纵向位置', 40.0, 72.0, float(p.preset.custom_position), 1.0)
            stroke = st.slider('黑色描边宽度', 0.0, 8.0, float(p.preset.stroke_width), .5)
            image_text = st.checkbox('允许图片内出现文字', p.preset.image_text)
            save_named = st.checkbox('同时保存为可复用的命名预设')
            if st.form_submit_button('保存预设设置', key='sb_save_preset'):
                p.preset = sb.Preset(name=name, style=style, voice_name=voice_name, voice_rate=rate, zoom=zoom,
                                     font_name=font, font_size=size, custom_position=position, stroke_width=stroke, image_text=image_text)
                if save_named:
                    sb.save_preset(p.preset)
                _save(p)
                _activate(p)
    with tabs[1]:
        if p.shots:
            full_narration = '\n\n'.join(shot.narration for shot in p.shots)
            estimated = sum(shot.duration for shot in p.shots)
            st.caption(f'共 {len(p.shots)} 个镜头 · 口播 {len(full_narration.replace(chr(10), ""))} 字符 · 分镜预计 {estimated:.0f} 秒（成片以配音时长为准）')
            with st.expander('完整口播预览'):
                st.text(full_narration)
        st.caption('生成分镜会使用已配置的文字模型。重新生成将替换现有方案，建议先复制草稿。')
        if st.button('使用文字模型生成 / 重做分镜', key='sb_generate', disabled=not p.source_text.strip()):
            with st.spinner('正在整理分镜…'):
                generated = sb.generate_plan(p)
                _save(generated)
                _activate(generated)
        if st.button('手工添加一个镜头', key='sb_add_shot', disabled=len(p.shots) >= 80):
            used = {s.id for s in p.shots}
            number = next(i for i in range(1, 1000) if f'{i:02}' not in used)
            p.shots.append(sb.Shot(id=f'{number:02}', narration='请填写口播', scene='请填写画面', prompt='请填写图片提示词'))
            _save(p)
            _activate(p)
        for index, shot in enumerate(p.shots):
            with st.expander(f'镜头 {shot.id} · {shot.narration[:30]}', expanded=True):
                with st.form(f'sb_shot_form_{shot.id}'):
                    narration = st.text_area('口播', shot.narration, key=f'sb_narration_{shot.id}')
                    scene = st.text_area('画面描述', shot.scene, key=f'sb_scene_{shot.id}')
                    prompt = st.text_area('图片提示词', shot.prompt, key=f'sb_prompt_{shot.id}')
                    negative = st.text_area('负面要求', shot.negative_prompt, key=f'sb_negative_{shot.id}')
                    duration = st.number_input('预计时长（秒，成片按配音时间轴校准）', 1.0, 60.0, float(shot.duration), key=f'sb_duration_{shot.id}')
                    has_product = st.checkbox('此镜头出现产品', value=shot.has_product or bool(shot.product_refs), key=f'sb_product_{shot.id}')
                    bound = st.multiselect('绑定产品参考图', list(p.references), default=shot.product_refs,
                                           format_func=lambda key: p.references[key], key=f'sb_bound_{shot.id}')
                    if st.form_submit_button('保存此镜头', key=f'sb_save_shot_{shot.id}'):
                        p.shots[index] = sb.Shot(id=shot.id, narration=narration, scene=scene, prompt=prompt,
                                                negative_prompt=negative, duration=duration, product_refs=bound, has_product=has_product or bool(bound))
                        _save(p)
                        _activate(p)
                moves = st.columns(2)
                if moves[0].button('上移', key=f'sb_up_{shot.id}', disabled=index == 0):
                    p.shots[index - 1], p.shots[index] = p.shots[index], p.shots[index - 1]
                    _save(p)
                    _activate(p)
                if moves[1].button('下移', key=f'sb_down_{shot.id}', disabled=index == len(p.shots) - 1):
                    p.shots[index + 1], p.shots[index] = p.shots[index], p.shots[index + 1]
                    _save(p)
                    _activate(p)
                remove = st.checkbox('确认移除此镜头', key=f'sb_remove_check_{shot.id}')
                if st.button('移除镜头', disabled=not remove, key=f'sb_remove_{shot.id}'):
                    p.shots.pop(index)
                    p.images.pop(shot.id, None)
                    _save(p)
                    _activate(p)
        with st.form('sb_notes_form'):
            adjustments = st.text_area('方案调整说明（每行一条）', '\n'.join(p.adjustments))
            publishing = st.text_area('发布文案', p.publishing_text)
            if st.form_submit_button('保存方案说明', key='sb_save_notes'):
                p.adjustments = [line.strip() for line in adjustments.splitlines() if line.strip()]
                p.publishing_text = publishing
                _save(p)
                _activate(p)
        if sb.is_confirmed(p):
            st.success('当前已保存方案已确认。修改方案后需要重新确认。')
        else:
            st.info('当前方案尚未确认，或保存的修改已使原确认失效。')
        if st.button('确认当前已保存的分镜方案', key='sb_confirm', disabled=not p.shots):
            sb.confirm(p)
            _save(p, '方案已确认')
            _activate(p)
        if sb.is_confirmed(p):
            try:
                package = sb.export_package(p)
                st.download_button('下载 imagegen 制作包', package, file_name=f'storyboard-{p.id[:8]}.zip', mime='application/zip', key='sb_export')
            except Exception:
                st.warning('制作包暂时无法导出。请在资料页修复缺失的参考图后重试。')
            st.caption('将制作包交给 Codex 对话中的 imagegen 生成逐镜图片，再到第 3 步回传。网站不会调用其他生图服务。')
    with tabs[2]:
        st.caption('图片对应当前已保存方案。修改提示词或参考图后，请重新生成受影响的镜头。')
        batch = st.file_uploader('按制作包说明回传图片 ZIP', type=['zip'], key='sb_zip')
        if st.button('导入图片 ZIP', key='sb_import_zip', disabled=batch is None):
            count = sb.import_images(p, batch.getvalue())
            _save(p, f'已导入 {count} 张图片')
            _activate(p)
        for shot in p.shots:
            with st.expander(f'镜头 {shot.id} 图片', expanded=shot.id not in p.images):
                if shot.id in p.images:
                    try:
                        st.image(str(sb.image_path(p, shot.id)), width=240)
                    except Exception:
                        st.warning('此镜头图片无法读取，请使用下方上传控件重新导入。')
                upload = st.file_uploader('上传此镜头图片', type=['png', 'jpg', 'jpeg', 'webp'], key=f'sb_image_{shot.id}')
                if st.button('保存此镜图片', key=f'sb_save_image_{shot.id}', disabled=upload is None):
                    sb.save_shot_image(p, shot.id, upload.getvalue())
                    _save(p)
                    _activate(p)
        st.caption('图片来源由你确认；网站无法通过像素核验生成工具。每次导入图片后需要重新确认来源。')
        provenance = st.checkbox('我确认所有回传图片均由本次方案通过 imagegen 生成', value=p.imagegen_confirmed, key='sb_provenance')
        if st.button('保存图片来源确认', key='sb_save_provenance'):
            p.imagegen_confirmed = provenance
            _save(p)
            _activate(p)
    with tabs[3]:
        st.caption('成片为 1080×1920，中央 1:1 清晰画面、外围同图模糊，慢放大；白字黑边字幕，无配乐。试听和生成将调用 Fish Audio，可能产生费用。')
        if st.button('试听前两句（Fish Audio）', key='sb_preview', disabled=not sb.is_confirmed(p)):
            from app.services import voice
            if not voice.get_fish_audio_api_key():
                raise ValueError('请先在设置中填写 Fish Audio API Key')
            target = sb.project_dir(p.id) / f'preview-{uuid4().hex}.mp3'
            target.parent.mkdir(parents=True, exist_ok=True)
            with st.spinner('正在生成试听…'):
                result = voice.tts(text='。'.join(s.narration for s in p.shots[:2]), voice_name=p.preset.voice_name,
                                   voice_rate=p.preset.voice_rate, voice_file=str(target))
                if result is None or not target.is_file():
                    raise ValueError('试听生成失败，请检查 Fish Audio 配置')
            st.session_state['sb_audio_preview'] = (sb.digest(p), target.read_bytes())
        preview = st.session_state.get('sb_audio_preview')
        if preview and preview[0] == sb.digest(p):
            st.audio(preview[1], format='audio/mp3')
        readiness_error = None
        try:
            sb.build_video_params(p)
        except Exception as exc:
            readiness_error = str(exc)
            st.info(f'生成前还需完成：{readiness_error}')
        busy = _busy_task(p)
        if busy:
            st.info('此草稿正在生成，可在下方查看进度与结果。')
        if st.button('生成最终视频', key='sb_start', disabled=readiness_error is not None or busy is not None):
            task_id = _submit_project(p)
            st.session_state['current_generation_task_id'] = task_id
            st.success('成片任务已提交，请在下方查看进度与结果。')
