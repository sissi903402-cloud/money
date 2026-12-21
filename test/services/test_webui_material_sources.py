from pathlib import Path


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"


def test_complete_video_keeps_only_current_material_sources():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert '"stock_video": ("pexels", "pexels_image")' in source
    assert '"local": ("local",)' in source
    assert '"ai_video"' not in source
    assert '"ai_image"' not in source
    assert '"pixabay": tr("Pixabay")' not in source
    assert '"coverr": tr("Coverr")' not in source
    assert '"wavespeed": tr("WaveSpeed AI Video")' not in source
    assert '"openai_image": tr("OpenAI Compatible Text-to-Image")' not in source


def test_complete_video_search_modes_expose_compact_material_planning():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert '"stock_video": ("pexels", "pexels_image")' in source
    assert '"local": ("local",)' in source


def test_complete_video_material_review_keeps_keywords_on_demand():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert '"pixabay": tr("Pixabay")' not in source
    assert '"coverr": tr("Coverr")' not in source
    assert '"wavespeed": tr("WaveSpeed AI Video")' not in source
    assert '"openai_image": tr("OpenAI Compatible Text-to-Image")' not in source


def test_webui_exposes_pexels_image_material_source():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert '"pexels_image"' in source
    assert "Pexels 图片" in source
    assert 'params.video_source in {"pexels", "pexels_image"}' in source


def test_material_planning_exposes_pexels_search_filters():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "MATERIAL_SEARCH_SCENE_LABELS" in source
    assert "MATERIAL_VISUAL_STYLE_LABELS" in source
    assert "MATERIAL_MOOD_LABELS" in source
    assert "material_search_scene_select" in source
    assert "material_visual_style_select" in source
    assert "material_mood_select" in source


def test_material_planning_writes_default_terms_for_pexels_runtime():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "material_plan.build_segment_search_terms" in source
    assert "params.video_terms = \", \".join(segment_terms)" in source
    assert 'st.session_state["video_terms"] = params.video_terms' in source


def test_segment_preview_supports_pexels_video_and_image_sources():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert 'params.video_source not in {"pexels", "pexels_image"}' in source
    assert "preview_service.fetch_pexels_image_preview_items" in source


def test_pexels_material_ratio_is_separate_from_final_canvas_ratio():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "PEXELS_MATERIAL_ORIENTATION_LABELS" in source
    assert "素材原始比例" in source
    assert "1:1 方形素材" in source
    assert "pexels_material_orientation_select" in source
    assert "_get_pexels_material_orientation(params)" in source
    assert "orientation=orientation" in source
    assert "画面填充方式" in source
    assert "主画面位置" in source


def test_global_material_overview_previews_all_segment_defaults():
    source = WEBUI_MAIN.read_text(encoding="utf-8")
    style_source = (ROOT_DIR / "webui" / "styles.css").read_text(encoding="utf-8")

    assert "def _render_global_material_overview" in source
    assert "全局素材总览" in source
    assert "global_material_overview_button" in source
    assert "global_material_overview_cards" in source
    assert '"orientation": orientation' in source
    assert "def _preview_card_class" in source
    assert "首帧" in source
    assert "segment_terms" in source
    assert "limit=1" in source
    assert ".mpt-preview-card--square" in style_source
    assert "aspect-ratio: 1 / 1" in style_source


def test_complete_video_visual_controls_use_visual_rhythm_not_raw_clip_seconds():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "画面填充方式" in source
    assert "画面节奏" in source
    assert "自动跟随口播段落" in source
    assert "visual_timing_mode_select" in source
    assert "params.video_clip_duration = 10" in source
    assert "每段素材最长时长（秒）" not in source
    assert "_render_video_settings(st.container(), params, compact=True)" in source


def test_export_count_is_shown_in_export_settings_not_material_settings():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "def _render_export_settings_controls(params):" in source
    assert "一次导出成片数" in source
    assert "_render_export_settings_controls(params)" in source


def test_complete_video_workflow_requires_step_checks_before_generation():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "complete_video_script_analyzed" in source
    assert "analyze_voiceover_script_button" in source
    assert "complete_video_materials_matched" in source
    assert "match_materials_from_script_button" in source
    assert "complete_video_audio_checked" in source
    assert "_get_complete_video_workflow_issues" in source
    assert "workflow_issues = _get_complete_video_workflow_issues" in source
    assert "disabled=bool(workflow_issues)" in source
    assert "流程检查" in source


def test_material_match_mode_requires_explicit_choice_before_analysis():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "def _render_material_match_mode_select" in source
    assert "先选择素材怎么对应口播" in source
    assert "index=None" in source
    assert "placeholder=\"请选择素材分段规则\"" in source
    assert "selected_match_mode = _get_selected_material_match_mode()" in source
    assert "disabled=not bool(params.video_script) or not selected_match_mode" in source
    assert "disabled=not script_ready or not match_mode" in source
    assert 'default_value="approx_45",\n                key="material_match_mode_select"' not in source


def test_specified_shot_count_storyboard_ui_outputs_only_required_columns():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert '"approx_45": "按指定镜头数拆分"' in source
    assert "分镜镜头数" in source
    assert "complete_video_shot_count" in source
    assert "shot_count=shot_count" in source
    assert "shot_count=_get_material_shot_count()" in source
    assert "def _segments_to_storyboard_rows" in source
    assert '"镜头序号": segment.index' in source
    assert '"镜头标题": segment.title or segment.summary' in source
    assert '"口播文本": segment.text' in source
    assert 'column_order=["镜头序号", "镜头标题", "口播文本"]' in source


def test_voiceover_script_box_shows_compact_count_and_duration_estimate():
    source = WEBUI_MAIN.read_text(encoding="utf-8")
    style_source = (ROOT_DIR / "webui" / "styles.css").read_text(encoding="utf-8")

    assert "voiceover_estimate.estimate_voiceover_text" in source
    assert "voiceover_estimate.format_voiceover_estimate" in source
    assert "voiceover-estimate-hint" in source
    assert "_render_voiceover_estimate_hint(params.video_script)" in source
    assert "voice_rate_select" in source
    assert ".voiceover-estimate-hint" in style_source
    assert "text-align: right" in style_source
    assert "font-size: 0.78rem" in style_source


def test_complete_video_batch_count_is_visible_and_backed_by_task_loop():
    source = WEBUI_MAIN.read_text(encoding="utf-8")
    task_source = (ROOT_DIR / "app" / "services" / "task.py").read_text(
        encoding="utf-8"
    )

    assert "批量生成说明" in source
    assert "本次会生成" in source
    assert "generate_button_label" in source
    assert "for i in range(len(final_video_paths), params.video_count)" in task_source
    assert "final-{index}.mp4" in task_source


def test_complete_video_has_separate_batch_voiceover_queue_mode():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "完整视频入口" in source
    assert "单条精修" in source
    assert "批量口播" in source
    assert "本批次任务数" in source
    assert "创建批量任务" in source
    assert "batch_voiceover_task_cards" in source
    assert "batch_generate_ready_tasks_button" in source
    assert "for item in ready_items:" in source
    assert "batch_params = params.model_copy" in source
    assert "batch_params.video_count = 1" in source


def test_single_task_accepts_authoritative_segment_documents_and_local_matching():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "complete_video_segment_document" in source
    assert "识别我的分段" in source
    assert "segmented_script.parse_segmented_text" in source
    assert "segmented_script.read_segmented_document" in source
    assert "分析并匹配画面" in source
    assert "local_vision.check_local_vision" in source
    assert "material_vision.analyze_material" in source
    assert "material_matcher.match_material_pool" in source
    assert "确认按文件名顺序" in source
    assert "swap_local_material_matches_button" in source


def test_batch_rows_keep_independent_segment_documents_matches_and_voices():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "batch_task_{index}_segment_document" in source
    assert "batch_task_{index}_explicit_segments" in source
    assert "batch_task_{index}_material_matches" in source
    assert "batch_task_{index}_material_match_signature" in source
    assert "_batch_task_voice_key(index)" in source
    assert "batch_params.script_segments" in source
    assert "batch_params.material_matches" in source
    assert "batch_params.audio_timing_recognition_enabled = True" in source


def test_batch_voiceover_uses_task_cards_and_progress_queue():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "batch_task_count_select" in source
    assert "create_batch_task_cards_button" in source
    assert "batch_voiceover_task_cards" in source
    assert "batch_task_{index}_script" in source
    assert "batch_task_{index}_materials" in source
    assert "批量任务会加入队列按顺序生成" in source
    assert "batch_submitted_task_ids" in source
    assert '@st.fragment(run_every="2s")\ndef _render_batch_task_progress' in source
    assert "sm.state.get_task(task_id)" in source
    assert "st.progress(progress" in source


def test_batch_voiceover_queue_dispatches_one_task_at_a_time():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "def _advance_batch_voiceover_queue" in source
    assert "batch_voiceover_queue_entries" in source
    assert '"status": "queued"' in source
    assert 'entry["status"] = "running"' in source
    assert 'entry["status"] = "complete"' in source
    assert 'entry["status"] = "failed"' in source
    assert "break" in source


def test_batch_voiceover_uploaded_materials_are_persisted_before_queue_submit():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert 'utils.task_dir(task_id), "uploaded-materials"' in source
    assert '_build_uploaded_file_path(' in source
    assert '"batch-material"' in source
    assert "file.getbuffer()" in source
    assert "batch_params.video_materials.append(m)" in source
