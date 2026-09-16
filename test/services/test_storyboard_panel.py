from pathlib import Path
from streamlit.testing.v1 import AppTest
from app.services import storyboard

APP = "from webui.storyboard_panel import render_storyboard_panel; render_storyboard_panel()"


def test_draft_can_be_saved_and_reopened(tmp_path, monkeypatch):
    monkeypatch.setattr(storyboard, 'storage_root', lambda root=None: Path(root or tmp_path))
    app = AppTest.from_string(APP).run()
    assert not app.exception
    app.text_input(key='sb_title').set_value('阿满的晚饭')
    app.text_area(key='sb_source').set_value('傍晚准备一碗热汤。')
    app.button(key='sb_save_source').click().run()
    assert not app.exception
    saved = storyboard.list_projects()
    assert len(saved) == 1
    assert saved[0].title == '阿满的晚饭'
    assert saved[0].source_text == '傍晚准备一碗热汤。'
    reopened = AppTest.from_string(APP).run()
    reopened.selectbox(key='sb_draft').select(saved[0].id)
    reopened.button(key='sb_open').click().run()
    assert not reopened.exception
    assert reopened.text_area(key='sb_source').value == '傍晚准备一碗热汤。'


def test_manual_shot_edit_and_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(storyboard, 'storage_root', lambda root=None: Path(root or tmp_path))
    app = AppTest.from_string(APP).run()
    app.text_input(key='sb_title').set_value('厨房小故事')
    app.text_area(key='sb_source').set_value('试着慢一点做饭。')
    app.button(key='sb_save_source').click().run()
    app.button(key='sb_add_shot').click().run()
    assert not app.exception
    app.text_area(key='sb_narration_01').set_value('热汤暖着手心。')
    app.text_area(key='sb_scene_01').set_value('厨房里端起白瓷碗。')
    app.text_area(key='sb_prompt_01').set_value('暖色厨房，中老年女性端起白瓷碗。')
    app.button(key='sb_save_shot_01').click().run()
    app.button(key='sb_confirm').click().run()
    assert not app.exception
    saved = storyboard.list_projects()[0]
    assert saved.shots[0].narration == '热汤暖着手心。'
    assert storyboard.is_confirmed(saved)


def test_confirmed_plan_allows_explicit_preview_but_blocks_video_without_images(tmp_path, monkeypatch):
    monkeypatch.setattr(storyboard, 'storage_root', lambda root=None: Path(root or tmp_path))
    project = storyboard.Project(source_text='厨房里的晚饭', shots=[storyboard.Shot(id='01', narration='慢慢做饭', scene='厨房', prompt='真实厨房')])
    storyboard.confirm(project)
    storyboard.save_project(project)
    app = AppTest.from_string(APP).run()
    app.selectbox(key='sb_draft').select(project.id)
    app.button(key='sb_open').click().run()
    assert not app.exception
    assert not app.button(key='sb_preview').disabled
    assert app.button(key='sb_start').disabled



def test_ready_project_submits_and_copy_preserves_content(tmp_path, monkeypatch):
    import io
    from PIL import Image
    from app.config import config
    from app.services import webui_task

    monkeypatch.setattr(storyboard, 'storage_root', lambda root=None: Path(root or tmp_path))
    monkeypatch.setitem(config.fish_audio, 'api_key', 'test-only-not-a-provider-key')
    submitted = []
    monkeypatch.setattr(webui_task, 'submit_generation', lambda **kwargs: submitted.append(kwargs))
    project = storyboard.Project(title='晚饭', source_text='厨房里的晚饭', shots=[storyboard.Shot(id='01', narration='慢慢做饭', scene='厨房', prompt='真实厨房')])
    storyboard.save_project(project)
    app = AppTest.from_string(APP).run()
    app.selectbox(key='sb_draft').select(project.id)
    app.button(key='sb_open').click().run()
    next(w for w in app.text_input if w.label == '预设名称（另存时使用）').set_value('晚饭预设')
    next(w for w in app.slider if w.label == '语速').set_value(0.85)
    next(w for w in app.checkbox if w.label == '同时保存为可复用的命名预设').check()
    app.button(key='sb_save_preset').click().run()
    app.button(key='sb_confirm').click().run()
    project = storyboard.load_project(project.id)
    assert project.preset.voice_rate == 0.85
    assert any(p.name == '晚饭预设' for p in storyboard.list_presets())
    image = io.BytesIO()
    Image.new('RGB', (256, 256), 'white').save(image, format='PNG')
    storyboard.save_shot_image(project, '01', image.getvalue())
    storyboard.save_project(project)
    app.selectbox(key='sb_draft').select(project.id)
    app.button(key='sb_open').click().run()
    app.checkbox(key='sb_provenance').check()
    app.button(key='sb_save_provenance').click().run()
    assert not app.exception
    assert not app.button(key='sb_start').disabled
    assert not submitted
    app.button(key='sb_start').click().run()
    assert not app.exception
    saved = storyboard.load_project(project.id)
    assert saved.task_ids == [app.session_state['current_generation_task_id']]
    assert submitted[0]['params'].video_source == 'local'
    assert submitted[0]['params'].voice_rate == 0.85
    app.button(key='sb_copy').click().run()
    assert not app.exception
    copies = [p for p in storyboard.list_projects() if p.id != project.id]
    assert len(copies) == 1
    assert copies[0].source_text == project.source_text
    assert copies[0].shots[0].narration == '慢慢做饭'
    assert copies[0].preset.name == '晚饭预设'
    assert not copies[0].task_ids
    assert not storyboard.is_confirmed(copies[0])



def test_preview_uses_environment_key_and_survives_rerun(tmp_path, monkeypatch):
    from app.config import config
    from app.services import voice
    monkeypatch.setattr(storyboard, 'storage_root', lambda root=None: Path(root or tmp_path))
    monkeypatch.setitem(config.fish_audio, 'api_key', '')
    monkeypatch.setenv('FISH_API_KEY', 'test-only-env-key')
    def fake_tts(**kwargs):
        Path(kwargs['voice_file']).write_bytes(b'preview audio')
        return object()
    monkeypatch.setattr(voice, 'tts', fake_tts)
    project = storyboard.Project(shots=[storyboard.Shot(id='01', narration='慢慢做饭', scene='厨房', prompt='厨房')])
    storyboard.confirm(project)
    storyboard.save_project(project)
    app = AppTest.from_string(APP).run()
    app.selectbox(key='sb_draft').select(project.id)
    app.button(key='sb_open').click().run()
    app.button(key='sb_preview').click().run()
    assert not app.error
    assert len(app.get('audio')) == 1
    app.run()
    assert len(app.get('audio')) == 1


def test_product_shot_requires_reference_and_sequence_can_move(tmp_path, monkeypatch):
    monkeypatch.setattr(storyboard, 'storage_root', lambda root=None: Path(root or tmp_path))
    project = storyboard.Project(shots=[storyboard.Shot(id=str(i), narration='口播', scene='画面', prompt='提示词') for i in (1, 2)])
    storyboard.save_project(project)
    app = AppTest.from_string(APP).run()
    app.selectbox(key='sb_draft').select(project.id)
    app.button(key='sb_open').click().run()
    app.button(key='sb_up_2').click().run()
    assert [s.id for s in storyboard.load_project(project.id).shots] == ['2', '1']
    app.checkbox(key='sb_product_2').check()
    app.button(key='sb_save_shot_2').click().run()
    app.button(key='sb_confirm').click().run()
    assert app.error
    assert not storyboard.is_confirmed(storyboard.load_project(project.id))


def _ready_project(tmp_path, monkeypatch):
    import io
    from PIL import Image
    from app.config import config
    monkeypatch.setattr(storyboard, 'storage_root', lambda root=None: Path(root or tmp_path))
    monkeypatch.setitem(config.fish_audio, 'api_key', 'test-only')
    project = storyboard.Project(shots=[storyboard.Shot(id='01', narration='慢慢做饭', scene='厨房', prompt='厨房')])
    storyboard.confirm(project)
    image = io.BytesIO()
    Image.new('RGB', (256, 256), 'white').save(image, format='PNG')
    storyboard.save_shot_image(project, '01', image.getvalue())
    project.imagegen_confirmed = True
    storyboard.save_project(project)
    return project


def test_submit_guard_checks_persisted_task_ids_for_stale_sessions(tmp_path, monkeypatch):
    import pytest
    from app.services import state as sm, webui_task
    from app.models import const
    from webui.storyboard_panel import _submit_project
    project = _ready_project(tmp_path, monkeypatch)
    stale = project.model_copy(deep=True)
    def submit(**kwargs):
        sm.state.update_task(kwargs['task_id'], state=const.TASK_STATE_PROCESSING)
    monkeypatch.setattr(webui_task, 'submit_generation', submit)
    task_id = _submit_project(project)
    with pytest.raises(ValueError, match='正在生成'):
        _submit_project(stale)
    assert storyboard.load_project(project.id).task_ids == [task_id]


def test_submit_failure_rolls_back_reserved_task_id(tmp_path, monkeypatch):
    import pytest
    from app.services import webui_task
    from webui.storyboard_panel import _submit_project
    project = _ready_project(tmp_path, monkeypatch)
    def fail(**kwargs):
        assert kwargs['task_id'] in storyboard.load_project(project.id).task_ids
        raise RuntimeError('queue unavailable')
    monkeypatch.setattr(webui_task, 'submit_generation', fail)
    with pytest.raises(RuntimeError, match='queue unavailable'):
        _submit_project(project)
    assert storyboard.load_project(project.id).task_ids == []
    assert project.task_ids == []


def test_missing_assets_keep_replacement_uploads_and_confirmation_visible(tmp_path, monkeypatch):
    project = _ready_project(tmp_path, monkeypatch)
    storyboard.image_path(project, '01').unlink()
    app = AppTest.from_string(APP).run()
    app.selectbox(key='sb_draft').select(project.id)
    app.button(key='sb_open').click().run()
    assert not app.exception
    assert any(w.key == 'sb_image_01' for w in app.get('file_uploader'))
    assert app.button(key='sb_save_provenance')
    assert app.warning


def test_missing_reference_keeps_upload_and_plan_controls_visible(tmp_path, monkeypatch):
    import io
    from PIL import Image
    project = _ready_project(tmp_path, monkeypatch)
    image = io.BytesIO()
    Image.new('RGB', (256, 256), 'red').save(image, format='PNG')
    reference = storyboard.save_reference(project, '产品.png', image.getvalue())
    project.shots[0].product_refs = [reference]
    storyboard.confirm(project)
    storyboard.save_project(project)
    storyboard.reference_path(project, reference).unlink()
    app = AppTest.from_string(APP).run()
    app.selectbox(key='sb_draft').select(project.id)
    app.button(key='sb_open').click().run()
    assert not app.exception
    assert app.button(key='sb_add_shot')
    assert app.button(key='sb_save_provenance')
    assert app.warning
