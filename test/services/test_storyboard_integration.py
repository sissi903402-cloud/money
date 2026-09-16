import io
from unittest.mock import Mock
from uuid import uuid4
import pytest
from PIL import Image
from app.models.schema import VideoParams
from app.services import storyboard as s, task as tm

@pytest.fixture
def ready(tmp_path, monkeypatch):
    monkeypatch.setattr(s, 'storage_root', lambda root=None: tmp_path)
    monkeypatch.setitem(tm.config.fish_audio, 'api_key', 'test-not-a-real-key')
    p = s.Project(shots=[s.Shot(id='01', narration='日子慢慢过。', scene='厨房', prompt='普通家庭')])
    data = io.BytesIO()
    Image.new('RGB',(800,800),'green').save(data,'PNG')
    s.confirm(p)
    s.save_shot_image(p, '01', data.getvalue())
    p.imagegen_confirmed = True
    return p

def test_params_keep_storyboard_and_fixed_settings(ready):
    params = s.build_video_params(ready)
    assert params.storyboard_project['id'] == ready.id
    assert params.video_source == 'local'
    assert params.font_size == 76 and params.custom_position == 67
    assert params.text_background_color is False

def test_missing_images_blocks_before_tts(ready, monkeypatch):
    params = s.build_video_params(ready)
    params.storyboard_project['images'] = {}
    tts = Mock()
    monkeypatch.setattr(tm, 'generate_audio', tts)
    result = tm.start(str(uuid4()), params)
    assert result['failed_stage'] == 'preflight'
    assert not tts.called

def test_changed_source_rejected_before_tts(ready, monkeypatch):
    params = s.build_video_params(ready)
    params.video_source = 'hybrid'
    tts = Mock()
    monkeypatch.setattr(tm, 'generate_audio', tts)
    result = tm.start(str(uuid4()), params)
    assert result['failed_stage'] == 'preflight'
    assert not tts.called

def test_storyboard_materials_skip_normal_preprocessing(ready, monkeypatch):
    params = s.build_video_params(ready)
    normal = Mock(side_effect=AssertionError('must not preprocess/zoom again'))
    monkeypatch.setattr(tm.video,'preprocess_video',normal)
    paths = tm.get_video_materials(str(uuid4()),params,'',3)
    assert paths == s.validate_ready(ready)
    assert not normal.called

def test_final_uses_storyboard_renderer(ready, monkeypatch, tmp_path):
    from app.services import storyboard_render
    params = s.build_video_params(ready)
    renderer = Mock(return_value='combined.mp4')
    monkeypatch.setattr(storyboard_render,'render_storyboard',renderer)
    monkeypatch.setattr(tm.video,'combine_videos',Mock(side_effect=AssertionError('must not shuffle')))
    monkeypatch.setattr(tm.video,'generate_video',Mock(return_value=True))
    monkeypatch.setattr(tm.voice,'get_audio_duration',lambda _: 2.3)
    result = tm.generate_final_videos(str(uuid4()),params,s.validate_ready(ready),'audio.mp3','sub.srt',3)
    assert len(result[0]) == 1
    assert renderer.call_args.kwargs['audio_duration'] == 2.3

def test_storyboard_disables_auto_publish(ready, monkeypatch):
    params = s.build_video_params(ready)
    monkeypatch.setattr(tm.utils,'check_ffmpeg_ready',lambda: True)
    monkeypatch.setattr(tm,'generate_script',lambda *a: params.video_script)
    monkeypatch.setattr(tm,'save_script_data',lambda *a: None)
    monkeypatch.setattr(tm,'generate_audio',lambda *a,**k: ('audio',3,object()))
    monkeypatch.setattr(tm,'generate_subtitle',lambda *a: 'subs')
    monkeypatch.setattr(tm,'generate_final_videos',lambda *a: (['final'],['combined'],[]))
    monkeypatch.setattr(tm.upload_post, 'upload_post_service', Mock(is_configured=lambda: True, auto_upload=True, platforms=['tiktok']))
    publish = Mock()
    monkeypatch.setattr(tm,'_schedule_cross_post',publish)
    result = tm.start(str(uuid4()),params)
    assert result['videos'] == ['final']
    assert not publish.called


def test_audio_routes_to_measured_per_shot(ready, monkeypatch):
    from app.services import storyboard_audio
    params = s.build_video_params(ready)
    measured = Mock(return_value=('audio.mp3',2.5,object()))
    monkeypatch.setattr(storyboard_audio,'generate_storyboard_audio',measured)
    monkeypatch.setattr(tm.voice,'tts',Mock(side_effect=AssertionError('no full-text synthesis')))
    result = tm.generate_audio(str(uuid4()),params,params.video_script)
    assert result[1] == 2.5
    assert measured.call_args.args[0]['id'] == ready.id


def test_storyboard_long_subtitles_fit_one_line(ready, monkeypatch, tmp_path):
    params = s.build_video_params(ready)
    text = '我现在做饭的时候总喜欢先把需要的东西准备好再慢慢开始这样就不会手忙脚乱'
    maker = tm.voice.populate_legacy_submaker_with_full_text(tm.voice.SubMaker(),text,8)
    monkeypatch.setattr(tm.utils,'task_dir',lambda _: str(tmp_path))
    subtitle_file = tm.generate_subtitle('test',params,text,maker,'unused.mp3')
    cues = tm.subtitle.file_to_subtitles(subtitle_file)
    assert len(cues) >= 3
    assert ''.join(cue[2] for cue in cues) == text
