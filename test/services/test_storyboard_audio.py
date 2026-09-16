import subprocess
from unittest.mock import patch
import imageio_ffmpeg
import pytest
from app.services import voice
from app.services.storyboard_audio import generate_storyboard_audio
from app.services.storyboard_render import align_shot_timeline


def project():
    return {'preset':{'voice_name':'fish_audio:test:Test','voice_rate':.92}, 'shots':[{'id':'01','narration':'今天真好。'},{'id':'02','narration':'明天再来。'}]}


def test_real_concat_uses_measured_shot_durations(tmp_path):
    durations = iter([.4,1.2])
    def fake_tts(**kwargs):
        seconds = next(durations)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-f','lavfi','-i',f'sine=frequency=440:duration={seconds}','-c:a','libmp3lame',kwargs['voice_file']],check=True)
        return voice.ensure_legacy_submaker_fields(voice.SubMaker())
    with patch.object(voice,'tts',side_effect=fake_tts) as provider:
        audio,duration,maker = generate_storyboard_audio(project(),str(tmp_path))
    assert provider.call_count == 2
    assert provider.call_args_list[0].kwargs['voice_rate'] == .92
    assert abs(duration-1.6)<.1
    assert abs(maker.offset[1][0]/10000000-.4)<.005
    srt = str(tmp_path/'subtitle.srt')
    voice.create_subtitle(maker,'今天真好。\n\n明天再来。',srt)
    timeline = align_shot_timeline(project()['shots'],srt,duration)
    assert abs(timeline[0][1]-.4)<.005
    assert timeline[-1][-1] == duration
    assert voice.get_audio_duration(audio)>1.5


def test_failed_shot_stops_with_actionable_error(tmp_path):
    with patch.object(voice,'tts',return_value=None) as provider:
        with pytest.raises(ValueError,match='镜头 01.*配音'):
            generate_storyboard_audio(project(),str(tmp_path))
    assert provider.call_count == 1
    assert not (tmp_path/'audio.mp3').exists()


def test_invalid_input_fails_before_provider(tmp_path):
    p=project()
    p['shots'][1]['narration']=''
    with patch.object(voice,'tts') as provider:
        with pytest.raises(ValueError):
            generate_storyboard_audio(p,str(tmp_path))
    provider.assert_not_called()
