"""Fish narration generated per shot with measured, sample-based boundaries."""
import math
import os
from pathlib import Path
import subprocess
import tempfile
import wave

import imageio_ffmpeg
from app.services import voice

SAMPLE_RATE = 44100


def _ffmpeg(args):
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y', *args], capture_output=True)
    if result.returncode:
        # Do not echo provider output or credentials into task errors.
        raise ValueError('分镜配音音频处理失败，请检查音频文件、FFmpeg 和磁盘空间')


def generate_storyboard_audio(project: dict, task_dir: str) -> tuple[str, float, voice.SubMaker]:
    """Return audio.mp3, measured final duration, and shifted legacy subtitle cues.

    Shot boundaries use decoded PCM sample counts; estimated sentence positions
    are confined to each individual shot. MP3s are decoded before concatenation
    so encoder padding does not accumulate at shot boundaries.
    """
    shots = project.get('shots', [])
    preset = project.get('preset', {})
    name = preset.get('voice_name', '')
    rate = float(preset.get('voice_rate', .92))
    if not shots or any(not str(s.get('narration', '')).strip() for s in shots):
        raise ValueError('每个分镜都需要非空口播，才能生成配音')
    if not name.startswith('fish_audio:') or not math.isfinite(rate) or not .7 <= rate <= 1.3:
        raise ValueError('请设置有效的 Fish Audio 音色和语速')
    folder = Path(task_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    combined = voice.ensure_legacy_submaker_fields(voice.SubMaker())
    combined.subs, combined.offset = [], []
    total_frames = 0
    with tempfile.TemporaryDirectory(prefix='storyboard-audio-',dir=str(folder)) as temp:
        working = Path(temp)
        with wave.open(str(working/'combined.wav'),'wb') as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(SAMPLE_RATE)
            for index, shot in enumerate(shots):
                label = str(shot.get('id', index+1))
                raw = working / f'shot-{index}.mp3'
                try:
                    maker = voice.tts(text=shot['narration'],voice_name=name,voice_rate=rate,voice_file=str(raw))
                except Exception as exc:
                    raise ValueError(f'镜头 {label} 配音生成失败，请检查 Fish Audio 配置后重试') from exc
                if maker is None or not raw.is_file() or not raw.stat().st_size:
                    raise ValueError(f'镜头 {label} 配音生成失败，请检查 Fish Audio 配置后重试')
                pcm = working / f'shot-{index}.wav'
                _ffmpeg(['-i',str(raw),'-vn','-ar',str(SAMPLE_RATE),'-ac','1','-c:a','pcm_s16le',str(pcm)])
                with wave.open(str(pcm),'rb') as reader:
                    frames = reader.getnframes()
                    if frames <= 0:
                        raise ValueError(f'镜头 {label} 配音时长为空，请重试')
                    while True:
                        chunk = reader.readframes(65536)
                        if not chunk:
                            break
                        writer.writeframesraw(chunk)
                # Rebuild cue estimates within this measured shot, ignoring the
                # provider's possible full-script heuristic or untrusted offsets.
                shot_maker = voice.populate_legacy_submaker_with_full_text(
                    voice.SubMaker(),voice._format_text(shot['narration']),frames/SAMPLE_RATE)
                start_tick = round(total_frames/SAMPLE_RATE*10000000)
                combined.subs.extend(shot_maker.subs)
                combined.offset.extend((start_tick+a,start_tick+b) for a,b in shot_maker.offset)
                total_frames += frames
        result = working / 'audio.mp3'
        _ffmpeg(['-i',str(working/'combined.wav'),'-c:a','libmp3lame','-b:a','192k',str(result)])
        duration = voice.get_audio_duration(str(result))
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError('合并配音时长无效，请重试')
        if combined.offset:
            start,_ = combined.offset[-1]
            combined.offset[-1] = (start,max(start+1,round(duration*10000000)))
        destination = folder / 'audio.mp3'
        os.replace(result,destination)
    return str(destination),duration,combined
