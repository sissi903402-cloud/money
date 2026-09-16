"""Deterministic SRT-aligned still-image storyboard rendering (silent video)."""
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageFilter, ImageOps

FPS = 30
SIZE = (1080, 1920)
WINDOW_TOP = 420


def _spoken(text):
    return "".join(c for c in unicodedata.normalize("NFKC", str(text)).casefold() if c.isalnum())


def _seconds(value):
    h, m, rest = value.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def align_shot_timeline(shots, subtitle_path, audio_duration):
    """Match normalized text exactly; interpolate only within a matched SRT cue.

    Silence before/after speech stays on the first/last shot. A boundary between
    cues uses the next cue's start; a boundary inside a cue is character-weighted.
    Shot duration estimates never override the recorded speech.
    """
    if not math.isfinite(audio_duration) or audio_duration <= 0:
        raise ValueError("音频时长必须大于零")
    narrations = [_spoken(s.get("narration", "")) for s in shots]
    if not narrations or any(not n for n in narrations):
        raise ValueError("每个分镜必须有非空口播，才能与字幕对齐")
    text = Path(subtitle_path).read_text(encoding="utf-8-sig")
    cues = []
    for block in re.split(r"\r?\n\s*\r?\n", text.strip()):
        lines = block.splitlines()
        timing = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing is None:
            raise ValueError("字幕格式无效，请重新生成 SRT 字幕")
        match = re.fullmatch(r"\s*(\d{2,}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2,}:\d{2}:\d{2}[,.]\d{3})\s*", lines[timing])
        if not match:
            raise ValueError("字幕时间格式无效，请重新生成 SRT 字幕")
        start, end = map(_seconds, match.groups())
        words = _spoken("".join(lines[timing + 1:]))
        if start < 0 or end <= start or end > audio_duration + .05:
            raise ValueError("字幕时长超出音频或时间区间无效，请重新生成字幕")
        if cues and start < cues[-1][1] - .001:
            raise ValueError("字幕时间重叠或顺序错误，请重新生成字幕")
        if words:
            cues.append((start, min(end, audio_duration), words))
    if "".join(c[2] for c in cues) != "".join(narrations):
        raise ValueError("字幕文字与分镜口播不一致，无法可靠对齐；请用当前完整口播重新生成音频和字幕")
    boundaries = [0.0]
    offset = 0
    for narration in narrations[:-1]:
        offset += len(narration)
        consumed = 0
        for start, end, words in cues:
            if offset < consumed + len(words):
                boundaries.append(start + (end - start) * (offset - consumed) / len(words))
                break
            consumed += len(words)
        else:
            raise ValueError("字幕无法定位分镜边界，请检查口播与字幕")
    boundaries.append(float(audio_duration))
    if any(b <= a for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError("分镜字幕时间区间为空，请检查字幕")
    return list(zip(boundaries, boundaries[1:]))


def _layers(source):
    source = ImageOps.exif_transpose(source).convert("RGB")
    foreground = ImageOps.fit(source, (1080, 1080), method=Image.Resampling.LANCZOS)
    background = ImageOps.fit(source, SIZE, method=Image.Resampling.LANCZOS)
    return background.filter(ImageFilter.GaussianBlur(radius=35)), foreground


def compose_frame(source, progress, zoom=.05):
    """Reference pixels: fixed square aperture, same-source static blur outside."""
    if not 0 <= zoom <= .2:
        raise ValueError("放大比例须在 0 到 0.2 之间")
    background, foreground = _layers(source)
    extent = round(1080 * (1 + zoom * min(1, max(0, progress))))
    foreground = foreground.resize((extent, extent), Image.Resampling.LANCZOS)
    left = (extent - 1080) // 2
    background.paste(foreground.crop((left, left, left + 1080, left + 1080)), (0, WINDOW_TOP))
    return np.array(background)


def _run(command):
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError("分镜视频编码失败，请检查图像和磁盘空间：\n" + result.stderr[-3500:])


def render_storyboard(shots: list[dict], image_paths: list[str], subtitle_path: str,
                      audio_duration: float, output_path: str, zoom: float=.05,
                      threads: int=2) -> str:
    """Return silent H.264 video, ready for MPT's audio/subtitle composition."""
    if len(shots) != len(image_paths):
        raise ValueError("每个分镜必须对应一张图片")
    if not math.isfinite(zoom) or not 0 <= zoom <= .2:
        raise ValueError("放大比例须在 0 到 0.2 之间")
    timeline = align_shot_timeline(shots, subtitle_path, audio_duration)
    # Round cumulative boundaries, not individual lengths: avoid cumulative drift.
    frame_ends = [round(end * FPS) for _, end in timeline]
    frame_ends[-1] = math.ceil(audio_duration * FPS)
    frame_starts = [0] + frame_ends[:-1]
    counts = [end - start for start, end in zip(frame_starts, frame_ends)]
    if min(counts) < 1:
        raise ValueError("分镜时长不足一帧，请合并过短分镜或重新生成字幕")
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    threads = max(1, int(threads))
    with tempfile.TemporaryDirectory(prefix="storyboard-", dir=str(output.parent)) as temp:
        folder = Path(temp)
        # Validate all assets before starting any encoding.
        for i, path in enumerate(image_paths):
            with Image.open(path) as source:
                background, foreground = _layers(source)
                background.save(folder / f"background-{i}.png")
                foreground.save(folder / f"foreground-{i}.png")
        for i, frames in enumerate(counts):
            filters = (
                f"[1:v]zoompan=z='1+{zoom}*on/{max(1,frames-1)}':"
                f"x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d={frames}:s=1080x1080:fps={FPS}[fg];"
                "[0:v][fg]overlay=x=0:y=420:shortest=1,setsar=1,format=yuv420p[out]"
            )
            _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                  "-loop", "1", "-framerate", str(FPS), "-i", str(folder / f"background-{i}.png"),
                  "-i", str(folder / f"foreground-{i}.png"),
                  "-filter_complex_threads", str(threads), "-filter_complex", filters,
                  "-map", "[out]", "-frames:v", str(frames), "-an", "-c:v", "libx264",
                  "-preset", "fast", "-crf", "20", "-threads", str(threads),
                  str(folder / f"shot-{i}.mp4")])
        manifest = folder / "concat.txt"
        manifest.write_text("".join(f"file 'shot-{i}.mp4'\n" for i in range(len(shots))), encoding="utf-8")
        result = folder / "result.mp4"
        _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
              "-safe", "1", "-i", str(manifest), "-c", "copy", "-movflags", "+faststart", str(result)])
        os.replace(result, output)
    return output_path


def reflow_storyboard_subtitles(subtitle_path: str, font_path: str, font_size: int,
                                stroke_width: float, width: int=972) -> None:
    """Split SRT cues into measured single lines without changing cue endpoints.

    Timing within an original cue is proportional to text length. Atomic replace
    keeps the original SRT intact when typography or millisecond timing fails.
    """
    from PIL import ImageFont
    if font_size <= 0 or width <= 0 or not math.isfinite(stroke_width) or stroke_width < 0:
        raise ValueError('字幕字号、描边和可用宽度无效')
    try:
        font = ImageFont.truetype(font_path, int(font_size))
    except OSError as exc:
        raise ValueError('字幕字体无法读取，请检查所选字体文件') from exc
    def fits(text):
        box = font.getbbox(text)
        return max(font.getlength(text), box[2]-box[0]) + 2*stroke_width <= width
    def stamp(ms):
        seconds, millis = divmod(ms,1000)
        minutes, seconds = divmod(seconds,60)
        hours, minutes = divmod(minutes,60)
        return f'{hours:02}:{minutes:02}:{seconds:02},{millis:03}'
    path = Path(subtitle_path)
    original = path.read_text(encoding='utf-8-sig')
    output = []
    previous_end = 0
    for block in re.split(r'\r?\n\s*\r?\n',original.strip()):
        lines = block.splitlines()
        timing = next((i for i,line in enumerate(lines) if '-->' in line),None)
        match = re.fullmatch(r'\s*(\d{2,}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2,}:\d{2}:\d{2}[,.]\d{3})\s*',lines[timing]) if timing is not None else None
        if not match:
            raise ValueError('字幕格式无效，请重新生成字幕')
        start,end = [round(_seconds(value)*1000) for value in match.groups()]
        text = ''.join(lines[timing+1:])
        if not text or end <= start or start < previous_end:
            raise ValueError('字幕时长或顺序无效，请重新生成字幕')
        previous_end = end
        pieces = []
        current = ''
        for character in text:
            if not fits(current+character):
                if not current or not fits(character):
                    raise ValueError('字幕单字超出画面，请减小字号或描边')
                pieces.append(current)
                current = character
            else:
                current += character
        if current:
            pieces.append(current)
        consumed = 0
        cursor = start
        for index,piece in enumerate(pieces):
            consumed += len(piece)
            boundary = end if index == len(pieces)-1 else start+round((end-start)*consumed/len(text))
            if boundary <= cursor:
                raise ValueError('字幕时长不足以拆分，请延长口播时间或减小字号')
            output.append(f'{len(output)+1}\n{stamp(cursor)} --> {stamp(boundary)}\n{piece}\n')
            cursor = boundary
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=str(path.parent),suffix='.srt.tmp',delete=False) as handle:
            temporary = handle.name
            handle.write('\n'.join(output))
        os.replace(temporary,path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
