"""Quality gate for imported projects. Delivery never submits generation."""

import json
import re
import shutil
import tempfile
from pathlib import Path

from app.services import fast_video

TIMES = re.compile(r"^(\d+):(\d\d):(\d\d),(\d{3}) --> (\d+):(\d\d):(\d\d),(\d{3})$")


def seconds(parts):
    h, m, s, ms = map(int, parts)
    return 3600 * h + 60 * m + s + ms / 1000


def words(text):
    return re.sub(r"\W", "", text)


def check_subtitles(folder, duration, script):
    alignment = json.loads((folder / "subtitle-alignment.json").read_text("utf-8"))
    captions = alignment["captions"]
    report = alignment["report"]
    if (
        report.get("estimated_chunks")
        or report.get("estimated_ranges")
        or "estimated" in report.get("strategy", "")
        or report.get("fallback_reason")
    ):
        raise ValueError("含估算字幕，请复核对齐")
    blocks = re.split(
        r"\n\s*\n", (folder / "subtitle.srt").read_text("utf-8-sig").strip()
    )
    if not captions or len(blocks) != len(captions):
        raise ValueError("字幕条数与对齐结果不符")
    end = 0
    texts = []
    for i, (block, caption) in enumerate(zip(blocks, captions), 1):
        rows = block.strip().splitlines()
        times = TIMES.fullmatch(rows[1].strip()) if len(rows) > 2 else None
        if not times:
            raise ValueError(f"第 {i} 条字幕格式异常")
        start = seconds(times.groups()[:4])
        stop = seconds(times.groups()[4:])
        text = "".join(rows[2:])
        if (
            start < end - 0.002
            or stop <= start
            or stop > duration + 0.1
            or abs(start - caption["start"]) > 0.1
            or abs(stop - caption["end"]) > 0.1
            or "estimated" in caption.get("source", "")
            or words(text) != words(caption["text"])
        ):
            raise ValueError(f"第 {i} 条字幕时间或内容需复核")
        texts.append(text)
        end = stop
    if words("".join(texts)) != words(script) or duration - end > 3:
        raise ValueError("字幕与口播文案或片尾时长不符")


def deliver(root, manifest, child, outputs):
    dirs = manifest.settings.get("project_dirs")
    if not dirs:
        return "生成完成"
    try:
        folder = root / "tasks" / child.task_id
        video = root / outputs[0]
        if video.resolve().parent != folder.resolve() or not video.stat().st_size:
            raise ValueError("未找到有效成片")
        info = fast_video.probe_media(str(video))
        if not fast_video.has_audio_stream(str(video)):
            raise ValueError("无音轨")
        import av

        with av.open(str(video)) as media:
            for stream in (media.streams.audio[0], media.streams.video[0]):
                if (
                    stream.duration is None
                    or abs(float(stream.duration * stream.time_base) - info.duration)
                    > 1
                ):
                    raise ValueError("音画时长不符")
        script = json.loads((folder / "task-request.json").read_text("utf-8"))[
            "params"
        ]["video_script"]
        check_subtitles(folder, info.duration, script)
        project = Path(dirs[child.index - 1])
        if (
            not project.is_absolute()
            or not project.is_dir()
            or not (project / "二创文案.txt").is_file()
        ):
            raise ValueError("原项目目录不可用")
        if re.sub(r"\s+", "", script) != re.sub(
            r"\s+", "", (project / "二创文案.txt").read_text("utf-8-sig")
        ):
            raise ValueError("原项目文案已改变")
        target = project / "最终成片"
        if target.resolve().parent != project.resolve():
            raise ValueError("归档目录异常")
        target.mkdir(exist_ok=True)
        name = (
            re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", child.title)[:70]
            + "_"
            + child.task_id[:8]
        )
        for source in (folder / "subtitle.srt", video):
            destination = target / (name + source.suffix)
            if destination.exists():
                import filecmp

                if not filecmp.cmp(source, destination, shallow=False):
                    raise ValueError("同名文件已存在，原文件已保留")
                continue
            with tempfile.NamedTemporaryFile(
                dir=target, delete=False, suffix=".part"
            ) as dst:
                temp = Path(dst.name)
            try:
                shutil.copyfile(source, temp)
                if temp.stat().st_size != source.stat().st_size:
                    raise OSError("归档复制不完整")
                temp.rename(destination)
            finally:
                temp.unlink(missing_ok=True)
        return "已检查并归档到最终成片"
    except Exception as exc:
        # Never turn a local copy failure into another paid voice request.
        return f"未归档，请复核 · {exc}"[:190]
