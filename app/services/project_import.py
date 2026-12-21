"""Read local storyboards without sending their images to a vision provider."""

from dataclasses import dataclass
from pathlib import Path
import re

from app.models.schema import ScriptSegmentParams

HEADER = re.compile(
    r"^(?:【镜头(\d+)】\s*\n镜头标题[：:](.*?)\n口播文本[：:]|镜头(\d+)[｜|](.*?)\n)",
    re.M,
)
IMAGE = re.compile(r"^(?:分镜|镜头)?(\d+)(?:[_ .、-]|$)")
EXCLUDED = re.compile(
    "历史版本|内部记录|审阅|备份|图书实拍|封面|参考图|最终成片|确认稿与分镜|精修版"
)


@dataclass(frozen=True)
class Project:
    folder: Path
    title: str
    script: str
    segments: tuple
    images: tuple
    issue: str = ""


def compact(text):
    return re.sub(r"\s+", "", text)


def parse_board(text):
    marks = list(HEADER.finditer(text))
    if not marks or text[: marks[0].start()].strip():
        raise ValueError("无法识别分镜格式")
    result = []
    for i, match in enumerate(marks, 1):
        number, title, alt, alt_title = match.groups()
        body = text[match.end() : marks[i].start() if i < len(marks) else None].strip()
        if int(number or alt) != i or not body:
            raise ValueError(f"第 {i} 镜缺失、重号或为空")
        result.append(
            ScriptSegmentParams(
                index=i, title=(title or alt_title or "").strip(), text=body
            )
        )
    return tuple(result)


def folders(root, depth):
    yield root
    if depth:
        for d in sorted(root.iterdir()):
            if (
                d.is_dir()
                and not EXCLUDED.search(d.name)
                and not d.is_symlink()
                and d.resolve().is_relative_to(root.resolve())
            ):
                yield from folders(d, depth - 1)


def read_project(d):
    title = (
        d.parent.name + d.name if re.fullmatch("[上中下续][篇集]?", d.name) else d.name
    )
    try:
        for name in ("二创文案.txt", "分镜头.txt"):
            if not (d / name).is_file():
                raise ValueError(f"缺少 {name}")
        script = (d / "二创文案.txt").read_text("utf-8-sig").strip()
        segments = parse_board((d / "分镜头.txt").read_text("utf-8-sig"))
        if compact(script) != compact("".join(s.text for s in segments)):
            raise ValueError("分镜口播与文案不一致，请检查版本")
        images = {}
        for folder in folders(d, 2):
            for f in folder.iterdir():
                if (
                    f.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}
                    or not f.is_file()
                    or EXCLUDED.search(f.name)
                ):
                    continue
                m = IMAGE.match(f.stem)
                if not m or f.is_symlink():
                    continue
                n = int(m[1])
                if n in images:
                    raise ValueError(f"图片编号 {n} 重复，请选择单一版本")
                images[n] = f
        missing = sorted(set(range(1, len(segments) + 1)) - images.keys())
        if missing:
            raise ValueError(f"缺少图片编号 {missing[:6]}")
        if (
            len(images) != len(segments)
            or len({p.parent for p in images.values()}) != 1
        ):
            raise ValueError("图片多于分镜或分散在多个目录")
        return Project(
            d, title, script, segments, tuple(images[i.index] for i in segments)
        )
    except (ValueError, OSError) as exc:
        return Project(d, title, "", (), (), str(exc))


def scan(root):
    if not root.is_absolute() or not root.is_dir() or root == root.parent:
        raise ValueError("请选择具体的本地项目或日期目录")
    items = [
        read_project(d)
        for d in folders(root, 2)
        if (d / "二创文案.txt").exists() or (d / "分镜头.txt").exists()
    ]
    return sorted(
        items,
        key=lambda p: (
            str(p.folder.parent),
            {"上": 1, "中": 2, "下": 3, "续": 4}.get(p.folder.name[:1], 5),
            p.title,
        ),
    )
