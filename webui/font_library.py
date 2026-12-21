"""Subtitle font discovery, labels, and safe local uploads."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import ImageFont


MAX_FONT_UPLOAD_BYTES = 100 * 1024 * 1024
SUPPORTED_FONT_SUFFIXES = {".ttf", ".ttc"}
CURATED_WINDOWS_FONTS = (
    "msyh.ttc",
    "msyhbd.ttc",
    "msyhl.ttc",
    "simhei.ttf",
    "simsun.ttc",
    "simkai.ttf",
    "simfang.ttf",
    "Deng.ttf",
    "Dengb.ttf",
    "Dengl.ttf",
)
FONT_LABELS = {
    "msyh.ttc": "微软雅黑 · 常规",
    "msyhbd.ttc": "微软雅黑 · 粗体",
    "msyhl.ttc": "微软雅黑 · 细体",
    "microsoftyaheinormal.ttc": "微软雅黑 · 常规",
    "microsoftyaheibold.ttc": "微软雅黑 · 粗体",
    "simhei.ttf": "黑体",
    "simsun.ttc": "宋体",
    "simkai.ttf": "楷体",
    "simfang.ttf": "仿宋",
    "deng.ttf": "等线 · 常规",
    "dengb.ttf": "等线 · 粗体",
    "dengl.ttf": "等线 · 细体",
    "stheitilight.ttc": "华文黑体 · 细体",
    "stheitimedium.ttc": "华文黑体 · 中等",
}


def discover_font_choices(resource_dir, system_dir=None) -> list[str]:
    """Return local fonts plus a small, useful set of installed system fonts."""
    resource_path = Path(resource_dir)
    local_fonts = sorted(
        path.name
        for path in resource_path.glob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_FONT_SUFFIXES
    )
    seen_names = {name.lower() for name in local_fonts}
    choices = list(local_fonts)

    if system_dir is None:
        system_dir = Path("C:/Windows/Fonts")
    system_path = Path(system_dir)
    for name in CURATED_WINDOWS_FONTS:
        candidate = system_path / name
        if candidate.is_file() and name.lower() not in seen_names:
            choices.append(str(candidate))
            seen_names.add(name.lower())
    return choices


def font_display_name(font_choice: str) -> str:
    """Give built-in fonts readable names while keeping the file identifiable."""
    filename = Path(str(font_choice)).name
    label = FONT_LABELS.get(filename.lower())
    if label:
        return f"{label}（{filename}）"
    return f"{Path(filename).stem}（自定义字体）"


def resolve_font_path(font_choice: str, resource_dir) -> str:
    choice = Path(str(font_choice))
    if choice.is_absolute():
        return str(choice)
    return str(Path(resource_dir) / choice)


def _upload_bytes(uploaded_file) -> bytes:
    if hasattr(uploaded_file, "getvalue"):
        return uploaded_file.getvalue()
    position = uploaded_file.tell() if hasattr(uploaded_file, "tell") else None
    payload = uploaded_file.read()
    if position is not None and hasattr(uploaded_file, "seek"):
        uploaded_file.seek(position)
    return payload


def save_uploaded_font(uploaded_file, target_dir) -> Path:
    """Validate and save a TTF/TTC upload inside the local font library."""
    raw_name = str(getattr(uploaded_file, "name", "")).replace("\\", "/")
    filename = Path(raw_name).name
    suffix = Path(filename).suffix.lower()
    if not filename or suffix not in SUPPORTED_FONT_SUFFIXES:
        raise ValueError("仅支持 .ttf 或 .ttc 字体文件。")

    payload = _upload_bytes(uploaded_file)
    if not payload:
        raise ValueError("字体文件为空。")
    if len(payload) > MAX_FONT_UPLOAD_BYTES:
        raise ValueError("字体文件不能超过 100 MB。")
    try:
        ImageFont.truetype(io.BytesIO(payload), size=20)
    except Exception as exc:
        raise ValueError("无法识别该字体文件，请选择有效的 TTF/TTC 字体。") from exc

    destination_dir = Path(target_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / filename
    if destination.exists() and destination.read_bytes() != payload:
        index = 2
        while True:
            candidate = destination_dir / f"{destination.stem}-{index}{destination.suffix}"
            if not candidate.exists():
                destination = candidate
                break
            index += 1
    destination.write_bytes(payload)
    return destination
