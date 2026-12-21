from io import BytesIO
from pathlib import Path

class NamedBytesIO(BytesIO):
    def __init__(self, payload: bytes, name: str):
        super().__init__(payload)
        self.name = name


def test_discover_font_choices_includes_curated_system_fonts_without_duplicates(tmp_path):
    from webui import font_library

    resource_dir = tmp_path / "resource"
    system_dir = tmp_path / "system"
    resource_dir.mkdir()
    system_dir.mkdir()
    (resource_dir / "msyh.ttc").write_bytes(b"local")
    (system_dir / "msyh.ttc").write_bytes(b"system duplicate")
    (system_dir / "simhei.ttf").write_bytes(b"system")
    (system_dir / "unrelated.ttf").write_bytes(b"not curated")

    choices = font_library.discover_font_choices(resource_dir, system_dir)

    assert choices == ["msyh.ttc", str(system_dir / "simhei.ttf")]


def test_font_display_name_uses_readable_chinese_label():
    from webui import font_library

    assert font_library.font_display_name("C:/Windows/Fonts/msyh.ttc") == (
        "微软雅黑 · 常规（msyh.ttc）"
    )
    assert font_library.font_display_name("my-story-font.ttf") == (
        "my-story-font（自定义字体）"
    )


def test_save_uploaded_font_sanitizes_name_and_validates_real_font(tmp_path):
    from webui import font_library

    source_font = (
        Path(__file__).parent.parent.parent
        / "resource"
        / "fonts"
        / "BeVietnamPro-Medium.ttf"
    )
    upload = NamedBytesIO(source_font.read_bytes(), "../我的故事字体.TTF")

    saved = font_library.save_uploaded_font(upload, tmp_path)

    assert saved.name == "我的故事字体.TTF"
    assert saved.parent == tmp_path
    assert saved.read_bytes() == source_font.read_bytes()
