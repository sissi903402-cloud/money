from pathlib import Path


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"


def test_webui_exposes_hybrid_image_pexels_material_source():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert '"hybrid"' in source
    assert "混合素材" in source
    assert "AI图" in source
    assert "Pexels" in source


def test_webui_accepts_hybrid_as_valid_generation_source():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    valid_source_block = source[
        source.index("if params.video_source not in [") : source.index(
            "if params.video_source == \"pexels\""
        )
    ]
    assert '"hybrid"' in valid_source_block
