from pathlib import Path


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"


def test_old_storyboard_panel_route_is_removed():
    source = WEBUI_MAIN.read_text(encoding="utf-8")

    assert "render_storyboard_panel" not in source
