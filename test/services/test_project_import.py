import json
import pytest
from PIL import Image
from app.services.project_import import scan
from app.services.project_delivery import check_subtitles


def test_numbered_import(tmp_path):
    d = tmp_path / "张自忠" / "上"
    folder = d / "组" / "镜头"
    folder.mkdir(parents=True)
    (d / "二创文案.txt").write_text("一。\n二。", encoding="utf-8-sig")
    (d / "分镜头.txt").write_text(
        "【镜头01】\n镜头标题：开头\n口播文本：一。\n镜头02｜结尾\n二。",
        encoding="utf-8",
    )
    for name in ("分镜02_尾.jpg", "镜头01_头.jpg", "封面.png"):
        Image.new("RGB", (10, 10)).save(folder / name)
    (project,) = scan(tmp_path)
    assert not project.issue and project.title == "张自忠上"
    assert [p.name for p in project.images] == ["镜头01_头.jpg", "分镜02_尾.jpg"]
    (folder / "分镜02_尾.jpg").unlink()
    assert "缺少图片" in scan(tmp_path)[0].issue
    (d / "二创文案.txt").write_text("新稿", encoding="utf-8")
    assert "不一致" in scan(tmp_path)[0].issue


def test_subtitle_gate(tmp_path):
    (tmp_path / "subtitle.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n文字", encoding="utf-8"
    )
    report = dict(captions=[dict(start=0, end=1, text="文字")], report={})
    f = tmp_path / "subtitle-alignment.json"
    f.write_text(json.dumps(report))
    check_subtitles(tmp_path, 1, "文字。")
    with pytest.raises(ValueError):
        check_subtitles(tmp_path, 1, "漏掉的文字")
    report["report"]["estimated_chunks"] = 1
    f.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        check_subtitles(tmp_path, 1, "文字。")


def test_project_tab():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("webui/Main.py", default_timeout=60).run()
    app.radio(key="creation_workflow_mode").set_value("project_import").run()
    assert not app.exception
    assert any(x.value == "项目批量制作" for x in app.subheader)


def test_scanned_task_uses_numbered_materials(tmp_path, monkeypatch):
    from app.config import config
    from app.services import batch_store, task_artifacts
    from webui.project_panel import draft
    from types import SimpleNamespace

    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setitem(config.app, "data_root", str(root))
    monkeypatch.setitem(config.app, "historical_data_roots", [])
    project = tmp_path / "示例"
    project.mkdir()
    (project / "二创文案.txt").write_text("你好", encoding="utf-8")
    (project / "分镜头.txt").write_text("镜头01｜开头\n你好", encoding="utf-8")
    Image.new("RGB", (20, 20)).save(project / "镜头01_开头.jpg")
    task = draft(
        1,
        scan(project)[0],
        SimpleNamespace(params={"voice_name": "example"}),
        "filename_order",
    )
    saved = batch_store.save_pending_batch(
        batch_id=None,
        title="示例",
        settings={"project_dirs": [str(project)]},
        tasks=[task],
        auto_clean=False,
    )
    assert not batch_store.preflight(saved)
    params = task_artifacts.read_task_request(saved.tasks[0].task_id)["params"]
    assert params.material_match_strategy == "filename_order"
    assert params.video_script == "你好" and params.voice_name == "example"
    assert params.subtitle_enabled and params.script_segments[0].text == "你好"
