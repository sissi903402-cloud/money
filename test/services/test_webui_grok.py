"""Exercise Grok via the standalone route exposed by the current WebUI."""

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

from PIL import Image
from streamlit.testing.v1 import AppTest

from app.config import config
from app.services import image_video, image_video_task


def test_grok_source_requires_confirmation_then_submits_without_secret_in_params(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(image_video, "tasks_root", lambda: tmp_path)
    monkeypatch.setattr(
        config, "app", dict(config.app, grok_video_api_key="grok-secret")
    )
    monkeypatch.setattr(config, "try_save_config", lambda *a, **kw: True)
    submit = Mock()
    monkeypatch.setattr(image_video_task, "submit_batch", submit)
    main = Path(__file__).resolve().parents[2] / "webui" / "Main.py"
    app = AppTest.from_file(str(main), default_timeout=60)
    app.session_state["creation_workflow_mode"] = "image_video"
    app.run()
    assert not app.exception
    assert app.selectbox(key="image_video_provider").value == "grok_legacy"
    row = app.session_state["image_video_rows"][0]
    image = BytesIO()
    Image.new("RGB", (16, 9), "white").save(image, format="PNG")
    app.file_uploader(key=f"image_video_upload_{row}").set_value(
        ("image.png", image.getvalue(), "image/png")
    ).run()
    app.text_area(key=f"image_video_prompt_{row}").set_value("AI office").run()
    assert app.button(key="image_video_submit").disabled
    app.checkbox(key="image_video_transfer_confirmed").check().run()
    assert app.button(key="image_video_submit").disabled
    submit.assert_not_called()
    app.checkbox(key="image_video_charge_confirmed").check().run()
    app.button(key="image_video_submit").click().run()
    assert not app.exception
    submit.assert_called_once()
    batch = image_video.load_batch(submit.call_args.args[0])
    assert batch.items[0].prompt == "AI office"
    assert "grok-secret" not in batch.model_dump_json()
