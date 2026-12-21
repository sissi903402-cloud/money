from app.services import image_motion


def test_zoom_options_remove_five_percent_and_offer_twenty_percent():
    assert image_motion.zoom_option_labels() == {
        "noticeable": "明显自然·10%（推荐）",
        "strong": "强烈·15%",
        "maximum": "超强·20%",
    }
