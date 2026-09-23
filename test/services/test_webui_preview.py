from webui import preview
import ast
from pathlib import Path


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, url, *, headers, params, timeout):
        self.calls.append(
            {
                "url": url,
                "headers": headers,
                "params": params,
                "timeout": timeout,
            }
        )
        return FakeResponse(self.payload)


def test_build_preview_query_prefers_first_keyword():
    query = preview.build_preview_query(
        video_terms="red bean tea, office wellness",
        video_subject="fallback subject",
        video_script="fallback script",
    )

    assert query == "red bean tea"


def test_effect_preview_cards_are_inside_collapsed_expander():
    tree = ast.parse(WEBUI_MAIN.read_text(encoding="utf-8"))
    render_preview_cards = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_render_preview_cards"
    )

    expander_calls = [
        node
        for node in ast.walk(render_preview_cards)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "expander"
    ]

    assert expander_calls, "_render_preview_cards should render previews in an expander"
    assert any(
        keyword.arg == "expanded"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is False
        for call in expander_calls
        for keyword in call.keywords
    )


def test_local_material_preview_is_collapsed_before_export():
    tree = ast.parse(WEBUI_MAIN.read_text(encoding="utf-8"))
    render_preview = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_render_local_material_preview"
    )

    expander_calls = [
        node
        for node in ast.walk(render_preview)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "expander"
    ]

    assert expander_calls
    assert any(
        keyword.arg == "expanded"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is True
        for call in expander_calls
        for keyword in call.keywords
    )


def test_build_preview_query_falls_back_to_script_words():
    query = preview.build_preview_query(
        video_terms="",
        video_subject="",
        video_script="red bean barley tea helps busy office workers feel light",
    )

    assert query == "red bean barley tea helps busy office"


def test_fetch_pexels_preview_items_sends_auth_and_normalizes_cards():
    session = FakeSession(
        {
            "videos": [
                {
                    "id": 123,
                    "url": "https://www.pexels.com/video/123/",
                    "image": "https://images.pexels.com/videos/123/fallback.jpeg",
                    "duration": 12,
                    "user": {"name": "Creator"},
                    "video_pictures": [
                        {"picture": ""},
                        {"picture": "https://images.pexels.com/videos/123/frame.jpeg"},
                    ],
                }
            ]
        }
    )

    cards = preview.fetch_pexels_preview_items(
        "tea",
        api_key="secret-key",
        orientation="portrait",
        limit=4,
        session=session,
    )

    assert session.calls == [
        {
            "url": "https://api.pexels.com/videos/search",
            "headers": {"Authorization": "secret-key"},
            "params": {"query": "tea", "orientation": "portrait", "per_page": 4},
            "timeout": 15,
        }
    ]
    assert cards == [
        {
            "id": "123",
            "image_url": "https://images.pexels.com/videos/123/frame.jpeg",
            "page_url": "https://www.pexels.com/video/123/",
            "duration": 12,
            "creator": "Creator",
        }
    ]


def test_fetch_pexels_preview_items_supports_square_orientation():
    session = FakeSession({"videos": []})

    preview.fetch_pexels_preview_items(
        "office",
        api_key="secret-key",
        orientation="square",
        limit=2,
        session=session,
    )

    assert session.calls[0]["params"] == {
        "query": "office",
        "orientation": "square",
        "per_page": 2,
    }


def test_fetch_pexels_image_preview_items_sends_auth_and_normalizes_cards():
    session = FakeSession(
        {
            "photos": [
                {
                    "id": 456,
                    "url": "https://www.pexels.com/photo/456/",
                    "src": {
                        "medium": "https://images.pexels.com/photos/456/medium.jpeg",
                        "large": "https://images.pexels.com/photos/456/large.jpeg",
                    },
                    "photographer": "Photo Creator",
                }
            ]
        }
    )

    cards = preview.fetch_pexels_image_preview_items(
        "office",
        api_key="secret-key",
        orientation="portrait",
        limit=3,
        session=session,
    )

    assert session.calls == [
        {
            "url": "https://api.pexels.com/v1/search",
            "headers": {"Authorization": "secret-key"},
            "params": {"query": "office", "orientation": "portrait", "per_page": 3},
            "timeout": 15,
        }
    ]
    assert cards == [
        {
            "id": "456",
            "image_url": "https://images.pexels.com/photos/456/large.jpeg",
            "page_url": "https://www.pexels.com/photo/456/",
            "duration": None,
            "creator": "Photo Creator",
        }
    ]


def test_fetch_pexels_image_preview_items_supports_square_orientation():
    session = FakeSession({"photos": []})

    preview.fetch_pexels_image_preview_items(
        "office",
        api_key="secret-key",
        orientation="square",
        limit=2,
        session=session,
    )

    assert session.calls[0]["params"] == {
        "query": "office",
        "orientation": "square",
        "per_page": 2,
    }
