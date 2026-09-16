import ast
from pathlib import Path


ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"

VOICE_REGION_HELPERS = {
    "AZURE_TTS_V1_DEFAULT_REGION",
    "AZURE_TTS_V1_DEFAULT_VOICE",
    "AZURE_TTS_V1_REGION_ORDER",
    "AZURE_TTS_V1_REGION_LOCALES",
    "AZURE_TTS_V1_REGION_COUNTRIES",
    "_azure_tts_v1_voice_locale",
    "_azure_tts_v1_voice_region",
    "_filter_azure_tts_v1_voices_by_region",
}


def _load_voice_region_helpers():
    tree = ast.parse(WEBUI_MAIN.read_text(encoding="utf-8"))
    selected_nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in VOICE_REGION_HELPERS
            for target in node.targets
        ):
            selected_nodes.append(node)
        elif (
            isinstance(node, ast.FunctionDef) and node.name in VOICE_REGION_HELPERS
        ):
            selected_nodes.append(node)

    namespace = {}
    module = ast.fix_missing_locations(ast.Module(body=selected_nodes, type_ignores=[]))
    exec(compile(module, str(WEBUI_MAIN), "exec"), namespace)
    return namespace


def test_azure_tts_v1_voice_region_maps_mainland_chinese_voice():
    namespace = _load_voice_region_helpers()
    assert "_azure_tts_v1_voice_region" in namespace
    voice_region = namespace["_azure_tts_v1_voice_region"]

    assert voice_region("zh-CN-XiaoxiaoNeural-Female") == "中国大陆"


def test_azure_tts_v1_voice_region_maps_vietnamese_voice_to_southeast_asia():
    namespace = _load_voice_region_helpers()
    assert "_azure_tts_v1_voice_region" in namespace
    voice_region = namespace["_azure_tts_v1_voice_region"]

    assert voice_region("vi-VN-HoaiMyNeural-Female") == "东南亚"


def test_filter_azure_tts_v1_voices_by_selected_region():
    namespace = _load_voice_region_helpers()
    assert "_filter_azure_tts_v1_voices_by_region" in namespace
    filter_voices_by_region = namespace["_filter_azure_tts_v1_voices_by_region"]
    voices = [
        "zh-CN-XiaoxiaoNeural-Female",
        "vi-VN-HoaiMyNeural-Female",
        "en-US-AriaNeural-Female",
    ]

    assert filter_voices_by_region(voices, "中国大陆") == [
        "zh-CN-XiaoxiaoNeural-Female"
    ]


def test_azure_tts_v1_renders_region_selector_before_voice_selector():
    tree = ast.parse(WEBUI_MAIN.read_text(encoding="utf-8"))
    audio_settings = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_render_audio_settings"
    )

    calls = [
        node
        for node in ast.walk(audio_settings)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "stable_selectbox"
    ]
    region_call_index = next(
        (
            call.lineno
            for call in calls
            if call.args
            and isinstance(call.args[0], ast.Constant)
            and call.args[0].value == "声音地区"
        ),
        None,
    )
    voice_call_index = next(
        (
            call.lineno
            for call in calls
            for keyword in call.keywords
            if keyword.arg == "key"
            and isinstance(keyword.value, ast.JoinedStr)
            and any(
                isinstance(value, ast.Constant)
                and value.value == "speech_synthesis_select_"
                for value in keyword.value.values
            )
        ),
        None,
    )

    assert region_call_index is not None
    assert voice_call_index is not None
    assert region_call_index < voice_call_index
