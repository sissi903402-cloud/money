import hashlib
import html
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import time
import webbrowser
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

import requests
import streamlit as st
from loguru import logger
from streamlit_tour import Tour

# WebUI 作为独立入口运行时，需要让项目根目录优先于第三方依赖，
# 避免依赖中的同名 app 包遮蔽 MoneyPrinterTurbo 自己的 app 包。
root_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if root_dir in sys.path:
    sys.path.remove(root_dir)
sys.path.insert(0, root_dir)

from app.config import config
from app.models import const
from app.models.llm_provider import (
    DEFAULT_LLM_PROVIDER_ID,
    LLM_PROVIDER_REGISTRY,
    get_llm_provider,
    normalize_provider_override,
)
from app.models.schema import (
    MaterialInfo,
    MaterialMatchParams,
    ScriptSegmentParams,
    VideoAspect,
    VideoConcatMode,
    VideoFitMode,
    VideoParams,
    VideoTransitionMode,
)
from app.services import bgm as bgm_service
from app.services import (
    cache_manager,
    batch_pipeline,
    image_motion,
    llm,
    loomloom,
    material_plan,
    material_upload,
    material_matcher,
    material_matching_workflow,
    metaso_minimax,
    ofox,
    subtitle,
    video,
    voiceover_estimate,
    volcengine_seedance,
    voice,
    webui_task,
    task_artifacts,
    task_cleanup,
    task_retry,
    generation_presets,
    segmented_script,
    local_vision,
    storage_roots,
)
from app.services import elevenlabs_music as elevenlabs_music_service
from app.services import sonilo as sonilo_service
from app.services import state as sm
from app.services import task as tm
from app.services import version_checker
from app.utils.logging_utils import configure_terminal_logger
from app.utils import utils
from webui import font_library
from webui import batch_workspace
from webui import batch_task_manager
from webui import generation_preset_panel
from webui import preview as preview_service
from webui import task_actions

st.set_page_config(
    page_title="money",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="auto",
    menu_items={
        "Report a bug": "https://github.com/harry0703/MoneyPrinterTurbo/issues",
        "About": "# money\nSimply provide a topic or keyword for a video, and it will "
        "automatically generate the video copy, video materials, video subtitles, "
        "and video background music before synthesizing a high-definition short "
        "video.\n\nhttps://github.com/harry0703/MoneyPrinterTurbo",
    },
)

batch_pipeline.ensure_started()


# Streamlit 1.59 会在页面右上角默认展示 Deploy、skills nudge 等平台入口。
# MoneyPrinterTurbo 是面向终端用户的本地工具，这些入口会造成顶部大块空白，
# 也会让新用户误以为需要安装额外组件。这里统一隐藏 Streamlit 平台工具栏，
# 并压缩主容器顶部留白，只保留项目自己的标题、语言选择和业务设置区域。
style_file = Path(__file__).with_name("styles.css")
streamlit_style = f"<style>{style_file.read_text(encoding='utf-8')}</style>"
st.markdown(streamlit_style, unsafe_allow_html=True)
# 定义资源目录
font_dir = os.path.join(root_dir, "resource", "fonts")
song_dir = os.path.join(root_dir, "resource", "songs")
i18n_dir = os.path.join(root_dir, "webui", "i18n")
config_file = os.path.join(root_dir, "webui", ".streamlit", "webui.toml")
# 语言列表必须在会话状态初始化前可用，首次访问时才能把浏览器 locale 映射到
# 项目真正支持的语言；自动识别结果只进入当前会话，不修改全局配置。
locales = utils.load_locales(i18n_dir)
DEFAULT_CHATTERBOX_BASE_URL = "http://127.0.0.1:4123/v1"
DEFAULT_CHATTERBOX_MODEL = "chatterbox"
DEFAULT_CHATTERBOX_VOICES = ["default-Female"]
ONBOARDING_TOUR_KEY = "mpt-onboarding-v1"
CUSTOM_LLM_ENDPOINT_ID = "custom"
VOICE_MODE_TTS = "tts"
VOICE_MODE_UPLOAD = "upload"
VOICE_MODE_NONE = "none"
WORKFLOW_LABELS = {
    "ordinary": "完整视频生成",
    "project_import": "项目批量制作",
    "image_video": "AI 视频生成",
}
LOOMLOOM_MAX_POLL_FAILURES = 5
AZURE_TTS_V1_DEFAULT_REGION = "中国大陆"
AZURE_TTS_V1_DEFAULT_VOICE = "zh-CN-XiaoxiaoNeural-Female"
AZURE_TTS_V1_REGION_ORDER = [
    "中国大陆",
    "中国香港",
    "中国台湾",
    "美国/加拿大",
    "欧洲",
    "东南亚",
    "南亚",
    "中东/非洲",
    "拉美",
    "其他地区",
]
AZURE_TTS_V1_REGION_LOCALES = {
    "中国大陆": {"zh-CN"},
    "中国香港": {"zh-HK"},
    "中国台湾": {"zh-TW"},
    "美国/加拿大": {"en-US", "en-CA", "fr-CA"},
    "东南亚": {
        "id-ID",
        "jv-ID",
        "km-KH",
        "lo-LA",
        "ms-MY",
        "my-MM",
        "th-TH",
        "vi-VN",
    },
}
AZURE_TTS_V1_REGION_COUNTRIES = {
    "欧洲": {
        "AT",
        "BE",
        "BG",
        "CH",
        "CY",
        "CZ",
        "DE",
        "DK",
        "EE",
        "ES",
        "FI",
        "FR",
        "GB",
        "GR",
        "HR",
        "HU",
        "IE",
        "IS",
        "IT",
        "LT",
        "LV",
        "MT",
        "NL",
        "NO",
        "PL",
        "PT",
        "RO",
        "SE",
        "SI",
        "SK",
        "TR",
    },
    "南亚": {"BD", "IN", "LK", "NP", "PK"},
    "中东/非洲": {
        "AE",
        "BH",
        "DZ",
        "EG",
        "ET",
        "IL",
        "IQ",
        "JO",
        "KE",
        "KW",
        "LB",
        "LY",
        "MA",
        "NG",
        "OM",
        "PS",
        "QA",
        "SA",
        "SY",
        "TN",
        "TZ",
        "YE",
        "ZA",
    },
    "拉美": {
        "AR",
        "BO",
        "BR",
        "CL",
        "CO",
        "CR",
        "CU",
        "DO",
        "EC",
        "GT",
        "HN",
        "MX",
        "NI",
        "PA",
        "PE",
        "PR",
        "PY",
        "SV",
        "US",
        "UY",
        "VE",
    },
}

# WebUI 按素材能力分组展示视频来源，但底层仍保存原有 video_source 值。
# AI 视频组与设置页共用同一业务顺序：合作服务商优先，并按秘塔、胜算云、
# 火山引擎排列；其余服务随后展示。这样用户在两个入口看到的顺序一致，同时
# 不改变 config.toml、历史任务和 API 请求中的字段语义，旧用户无需迁移配置。
VIDEO_SOURCE_GROUPS = {
    "stock_video": ("pexels", "pexels_image"),
    "local": ("local",),
}
COMPLETE_VIDEO_MODE_LABELS = {
    "upload": "上传素材成片",
    "search": "素材搜索成片",
    "mixed": "混合素材成片",
}
COMPLETE_VIDEO_ENTRY_LABELS = {
    "single": "单条精修",
    "batch": "批量口播",
}
COMPLETE_VIDEO_MODE_DEFAULT_SOURCES = {
    "upload": "local",
    "search": "pexels",
    "mixed": "pexels",
}
COMPLETE_VIDEO_MODE_DEFAULT_FIT_MODES = {
    "upload": VideoFitMode.contain.value,
    "search": VideoFitMode.cover.value,
    "mixed": VideoFitMode.contain.value,
}
MATERIAL_MATCH_MODE_LABELS = {
    "approx_45": "按指定镜头数拆分",
    "subtitle_line": "一句字幕对应一个素材",
    "paragraph": "一段文案对应一个素材",
    "auto": "系统自动判断",
}
MATERIAL_MATCH_MODE_HELP = {
    "approx_45": "按你输入的镜头数拆分完整口播，输出镜头序号、镜头标题和口播文本。",
    "subtitle_line": "适合需要画面跟字幕强同步的短视频，但素材段会比较多。",
    "paragraph": "适合你已经手动分好段落，一段口播只配一个素材。",
    "auto": "系统会根据段落数量和长度自动选择更合适的分段方式。",
}
MATERIAL_SEARCH_SCENE_LABELS = {
    key: labels[0] for key, labels in material_plan.MATERIAL_SEARCH_SCENES.items()
}
MATERIAL_VISUAL_STYLE_LABELS = {
    key: labels[0] for key, labels in material_plan.MATERIAL_VISUAL_STYLES.items()
}
MATERIAL_SEARCH_STYLE_LABELS = MATERIAL_VISUAL_STYLE_LABELS
MATERIAL_MOOD_LABELS = {
    key: labels[0] for key, labels in material_plan.MATERIAL_SEARCH_MOODS.items()
}
MATERIAL_ASSET_TYPE_LABELS = {
    key: labels[0] for key, labels in material_plan.MATERIAL_ASSET_TYPES.items()
}
PEXELS_MATERIAL_ORIENTATION_LABELS = {
    "auto": "跟随成片比例",
    VideoAspect.square.value: "1:1 方形素材",
    VideoAspect.portrait.value: "9:16 竖版素材",
    VideoAspect.landscape.value: "16:9 横版素材",
}
MATERIAL_CANDIDATES_PER_SEGMENT = 1
MATERIAL_BACKGROUND_LABELS = {
    "black": "黑色背景",
    "blur": "模糊背景",
}
MATERIAL_POSITION_LABELS = {
    "center": "画面居中",
    "top": "画面靠上",
    "bottom": "画面靠下",
}
MATERIAL_IMAGE_MOTION_LABELS = {
    "zoom_in": "平滑放大",
    "none": "无动效",
}
MATERIAL_IMAGE_ZOOM_STRENGTH_LABELS = image_motion.zoom_option_labels()
# Upload-Post 的 API Key 与发布用户分别在两个页面管理，并且发布用户名称
# 不等于登录邮箱。集中维护入口可以避免多语言文案各自硬编码 URL 后发生偏差，
# 也方便用户从 WebUI 直接完成首次配置和后续账号维护。
UPLOAD_POST_API_KEYS_URL = "https://app.upload-post.com/api-keys"
UPLOAD_POST_MANAGE_USERS_URL = "https://app.upload-post.com/manage-users"
# “默认”是 WebUI 专用哨兵，不会写入 config.toml，也不会传给 FFmpeg。
# 后端在 video_codec 未配置时继续采用稳定的 libx264；单独保留该哨兵可以区分
# “跟随项目默认策略”和“用户明确固定 libx264”，便于未来安全调整默认策略。
DEFAULT_VIDEO_CODEC_OPTION = "__default__"
PREVIEW_FRAME_COUNT = 6
DEFAULT_SUBTITLE_SETTINGS = {
    "subtitle_enabled": True,
    "font_name": "MicrosoftYaHeiBold.ttc",
    "subtitle_position": "bottom",
    "custom_position": 70.0,
    "text_fore_color": "#FFFFFF",
    "font_size": 60,
    "stroke_color": "#000000",
    "stroke_width": 1.5,
    "subtitle_background_enabled": False,
    "subtitle_background_color": "#000000",
    "rounded_subtitle_background": False,
}
LOCAL_MATERIAL_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".flv",
    ".mkv",
    ".jpg",
    ".jpeg",
    ".png",
}
CUSTOM_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
_FINAL_VIDEO_PATTERN = re.compile(
    r"^final-(?P<index>\d+)\.(?P<extension>mp4|mov|mkv|webm)$",
    re.IGNORECASE,
)
_DOWNLOAD_FILENAME_INVALID_PATTERN = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED_FILENAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {
        f"{prefix}{number}"
        for prefix in ("COM", "LPT")
        for number in range(1, 10)
    }
    # Win32 还会把 Latin-1 上标数字 ¹、²、³ 识别为设备编号。虽然这类主题
    # 很少见，但仍会导致 Windows 下载失败，因此与普通数字保留名统一处理。
    | {
        f"{prefix}{number}"
        for prefix in ("COM", "LPT")
        for number in ("¹", "²", "³")
    }
)
_RUNTIME_CONFIG_SECTIONS = {
    "app": config.app,
    "azure": config.azure,
    "chatterbox": config.chatterbox,
    "elevenlabs": config.elevenlabs,
    "minimax_tts": config.minimax_tts,
    "siliconflow": config.siliconflow,
    "fish_audio": config.fish_audio,
    "ui": config.ui,
}
# 设置预设与密钥备份使用各自的文件标识。导入时先校验 schema 和版本，
# 避免把任务记录、config.toml 或其它 JSON 误当成本功能的导出文件。
SETTINGS_PRESET_SCHEMA = "moneyprinterturbo.settings-preset"
SETTINGS_PRESET_VERSION = 1
SETTINGS_PRESET_FILE_NAME = "moneyprinterturbo-settings.json"
KEY_BACKUP_SCHEMA = "moneyprinterturbo.key-backup"
KEY_BACKUP_VERSION = 1
KEY_BACKUP_FILE_NAME = "moneyprinterturbo-keys.json"
# 预设只描述生成参数。素材、配音和配乐都是本机文件路径，预设通常要在另一台
# 机器或另一个容器里导入，带上这些路径只会指向不存在的文件。
PRESET_EXCLUDED_PARAM_KEYS = frozenset(
    {
        "video_materials",
        "custom_audio_file",
        "bgm_file",
    }
)
# 密钥按配置项名称后缀识别。新增 Provider 只要沿用现有命名，就会自动进入
# 备份，不需要再维护第二份密钥清单。
CREDENTIAL_KEY_SUFFIXES = (
    "api_key",
    "api_keys",
    "api_token",
    "access_key",
    "secret_key",
    "speech_key",
)
# 只恢复密钥而不恢复配套配置项时，凭据仍然不可用。这些配套项与密钥一起备份。
CREDENTIAL_COMPANION_KEYS = {
    # Azure 语音必须同时知道区域。
    "azure": ("speech_region",),
    # Provider 的额外字段由 Registry 声明，例如 Cloudflare AI Gateway 的
    # Account ID 和 Gateway ID。只恢复 API Key 而丢掉这些字段时，换到另一台
    # 机器后该 Provider 仍然无法调用。从 Registry 读取可以让以后新增的
    # Provider 自动进入备份，不需要在这里维护第二份字段清单。
    "app": tuple(
        provider.config_key(field.config_suffix)
        for provider in LLM_PROVIDER_REGISTRY
        for field in provider.extra_fields
    ),
}

NON_LLM_COMPANION_KEYS = {
    "app": ("upload_post_username",)
}
# 同一个密钥在不同面板可能使用各自的控件 key：音频面板直接编辑 Gemini 和
# MiMo 的 LLM 密钥。恢复备份时必须清除每一个别名，否则遗留的旧值
# 会在下一次 rerun 覆盖刚刚恢复的密钥。
CREDENTIAL_WIDGET_STATE_ALIASES = {
    ("app", "gemini_api_key"): ("gemini_tts_api_key_input",),
    ("app", "mimo_api_key"): ("mimo_tts_api_key_input",),
}
# ui 分区只保存界面偏好，不含任何凭据，备份时整体跳过。
KEY_BACKUP_EXCLUDED_SECTIONS = frozenset({"ui"})


# -----------------------------------------------------------------------------
# 启动配置、会话状态与本地化
# -----------------------------------------------------------------------------


def _set_runtime_config(section_name, key, value):
    """
    更新 WebUI 配置，但不等待正在生成视频的后台任务。

    后台任务结束前，配置层只保留同一配置项的最新值；任务释放配置锁时会自动
    应用并保存。页面控件值仍由 Streamlit session_state 维护，因此暂存期间的
    rerun 不会把用户刚输入的内容重置为旧配置。
    """
    config_section = _RUNTIME_CONFIG_SECTIONS[section_name]
    updated = config.update_config_nonblocking(config_section, key, value)
    if not updated:
        logger.debug(f"deferred WebUI config update: section={section_name}, key={key}")
    return updated


def _delete_runtime_config(section_name, key):
    """删除 WebUI 配置项；后台任务占用配置时延后执行。"""
    config_section = _RUNTIME_CONFIG_SECTIONS[section_name]
    deleted = config.delete_config_nonblocking(config_section, key)
    if not deleted:
        logger.debug(f"deferred WebUI config delete: section={section_name}, key={key}")
    return deleted


def _save_runtime_config():
    """请求保存 WebUI 配置；后台任务占用配置时立即返回。"""
    saved = config.try_save_config()
    if not saved:
        logger.debug("deferred WebUI config save until active task completes")
    return saved


def _saved_ui_choice(key, options, default):
    """读取一个持久化选择，并把旧配置或手工编辑的非法值降级为默认值。"""
    options = list(options)
    saved = config.ui.get(key, default)
    numeric_default = isinstance(default, (int, float)) and not isinstance(
        default, bool
    )
    # bool 是 int 的子类，``True == 1``。手工把数值选项写成 TOML
    # 布尔值时必须拒绝，不能让它伪装成第一个数值 option。
    if numeric_default and isinstance(saved, bool):
        return default
    for option in options:
        if saved == option:
            # 返回 options 中的真实值，顺便把 TOML 1.0 等价归一化为
            # 整数选项 1，避免下游参数类型随配置写法漂移。
            return option

    # TOML 中的数值通常保留原类型；仍兼容用户手工写成字符串的情况。
    if numeric_default and isinstance(saved, str):
        try:
            converted = type(default)(saved)
        except (TypeError, ValueError):
            converted = None
        for option in options:
            if converted == option:
                return option
    return default


def _saved_ui_number(key, default, minimum, maximum, number_type=float):
    """读取并限幅持久化数值，避免非法配置破坏 Streamlit slider。"""
    try:
        saved = config.ui.get(key, default)
        if isinstance(saved, bool):
            raise ValueError("boolean is not a numeric setting")
        value = number_type(saved)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("non-finite value")
    except (TypeError, ValueError, OverflowError):
        value = default
    return min(maximum, max(minimum, value))


def _saved_ui_bool(key, default):
    """兼容 TOML 布尔值和常见手工字符串，拒绝含义不明的旧值。"""
    value = config.ui.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return default


def _saved_ui_color(key, default):
    """只把标准六位十六进制颜色传给 Streamlit color picker。"""
    value = str(config.ui.get(key, default) or "").strip()
    if re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        return value
    return default


def _saved_ui_text(key, default="", max_length=None):
    """读取持久化文本并遵守对应 WebUI 控件的长度上限。"""
    value = str(config.ui.get(key, default) or default)
    if max_length is not None:
        value = value[:max_length]
    return value


def _run_llm_read_operation(operation_name, operation):
    """
    使用稳定的当前 LLM 配置执行只读请求，并避免等待视频生成任务。

    能立即取得配置锁时继续沿用原来的互斥保护；锁已被后台视频任务持有时，
    全局配置在任务结束前不会发生变化，因此可以安全复制当前配置，并叠加页面
    尚未落盘的 Provider、模型和密钥。这样新文案使用界面中的最新选择，同时
    不会改变正在生成的视频任务。
    """
    with config.try_runtime_config_lock() as lock_acquired:
        # 配置层在复制全局值和叠加待更新值期间持有队列锁，因此快照只能看到
        # 更新前或更新后的完整状态，不会混用两组 Provider 参数。
        app_config_snapshot = config.snapshot_config_with_pending(config.app)
        if lock_acquired:
            return operation(app_config_snapshot)

    logger.info(
        f"run read-only LLM operation with active task configuration: "
        f"operation={operation_name}"
    )
    return operation(app_config_snapshot)


def _parse_chatterbox_voices(voices):
    # Chatterbox 是自托管服务，音色列表由用户在 WebUI 中手动输入。
    # 这里统一兼容 TOML 数组和输入框里的逗号分隔字符串，避免下拉框、
    # 试听按钮和后续生成流程使用不同格式导致状态不一致。
    if isinstance(voices, str):
        return [v.strip() for v in voices.split(",") if v.strip()]
    return [str(v).strip() for v in voices or [] if str(v).strip()]


def _sync_chatterbox_config_from_session_state():
    # Streamlit 的按钮会触发整页 rerun，而 Chatterbox 配置输入框位于
    # “试听语音合成”按钮之后。如果试听时只读取 config.chatterbox，可能拿不到
    # 用户刚在输入框里填入的 base_url/model/voices。先从 session_state 同步一次，
    # 可以保证按钮逻辑和输入框显示逻辑使用同一份最新配置。
    _set_runtime_config(
        "chatterbox",
        "base_url",
        (
            st.session_state.get(
                "chatterbox_base_url_input",
                config.chatterbox.get("base_url") or DEFAULT_CHATTERBOX_BASE_URL,
            )
            or ""
        ).strip(),
    )
    _set_runtime_config(
        "chatterbox",
        "api_key",
        st.session_state.get(
            "chatterbox_api_key_input", config.chatterbox.get("api_key", "")
        ),
    )
    _set_runtime_config(
        "chatterbox",
        "model_id",
        (
            st.session_state.get(
                "chatterbox_model_input",
                config.chatterbox.get("model_id") or DEFAULT_CHATTERBOX_MODEL,
            )
            or DEFAULT_CHATTERBOX_MODEL
        ).strip(),
    )
    _set_runtime_config(
        "chatterbox",
        "voices",
        _parse_chatterbox_voices(
            st.session_state.get(
                "chatterbox_voices_input",
                config.chatterbox.get("voices") or DEFAULT_CHATTERBOX_VOICES,
            )
        ),
    )


def _detect_audio_mime(audio_file: str, audio_bytes: bytes) -> str:
    # 有些 OpenAI-compatible TTS 服务，例如 travisvn/chatterbox-tts-api，
    # 即使请求 response_format=mp3，也会返回 WAV 内容。WebUI 试听如果固定
    # 使用 audio/mp3，浏览器可能无法播放，因此这里按文件头识别真实格式。
    header = audio_bytes[:12]
    if header.startswith(b"RIFF") and header[8:12] == b"WAVE":
        return "audio/wav"
    if header.startswith(b"ID3") or header[:2] in (
        b"\xff\xfb",
        b"\xff\xf3",
        b"\xff\xf2",
    ):
        return "audio/mp3"
    if header.startswith(b"OggS"):
        return "audio/ogg"
    ext = os.path.splitext(audio_file)[1].lower()
    return {
        ".wav": "audio/wav",
        ".m4a": "audio/mp4",
        ".aac": "audio/aac",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
    }.get(ext, "audio/mp3")


def _build_uploaded_file_path(uploaded_file, target_dir, allowed_extensions, prefix):
    """为浏览器上传文件生成受控的服务端保存路径。"""
    original_name = os.path.basename(str(uploaded_file.name or ""))
    extension = os.path.splitext(original_name)[1].lower()
    if extension not in allowed_extensions:
        logger.warning(
            f"reject unsupported uploaded file extension: {original_name or '<empty>'}"
        )
        raise ValueError("unsupported uploaded file type")

    normalized_target_dir = os.path.realpath(target_dir)
    os.makedirs(normalized_target_dir, exist_ok=True)
    # 不复用浏览器传入的文件名，避免路径分隔符、控制字符或同名覆盖。UUID 只用于
    # 服务端落盘，不改变用户在上传控件中看到的原始名称。
    file_path = os.path.realpath(
        os.path.join(normalized_target_dir, f"{prefix}-{uuid4().hex}{extension}")
    )
    if os.path.commonpath([normalized_target_dir, file_path]) != normalized_target_dir:
        logger.warning(f"invalid uploaded file path: {file_path}")
        raise ValueError("invalid uploaded file path")
    return file_path


def _initialize_session_state():
    """集中初始化跨 rerun 保留的页面状态。"""
    if not st.session_state.get("cross_post_recovery_checked"):
        # WebUI 可以不经过 FastAPI 独立运行，因此也需要在首次会话初始化时处理
        # 进程重启留下的发布状态。恢复失败时不写标记，后续 rerun 会再次尝试。
        recovered = tm.recover_interrupted_cross_posts()
        if recovered is not None:
            st.session_state["cross_post_recovery_checked"] = True

    saved_ui_language = config.ui.get("language", "")
    browser_locale = st.context.locale
    initial_ui_language = utils.resolve_ui_language(
        saved_language=saved_ui_language,
        browser_locale=browser_locale,
        supported_languages=locales.keys(),
    )

    defaults = {
        "video_subject": "",
        "video_script": "",
        "video_terms": "",
        "paragraph_number_input": _saved_ui_number(
            "paragraph_number",
            1,
            llm.MIN_SCRIPT_PARAGRAPH_NUMBER,
            llm.MAX_SCRIPT_PARAGRAPH_NUMBER,
            int,
        ),
        "video_script_prompt": _saved_ui_text(
            "video_script_prompt",
            max_length=llm.MAX_SCRIPT_PROMPT_LENGTH,
        ),
        "custom_system_prompt": _saved_ui_text(
            "custom_system_prompt",
            llm.DEFAULT_SCRIPT_SYSTEM_PROMPT,
            llm.MAX_SCRIPT_SYSTEM_PROMPT_LENGTH,
        ),
        "match_materials_to_script": bool(
            config.app.get("match_materials_to_script", False)
        ),
        "custom_bgm_file_input": _saved_ui_text("custom_bgm_file"),
        "sonilo_bgm_prompt_input": _saved_ui_text(
            "sonilo_bgm_prompt",
            max_length=sonilo_service.MAX_PROMPT_LENGTH,
        ),
        "elevenlabs_music_prompt_input": _saved_ui_text(
            "elevenlabs_music_prompt",
            max_length=elevenlabs_music_service.MAX_PROMPT_LENGTH,
        ),
        "subtitle_enabled_checkbox": _saved_ui_bool("subtitle_enabled", True),
        "stroke_color_picker": _saved_ui_color("stroke_color", "#000000"),
        "stroke_width_slider": _saved_ui_number(
            "stroke_width", 1.5, 0.0, 10.0
        ),
        "loomloom_candidate_count": _saved_ui_number(
            "loomloom_candidate_count",
            3,
            1,
            loomloom.MAX_SCRIPT_CANDIDATES,
            int,
        ),
        "loomloom_script_duration_seconds": _saved_ui_number(
            "loomloom_script_duration_seconds", 60, 10, 600, int
        ),
        "ui_language": initial_ui_language,
        # 已落盘的本地素材允许用户只修改文案后继续复用。
        "local_video_materials": [],
        # 生成按钮回调先登记任务，使顶部入口能立即显示运行中数量。
        "active_generation_tasks": {},
        # 最近一次从当前页面提交的任务。生成改为后台执行后，页面 Fragment
        # 通过这个 ID 查询状态；刷新时不再依赖正在执行的旧页面脚本。
        "current_generation_task_id": "",
        # LoomLoom 询价与执行必须跨 Streamlit rerun 保留完全相同的输入和
        # clientRequestId，避免网络重试产生重复付费任务。
        "loomloom_script_batch": None,
        "loomloom_script_quote": None,
        "loomloom_script_input_signature": "",
        "loomloom_client_request_id": "",
        "loomloom_run_id": "",
        "loomloom_run_status": "",
        "loomloom_run_error": "",
        "loomloom_poll_failure_count": 0,
        "loomloom_poll_retry_after": 0.0,
        "loomloom_poll_paused": False,
        "loomloom_script_candidates": (),
        "loomloom_candidate_errors": (),
        "loomloom_selected_candidate": 0,
        "loomloom_video_batch": None,
        "loomloom_video_quote": None,
        "loomloom_video_input_signature": "",
        "loomloom_video_client_request_id": "",
        "loomloom_video_confirm_charge": False,
        "wavespeed_confirm_charge": False,
        "volcengine_seedance_confirm_charge": False,
        "ofox_confirm_charge": False,
        "grok_confirm_charge": False,
        "metaso_minimax_confirm_charge": False,
        # AI 视频按素材段计费，默认只生成一段，用户确认效果后再主动增加数量。
        "loomloom_video_scene_count": _saved_ui_number(
            "loomloom_video_scene_count",
            1,
            1,
            loomloom.MAX_VIDEO_SCENES,
            int,
        ),
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


_initialize_session_state()


def tr(key):
    loc = locales.get(st.session_state["ui_language"], {})
    value = loc.get("Translation", {}).get(key)
    if value is not None:
        return value
    # 新功能优先维护中英文。其它语言缺少单项翻译时统一回退英文，避免在多个
    # locale 中复制相同英文后长期失去同步；英文也没有该键时才显示原始 key。
    return locales.get("en", {}).get("Translation", {}).get(key, key)


# -----------------------------------------------------------------------------
# 任务管理：历史扫描、运行状态、参数恢复与列表交互
# -----------------------------------------------------------------------------


def _format_task_time(timestamp):
    if not timestamp:
        return "-"
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M")


def _format_task_subject(subject, max_length=30):
    subject = str(subject or "").replace("\n", " ").strip()
    if len(subject) <= max_length:
        return subject or "-"
    return f"{subject[:max_length]}..."


def _safe_load_task_script(task_path):
    script_file = os.path.join(task_path, "script.json")
    if not os.path.isfile(script_file):
        return {}

    try:
        with open(script_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"failed to read task script data: {script_file}, {e}")
        return {}


def _find_final_task_video(task_path: str) -> str:
    """
    返回任务目录中序号最小的最终成片。

    合成流程还会产生 combined、temp-clip 和 MoviePy 临时文件，这些文件不能
    表示任务已成功完成，因此这里只接受 ``final-<序号>.<扩展名>``。
    """
    try:
        files = os.listdir(task_path)
    except OSError:
        return ""

    candidates = []
    for file_name in files:
        match = _FINAL_VIDEO_PATTERN.fullmatch(file_name)
        if match:
            candidates.append((int(match.group("index")), file_name))

    if not candidates:
        return ""

    _, file_name = min(candidates, key=lambda item: item[0])
    return os.path.join(task_path, file_name)


def _build_restore_upload_requirements(params: Mapping) -> dict:
    """
    记录历史任务中无法由 Streamlit 自动恢复的上传文件依赖。

    浏览器不允许程序重新填充 file_uploader，因此恢复任务时需要单独记录本地
    素材和自定义音频依赖，并在用户重新生成前检查是否已经主动补充或替换。
    """
    return {
        "local_materials": params.get("video_source") == "local",
        "custom_audio": bool(params.get("custom_audio_file")),
        "original_voice_name": params.get("voice_name") or "",
    }


def _get_unmet_restore_upload_requirements(
    requirements: Mapping | None,
    *,
    video_source: str,
    voice_name: str,
    has_local_materials: bool,
    has_custom_audio: bool,
    voice_mode: str | None = None,
) -> set[str]:
    """返回当前表单仍未满足的历史上传文件依赖。"""
    requirements = requirements or {}
    unmet = set()

    if (
        requirements.get("local_materials")
        and video_source == "local"
        and not has_local_materials
    ):
        unmet.add("local_materials")

    if requirements.get("custom_audio") and not has_custom_audio:
        if voice_mode is not None:
            # 新版 WebUI 使用显式配音方式。用户切换到自动配音或无配音，表示
            # 已主动替换历史上传音频；只有继续选择上传模式时才要求重新上传。
            if voice_mode == VOICE_MODE_UPLOAD:
                unmet.add("custom_audio")
        elif voice_name == requirements.get("original_voice_name", ""):
            # 保留旧调用方按音色判断的兼容行为，避免影响 API 和已有测试工具。
            unmet.add("custom_audio")

    return unmet


def _queue_task_restore(task_id):
    # 任务列表运行在 fragment 中，不能直接修改已经创建的主表单控件状态。
    # 这里只记录候选任务并触发整页 rerun，确认和参数恢复由主页面统一处理。
    st.session_state["task_restore_candidate_id"] = task_id
    st.session_state["task_manager_popover_nonce"] = (
        st.session_state.get("task_manager_popover_nonce", 0) + 1
    )
    st.rerun(scope="app")


def _normalize_task_state(state):
    if state in (
        const.TASK_STATE_COMPLETE,
        const.TASK_STATE_FAILED,
        const.TASK_STATE_PROCESSING,
        const.TASK_STATE_PAUSE_REQUESTED,
        const.TASK_STATE_PAUSED,
        const.TASK_STATE_ALIGNMENT_REQUIRED,
        const.TASK_STATE_GENERATION_BLOCKED,
    ):
        return state
    try:
        return int(state)
    except (TypeError, ValueError):
        return state


def _task_progress_text(task):
    progress = max(0, min(100, int((task or {}).get("progress", 0) or 0)))
    current = int((task or {}).get("progress_current", 0) or 0)
    total = int((task or {}).get("progress_total", 0) or 0)
    stage = str(
        (task or {}).get("generation_stage_label")
        or (task or {}).get("progress_stage")
        or ""
    ).strip()
    if stage == const.PIPELINE_STAGE_SUBTITLE:
        stage = "正在对齐字幕"
    if total <= 0:
        return f"{progress}%"
    mode = "接着上次继续" if (task or {}).get("progress_resumed") else "本次继续处理"
    position = f"{current}/{total}"
    return " · ".join(part for part in (f"{progress}%", stage, position, mode) if part)


def _task_control_kind(task):
    state = _normalize_task_state((task or {}).get("state"))
    if state in {
        const.TASK_STATE_PAUSED,
        const.TASK_STATE_FAILED,
        const.TASK_STATE_ALIGNMENT_REQUIRED,
        const.TASK_STATE_GENERATION_BLOCKED,
    }:
        return "resume"
    if state in {const.TASK_STATE_PROCESSING, const.TASK_STATE_PAUSE_REQUESTED}:
        if state == const.TASK_STATE_PAUSE_REQUESTED or (task or {}).get(
            "pause_requested"
        ):
            return "pausing"
        return "pause"
    return "none"


def _render_task_control_action(task_id, task, *, key_prefix, compact=False):
    """Render the same durable pause/resume action in every task surface."""
    action = _task_control_kind(task)
    if action == "none":
        return False
    if action == "pausing":
        st.button(
            tr("Task Pausing"),
            key=f"pause_task_{key_prefix}_{task_id}",
            disabled=True,
            use_container_width=True,
            icon=":material/hourglass_top:",
        )
        return False
    if action == "pause":
        if st.button(
            tr("Pause Task"),
            key=f"pause_task_{key_prefix}_{task_id}",
            use_container_width=True,
            icon=":material/pause:",
        ):
            result = webui_task.request_pause(task_id)
            if result in {"paused", "pause_requested", "complete"}:
                st.rerun(scope="app")
            else:
                st.error(tr("Task Control Failed"))
            return True
        return False
    state = _normalize_task_state((task or {}).get("state"))
    retrying_failed = state == const.TASK_STATE_FAILED
    try:
        if st.button(
            "继续生成" if retrying_failed else tr("Resume Task"),
            key=f"resume_task_{key_prefix}_{task_id}",
            use_container_width=True,
            icon=":material/play_arrow:",
        ):
            if retrying_failed:
                target_task_id = webui_task.retry_failed_generation(task_id)
                subject = (task or {}).get("subject") or task_id
                _add_active_generation_task(target_task_id, subject=subject)
            else:
                webui_task.resume_generation(task_id)
            st.rerun(scope="app")
            return True
    except task_retry.MissingRetryInputs as exc:
        st.error("原任务素材已缺失：" + "、".join(exc.missing_inputs))
    except ValueError as exc:
        st.error(str(exc))
    return False


def _render_task_regenerate_action(task_id, *, key_prefix, disabled=False):
    task_path = str(storage_roots.resolve_task_dir(str(task_id)))
    has_restore_data = any(
        os.path.isfile(os.path.join(task_path, file_name))
        for file_name in ("task-request.json", "script.json")
    )
    label = "调整后生成"
    if st.button(
        label,
        key=f"restore_task_{key_prefix}_{task_id}",
        use_container_width=True,
        icon=":material/replay:",
        help=label,
        disabled=disabled or not has_restore_data,
    ):
        _queue_task_restore(task_id)
        return True
    return False


def _continue_with_estimated_timeline(task_id):
    request = task_artifacts.read_task_request(task_id)
    params = request["params"].model_copy(deep=True)
    params.allow_estimated_timeline = True
    task_artifacts.write_task_request(
        task_id,
        params,
        stop_at=request.get("stop_at", "video"),
        source_task_id=request.get("source_task_id"),
    )
    webui_task.resume_generation(task_id)


def _task_alignment_status(task_id, task):
    if _normalize_task_state((task or {}).get("state")) == const.TASK_STATE_ALIGNMENT_REQUIRED:
        return "字幕待对齐", "required", ""
    mode = str((task or {}).get("timeline_mode") or "")
    timeline_path = ""
    summary = {}
    try:
        checkpoint = task_artifacts.read_pipeline_checkpoint(task_id)
        artifacts = checkpoint.get("artifacts") or {}
        if not mode:
            mode = str(artifacts.get("timeline_mode") or "")
        timeline_path = str(artifacts.get("segment_timeline_path") or "")
        summary = artifacts.get("subtitle_alignment_summary") or {}
    except (FileNotFoundError, OSError, ValueError):
        pass
    labels = {
        "precise": "精确对齐",
        "hybrid": "混合对齐",
        "estimated": "快速估算",
    }
    label = labels.get(mode, "")
    if label and summary:
        label += (
            f" · 精确 {int(summary.get('precise') or 0)} 段"
            f" · 混合 {int(summary.get('hybrid') or 0)} 段"
            f" · 估算 {int(summary.get('estimated') or 0)} 段"
        )
    return label, mode, timeline_path


def _active_generation_tasks():
    tasks = st.session_state.setdefault("active_generation_tasks", {})
    if not isinstance(tasks, dict):
        tasks = {}
        st.session_state["active_generation_tasks"] = tasks
    return tasks


def _add_active_generation_task(task_id, subject=None):
    tasks = _active_generation_tasks()
    task = tasks.setdefault(task_id, {})
    task["subject"] = subject or task.get("subject") or task_id
    task["mtime"] = task.get("mtime") or datetime.now().timestamp()


def _remove_active_generation_task(task_id):
    tasks = _active_generation_tasks()
    if task_id in tasks:
        del tasks[task_id]
    if st.session_state.get("pending_generation_task_id") == task_id:
        del st.session_state["pending_generation_task_id"]


def _prepare_generation_task():
    # st.button 的 on_click 会在页面脚本重新执行前触发。这里提前生成任务 ID，
    # 顶部任务管理入口就能在同一次 rerun 中显示“生成中”数量。
    task_id = str(uuid4())
    st.session_state["pending_generation_task_id"] = task_id
    subject = st.session_state.get("video_subject") or st.session_state.get(
        "video_script"
    )
    _add_active_generation_task(task_id, subject=subject)


def _task_state_label(state, has_video):
    normalized_state = _normalize_task_state(state)
    if normalized_state == const.TASK_STATE_COMPLETE:
        return tr("Task Status Complete")
    if normalized_state == const.TASK_STATE_FAILED:
        return tr("Task Status Failed")
    if normalized_state == const.TASK_STATE_PROCESSING:
        return tr("Task Status Processing")
    if normalized_state == const.TASK_STATE_PAUSE_REQUESTED:
        return tr("Task Pausing")
    if normalized_state == const.TASK_STATE_PAUSED:
        return tr("Task Status Paused")
    if normalized_state == const.TASK_STATE_ALIGNMENT_REQUIRED:
        return "字幕待对齐"
    if normalized_state == const.TASK_STATE_GENERATION_BLOCKED:
        return "生成模式待确认"
    if has_video:
        return tr("Task Status Complete")
    return tr("Task Status History")


def _task_state_filter_key(task):
    normalized_state = _normalize_task_state(task.get("state"))
    if normalized_state == const.TASK_STATE_PROCESSING:
        return "processing"
    if normalized_state == const.TASK_STATE_PAUSE_REQUESTED or task.get(
        "pause_requested"
    ):
        return "processing"
    if normalized_state == const.TASK_STATE_PAUSED:
        return "paused"
    if normalized_state == const.TASK_STATE_FAILED:
        return "failed"
    if normalized_state == const.TASK_STATE_ALIGNMENT_REQUIRED:
        return "paused"
    if normalized_state == const.TASK_STATE_GENERATION_BLOCKED:
        return "paused"
    if normalized_state == const.TASK_STATE_COMPLETE or task["video_file"]:
        return "complete"
    return "history"


def _scan_history_tasks(limit=30):
    # 任务管理 fragment 每两秒刷新一次。先只读取低成本的目录元数据并截取最近
    # 的任务，再解析 script.json 和视频列表，避免历史任务很多时反复扫描全部内容。
    task_entries = []
    task_roots = (
        storage_roots.iter_task_roots()
        if "storage_roots" in globals()
        else (utils.task_dir(),)
    )
    for tasks_root in task_roots:
        try:
            entries = os.scandir(tasks_root)
        except OSError as e:
            logger.warning(f"failed to scan task directory: {tasks_root}, {e}")
            continue
        with entries:
            for entry in entries:
                try:
                    if entry.name.startswith(".") or not entry.is_dir(
                        follow_symlinks=False
                    ):
                        continue
                    has_script = os.path.isfile(
                        os.path.join(entry.path, "script.json")
                    )
                    has_recoverable_checkpoint = os.path.isfile(
                        os.path.join(entry.path, "task-request.json")
                    ) and os.path.isfile(
                        os.path.join(entry.path, "pipeline-checkpoint.json")
                    )
                    has_final_video = bool(_find_final_task_video(entry.path))
                    if not (
                        has_script or has_recoverable_checkpoint or has_final_video
                    ):
                        continue
                    task_entries.append(
                        (
                            entry.stat(follow_symlinks=False).st_mtime,
                            entry.name,
                            entry.path,
                        )
                    )
                except OSError as e:
                    # 单个任务目录可能正在被删除，不应因此让整个任务面板失效。
                    logger.debug(f"skip unavailable task directory: {entry.path}, {e}")

    task_entries.sort(key=lambda item: item[0], reverse=True)
    tasks = []
    for mtime, name, task_path in task_entries[:limit]:
        script_data = _safe_load_task_script(task_path)
        params_data = script_data.get("params", {}) if script_data else {}
        video_file = _find_final_task_video(task_path)
        recoverable_request = None
        recoverable_checkpoint = None
        try:
            recoverable_checkpoint = task_artifacts.read_pipeline_checkpoint(name)
            if not video_file:
                recoverable_request = task_artifacts.read_task_request(name)
        except (FileNotFoundError, OSError, ValueError):
            recoverable_request = None
            recoverable_checkpoint = None
        if recoverable_request and not params_data:
            params_data = recoverable_request["params"].model_dump(mode="json")
        checkpoint_progress = {
            const.PIPELINE_STAGE_SCRIPT: 10,
            const.PIPELINE_STAGE_TERMS: 20,
            const.PIPELINE_STAGE_AUDIO: 30,
            const.PIPELINE_STAGE_SUBTITLE: 40,
            const.PIPELINE_STAGE_TIMELINE: 45,
            const.PIPELINE_STAGE_MATERIALS: 50,
            getattr(const, "PIPELINE_STAGE_SEGMENTS", "segments"): 70,
            getattr(const, "PIPELINE_STAGE_CONCAT", "concat"): 90,
            const.PIPELINE_STAGE_VIDEO: 100,
        }
        recoverable = bool(recoverable_request and recoverable_checkpoint)
        checkpoint_artifacts = (recoverable_checkpoint or {}).get("artifacts", {})
        progress_detail = checkpoint_artifacts.get("progress_detail") or {}
        checkpoint_stage = (recoverable_checkpoint or {}).get("stage")
        has_balanced_checkpoint = isinstance(
            checkpoint_artifacts.get("balanced_video"), dict
        )
        subject = (
            params_data.get("video_subject")
            or script_data.get("script", "")[:40]
            or name
        )
        tasks.append(
            {
                "task_id": name,
                "subject": subject,
                "state": (
                    const.TASK_STATE_COMPLETE
                    if video_file
                    else (
                        const.TASK_STATE_GENERATION_BLOCKED
                        if recoverable
                        and checkpoint_artifacts.get("generation_block_reason")
                        else (const.TASK_STATE_PAUSED if recoverable else None)
                    )
                ),
                "progress": (
                    100
                    if video_file
                    else checkpoint_progress.get(
                        (recoverable_checkpoint or {}).get("stage"), 0
                    )
                ),
                "progress_stage": progress_detail.get("stage") or checkpoint_stage,
                "progress_current": int(progress_detail.get("current") or 0),
                "progress_total": int(progress_detail.get("total") or 0),
                "progress_resumed": bool(progress_detail.get("resumed")),
                "mtime": mtime,
                "task_path": task_path,
                "video_file": video_file,
                "generation_mode_actual": checkpoint_artifacts.get(
                    "generation_mode_actual"
                ) or ("balanced" if has_balanced_checkpoint else None),
                "generation_mode_requested": checkpoint_artifacts.get(
                    "generation_mode_requested"
                ) or params_data.get("video_generation_mode"),
                "generation_encoder_actual": checkpoint_artifacts.get(
                    "generation_encoder_actual"
                ) or (
                    checkpoint_artifacts.get("balanced_video", {}).get("codec")
                    if has_balanced_checkpoint
                    else None
                ),
                "generation_block_reason": checkpoint_artifacts.get(
                    "generation_block_reason"
                ),
                "generation_stage_label": checkpoint_artifacts.get(
                    "generation_stage_label"
                ) or {
                    getattr(const, "PIPELINE_STAGE_SEGMENTS", "segments"): "分镜渲染",
                    getattr(const, "PIPELINE_STAGE_CONCAT", "concat"): "片段拼接",
                    const.PIPELINE_STAGE_VIDEO: "完成",
                }.get(checkpoint_stage),
                "generation_fallback_reason": checkpoint_artifacts.get(
                    "generation_fallback_reason"
                ),
                "source": "history",
            }
        )

    return tasks


def _collect_task_summaries(limit=20):
    history_tasks = {task["task_id"]: task for task in _scan_history_tasks(limit=50)}

    try:
        runtime_tasks, _ = sm.state.get_all_tasks(1, 50)
    except Exception as e:
        logger.warning(f"failed to load runtime tasks: {e}")
        runtime_tasks = []

    for task in runtime_tasks:
        task_id = task.get("task_id", "")
        if not task_id:
            continue

        task_path = str(storage_roots.resolve_task_dir(task_id))
        history_task = history_tasks.get(task_id, {})
        video_files = task.get("videos") or []
        video_file = (
            video_files[0] if video_files else history_task.get("video_file", "")
        )
        subject = (
            task.get("video_subject")
            or history_task.get("subject")
            or (task.get("script", "")[:40] if task.get("script") else "")
            or task_id
        )

        pause_requested = bool(task.get("pause_requested"))
        history_tasks[task_id] = {
            "task_id": task_id,
            "subject": subject,
            "state": (
                const.TASK_STATE_PAUSE_REQUESTED
                if pause_requested
                and _normalize_task_state(task.get("state"))
                == const.TASK_STATE_PROCESSING
                else task.get("state")
            ),
            "cross_post_state": task.get("cross_post_state"),
            "pause_requested": pause_requested,
            "progress": int(task.get("progress", 0) or 0),
            "mtime": os.path.getmtime(task_path)
            if os.path.isdir(task_path)
            else history_task.get("mtime", 0),
            "task_path": task_path,
            "video_file": video_file,
            "generation_mode_actual": task.get("generation_mode_actual")
            or history_task.get("generation_mode_actual"),
            "generation_mode_requested": task.get("generation_mode_requested")
            or history_task.get("generation_mode_requested"),
            "generation_encoder_actual": task.get("generation_encoder_actual")
            or history_task.get("generation_encoder_actual"),
            "generation_block_reason": task.get("generation_block_reason")
            or history_task.get("generation_block_reason"),
            "generation_stage_label": task.get("generation_stage_label")
            or history_task.get("generation_stage_label"),
            "generation_fallback_reason": task.get("generation_fallback_reason")
            or history_task.get("generation_fallback_reason"),
            "source": "runtime",
        }

    for task_id, active_task in _active_generation_tasks().items():
        history_task = history_tasks.get(task_id, {})
        if history_task.get("source") == "runtime":
            # Session state only bridges the tiny interval before the durable
            # task appears. Once it does, never mask pause or terminal fields.
            continue
        if history_task and _task_state_filter_key(history_task) in {
            "complete",
            "failed",
            "paused",
        }:
            # 会话中的 active 标记只负责覆盖任务刚提交到状态存储前的极短窗口。
            # 后台任务结束后必须以真实终态为准，不能把失败任务重新显示为生成中。
            continue

        task_path = str(storage_roots.resolve_task_dir(task_id))
        history_tasks[task_id] = {
            "task_id": task_id,
            "subject": active_task.get("subject")
            or history_task.get("subject")
            or task_id,
            "state": const.TASK_STATE_PROCESSING,
            "progress": history_task.get("progress", 0),
            "mtime": active_task.get("mtime")
            or history_task.get("mtime", datetime.now().timestamp()),
            "task_path": task_path,
            "video_file": history_task.get("video_file", ""),
            "generation_mode_actual": history_task.get("generation_mode_actual"),
            "generation_stage_label": history_task.get("generation_stage_label"),
            "generation_fallback_reason": history_task.get(
                "generation_fallback_reason"
            ),
            "source": "active",
        }

    tasks = list(history_tasks.values())
    return sorted(tasks, key=lambda item: item["mtime"], reverse=True)[:limit]


def _is_headless_server():
    # Docker 或无桌面的服务器部署中，WebUI 进程接触不到用户的桌面环境：
    # xdg-open / webbrowser 只会在容器内静默失败。此时应改为浏览器内预览
    # 视频、以路径提示代替打开目录。macOS/Windows 桌面部署不受影响。
    if sys.platform == "darwin" or sys.platform.startswith("win"):
        return False
    return not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _open_task_path(task_path):
    normalized_path = os.path.abspath(task_path)
    tasks_root = next(
        (
            os.path.abspath(str(root))
            for root in storage_roots.iter_task_roots()
            if normalized_path.startswith(os.path.abspath(str(root)) + os.sep)
        ),
        None,
    )
    if tasks_root is None:
        logger.warning(f"invalid task folder path: {normalized_path}")
        return
    if not os.path.isdir(normalized_path):
        return
    if _is_headless_server():
        # storage 目录通常以卷挂载映射回宿主机，提示相对路径即可定位文件。
        rel_path = os.path.relpath(normalized_path, os.path.dirname(tasks_root)).replace(os.sep, "/")
        st.toast(f"{tr('Open Task Folder')}: ./storage/{rel_path}", icon="📂")
        return
    task_actions.open_directory(normalized_path)


def _open_task_video(video_file):
    normalized_file = os.path.abspath(video_file)

    # 视频路径来自任务目录扫描或运行期状态。这里仍然限制只能打开任务目录
    # 内的文件，避免 UI 操作被异常路径扩展成任意本地文件打开能力。
    if not any(
        normalized_file.startswith(os.path.abspath(str(root)) + os.sep)
        for root in storage_roots.iter_task_roots()
    ):
        logger.warning(f"invalid task video path: {normalized_file}")
        return
    if not os.path.isfile(normalized_file):
        logger.warning(f"task video does not exist: {normalized_file}")
        return

    if _is_headless_server():
        # 无桌面环境时在任务面板内嵌播放器预览，代替调用系统播放器。
        st.session_state["task_preview_video_file"] = normalized_file
        return

    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", normalized_file])
        elif sys.platform.startswith("win"):
            os.startfile(normalized_file)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", normalized_file])
    except Exception as e:
        logger.error(f"failed to open task video: {normalized_file}, {e}")


def _delete_task(task_id, task_path, task_state=None):
    # 页面展示的状态可能落后于后台任务。删除前同时检查传入状态、当前会话的
    # 活跃任务和最新状态，避免任务刚开始或已产出中间视频时被误删。
    current_task = None
    try:
        current_task = sm.state.get_task(task_id)
    except Exception as e:
        logger.exception(f"failed to verify task state before deletion: {task_id}, {e}")
        return False

    task_snapshot = dict(current_task or {})
    task_snapshot.setdefault("state", task_state)
    if task_id in _active_generation_tasks():
        task_snapshot["state"] = const.TASK_STATE_PROCESSING

    if tm.is_task_busy(task_snapshot):
        logger.warning(f"refused to delete running task: {task_id}")
        return False

    normalized_path = os.path.abspath(task_path)

    # 删除任务会移除任务状态和本地生成文件。这里必须限定在 storage/tasks
    # 下，避免异常 task_path 造成误删其它本地目录。
    if not any(
        normalized_path.startswith(os.path.abspath(str(root)) + os.sep)
        for root in storage_roots.iter_task_roots()
    ):
        logger.warning(f"invalid task folder path for deletion: {normalized_path}")
        return False

    try:
        if hasattr(sm.state, "delete_task"):
            sm.state.delete_task(task_id)
        if os.path.isdir(normalized_path):
            shutil.rmtree(normalized_path)
        logger.info(f"deleted task: {task_id}")
        return True
    except Exception as e:
        logger.exception(f"failed to delete task: {task_id}, {e}")
        return False


def _count_processing_tasks(tasks):
    # 顶部任务管理入口只需要展示“生成中”任务数量。
    # 这里复用内部状态 key 判断，避免依赖多语言展示文案导致不同语言下统计不一致。
    processing_task_ids = {
        task["task_id"]
        for task in tasks
        if _task_state_filter_key(task) == "processing"
    }
    return len(processing_task_ids)


def _task_manager_label(counts):
    label = tr("Task Manager")
    parts = [label]
    if counts["running"]:
        parts.append(f"进行中 {counts['running']}")
    if counts["pending"]:
        parts.append(f"待生成 {counts['pending']}")
    return " · ".join(parts)


def _task_manager_filter_key(task):
    key = _task_state_filter_key(task)
    if key in {"processing", "paused"}:
        return "running"
    if key == "failed":
        return "failed"
    return "complete"


def _build_video_download_name(subject, index, total):
    """根据视频主题生成跨平台安全的下载文件名。"""
    safe_subject = _DOWNLOAD_FILENAME_INVALID_PATTERN.sub(" ", str(subject or ""))
    safe_subject = re.sub(r"\s+", " ", safe_subject).strip(" .")[:80].rstrip(" .")
    if not safe_subject:
        safe_subject = "video"
    # Win32 在识别设备名时会忽略扩展名前的尾随空格和句点。与背景音乐上传
    # 的现有规则保持一致，避免 ``CON .topic`` 绕过保留名保护。
    windows_basename = safe_subject.split(".", 1)[0].rstrip(" .").upper()
    if windows_basename in _WINDOWS_RESERVED_FILENAMES:
        safe_subject = f"_{safe_subject}"

    suffix = f"-{index}" if total > 1 else ""
    return f"{safe_subject}{suffix}.mp4"


def _render_task_table(filtered_tasks, key_prefix):
    with st.container(key=f"task_table_header_{key_prefix}"):
        header_cols = st.columns([1.1, 1.7, 3.0, 0.8, 1.6], vertical_alignment="center")
        header_cols[0].caption(tr("Task Status"))
        header_cols[1].caption(tr("Task Updated At"))
        header_cols[2].caption(tr("Task Subject"))
        header_cols[3].caption(tr("Task Progress"))
        header_cols[4].caption(tr("Task Actions"))

    if not filtered_tasks:
        st.info(tr("No Tasks Match Filter"))
        return

    visible_tasks = filtered_tasks[:12]
    list_height = min(390, max(96, len(visible_tasks) * 58))
    with st.container(height=list_height, border=False):
        for task in visible_tasks:
            task_id = task["task_id"]
            has_video = bool(task["video_file"] and os.path.isfile(task["video_file"]))
            is_processing = _task_state_filter_key(task) == "processing"
            is_busy = is_processing or tm.is_task_busy(task)
            safe_task_key = "".join(ch if ch.isalnum() else "_" for ch in task_id)[:40]

            # 使用 Streamlit 原生 bordered container + columns 保留每行操作。
            # 相比自定义 HTML/CSS 表格，这种方式对 Streamlit 版本变更更稳；
            # 相比 dataframe，又能保留播放、打开目录、删除等行内动作。
            with st.container(
                key=f"task_row_{key_prefix}_{safe_task_key}", border=True
            ):
                row_cols = st.columns(
                    [1.1, 1.7, 3.0, 0.8, 1.6],
                    vertical_alignment="center",
                )
                row_cols[0].write(_task_state_label(task["state"], has_video))
                row_cols[1].write(_format_task_time(task["mtime"]))
                row_cols[2].write(_format_task_subject(task["subject"]))
                actual_mode = task.get("generation_mode_actual")
                requested_mode = task.get("generation_mode_requested")
                encoder = task.get("generation_encoder_actual")
                stage_label = task.get("generation_stage_label")
                block_reason = task.get("generation_block_reason")
                generation_details = []
                if requested_mode:
                    generation_details.append(f"选择：{requested_mode}")
                if actual_mode:
                    generation_details.append(
                        "实际：均衡模式" if actual_mode == "balanced" else "实际：兼容模式"
                    )
                if encoder:
                    generation_details.append(f"编码器：{encoder}")
                if stage_label:
                    generation_details.append(str(stage_label))
                if block_reason:
                    generation_details.append(f"阻断原因：{block_reason}")
                if generation_details:
                    row_cols[2].caption(" · ".join(generation_details))
                row_cols[3].write(_task_progress_text(task))

                action_cols = row_cols[4].columns(
                    6,
                    vertical_alignment="center",
                    gap="small",
                )
                with action_cols[0]:
                    play_label = tr("Play")
                    if st.button(
                        play_label,
                        key=f"play_task_{key_prefix}_{task_id}",
                        use_container_width=True,
                        icon=":material/play_arrow:",
                        help=play_label,
                        disabled=not has_video,
                    ):
                        _open_task_video(task["video_file"])

                with action_cols[1]:
                    open_label = tr("Open Task Folder")
                    if st.button(
                        open_label,
                        key=f"open_task_{key_prefix}_{task_id}",
                        use_container_width=True,
                        icon=":material/folder_open:",
                        help=open_label,
                    ):
                        _open_task_path(task["task_path"])

                with action_cols[2]:
                    _render_task_control_action(
                        task_id,
                        task,
                        key_prefix=key_prefix,
                        compact=True,
                    )

                with action_cols[3]:
                    _render_task_regenerate_action(
                        task_id,
                        key_prefix=key_prefix,
                        disabled=is_processing,
                    )

                with action_cols[4]:
                    if st.button(
                        "清理空间",
                        key=f"cleanup_task_{key_prefix}_{task_id}",
                        use_container_width=True,
                        icon=":material/cleaning_services:",
                        help="清理空间",
                        disabled=is_busy,
                    ):
                        st.session_state["cleanup_task_candidate"] = task_id

                with action_cols[5]:
                    delete_label = tr("Delete Task")
                    delete_help = (
                        f"{delete_label} ({tr('Task Status Processing')})"
                        if is_busy
                        else delete_label
                    )
                    if st.button(
                        delete_label,
                        key=f"delete_task_{key_prefix}_{task_id}",
                        use_container_width=True,
                        icon=":material/delete:",
                        help=delete_help,
                        disabled=is_busy,
                    ):
                        if _delete_task(task_id, task["task_path"], task["state"]):
                            st.toast(tr("Task Deleted"))
                            st.rerun()
                        else:
                            st.error(tr("Task Delete Failed"))

                if st.session_state.get("cleanup_task_candidate") == task_id:
                    try:
                        cleanup_plan = task_cleanup.build_cleanup_plan(task_id)
                    except (FileNotFoundError, task_cleanup.UnsafeCleanupPath) as exc:
                        st.error(f"无法扫描可清理文件：{exc}")
                    else:
                        st.info(
                            f"预计释放 {_format_file_size(cleanup_plan.reclaimable_bytes)}，"
                            f"共 {len(cleanup_plan.entries)} 个素材或中间文件。"
                        )
                        if cleanup_plan.removes_retry_inputs:
                            st.warning("清理后将无法复用原素材一键重新生成。")
                        choices = st.columns(3)
                        if choices[0].button(
                            "只删除素材和中间文件",
                            key=f"confirm_cleanup_task_{task_id}",
                        ):
                            result = task_cleanup.clean_reclaimable(cleanup_plan)
                            st.session_state.pop("cleanup_task_candidate", None)
                            st.toast(f"已释放 {_format_file_size(result.deleted_bytes)}")
                            st.rerun(scope="app")
                        if choices[1].button(
                            "删除整个任务",
                            key=f"confirm_delete_whole_task_{task_id}",
                        ):
                            if _delete_task(task_id, task["task_path"], task["state"]):
                                st.session_state.pop("cleanup_task_candidate", None)
                                st.rerun(scope="app")
                        if choices[2].button(
                            "取消", key=f"cancel_cleanup_task_{task_id}"
                        ):
                            st.session_state.pop("cleanup_task_candidate", None)


def _render_task_manager_panel(tasks=None, batches=None):
    tasks = tasks if tasks is not None else _collect_task_summaries()
    batches = batches if batches is not None else batch_task_manager.collect_batch_summaries()
    labels = {
        "all": "全部",
        "pending": "待生成",
        "running": "进行中",
        "complete": "已完成",
        "failed": "失败",
    }
    selected = st.segmented_control(
        "任务筛选",
        options=list(labels),
        format_func=labels.get,
        default="all",
        key="unified_task_manager_filter",
    ) or "all"
    visible_batches = [
        item for item in batches if selected == "all" or item.filter_key == selected
    ]
    visible_tasks = [
        task
        for task in tasks
        if selected == "all" or _task_manager_filter_key(task) == selected
    ]
    batch_task_manager.render_batch_task_manager(
        visible_batches,
        selected="all",
        show_filter=False,
    )
    if visible_batches and visible_tasks:
        st.divider()
    if not visible_tasks and not visible_batches:
        st.info(f"暂无{labels[selected]}任务")
        return
    if not visible_tasks:
        _render_task_video_preview()
        return

    _render_task_table(visible_tasks, selected)

    _render_task_video_preview()


def _render_task_video_preview():
    # 无桌面部署下“播放”按钮的浏览器内回退：在任务面板底部渲染播放器。
    preview_file = st.session_state.get("task_preview_video_file")
    if not preview_file:
        return

    if not (
        any(
            preview_file.startswith(os.path.abspath(str(root)) + os.sep)
            for root in storage_roots.iter_task_roots()
        )
        and os.path.isfile(preview_file)
    ):
        st.session_state.pop("task_preview_video_file", None)
        return

    st.divider()
    preview_cols = st.columns([5, 1], vertical_alignment="center")
    task_name = os.path.basename(os.path.dirname(preview_file))
    preview_cols[0].caption(f"{os.path.basename(preview_file)} · {task_name}")
    closed = preview_cols[1].button(
        "✕",
        key="close_task_video_preview",
        use_container_width=True,
        help=tr("Close"),
    )
    if closed:
        st.session_state.pop("task_preview_video_file", None)
        return
    st.video(preview_file)


@st.fragment(run_every="2s")
def _render_task_manager_entry():
    # 任务可能由当前页面或其它页面触发生成。入口单独用 fragment 定时刷新，
    # 只更新任务数量和 popover 内容，不打断主页面表单输入。
    task_summaries = _collect_task_summaries()
    batches = batch_task_manager.collect_batch_summaries()
    counted_tasks = [
        {**task, "filter_key": _task_manager_filter_key(task)}
        for task in task_summaries
    ]
    counts = batch_task_manager.task_manager_counts(counted_tasks, batches)
    with st.container(key="task_manager_entry", width="content"):
        with st.popover(
            _task_manager_label(counts),
            width="content",
            key=(
                "task_manager_popover_"
                f"{st.session_state.get('task_manager_popover_nonce', 0)}"
            ),
        ):
            _render_task_manager_panel(task_summaries, batches)


def _load_task_restore_payload(task_id):
    if "storage_roots" not in globals():
        tasks_root = os.path.realpath(utils.task_dir())
        task_path = os.path.realpath(os.path.join(tasks_root, str(task_id)))
        registered_roots = (tasks_root,)
    else:
        task_path = os.path.realpath(storage_roots.resolve_task_dir(str(task_id)))
        registered_roots = tuple(storage_roots.iter_task_roots())
    if not any(
        task_path.startswith(os.path.realpath(root) + os.sep)
        for root in registered_roots
    ):
        logger.warning(f"invalid task restore path: {task_id}")
        return None

    script_data = _safe_load_task_script(task_path)
    try:
        saved_request = task_artifacts.read_task_request(str(task_id))
        params_input = saved_request["params"].model_dump(mode="json")
    except (FileNotFoundError, OSError, ValueError):
        raw_params = script_data.get("params")
        if not isinstance(raw_params, dict):
            logger.warning(f"task has no restorable parameters: {task_id}")
            return None
        params_input = dict(raw_params)
        if script_data.get("script"):
            params_input["video_script"] = script_data["script"]
        if script_data.get("search_terms"):
            params_input["video_terms"] = script_data["search_terms"]

    try:
        params = VideoParams.model_validate(params_input).model_dump(mode="json")
    except Exception as e:
        logger.warning(f"failed to validate task restore parameters: {task_id}, {e}")
        return None

    reusable_inputs = {}
    material_paths = []
    for entry in params.get("video_materials") or []:
        raw_path = entry.get("url") if isinstance(entry, dict) else None
        if raw_path:
            material_paths.append(raw_path)
    candidate_inputs = {
        "video_materials": material_paths,
        "custom_audio_file": params.get("custom_audio_file") or "",
    }
    for field, values in candidate_inputs.items():
        paths = values if isinstance(values, list) else [values]
        safe_paths = []
        for raw_path in paths:
            if not raw_path:
                continue
            resolved = os.path.realpath(raw_path)
            try:
                if (
                    os.path.commonpath([task_path, resolved]) == task_path
                    and os.path.isfile(resolved)
                ):
                    safe_paths.append(resolved)
            except ValueError:
                continue
        if safe_paths:
            reusable_inputs[field] = safe_paths if isinstance(values, list) else safe_paths[0]

    return {
        "task_id": str(task_id),
        "source_task_id": str(task_id),
        "subject": params.get("video_subject") or script_data.get("script") or task_id,
        "params": params,
        "reusable_inputs": reusable_inputs,
    }


def _infer_tts_server_from_voice(voice_name):
    if voice.is_no_voice(voice_name):
        return voice.NO_VOICE_NAME
    if voice.is_siliconflow_voice(voice_name):
        return "siliconflow"
    if voice.is_gemini_voice(voice_name):
        return "gemini-tts"
    if voice.is_mimo_voice(voice_name):
        return "mimo-tts"
    if voice.is_minimax_voice(voice_name):
        return "minimax-tts"
    if voice.is_elevenlabs_voice(voice_name):
        return "elevenlabs"
    if voice.is_chatterbox_voice(voice_name):
        return "chatterbox"
    if voice.is_fish_audio_voice(voice_name):
        return "fish_audio"
    if voice.is_azure_v2_voice(voice_name):
        return "azure-tts-v2"
    return "azure-tts-v1"


def _azure_tts_v1_voice_locale(voice_name):
    parts = str(voice_name or "").split("-")
    if len(parts) < 2:
        return ""
    return "-".join(parts[:2])


def _azure_tts_v1_voice_region(voice_name):
    locale = _azure_tts_v1_voice_locale(voice_name)
    if not locale:
        return "其他地区"

    for region, locales in AZURE_TTS_V1_REGION_LOCALES.items():
        if locale in locales:
            return region

    country = locale.split("-", 1)[1] if "-" in locale else ""
    for region, countries in AZURE_TTS_V1_REGION_COUNTRIES.items():
        if country in countries:
            return region

    return "其他地区"


def _filter_azure_tts_v1_voices_by_region(voices, region):
    selected_region = (
        region if region in AZURE_TTS_V1_REGION_ORDER else AZURE_TTS_V1_DEFAULT_REGION
    )
    return [
        voice_name
        for voice_name in voices
        if _azure_tts_v1_voice_region(voice_name) == selected_region
    ]


def _set_stable_widget_value(key, value):
    if value is not None:
        st.session_state[localized_widget_key(key)] = value


def _apply_pending_task_restore():
    payload = st.session_state.pop("task_restore_payload", None)
    if not payload:
        return False

    _apply_restored_params(payload["params"])
    st.session_state["regeneration_source_task_id"] = payload.get(
        "source_task_id", payload["task_id"]
    )
    st.session_state["regeneration_reusable_inputs"] = payload.get(
        "reusable_inputs", {}
    )
    st.session_state["regeneration_reuse_original_inputs"] = bool(
        payload.get("reuse_original_inputs", True)
    )
    reusable = payload.get("reusable_inputs") or {}
    requirements = st.session_state.get("task_restore_upload_requirements", {})
    if reusable.get("video_materials"):
        requirements["local_materials"] = False
    if reusable.get("custom_audio_file"):
        requirements["custom_audio"] = False
    st.session_state["task_restore_upload_requirements"] = requirements
    st.session_state["task_restore_succeeded"] = True
    logger.info(f"restored task configuration: {payload['task_id']}")
    return True


def _apply_restored_params(params, *, preserve_task_inputs=False):
    """
    把一份完整的生成参数写回页面控件状态。

    历史任务恢复和设置预设导入使用同一份参数模型，因此共用同一个实现，避免
    新增字段时只更新其中一条路径。调用方必须在渲染任何控件之前执行，否则
    Streamlit 会拒绝修改已经实例化的控件状态。
    """
    # 文案与高级脚本设置。
    if not preserve_task_inputs:
        video_terms = params.get("video_terms") or ""
        if isinstance(video_terms, list):
            video_terms = ", ".join(str(term) for term in video_terms)
        st.session_state["video_subject"] = params.get("video_subject") or ""
        st.session_state["video_script"] = params.get("video_script") or ""
        st.session_state["video_terms"] = str(video_terms)
    _set_stable_widget_value(
        "script_language_select", params.get("video_language") or ""
    )
    st.session_state["paragraph_number_input"] = params.get("paragraph_number", 1)
    st.session_state["video_script_prompt"] = params.get("video_script_prompt") or ""
    st.session_state["custom_system_prompt"] = (
        params.get("custom_system_prompt") or llm.DEFAULT_SCRIPT_SYSTEM_PROMPT
    )

    # 视频设置。素材上传控件不能由服务端写入，因此本地素材需要用户重新选择。
    video_source = params.get("video_source") or "pexels"
    _set_stable_widget_value("video_source_select", video_source)
    _set_stable_widget_value(
        "video_concat_mode_select", params.get("video_concat_mode") or "random"
    )
    _set_stable_widget_value(
        "video_transition_mode_select",
        params.get("video_transition_mode") or VideoTransitionMode.none.value,
    )
    _set_stable_widget_value(
        f"video_aspect_for_{video_source}",
        params.get("video_aspect") or VideoAspect.portrait.value,
    )
    _set_stable_widget_value(
        "video_fit_mode_select",
        params.get("video_fit_mode") or VideoFitMode.cover.value,
    )
    _set_stable_widget_value(
        "video_clip_duration_select", params.get("video_clip_duration", 3)
    )
    _set_stable_widget_value(
        "video_clip_speed_slider",
        # API 可以写入超过 WebUI 范围的速度，任务生成阶段会安全归一化，但
        # 历史记录仍可能保留原值。恢复任务前再次归一化，避免给 Streamlit
        # slider 注入越界值、NaN 或无穷值导致控件状态异常。
        utils.normalize_clip_speed(params.get("video_clip_speed", 1.0)),
    )
    _set_stable_widget_value("video_count_select", params.get("video_count", 1))
    st.session_state["match_materials_to_script"] = bool(
        params.get("match_materials_to_script", False)
    )

    # 音频设置。TTS server 未写入旧任务，根据历史 voice_name 推断。
    voice_name = params.get("voice_name") or voice.NO_VOICE_NAME
    tts_server = _infer_tts_server_from_voice(voice_name)
    if params.get("custom_audio_file"):
        voice_mode = VOICE_MODE_UPLOAD
    elif voice.is_no_voice(voice_name):
        voice_mode = VOICE_MODE_NONE
    else:
        voice_mode = VOICE_MODE_TTS
    _set_stable_widget_value("voice_mode_control", voice_mode)
    if tts_server != voice.NO_VOICE_NAME:
        _set_stable_widget_value("tts_server_select", tts_server)
        _set_stable_widget_value(f"speech_synthesis_select_{tts_server}", voice_name)
    _set_stable_widget_value("voice_volume_select", params.get("voice_volume", 1.0))
    _set_stable_widget_value("voice_rate_select", params.get("voice_rate", 1.0))
    bgm_type = params.get("bgm_type") or ""
    _set_stable_widget_value("bgm_type_select", bgm_type)
    _set_stable_widget_value("bgm_volume_select", params.get("bgm_volume", 0.2))
    if not preserve_task_inputs:
        st.session_state["custom_bgm_file_input"] = params.get("bgm_file") or ""
    st.session_state["sonilo_bgm_prompt_input"] = (
        params.get("video_music_prompt") or params.get("sonilo_bgm_prompt") or ""
    )
    st.session_state["elevenlabs_music_prompt_input"] = (
        params.get("video_music_prompt") or ""
    )

    # 字幕设置。对旧任务中的越界数值做最小限幅，避免 Slider 无法初始化。
    st.session_state["subtitle_enabled_checkbox"] = bool(
        params.get("subtitle_enabled", True)
    )
    _set_stable_widget_value("font_name_select", params.get("font_name") or "")
    _set_stable_widget_value(
        "subtitle_position_select", params.get("subtitle_position") or "bottom"
    )
    custom_position = min(100.0, max(0.0, float(params.get("custom_position", 70.0))))
    st.session_state["custom_position_input"] = custom_position
    st.session_state["font_color_picker"] = params.get("text_fore_color") or "#FFFFFF"
    st.session_state["font_size_slider"] = min(
        100, max(30, int(params.get("font_size", 60)))
    )
    st.session_state["stroke_color_picker"] = params.get("stroke_color") or "#000000"
    st.session_state["stroke_width_slider"] = min(
        10.0, max(0.0, float(params.get("stroke_width", 1.5)))
    )
    background_color = params.get("text_background_color")
    background_enabled = bool(background_color)
    st.session_state["subtitle_background_enabled_checkbox"] = background_enabled
    if isinstance(background_color, str):
        st.session_state["subtitle_background_color_picker"] = background_color
    st.session_state["rounded_subtitle_background_checkbox"] = bool(
        params.get("rounded_subtitle_background", False) and background_enabled
    )

    if not preserve_task_inputs:
        st.session_state.pop("local_video_materials_uploader", None)
        # 历史任务只保存素材路径，不能保证这些文件在当前环境仍然存在。
        # 同时清空当前页面已缓存的上传素材，避免恢复后误用另一个任务的文件。
        st.session_state["local_video_materials"] = []
        st.session_state.pop("custom_audio_file_uploader", None)
        st.session_state.pop("custom_bgm_uploader", None)
        st.session_state.pop("custom_bgm_validation", None)
        st.session_state["task_restore_upload_requirements"] = (
            _build_restore_upload_requirements(params)
        )

    return True


def _dismiss_task_restore_dialog():
    st.session_state.pop("task_restore_candidate_id", None)


@st.dialog(
    tr("Regenerate Task"),
    width="small",
    on_dismiss=_dismiss_task_restore_dialog,
)
def _render_task_restore_dialog(task_id):
    payload = _load_task_restore_payload(task_id)
    if payload is None:
        st.error(tr("Task Restore Failed"))
        if st.button(tr("Cancel"), key="cancel_invalid_task_restore"):
            st.session_state.pop("task_restore_candidate_id", None)
            st.rerun(scope="app")
        return

    st.write(tr("Regenerate Task Confirmation"))
    st.caption(_format_task_subject(payload["subject"], max_length=80))
    reusable_inputs = payload.get("reusable_inputs") or {}
    if reusable_inputs:
        payload["reuse_original_inputs"] = st.checkbox(
            "复用原任务中仍然有效的上传素材和配音",
            value=True,
            key=f"reuse_original_inputs_{task_id}",
        )
    cancel_col, load_col = st.columns(2)
    if cancel_col.button(
        tr("Cancel"),
        key="cancel_task_restore",
        use_container_width=True,
    ):
        st.session_state.pop("task_restore_candidate_id", None)
        st.rerun(scope="app")
    if load_col.button(
        tr("Load Task Configuration"),
        key="confirm_task_restore",
        type="primary",
        use_container_width=True,
    ):
        st.session_state["task_restore_payload"] = payload
        st.session_state.pop("task_restore_candidate_id", None)
        st.rerun(scope="app")


def _dismiss_settings_dialog():
    """关闭设置弹窗，并确保下一次整页 rerun 不会再次自动打开。"""
    st.session_state["settings_dialog_open"] = False


def _open_settings_dialog(target_tab=None):
    """打开设置弹窗，并可直接定位到指定业务标签页。"""
    st.session_state["settings_dialog_open"] = True
    if target_tab:
        # 这里只保存稳定的业务 ID，不保存翻译文本；真正创建 tabs 前再根据
        # 当前界面语言解析 label，避免用户切换语言后旧文案成为非法选项。
        st.session_state["settings_dialog_target_tab"] = target_tab


def _open_material_settings_dialog():
    """供视频来源组件回调使用：直接打开素材服务设置。"""
    _open_settings_dialog("material")


def _render_brand(available_update: str | None = None):
    """渲染项目名称、当前版本和可选的更新入口。"""
    update_link = ""
    if available_update:
        update_label = html.escape(
            tr("Update Available").format(version=available_update)
        )
        # Streamlit 会继续用 Markdown 解析传入的 HTML。这里保持链接为单行，
        # 避免多行字符串的缩进被识别成代码块，导致页面直接显示 HTML 源码。
        update_link = (
            '<a class="mpt-brand__update" '
            f'href="{version_checker.LATEST_RELEASE_PAGE_URL}" '
            'target="_blank" rel="noopener noreferrer" '
            f'aria-label="{update_label}" title="{update_label}">'
            f"{update_label}</a>"
        )
    st.markdown(
        f"""
        <h1 class="mpt-brand">
            <span class="mpt-brand__name">money</span>
            <a class="mpt-brand__version"
               href="https://github.com/harry0703/MoneyPrinterTurbo"
               target="_blank"
               rel="noopener noreferrer"
               aria-label="Open MoneyPrinterTurbo on GitHub"
               title="Open project on GitHub">v{html.escape(str(config.project_version))}</a>
            {update_link}
        </h1>
        """,
        unsafe_allow_html=True,
    )


@st.fragment(run_every="1s")
def _render_pending_version_check():
    """检查未完成时只刷新品牌区域，避免阻塞或反复执行整页表单。"""
    snapshot = version_checker.poll_available_update(config.project_version)
    if snapshot.complete:
        # 检查完成后刷新一次整页，让顶部栏改为静态渲染并停止 fragment 轮询。
        # 该刷新发生在后台请求完成之后，不会延迟初始页面的其它内容。
        st.rerun(scope="app")
    _render_brand()


def _render_top_bar():
    """渲染品牌、任务管理、设置和语言切换组成的页面顶部栏。"""
    # 顶部栏分为品牌区和操作区两个独立区域。窄屏下由 Streamlit
    # 将两个区域整体换行，操作区内部再根据剩余宽度自动换行。
    with st.container(key="top_bar"):
        brand_col, actions_col = st.columns(
            [3.5, 2.0],
            vertical_alignment="center",
            gap="small",
        )

    with brand_col:
        update_snapshot = version_checker.poll_available_update(config.project_version)
        if update_snapshot.complete:
            _render_brand(update_snapshot.available_version)
        else:
            _render_pending_version_check()

    with actions_col:
        with st.container(
            key="top_bar_actions",
            horizontal=True,
            horizontal_alignment="right",
            vertical_alignment="center",
            gap="small",
            width="stretch",
        ):
            _render_task_manager_entry()

            st.button(
                tr("Settings"),
                key="open_settings_dialog_button",
                type="secondary",
                icon=":material/settings:",
                width="content",
                on_click=_open_settings_dialog,
            )

            language_codes = list(locales.keys())
            selected_index = 0
            for i, code in enumerate(language_codes):
                if code == st.session_state.get("ui_language", ""):
                    selected_index = i

            selected_language_code = st.selectbox(
                "Language / 语言",
                options=language_codes,
                index=selected_index,
                format_func=lambda code: locales[code].get("Language", code),
                key="top_language_code_selector",
                label_visibility="collapsed",
                width=180,
            )
            if selected_language_code:
                previous_language = st.session_state.get("ui_language", "")
                if selected_language_code != previous_language:
                    logger.info(
                        "UI language changed by user: "
                        f"previous_language={previous_language or '<empty>'}, "
                        f"selected_language={selected_language_code}"
                    )
                    st.session_state["ui_language"] = selected_language_code
                    # 浏览器自动识别只影响当前会话；只有用户主动切换下拉框时才
                    # 写入 config.toml，后续新会话将优先使用该明确选择。
                    _set_runtime_config("ui", "language", selected_language_code)
                    _save_runtime_config()
                    # 切换语言后强制刷新，避免 selectbox 继续展示旧语言文案。
                    st.rerun()


support_locales = [
    "zh-CN",
    "zh-HK",
    "zh-TW",
    "de-DE",
    "en-US",
    "es-ES",
    "fr-FR",
    "it-IT",
    "ru-RU",
    "vi-VN",
    "th-TH",
    "tr-TR",
]


# -----------------------------------------------------------------------------
# 通用 UI 组件、资源缓存与日志
# -----------------------------------------------------------------------------


@st.cache_data(ttl=30, show_spinner=False)
def get_all_fonts():
    # 字体目录很少变化，但 Streamlit 每次控件交互都会 rerun 页面。短周期缓存
    # 可以避免连续重复 os.walk，同时保证新增字体后最多 30 秒即可被发现。
    return font_library.discover_font_choices(font_dir)


@st.cache_data(ttl=30, show_spinner=False)
def get_all_songs():
    # 背景音乐与字体使用相同的短周期策略，不做永久缓存，兼顾 rerun 性能和
    # 用户运行期间手动添加音乐文件的场景。
    songs = []
    for root, dirs, files in os.walk(song_dir):
        for file in files:
            if file.endswith(".mp3"):
                songs.append(file)
    return songs


def open_task_folder(task_id):
    try:
        # task_id 应始终是服务端生成的 UUID。这里先做格式校验，避免异常值
        # 通过路径拼接访问任务目录之外的位置，也避免后续打开目录时触发
        # 平台 shell 对特殊字符的解释。
        normalized_task_id = str(UUID(str(task_id)))
        tasks_root = os.path.abspath(os.path.join(root_dir, "storage", "tasks"))
        path = os.path.abspath(os.path.join(tasks_root, normalized_task_id))

        # 即使 UUID 校验通过，也再次确认最终路径仍在任务根目录内，避免
        # 未来调用方调整 task_id 来源时引入路径穿越风险。
        if not path.startswith(tasks_root + os.sep):
            logger.warning(f"invalid task folder path: {path}")
            return

        if os.path.isdir(path):
            task_actions.open_directory(path)
    except Exception as e:
        logger.exception(f"failed to open task folder: task_id={task_id}, error={e}")


@st.cache_resource
def init_log():
    # 基础日志 Handler 属于进程级资源，而不是页面会话状态。Streamlit 每次组件
    # 交互都会 rerun 页面脚本，代码热重载也可能让缓存失效。日志初始化只能
    # 精确替换终端 Handler，不能清空正在生成任务使用的 WebUI 临时 Handler。
    _lvl = "DEBUG"

    return configure_terminal_logger(
        sys.stdout,
        level=_lvl,
        colorize=True,
    )


init_log()


def tr_optional(key, fallback_language=""):
    loc = locales.get(st.session_state["ui_language"], {})
    value = loc.get("Translation", {}).get(key, "")
    if not value and fallback_language:
        fallback_loc = locales.get(fallback_language, {})
        value = fallback_loc.get("Translation", {}).get(key, "")
    return value if value else ""


def render_onboarding_tour():
    # 引导只覆盖三个稳定入口，不尝试控制 Dialog、Tabs 或业务表单。这样既能让
    # 新用户理解完整流程，也不会把引导状态与 Streamlit 的动态组件生命周期耦合。
    steps = [
        Tour.bind(
            "open_settings_dialog_button",
            title=tr("Onboarding Model Settings Title"),
            desc=tr("Onboarding Model Settings Description"),
            side="bottom",
            align="end",
        ),
        Tour.bind(
            "main_settings_grid",
            title=tr("Onboarding Creation Settings Title"),
            desc=tr("Onboarding Creation Settings Description"),
            side="top",
            align="center",
        ),
        Tour.bind(
            "generate_video_button",
            title=tr("Onboarding Generate Video Title"),
            desc=tr("Onboarding Generate Video Description"),
            side="top",
            align="center",
        ),
    ]

    # streamlit-tour 1.1.0 没有在 Python 构造参数中暴露导航文案，但底层
    # Driver.js 支持在每一步的 popover 配置中覆盖按钮文本。这里统一注入本地化
    # 文案，并对内容做 HTML 转义，因为组件会通过 innerHTML 渲染这些字段。
    previous_text = html.escape(tr("Onboarding Previous"))
    next_text = html.escape(tr("Onboarding Next"))
    done_text = html.escape(tr("Onboarding Done"))
    for index, step in enumerate(steps):
        step.popover["prevBtnText"] = f"&larr; {previous_text}"
        # Driver.js 会在合并单步配置时覆盖已经替换过变量的进度模板，因此直接
        # 写入当前步骤和总步骤数，避免页面显示未解析的 {{current}} 占位符。
        step.popover["progressText"] = f"{index + 1} / {len(steps)}"
        if index == len(steps) - 1:
            step.popover["doneBtnText"] = done_text
        else:
            step.popover["nextBtnText"] = f"{next_text} &rarr;"

    tour = Tour(
        steps=steps,
        key=ONBOARDING_TOUR_KEY,
        show_progress=True,
        animate=True,
        overlay_opacity=0.55,
        one_time_tour=True,
    )

    # 每个 Streamlit 会话只主动启动一次。是否已经完成则由组件通过浏览器
    # localStorage 判断，避免页面 rerun 或普通控件交互反复弹出引导。
    auto_start_key = f"{ONBOARDING_TOUR_KEY}-auto-started"
    if not st.session_state.get(auto_start_key, False):
        st.session_state[auto_start_key] = True
        tour.start()


def _render_generation_logs(task_id):
    """渲染后台任务日志快照，不从工作线程访问 Streamlit 会话状态。"""
    if config.ui.get("hide_log", False):
        return

    log_records = webui_task.get_task_logs(task_id)
    if not log_records:
        return

    st.code("\n".join(log_records))


def _render_generation_task_snapshot(task_id, task):
    """根据状态存储中的快照渲染进度、失败原因或最终成片。"""
    if not task:
        st.info(tr("Generating Video"))
        _render_generation_logs(task_id)
        return

    state = _normalize_task_state(task.get("state"))
    if state == const.TASK_STATE_PROCESSING and task.get("pause_requested"):
        state = const.TASK_STATE_PAUSE_REQUESTED
    progress = max(0, min(100, int(task.get("progress", 0) or 0)))
    if "_task_alignment_status" in globals():
        alignment_label, alignment_mode, timeline_path = _task_alignment_status(
            task_id, task
        )
    else:
        alignment_label, alignment_mode, timeline_path = "", "", ""
    if alignment_label:
        st.caption(f"字幕与口播：{alignment_label}")
    if state == const.TASK_STATE_PROCESSING:
        st.info(tr("Generating Video"))
        st.progress(
            progress,
            text=f"{tr('Task Progress')}: {_task_progress_text(task)}",
        )
        _render_task_control_action(
            task_id, task, key_prefix="current", compact=False
        )
        _render_generation_logs(task_id)
        return

    if state == const.TASK_STATE_PAUSE_REQUESTED:
        st.info(tr("Task Pausing"))
        st.progress(progress, text=f"{tr('Task Progress')}: {_task_progress_text(task)}")
        _render_task_control_action(task_id, task, key_prefix="current")
        _render_generation_logs(task_id)
        return

    if state == const.TASK_STATE_PAUSED:
        st.info(tr("Task Status Paused"))
        st.progress(progress, text=f"{tr('Task Progress')}: {_task_progress_text(task)}")
        if task.get("resume_error"):
            st.warning(str(task["resume_error"]))
        _render_task_control_action(task_id, task, key_prefix="current")
        _render_task_regenerate_action(task_id, key_prefix="current")
        _render_generation_logs(task_id)
        return

    if state == const.TASK_STATE_ALIGNMENT_REQUIRED:
        st.warning(
            "字幕待对齐：系统没有拿到足够可靠的语音时间点，已保留配音和字幕，"
            "不会继续生成可能在中段错位的成片。"
        )
        st.progress(progress, text=f"{tr('Task Progress')}: {_task_progress_text(task)}")
        action_cols = st.columns(2)
        if action_cols[0].button(
            "仅重试估算片段",
            key=f"retry_alignment_{task_id}",
            use_container_width=True,
        ):
            try:
                webui_task.resume_generation(
                    task_id, retry_estimated_alignment=True
                )
                st.rerun(scope="app")
            except ValueError as exc:
                st.error(str(exc))
        confirm_estimated = st.checkbox(
            "我确认使用快速估算继续（中段字幕可能有偏差）",
            key=f"confirm_estimated_timeline_{task_id}",
        )
        if action_cols[1].button(
            "使用快速估算继续",
            key=f"continue_estimated_timeline_{task_id}",
            disabled=not confirm_estimated,
            use_container_width=True,
        ):
            try:
                _continue_with_estimated_timeline(task_id)
                st.rerun(scope="app")
            except (FileNotFoundError, OSError, ValueError) as exc:
                st.error(str(exc))
        _render_task_regenerate_action(task_id, key_prefix="current")
        _render_generation_logs(task_id)
        return

    if state == const.TASK_STATE_GENERATION_BLOCKED:
        requested_mode = str(task.get("generation_mode_requested") or "balanced")
        actual_mode = task.get("generation_mode_actual")
        encoder = task.get("generation_encoder_actual")
        reason = str(task.get("generation_block_reason") or "unknown")
        st.warning(
            "均衡模式已在编码前停止，没有自动切换兼容模式。"
            f"选择模式：{requested_mode}；实际模式：{actual_mode or '尚未开始'}；"
            f"编码器：{encoder or '尚未选择'}；阻断原因：{reason}。"
        )
        st.progress(progress, text=f"{tr('Task Progress')}: {_task_progress_text(task)}")
        action_cols = st.columns(2)
        if action_cols[0].button(
            "重试均衡检查",
            key=f"retry_balanced_mode_{task_id}",
            use_container_width=True,
        ):
            try:
                webui_task.resume_generation(task_id, requested_mode="balanced")
                st.rerun(scope="app")
            except ValueError as exc:
                st.error(str(exc))
        confirm_compatibility = st.checkbox(
            "我确认本次任务改用兼容模式",
            key=f"confirm_compatibility_mode_{task_id}",
        )
        if action_cols[1].button(
            "确认改用兼容模式",
            key=f"switch_compatibility_mode_{task_id}",
            disabled=not confirm_compatibility,
            use_container_width=True,
        ):
            try:
                webui_task.resume_generation(
                    task_id,
                    requested_mode="compatibility",
                    confirm_mode_change=True,
                )
                st.rerun(scope="app")
            except ValueError as exc:
                st.error(str(exc))
        _render_generation_logs(task_id)
        return

    if state == const.TASK_STATE_FAILED:
        error = str(task.get("error") or "").strip()
        message = tr("Video Generation Failed")
        st.error(f"{message}: {error}" if error else message)
        if task.get("resume_error"):
            st.warning(str(task["resume_error"]))
        _render_task_control_action(task_id, task, key_prefix="current")
        _render_task_regenerate_action(task_id, key_prefix="current")
        _render_generation_logs(task_id)
        return

    video_files = task.get("videos") or []
    if state != const.TASK_STATE_COMPLETE or not video_files:
        st.error(tr("Video Generation Failed"))
        _render_task_regenerate_action(task_id, key_prefix="current")
        _render_generation_logs(task_id)
        return

    st.success(tr("Video Generation Completed"))
    preview_start_time = 0.0
    if alignment_mode == "precise" and timeline_path:
        preview_points = preview_service.load_timeline_preview_points(timeline_path)
        if preview_points:
            selected_point = st.selectbox(
                "对齐预览位置",
                preview_points,
                format_func=lambda item: {
                    "start": "开头",
                    "middle": "中段",
                    "end": "结尾",
                }.get(item["position"], item["position"])
                + f" · {item['title']} · {item['timestamp']:.1f} 秒",
                key=f"alignment_preview_point_{task_id}",
            )
            preview_start_time = selected_point["timestamp"]
    for warning in task.get("warnings") or []:
        if isinstance(warning, Mapping) and warning.get("code") == "sonilo_bgm_failed":
            st.warning(
                tr("Sonilo BGM Fallback Warning").format(
                    index=warning.get("video_index", "")
                )
            )
        elif (
            isinstance(warning, Mapping)
            and warning.get("code") == "elevenlabs_bgm_failed"
        ):
            st.warning(
                tr("ElevenLabs BGM Fallback Warning").format(
                    index=warning.get("video_index", "")
                )
            )
        else:
            st.warning(str(warning))

    try:
        player_cols = st.columns(len(video_files) * 2 + 1)
        for i, url in enumerate(video_files):
            with player_cols[i * 2 + 1]:
                if preview_start_time > 0:
                    st.video(url, start_time=preview_start_time)
                else:
                    st.video(url)
                if not os.path.isfile(url):
                    logger.warning(
                        f"generated video is unavailable for download: "
                        f"task_id={task_id}, video_file={url}"
                    )
                    continue

                download_label = tr("Download Video")
                if len(video_files) > 1:
                    download_label = f"{download_label} {i + 1}"
                download_name = _build_video_download_name(
                    task.get("video_subject"),
                    i + 1,
                    len(video_files),
                )
                with open(url, "rb") as video_file:
                    st.download_button(
                        download_label,
                        data=video_file,
                        file_name=download_name,
                        mime=mimetypes.guess_type(url)[0] or "video/mp4",
                        key=f"download_generated_video_{task_id}_{i}",
                        icon=":material/download:",
                        on_click="ignore",
                        use_container_width=True,
                    )
    except Exception as exc:
        logger.exception(
            f"failed to render generated video preview: task_id={task_id}, "
            f"video_files={video_files}, error={exc}"
        )

    _render_task_regenerate_action(task_id, key_prefix="current")
    _render_generation_logs(task_id)
    if st.session_state.get("handled_generation_task_id") != task_id:
        # Fragment 可能重复渲染同一个完成任务。无论是否开启自动打开目录，
        # 每个任务都只处理一次完成事件，避免重复弹出资源管理器或重复写入日志。
        st.session_state["handled_generation_task_id"] = task_id
        if config.ui.get("open_task_folder_on_completion", True):
            open_task_folder(task_id)
        logger.info(f"{tr('Video Generation Completed')}: task_id={task_id}")


@st.fragment(run_every=webui_task.TASK_LOG_REFRESH_INTERVAL_SECONDS)
def _render_running_generation_task(task_id):
    """只在任务运行期间轮询；结束后切回静态结果，停止不必要的定时刷新。"""
    try:
        task = sm.state.get_task(task_id)
    except Exception as exc:
        logger.exception(
            f"failed to query WebUI generation task: task_id={task_id}, error={exc}"
        )
        st.error(tr("Video Generation Failed"))
        return

    state = _normalize_task_state((task or {}).get("state"))
    if state in {
        const.TASK_STATE_COMPLETE,
        const.TASK_STATE_FAILED,
        const.TASK_STATE_PAUSED,
        const.TASK_STATE_ALIGNMENT_REQUIRED,
        const.TASK_STATE_GENERATION_BLOCKED,
    }:
        _remove_active_generation_task(task_id)
        # 完整页面脚本现在没有耗时生成逻辑，可以安全 rerun 并把结果改为静态
        # 渲染。这样任务结束后不会让浏览器永久保留一个两秒轮询的 Fragment。
        st.rerun(scope="app")

    _render_generation_task_snapshot(task_id, task)


def _render_current_generation_task():
    """在生成按钮下方恢复当前页面最近提交任务的可查询 UI。"""
    task_id = st.session_state.get("current_generation_task_id", "")
    if not task_id:
        return

    try:
        task = sm.state.get_task(task_id)
    except Exception as exc:
        logger.exception(
            f"failed to query current WebUI task: task_id={task_id}, error={exc}"
        )
        st.error(tr("Video Generation Failed"))
        return

    state = _normalize_task_state((task or {}).get("state"))
    if state in {
        const.TASK_STATE_COMPLETE,
        const.TASK_STATE_FAILED,
        const.TASK_STATE_PAUSED,
        const.TASK_STATE_ALIGNMENT_REQUIRED,
        const.TASK_STATE_GENERATION_BLOCKED,
    }:
        _remove_active_generation_task(task_id)
        _render_generation_task_snapshot(task_id, task)
        return

    _render_running_generation_task(task_id)


def get_llm_provider_tips(provider_id, **kwargs):
    # LLM provider 说明文案统一使用 `llm_provider_tips.<provider_id>` 规则。
    # 这样新增 provider 时只需要在 locale 中补文案；没有文案时不展示提示块，
    # 避免 Main.py 里继续堆叠大量中英文硬编码说明。
    provider = get_llm_provider(provider_id)
    if provider is None:
        return ""

    # Provider 配置说明目前统一维护中文和英文两套规范模板；其它界面语言
    # 统一使用英文，避免在 locale 中复制英文后长期不同步。后续某个语种完成
    # 全量翻译后，再将它加入这里的独立维护范围。
    ui_language = st.session_state.get("ui_language", "en")
    tips_language = ui_language if ui_language in {"zh", "en"} else "en"
    tips = (
        locales.get(tips_language, {}).get("Translation", {}).get(provider.tips_key, "")
    )
    if not tips:
        return tips

    service_endpoint = provider.preferred_service_endpoint(
        prefer_international=tips_language == "en"
    )
    api_key_url = (
        service_endpoint.api_key_url
        if service_endpoint
        else provider.effective_api_key_url()
    )
    format_context = {
        "api_key_url": api_key_url,
        "default_model": provider.default_model,
        "default_base_url": (
            service_endpoint.base_url
            if service_endpoint
            else provider.effective_default_base_url
        ),
        "model_docs_url": service_endpoint.model_docs_url if service_endpoint else "",
        **{
            f"default_{field.config_suffix}": field.default_value
            for field in provider.extra_fields
        },
        **kwargs,
    }
    try:
        return tips.format(**format_context)
    except Exception as e:
        logger.warning(f"format llm provider tips failed: {provider_id}, {e}")
        return tips


def format_llm_connection_error(provider_id, base_url, error):
    """为可明确定位的鉴权错误补充配置检查建议，同时保留原始响应。"""
    error_text = str(error or "").strip()
    normalized_error = error_text.lower()
    authentication_markers = (
        "401",
        "authentication",
        "invalid api key",
        "invalid_api_key",
        "unauthorized",
    )
    provider = get_llm_provider(provider_id)
    if provider is None or not provider.service_endpoints or not any(
        marker in normalized_error for marker in authentication_markers
    ):
        return error_text

    message = tr_optional(
        provider.authentication_error_key,
        fallback_language="en",
    )
    if not message:
        return error_text
    return message.format(base_url=base_url or "-", error=error_text)


def get_llm_provider_label(provider):
    return tr_optional(provider.label_key) or provider.default_label


def get_tts_provider_tips(provider_id):
    # TTS 配置说明与 LLM Provider 采用相同维护策略：只维护中英文，
    # 其它界面语言统一回退英文，避免复制后长期不同步。
    ui_language = st.session_state.get("ui_language", "en")
    tips_language = ui_language if ui_language in {"zh", "en"} else "en"
    return (
        locales.get(tips_language, {})
        .get("Translation", {})
        .get(f"tts_provider_tips.{provider_id}", "")
    )


def localized_widget_key(name, *parts):
    # 部分 Streamlit selectbox 使用稳定 key 记住选择状态，但展示文本来自 locale。
    # 语言切换时把语言也放进 key，可以强制重建控件，避免选中项仍显示旧语言。
    language = st.session_state.get("ui_language", config.ui.get("language", ""))
    suffix_parts = [name, language, *[str(part) for part in parts if part]]
    return "_".join(suffix_parts)


def stable_selectbox(label, options, default_value, key, format_func=None, **kwargs):
    # Streamlit 1.59 对 selectbox 的状态复用更敏感：如果控件没有固定 key，
    # 或者真实选项只是一组临时下标，页面 rerun 后容易被重新计算的 index 覆盖，
    # 表现为用户第一次选择不生效、需要再选一次。这个 helper 统一用稳定业务值
    # 作为真实选项，并在 session_state 里保存该值；展示文案只通过 format_func
    # 转换，避免翻译文案、选项顺序或上游配置变化影响选择状态。
    options = list(options)
    if not options:
        raise ValueError(f"selectbox options cannot be empty: {key}")

    if default_value not in options:
        default_value = options[0]

    widget_key = localized_widget_key(key)
    selected_value = st.session_state.get(widget_key)
    accepts_custom_value = bool(kwargs.get("accept_new_options"))
    has_valid_custom_value = (
        accepts_custom_value
        and isinstance(selected_value, str)
        and bool(selected_value.strip())
    )
    if selected_value not in options and not has_valid_custom_value:
        # 如果上游选项发生变化（例如切换 TTS provider 后声音列表变了），
        # 旧值已经不合法。控件创建前直接初始化 session_state，之后只让 key
        # 管理状态，不再同时传入 index。这样可以避免 Streamlit 在 rerun 时
        # 用重新计算的 index 覆盖用户刚选择的值，导致第一次选择不生效。
        st.session_state[widget_key] = default_value

    if format_func is None:
        format_func = str

    return st.selectbox(
        label,
        options=options,
        format_func=format_func,
        key=widget_key,
        **kwargs,
    )


# Streamlit 原生 selectbox 暂不支持 HTML optgroup。这里使用 1.59 自带的
# Components v2 封装原生 <select>/<optgroup>，无需引入前端依赖，同时保留浏览器
# 原生的键盘导航、无障碍语义和移动端选择体验。组件只传递固定业务值和翻译文本，
# 不接收任意 HTML，从边界上避免配置内容进入 innerHTML。
_GROUPED_SELECT_COMPONENT = st.components.v2.component(
    "mpt_grouped_select",
    html="""
        <div class="mpt-grouped-select">
            <div class="mpt-grouped-select__label-row">
                <label class="mpt-grouped-select__label"></label>
                <button class="mpt-grouped-select__settings" type="button"></button>
            </div>
            <div class="mpt-grouped-select__control">
                <select></select>
            </div>
        </div>
    """,
    css="""
        .mpt-grouped-select {
            width: 100%;
            color: var(--st-text-color);
            font-family: var(--st-font);
        }

        .mpt-grouped-select__label-row {
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            gap: 0.45rem;
            margin-bottom: 0.35rem;
        }

        .mpt-grouped-select__label {
            font-size: 0.875rem;
            line-height: 1.25rem;
        }

        .mpt-grouped-select__settings {
            padding: 0;
            border: 0;
            background: transparent;
            color: var(--st-link-color);
            font: inherit;
            font-size: 0.8rem;
            line-height: 1.25rem;
            cursor: pointer;
        }

        .mpt-grouped-select__settings:hover {
            text-decoration: underline;
            text-underline-offset: 0.15rem;
        }

        .mpt-grouped-select__settings:focus-visible {
            border-radius: 0.2rem;
            outline: 2px solid var(--st-primary-color);
            outline-offset: 2px;
        }

        .mpt-grouped-select__control {
            position: relative;
        }

        .mpt-grouped-select__control::after {
            position: absolute;
            top: 50%;
            right: 1rem;
            width: 0.55rem;
            height: 0.55rem;
            border-right: 2px solid currentColor;
            border-bottom: 2px solid currentColor;
            content: "";
            pointer-events: none;
            transform: translateY(-70%) rotate(45deg);
        }

        .mpt-grouped-select select {
            width: 100%;
            min-height: 2.5rem;
            padding: 0.45rem 2.75rem 0.45rem 0.75rem;
            border: 1px solid color-mix(in srgb, currentColor 20%, transparent);
            border-radius: 0.5rem;
            outline: none;
            appearance: none;
            background: var(--st-secondary-background-color);
            color: inherit;
            font: inherit;
            cursor: pointer;
        }

        .mpt-grouped-select select:hover {
            border-color: color-mix(in srgb, currentColor 36%, transparent);
        }

        .mpt-grouped-select select:focus-visible {
            border-color: var(--st-primary-color);
            box-shadow: 0 0 0 1px var(--st-primary-color);
        }
    """,
    js="""
        export default function(component) {
            const { data, parentElement, setTriggerValue } = component;
            const label = parentElement.querySelector("label");
            const settings = parentElement.querySelector(".mpt-grouped-select__settings");
            const select = parentElement.querySelector("select");

            label.textContent = data.label;
            settings.textContent = data.settingsLabel;
            settings.hidden = !data.settingsLabel;
            select.id = data.controlId;
            label.htmlFor = data.controlId;
            select.setAttribute("aria-label", data.label);
            select.replaceChildren();

            for (const groupData of data.groups) {
                const group = document.createElement("optgroup");
                group.label = groupData.label;
                for (const optionData of groupData.options) {
                    const option = document.createElement("option");
                    option.value = optionData.value;
                    option.textContent = optionData.label;
                    group.appendChild(option);
                }
                select.appendChild(group);
            }

            select.value = data.value;
            const handleChange = () => {
                setTriggerValue("selected", select.value);
            };
            const handleSettings = () => {
                setTriggerValue("settings", true);
            };
            select.addEventListener("change", handleChange);
            settings.addEventListener("click", handleSettings);

            return () => {
                select.removeEventListener("change", handleChange);
                settings.removeEventListener("click", handleSettings);
            };
        }
    """,
)


def grouped_selectbox(
    label,
    groups,
    default_value,
    key,
    format_func=None,
    settings_label="",
    on_settings=None,
):
    """渲染带不可选分组标题的单个下拉框，并返回稳定业务值。"""
    if format_func is None:
        format_func = str

    normalized_groups = []
    valid_values = []
    for group_label, options in groups:
        normalized_options = []
        for option in options:
            valid_values.append(option)
            normalized_options.append(
                {"value": option, "label": str(format_func(option))}
            )
        if normalized_options:
            normalized_groups.append(
                {"label": str(group_label), "options": normalized_options}
            )

    if not valid_values:
        raise ValueError(f"grouped selectbox options cannot be empty: {key}")
    if len(set(valid_values)) != len(valid_values):
        raise ValueError(f"grouped selectbox options must be unique: {key}")
    if default_value not in valid_values:
        default_value = valid_values[0]

    # 业务选择保存在与旧 selectbox 相同的 session key 中，设置预设恢复和
    # 语言切换逻辑无需分叉；组件自身使用独立 key，避免与业务状态冲突。
    widget_key = localized_widget_key(key)
    if widget_key not in st.session_state:
        st.session_state[widget_key] = default_value
    selected_value = st.session_state[widget_key]
    if selected_value not in valid_values:
        selected_value = default_value
        st.session_state[widget_key] = selected_value

    result = _GROUPED_SELECT_COMPONENT(
        key=f"{widget_key}_component",
        data={
            "label": label,
            "settingsLabel": settings_label,
            # 显式关联可见 label 与原生 select。组件 key 由固定业务名称和
            # 语言代码组成，在页面内唯一，既方便鼠标点击标签聚焦控件，
            # 也不会引入随机 ID 导致每次 rerun 都重建前端状态。
            "controlId": f"{widget_key}_control",
            "value": selected_value,
            "groups": normalized_groups,
        },
        on_selected_change=lambda: None,
        on_settings_change=on_settings or (lambda: None),
    )
    changed_value = getattr(result, "selected", None)
    if changed_value in valid_values and changed_value != selected_value:
        st.session_state[widget_key] = changed_value
        # Components v2 在当前脚本轮次返回事件时，本轮传给前端的 data 仍是
        # 事件发生前的旧值。立即自动 rerun，让组件和依赖 video_source 的控件
        # 同时收到新值；否则下拉框会被旧 data 短暂覆盖，用户只能再选一次。
        st.rerun()

    return selected_value


def sync_script_order_concat_mode():
    """在文案顺序匹配开启时固定使用顺序拼接，并在关闭后恢复原选择。"""
    widget_key = localized_widget_key("video_concat_mode_select")
    previous_key = "video_concat_mode_before_script_order_match"
    match_script_order = bool(st.session_state.get("match_materials_to_script", False))

    if match_script_order:
        current_mode = st.session_state.get(widget_key, VideoConcatMode.random.value)
        if current_mode != VideoConcatMode.sequential.value:
            st.session_state[previous_key] = current_mode
        st.session_state[widget_key] = VideoConcatMode.sequential.value
        return

    previous_mode = st.session_state.pop(previous_key, None)
    if previous_mode in {
        VideoConcatMode.sequential.value,
        VideoConcatMode.random.value,
    }:
        st.session_state[widget_key] = previous_mode


def reset_script_system_prompt():
    """将高级脚本设置中的系统提示词恢复为当前版本的默认内容。"""
    st.session_state["custom_system_prompt"] = llm.DEFAULT_SCRIPT_SYSTEM_PROMPT


def reset_subtitle_settings():
    """恢复 WebUI 字幕控件和持久化配置中的默认值。"""
    defaults = DEFAULT_SUBTITLE_SETTINGS
    st.session_state["subtitle_enabled_checkbox"] = defaults["subtitle_enabled"]
    _set_stable_widget_value("font_name_select", defaults["font_name"])
    _set_stable_widget_value("subtitle_position_select", defaults["subtitle_position"])
    st.session_state["custom_position_input"] = float(defaults["custom_position"])
    st.session_state["font_color_picker"] = defaults["text_fore_color"]
    st.session_state["font_size_slider"] = defaults["font_size"]
    st.session_state["stroke_color_picker"] = defaults["stroke_color"]
    st.session_state["stroke_width_slider"] = defaults["stroke_width"]
    st.session_state["subtitle_background_enabled_checkbox"] = defaults[
        "subtitle_background_enabled"
    ]
    st.session_state["subtitle_background_color_picker"] = defaults[
        "subtitle_background_color"
    ]
    st.session_state["rounded_subtitle_background_checkbox"] = defaults[
        "rounded_subtitle_background"
    ]

    # 同步会持久化的 UI 选项，确保恢复后刷新页面仍保持默认设置。
    for key in (
        "subtitle_enabled",
        "font_name",
        "subtitle_position",
        "custom_position",
        "text_fore_color",
        "font_size",
        "stroke_color",
        "stroke_width",
        "subtitle_background_enabled",
        "subtitle_background_color",
        "rounded_subtitle_background",
    ):
        _set_runtime_config("ui", key, defaults[key])


@st.dialog(tr("Final Prompt Preview"), width="large")
def render_script_prompt_preview(prompt):
    """展示将要发送给大模型的完整脚本生成提示词。"""
    st.code(prompt, language="markdown", wrap_lines=True)


def stable_segmented_control(
    label, options, default_value, key, format_func=None, **kwargs
):
    """使用稳定业务值创建单选分段控件，避免语言切换后状态被展示文案覆盖。"""
    options = list(options)
    if not options:
        raise ValueError(f"segmented control options cannot be empty: {key}")

    if default_value not in options:
        default_value = options[0]

    widget_key = localized_widget_key(key)
    if st.session_state.get(widget_key) not in options:
        st.session_state[widget_key] = default_value

    return st.segmented_control(
        label,
        options=options,
        selection_mode="single",
        required=True,
        format_func=format_func or str,
        key=widget_key,
        **kwargs,
    )


@st.cache_data(ttl=300, show_spinner=False)
def get_groq_model_ids(api_key: str, base_url: str) -> list[str]:
    if not api_key:
        return []

    normalized_base_url = (
        (base_url or "https://api.groq.com/openai/v1").strip().rstrip("/")
    )
    models_url = f"{normalized_base_url}/models"

    try:
        response = requests.get(
            models_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data", [])

        model_ids = []
        for item in data:
            if isinstance(item, dict):
                model_id = item.get("id")
                if isinstance(model_id, str) and model_id.strip():
                    model_ids.append(model_id.strip())

        return sorted(set(model_ids))
    except Exception as e:
        logger.warning(f"failed to fetch groq models: {e}")
        return []


def _get_material_api_keys(config_key):
    """将配置中的素材 API Key 统一转换为 WebUI 可编辑字符串。"""
    api_keys = config.app.get(config_key, [])
    if isinstance(api_keys, str):
        api_keys = [api_keys]
    return ", ".join(api_keys)


def _save_material_api_keys(config_key, value):
    """保存逗号分隔的素材 API Key；空输入不覆盖已保存密钥。"""
    normalized_value = value.replace(" ", "")
    if not normalized_value:
        return
    _set_runtime_config(
        "app",
        config_key,
        normalized_value.split(",") if normalized_value else [],
    )


def _format_file_size(size_bytes):
    """将字节数格式化为适合设置页展示的紧凑容量文本。"""
    size = float(max(0, size_bytes))
    units = ("B", "KB", "MB", "GB", "TB")
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.2f} {unit}"
        size /= 1024
    return f"{size_bytes} B"


def _choose_storage_directory():
    """Open the native Windows picker when a desktop is available."""
    if not sys.platform.startswith("win"):
        return ""
    try:
        import tkinter
        from tkinter import filedialog

        root = tkinter.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            return filedialog.askdirectory(
                title="选择 money 数据目录",
                initialdir=str(storage_roots.current_root()),
            )
        finally:
            root.destroy()
    except Exception as exc:
        logger.debug(f"native storage directory picker unavailable: {exc}")
        return ""


def _render_storage_location_settings(panel):
    with panel:
        st.subheader("数据存储位置")
        st.caption("更换目录只影响之后新建的任务；旧任务不会搬家，仍会保留在任务管理中。")
        current = storage_roots.current_root()
        pending_path = st.session_state.pop("pending_data_root_path", None)
        if pending_path:
            st.session_state["data_root_path"] = pending_path
        path_value = st.text_input(
            "新任务数据目录",
            value=str(current),
            key="data_root_path",
        )
        if st.button("选择文件夹", key="choose_data_root", use_container_width=True):
            selected = _choose_storage_directory()
            if selected:
                st.session_state["pending_data_root_path"] = selected
                st.rerun(scope="fragment")
        validation = storage_roots.validate_root(path_value)
        if validation.writable:
            st.caption(
                f"可用空间：{validation.free_bytes / (1024 ** 3):.2f} GB · "
                f"规范路径：{validation.path}"
            )
        else:
            st.error(f"目录不可用：{validation.error}")
        active = batch_pipeline.active_batch_count() + _count_processing_tasks(
            _collect_task_summaries()
        )
        if active:
            st.warning(f"当前有 {active} 个批次正在执行，完成或暂停后才能切换目录。")
        if st.button(
            "保存数据目录",
            key="save_data_root",
            type="primary",
            use_container_width=True,
            disabled=active > 0 or not validation.writable,
        ):
            try:
                changed = storage_roots.set_current_root(
                    validation.path, active_batch_count=active
                )
            except (storage_roots.StorageRootError, OSError) as exc:
                st.error(f"保存失败：{exc}")
            else:
                st.success(f"新任务将保存到：{changed.path}")

        historical = [
            item for item in storage_roots.configured_roots() if not item.current
        ]
        if historical:
            with st.expander("历史数据目录", expanded=False):
                for item in historical:
                    state = "可用" if item.available else "暂不可用"
                    st.caption(f"{item.path} · {state}")
        auto_clean = st.checkbox(
            "成片成功后自动清理素材和中间文件",
            value=bool(config.app.get("auto_clean_completed_tasks", False)),
            key="auto_clean_completed_tasks",
            help="仅在最终成片通过校验后执行；会保留成片、任务配置、匹配结果和历史记录。",
        )
        _set_runtime_config("app", "auto_clean_completed_tasks", auto_clean)


def _render_storage_cleanup_settings(panel):
    with panel:
        st.subheader("空间占用")
        usage = task_cleanup.storage_usage(storage_roots.current_root())
        labels = {
            "task_reclaimable": "任务素材和中间文件",
            "finals": "最终成片",
            "video_cache": "视频缓存",
            "image_cache": "图片缓存",
            "material_search_cache": "素材搜索缓存",
            "vision_cache": "画面分析缓存",
            "temp": "临时文件",
        }
        st.dataframe(
            [
                {
                    "类别": labels.get(item.category, item.category),
                    "文件数": item.file_count,
                    "占用": _format_file_size(item.bytes),
                }
                for item in usage
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.caption("任务素材清理由任务管理中的批次或单任务入口执行，删除前会显示可释放空间。")


@st.cache_data(ttl=30, show_spinner=False)
def _get_video_cache_stats(max_age_days=None):
    """
    短周期缓存目录统计，避免设置弹窗内普通控件交互反复扫描大量文件。

    缓存键包含清理天数，因此切换范围只会为每个范围扫描一次；主动刷新或清理
    完成后会显式清空，最多 30 秒的缓存不会影响实际删除时的二次扫描。
    """
    return cache_manager.get_video_cache_stats(max_age_days=max_age_days)


def _render_cache_management_settings(panel):
    """渲染默认在线视频素材缓存的统计、预览和安全清理操作。"""
    with panel:
        cleanup_message = st.session_state.pop("video_cache_cleanup_message", None)
        if cleanup_message:
            message_type, message = cleanup_message
            if message_type == "success":
                st.success(message)
            else:
                st.warning(message)

        st.caption(tr("Video Cache Directory"))
        st.code(cache_manager.video_cache_dir(), language="text")

        total_stats = _get_video_cache_stats()
        metric_count, metric_size, metric_oldest = st.columns(3)
        metric_count.metric(tr("Cache File Count"), total_stats.file_count)
        metric_size.metric(
            tr("Cache Total Size"), _format_file_size(total_stats.total_size)
        )
        oldest_text = (
            datetime.fromtimestamp(total_stats.oldest_mtime).strftime("%Y-%m-%d")
            if total_stats.oldest_mtime is not None
            else "-"
        )
        metric_oldest.metric(tr("Oldest Cache Date"), oldest_text)

        st.caption(tr("Video Cache Management Help"))
        cleanup_options = (30, 7, 90, None)
        cleanup_labels = {
            30: tr("Cache Older Than 30 Days"),
            7: tr("Cache Older Than 7 Days"),
            90: tr("Cache Older Than 90 Days"),
            None: tr("All Video Cache"),
        }
        max_age_days = st.selectbox(
            tr("Cache Cleanup Range"),
            options=cleanup_options,
            format_func=lambda value: cleanup_labels[value],
            key="video_cache_cleanup_range",
        )
        cleanup_preview = _get_video_cache_stats(max_age_days=max_age_days)
        st.info(
            tr("Cache Cleanup Preview").format(
                count=cleanup_preview.file_count,
                size=_format_file_size(cleanup_preview.total_size),
            )
        )

        confirm_nonce = st.session_state.get("video_cache_cleanup_confirm_nonce", 0)
        confirmed = st.checkbox(
            tr("Confirm Cache Cleanup"),
            key=f"video_cache_cleanup_confirm_{confirm_nonce}",
        )
        refresh_col, open_col, cleanup_col = st.columns(3)
        if refresh_col.button(
            tr("Refresh Cache Stats"),
            key="refresh_video_cache_stats",
            use_container_width=True,
            icon=":material/refresh:",
        ):
            _get_video_cache_stats.clear()
            st.rerun(scope="fragment")

        if open_col.button(
            tr("Open Cache Directory"),
            key="open_video_cache_directory",
            use_container_width=True,
            icon=":material/folder_open:",
        ):
            webbrowser.open(Path(cache_manager.video_cache_dir()).as_uri())

        cleanup_disabled = not confirmed or cleanup_preview.file_count == 0
        if cleanup_col.button(
            tr("Clean Cache Now"),
            key="clean_video_cache_now",
            type="primary",
            disabled=cleanup_disabled,
            use_container_width=True,
            icon=":material/delete_sweep:",
        ):
            result = cache_manager.clean_video_cache(max_age_days=max_age_days)
            message_key = (
                "Cache Cleanup Completed With Failures"
                if result.failed_count
                else "Cache Cleanup Completed"
            )
            st.session_state["video_cache_cleanup_message"] = (
                "warning" if result.failed_count else "success",
                tr(message_key).format(
                    count=result.deleted_count,
                    size=_format_file_size(result.deleted_size),
                    failed=result.failed_count,
                ),
            )
            # Streamlit 不允许在控件实例化后修改同名 session_state。通过递增
            # nonce 让下一次 fragment rerun 创建未勾选的新控件，避免清理完成后
            # 危险确认状态被继续保留。
            st.session_state["video_cache_cleanup_confirm_nonce"] = confirm_nonce + 1
            _get_video_cache_stats.clear()
            st.rerun(scope="fragment")


# -----------------------------------------------------------------------------
# 设置预设导出导入与密钥备份
# -----------------------------------------------------------------------------


def _is_credential_config_key(key):
    """判断一个配置项名称是否表示凭据。"""
    return str(key).endswith(CREDENTIAL_KEY_SUFFIXES)


def _is_backup_config_key(section_name, key):
    """凭据本身及其配套配置项都属于密钥备份范围。"""
    if _is_credential_config_key(key):
        return True
    if key in CREDENTIAL_COMPANION_KEYS.get(section_name, ()):
        return True
    return key in NON_LLM_COMPANION_KEYS.get(section_name, ())


def _credential_widget_state_keys(section_name, key):
    """
    返回某个凭据配置项对应的全部 Streamlit 控件 key。

    密码输入框都带 key，Streamlit 中 session_state 的值优先于控件的 value
    参数。恢复备份后必须清除这些残留控件状态，否则页面会继续显示旧密钥，
    并在下一次 rerun 把旧值重新写回配置，让恢复看起来没有生效。多个面板
    共用同一个密钥时会各自持有控件状态，因此返回默认 key 和全部别名。
    """
    if section_name == "app":
        default_widget_key = f"{key}_input"
    else:
        default_widget_key = f"{section_name}_{key}_input"
    return (
        default_widget_key,
        *CREDENTIAL_WIDGET_STATE_ALIASES.get((section_name, key), ()),
    )


def _normalize_backup_value(value):
    """归一化备份值，丢弃空字符串和空列表，避免恢复时覆盖成空配置。"""
    if isinstance(value, list):
        items = [
            str(item).strip()
            for item in value
            if isinstance(item, (str, int, float)) and str(item).strip()
        ]
        return items or None
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        text = str(value).strip()
        return text or None
    return None


def _collect_key_backup(config_sections):
    """从运行期配置分区中收集所有已填写的密钥及其配套配置项。"""
    backup = {}
    for section_name, section in config_sections.items():
        if section_name in KEY_BACKUP_EXCLUDED_SECTIONS:
            continue
        entries = {}
        for key, value in section.items():
            if not _is_backup_config_key(section_name, key):
                continue
            normalized_value = _normalize_backup_value(value)
            if normalized_value is not None:
                entries[key] = normalized_value
        if entries:
            backup[section_name] = entries
    return backup


def _count_backup_keys(backup):
    """统计备份中的配置项数量，用于界面提示和禁用空导出。"""
    return sum(len(entries) for entries in backup.values())


def _build_key_backup_payload(config_sections, app_version):
    """构造密钥备份文件内容。"""
    return {
        "schema": KEY_BACKUP_SCHEMA,
        "version": KEY_BACKUP_VERSION,
        "app_version": str(app_version),
        "keys": _collect_key_backup(config_sections),
    }


def _load_transfer_payload(raw_bytes, schema, version):
    """
    解析导出文件，并校验它确实来自本功能的同一版本。

    用户可能上传任意 JSON。这里只接受声明了正确 schema 和版本的文件，让错误
    提示停留在导入入口，而不是把无法识别的内容写进配置或控件状态。
    Windows 编辑器可能保存带 BOM 的 JSON，因此按 utf-8-sig 解码。
    """
    payload = json.loads(raw_bytes.decode("utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("exported file must contain a JSON object")
    if payload.get("schema") != schema:
        raise ValueError(f"unexpected schema: {payload.get('schema')!r}")
    if payload.get("version") != version:
        raise ValueError(f"unsupported version: {payload.get('version')!r}")
    return payload


def _parse_key_backup(raw_bytes, config_sections):
    """
    解析密钥备份文件，只保留当前版本认识的分区和配置项。

    备份文件可以手工编辑，也可能来自更新的版本。未知分区或非密钥配置项一律
    忽略，避免通过导入功能改写与凭据无关的配置。
    """
    payload = _load_transfer_payload(raw_bytes, KEY_BACKUP_SCHEMA, KEY_BACKUP_VERSION)
    keys = payload.get("keys")
    if not isinstance(keys, dict):
        raise ValueError("key backup file has no keys object")

    restored = {}
    for section_name, entries in keys.items():
        if section_name not in config_sections:
            continue
        if section_name in KEY_BACKUP_EXCLUDED_SECTIONS:
            continue
        if not isinstance(entries, dict):
            continue
        section_entries = {}
        for key, value in entries.items():
            if not _is_backup_config_key(section_name, key):
                continue
            normalized_value = _normalize_backup_value(value)
            if normalized_value is not None:
                section_entries[key] = normalized_value
        if section_entries:
            restored[section_name] = section_entries

    if not restored:
        raise ValueError("key backup file contains no restorable keys")
    return restored


def _build_settings_preset_payload(params, app_version):
    """构造生成参数预设文件内容。"""
    preset_params = generation_presets.project_preset_params(params)
    return {
        "schema": SETTINGS_PRESET_SCHEMA,
        "version": SETTINGS_PRESET_VERSION,
        "app_version": str(app_version),
        "params": preset_params,
    }


def _parse_settings_preset(raw_bytes):
    """
    解析预设文件并交给 VideoParams 校验。

    预设可以在其它机器上生成，也可能被手工编辑。统一走模型校验可以复用既有
    的取值范围约束，非法预设在导入时就被拒绝，而不是在生成任务时才失败。
    """
    payload = _load_transfer_payload(
        raw_bytes, SETTINGS_PRESET_SCHEMA, SETTINGS_PRESET_VERSION
    )
    preset_params = payload.get("params")
    if not isinstance(preset_params, dict):
        raise ValueError("settings preset file has no params object")

    return generation_presets.validate_preset_params(preset_params)


def _apply_key_backup(restored_keys):
    """把解析后的密钥写回运行期配置，并清除对应控件的残留状态。"""
    restored_count = 0
    for section_name, entries in restored_keys.items():
        for key, value in entries.items():
            _set_runtime_config(section_name, key, value)
            for widget_key in _credential_widget_state_keys(section_name, key):
                st.session_state.pop(widget_key, None)
            restored_count += 1
    # ElevenLabs 音色列表按密钥缓存，换用另一份备份后必须重新拉取。
    for cache_key in list(st.session_state.keys()):
        if str(cache_key).startswith("elevenlabs_voices_"):
            del st.session_state[cache_key]
    return restored_count


def _apply_pending_settings_preset():
    """在渲染任何控件之前应用已导入的预设。"""
    preset_params = st.session_state.pop("settings_preset_payload", None)
    if not preset_params:
        return False

    _apply_restored_params(preset_params)
    logger.info("applied imported settings preset")
    return True


def _render_settings_transfer(params):
    """渲染生成参数预设的导出与导入入口。"""
    with st.expander(tr("Settings Preset"), expanded=False):
        st.caption(tr("Settings Preset Help"))
        preset_payload = _build_settings_preset_payload(
            params.model_dump(mode="json"), config.project_version
        )
        st.download_button(
            tr("Export Settings"),
            data=json.dumps(preset_payload, ensure_ascii=False, indent=2).encode(
                "utf-8"
            ),
            file_name=SETTINGS_PRESET_FILE_NAME,
            mime="application/json",
            use_container_width=True,
            key="export_settings_preset_button",
            icon=":material/download:",
        )
        uploaded_preset = st.file_uploader(
            tr("Import Settings"),
            type=["json"],
            key="settings_preset_uploader",
        )
        if uploaded_preset is None:
            return
        # 上传的文件在之后每次 rerun 都会重新出现。记录已处理的文件标识，
        # 避免用户改完控件后被同一个预设反复覆盖。
        if st.session_state.get("settings_preset_file_id") == uploaded_preset.file_id:
            return

        st.session_state["settings_preset_file_id"] = uploaded_preset.file_id
        try:
            preset_params = _parse_settings_preset(uploaded_preset.getvalue())
        except Exception as e:
            logger.warning(f"failed to import settings preset: {e}")
            st.error(tr("Settings Preset Import Failed"))
            return

        st.session_state["settings_preset_payload"] = preset_params
        st.rerun()


def _render_key_backup_settings(panel):
    """渲染密钥备份的导出与恢复入口。"""
    with panel:
        backup_message = st.session_state.pop("key_backup_message", None)
        if backup_message:
            message_type, message = backup_message
            if message_type == "success":
                st.success(message)
            else:
                st.error(message)

        st.caption(tr("Key Backup Help"))
        st.warning(tr("Key Backup Warning"))

        backup_payload = _build_key_backup_payload(
            _RUNTIME_CONFIG_SECTIONS, config.project_version
        )
        backup_key_count = _count_backup_keys(backup_payload["keys"])
        st.caption(tr("Key Backup Summary").format(count=backup_key_count))
        st.download_button(
            tr("Export Keys"),
            data=json.dumps(backup_payload, ensure_ascii=False, indent=2).encode(
                "utf-8"
            ),
            file_name=KEY_BACKUP_FILE_NAME,
            mime="application/json",
            disabled=backup_key_count == 0,
            use_container_width=True,
            key="export_key_backup_button",
            icon=":material/download:",
        )

        uploaded_backup = st.file_uploader(
            tr("Import Keys"),
            type=["json"],
            key="key_backup_uploader",
        )
        if uploaded_backup is None:
            return
        if st.session_state.get("key_backup_file_id") == uploaded_backup.file_id:
            return

        st.session_state["key_backup_file_id"] = uploaded_backup.file_id
        try:
            restored_keys = _parse_key_backup(
                uploaded_backup.getvalue(), _RUNTIME_CONFIG_SECTIONS
            )
        except Exception as e:
            logger.warning(f"failed to import key backup: {e}")
            st.session_state["key_backup_message"] = (
                "error",
                tr("Key Restore Failed"),
            )
        else:
            restored_count = _apply_key_backup(restored_keys)
            _save_runtime_config()
            logger.info(f"restored keys from backup file: count={restored_count}")
            st.session_state["key_backup_message"] = (
                "success",
                tr("Keys Restored").format(count=restored_count),
            )
        # 主页面上的 TTS 密钥输入框也需要读取恢复后的配置，因此整页刷新。
        # 设置弹窗的打开状态保存在 session_state 中，刷新后会重新展开。
        st.rerun(scope="app")


# -----------------------------------------------------------------------------
# 设置与提示词弹窗
# -----------------------------------------------------------------------------


# 设置属于低频操作，使用中等尺寸 Dialog 避免长期占用主页面纵向空间，
# 同时控制阅读行宽，避免弹窗在宽屏设备上显得过于松散。
# Dialog 继承 fragment 行为，内部控件交互只重绘弹窗；函数末尾单独保存配置，
# 关闭时通过回调触发整页同步，确保生成流程读取最新 Provider 和界面设置。
@st.dialog(
    tr("Settings"),
    width="medium",
    on_dismiss=_dismiss_settings_dialog,
)
def _render_settings_dialog():
    with st.container():
        # 历史 hide_config 只用于隐藏旧基础设置面板。改为固定设置入口后，该值
        # 不再有用户可见意义，统一迁移为 false，避免旧配置影响后续版本。
        _set_runtime_config("app", "hide_config", False)
        settings_tab_labels = [
            tr("LLM Settings Tab"),
            tr("Material API Tab"),
            tr("Auto-Publish Settings"),
            tr("Interface Settings Tab"),
            tr("Key Backup Tab"),
            tr("Cache Management Tab"),
        ]
        settings_tab_targets = {
            "llm": tr("LLM Settings Tab"),
            "material": tr("Material API Tab"),
        }
        settings_tabs_key = localized_widget_key("settings_dialog_tabs")
        target_tab = st.session_state.pop("settings_dialog_target_tab", None)
        if target_tab in settings_tab_targets:
            # st.tabs 使用显示 label 作为状态值。入口按钮只保存稳定业务 ID，
            # 到这里再写入当前语言的 label，即可精确定位且兼容语言切换。
            st.session_state[settings_tabs_key] = settings_tab_targets[target_tab]

        (
            middle_config_panel,
            right_config_panel,
            publish_config_panel,
            left_config_panel,
            key_backup_panel,
            cache_config_panel,
        ) = st.tabs(
            settings_tab_labels,
            key=settings_tabs_key,
            on_change="rerun",
        )

        with publish_config_panel:
            st.write(tr("Automatically publish generated videos to social media using upload-post.com"))
            st.info(
                tr("Upload-Post Setup Guide").format(
                    api_keys_url=UPLOAD_POST_API_KEYS_URL,
                    manage_users_url=UPLOAD_POST_MANAGE_USERS_URL,
                )
            )

            is_enabled = config.app.get("upload_post_enabled", False)
            is_auto = config.app.get("upload_post_auto_upload", False)

            # 两个键各自独立:enabled 允许外部流程调用 Upload-Post,
            # auto_upload 才决定渲染完成后是否自动发布。合并成一个复选框会在
            # 两键不一致的配置下,仅打开设置对话框就把 enabled 改写为 False。
            upload_post_enabled = st.checkbox(
                tr("Enable Upload-Post Integration"),
                value=is_enabled,
                key="upload_post_enabled_checkbox"
            )
            if upload_post_enabled != is_enabled:
                _set_runtime_config("app", "upload_post_enabled", upload_post_enabled)

            upload_post_auto_upload = st.checkbox(
                tr("Enable Auto-Publish"),
                value=is_auto,
                key="upload_post_auto_upload_checkbox"
            )
            if upload_post_auto_upload != is_auto:
                _set_runtime_config("app", "upload_post_auto_upload", upload_post_auto_upload)

            upload_post_api_key = st.text_input(
                tr("Upload-Post API Key"),
                value=config.app.get("upload_post_api_key", ""),
                type="password",
                help=tr("Upload-Post API Key Help").format(
                    api_keys_url=UPLOAD_POST_API_KEYS_URL
                ),
                key="upload_post_api_key_input"
            )
            if upload_post_api_key != config.app.get("upload_post_api_key", ""):
                _set_runtime_config("app", "upload_post_api_key", upload_post_api_key)

            upload_post_username = st.text_input(
                tr("Upload-Post Profile Username"),
                value=config.app.get("upload_post_username", ""),
                help=tr("Upload-Post Profile Username Help").format(
                    manage_users_url=UPLOAD_POST_MANAGE_USERS_URL
                ),
                key="upload_post_username_input"
            )
            if upload_post_username != config.app.get("upload_post_username", ""):
                _set_runtime_config("app", "upload_post_username", upload_post_username)

            upload_post_platforms = st.multiselect(
                tr("Platforms"),
                options=["tiktok", "instagram", "youtube"],
                default=config.app.get("upload_post_platforms", ["tiktok", "instagram"]),
                help="Select platforms to publish to",
                key="upload_post_platforms_multiselect"
            )
            if upload_post_platforms != config.app.get("upload_post_platforms", ["tiktok", "instagram"]):
                _set_runtime_config("app", "upload_post_platforms", upload_post_platforms)

            if "youtube" in upload_post_platforms:
                yt_status_options = ["public", "private", "unlisted"]
                yt_saved = config.app.get("upload_post_youtube_privacy_status", "public")
                if yt_saved not in yt_status_options:
                    yt_saved = "public"
                upload_post_youtube_privacy_status = st.selectbox(
                    tr("YouTube Privacy Status"),
                    options=yt_status_options,
                    index=yt_status_options.index(yt_saved),
                    key="upload_post_youtube_privacy_status_selectbox"
                )
                if upload_post_youtube_privacy_status != config.app.get("upload_post_youtube_privacy_status", "public"):
                    _set_runtime_config("app", "upload_post_youtube_privacy_status", upload_post_youtube_privacy_status)

        # 左侧面板 - 日志设置
        with left_config_panel:
            hide_log = st.checkbox(
                tr("Hide Log"),
                value=config.ui.get("hide_log", False),
                key="hide_log_checkbox",
            )
            _set_runtime_config("ui", "hide_log", hide_log)

        _render_storage_location_settings(cache_config_panel)
        _render_storage_cleanup_settings(cache_config_panel)
        _render_cache_management_settings(cache_config_panel)
        # 密钥恢复会写回配置并清除密码控件状态，必须在下面渲染这些控件之前执行。
        _render_key_backup_settings(key_backup_panel)

        # 中间面板 - LLM 设置

        with middle_config_panel:
            # 下拉顺序、默认 label 和稳定 provider id 全部来自 Registry；locale
            # 只覆盖展示文案，不再让 Main.py 维护第二份 Provider 列表。
            llm_provider_ids = [
                provider.provider_id for provider in LLM_PROVIDER_REGISTRY
            ]
            llm_provider_labels = {
                provider.provider_id: get_llm_provider_label(provider)
                for provider in LLM_PROVIDER_REGISTRY
            }
            saved_llm_provider = config.app.get(
                "llm_provider", DEFAULT_LLM_PROVIDER_ID
            ).lower()
            if saved_llm_provider not in llm_provider_ids:
                saved_llm_provider = DEFAULT_LLM_PROVIDER_ID

            llm_provider = stable_selectbox(
                tr("LLM Provider"),
                options=llm_provider_ids,
                default_value=saved_llm_provider,
                key="llm_provider_select",
                format_func=lambda provider_id: llm_provider_labels[provider_id],
            )
            # 配置表单和 Provider 说明并排展示，减少长说明在窄列中的换行，
            # 同时充分利用基础设置面板的横向空间。
            llm_form_panel, llm_help_panel = st.columns(
                [0.9, 1.1],
                gap="large",
                vertical_alignment="top",
            )
            llm_helper = llm_help_panel.container()
            _set_runtime_config("app", "llm_provider", llm_provider)
            llm_provider_spec = get_llm_provider(llm_provider)
            if llm_provider_spec is None:
                # 正常情况下下拉选项全部来自 Registry，不会进入该分支；保留
                # 明确错误用于诊断损坏的 session state 或后续接入遗漏。
                raise RuntimeError(f"unsupported llm provider: {llm_provider}")

            llm_api_key = config.app.get(llm_provider_spec.config_key("api_key"), "")
            configured_llm_base_url = config.app.get(
                llm_provider_spec.config_key("base_url"), ""
            )
            llm_default_base_url = llm_provider_spec.effective_default_base_url
            llm_base_url = configured_llm_base_url or llm_default_base_url
            llm_model_name = llm_provider_spec.resolve_model_name(
                config.app.get(llm_provider_spec.config_key("model_name"), "")
            )

            provider_tip_context = {}
            selected_service_endpoint = None
            if llm_provider_spec.service_endpoints:
                # Kimi 等 Provider 的中国站和国际站使用不同账号体系。只让用户
                # 选择服务区域，再由 Registry 同步 API 申请入口和 Base URL，
                # 避免手工组合错误。已有空 Base URL 配置继续沿用中国站，只有
                # 尚未填写 Key 的全新配置才根据界面语言推荐对应入口。
                selected_service_endpoint = (
                    llm_provider_spec.select_service_endpoint(
                        configured_llm_base_url,
                        has_api_key=bool(str(llm_api_key).strip()),
                        prefer_international=(
                            st.session_state.get("ui_language", "en") != "zh"
                        ),
                    )
                )
                endpoint_options = [
                    endpoint.endpoint_id
                    for endpoint in llm_provider_spec.service_endpoints
                ] + [CUSTOM_LLM_ENDPOINT_ID]
                default_endpoint_id = (
                    selected_service_endpoint.endpoint_id
                    if selected_service_endpoint
                    else CUSTOM_LLM_ENDPOINT_ID
                )
                endpoint_labels = {
                    endpoint.endpoint_id: (
                        tr_optional(
                            llm_provider_spec.endpoint_label_key(endpoint.endpoint_id),
                            fallback_language="en",
                        )
                        or endpoint.default_label
                    )
                    for endpoint in llm_provider_spec.service_endpoints
                }
                endpoint_labels[CUSTOM_LLM_ENDPOINT_ID] = (
                    tr_optional("Custom API Endpoint", fallback_language="en")
                    or "Custom API Endpoint"
                )
                with llm_form_panel:
                    selected_endpoint_id = stable_selectbox(
                        tr_optional(
                            llm_provider_spec.endpoint_selector_label_key,
                            fallback_language="en",
                        )
                        or tr("API Platform"),
                        options=endpoint_options,
                        default_value=default_endpoint_id,
                        key=f"{llm_provider}_service_endpoint_select",
                        format_func=lambda endpoint_id: endpoint_labels[endpoint_id],
                        help=(
                            tr_optional(
                                llm_provider_spec.endpoint_selector_help_key,
                                fallback_language="en",
                            )
                            or None
                        ),
                    )
                selected_service_endpoint = next(
                    (
                        endpoint
                        for endpoint in llm_provider_spec.service_endpoints
                        if endpoint.endpoint_id == selected_endpoint_id
                    ),
                    None,
                )
                if selected_service_endpoint:
                    llm_base_url = selected_service_endpoint.base_url
                    provider_tip_context.update(
                        {
                            "api_key_url": selected_service_endpoint.api_key_url,
                            "default_base_url": selected_service_endpoint.base_url,
                            "model_docs_url": selected_service_endpoint.model_docs_url,
                        }
                    )
                else:
                    # 自定义模式只保留用户明确保存的地址，不将某个标准区域伪装
                    # 成自定义值。输入为空时配置不会持久化，下一次仍回到兼容默认。
                    llm_base_url = str(configured_llm_base_url or "").strip()

            if llm_provider == "ollama":
                llm_default_base_url = config.get_default_ollama_base_url()
                if not llm_base_url:
                    llm_base_url = llm_default_base_url
                docker_hint = ""
                if config.is_running_in_container():
                    docker_hint = tr_optional(
                        "llm_provider_tips.ollama.docker_hint",
                        fallback_language="en",
                    )
                provider_tip_context["docker_hint"] = docker_hint

            tips = get_llm_provider_tips(llm_provider, **provider_tip_context)
            if tips:
                with llm_helper:
                    st.info(tips)

            st_llm_api_key = llm_api_key
            if llm_provider_spec.show_api_key:
                st_llm_api_key = llm_form_panel.text_input(
                    tr("API Key"),
                    value=llm_api_key,
                    type="password",
                    key=f"{llm_provider}_api_key_input",
                )

            st_llm_base_url = llm_base_url
            if llm_provider_spec.show_base_url:
                st_llm_base_url = llm_form_panel.text_input(
                    tr("Base Url"),
                    value=llm_base_url,
                    key=(
                        f"{llm_provider}_base_url_"
                        f"{selected_service_endpoint.endpoint_id}_input"
                        if selected_service_endpoint
                        else f"{llm_provider}_base_url_custom_input"
                    ),
                    disabled=selected_service_endpoint is not None,
                )
            st_llm_model_name = ""
            if llm_provider == "groq":
                effective_api_key = st_llm_api_key or llm_api_key
                effective_base_url = st_llm_base_url or llm_base_url
                groq_models = get_groq_model_ids(
                    api_key=effective_api_key,
                    base_url=effective_base_url,
                )

                if groq_models:
                    selected_index = 0
                    if llm_model_name in groq_models:
                        selected_index = groq_models.index(llm_model_name)

                    st_llm_model_name = llm_form_panel.selectbox(
                        tr("Model Name"),
                        options=groq_models,
                        index=selected_index,
                        key="groq_model_name_select",
                    )
                else:
                    st_llm_model_name = llm_form_panel.text_input(
                        tr("Model Name"),
                        value=llm_model_name,
                        key="groq_model_name_input",
                    )
                    if effective_api_key:
                        llm_form_panel.caption(tr("Groq Model List Load Failed"))
                    else:
                        llm_form_panel.caption(
                            tr("Groq API Key Required for Model List")
                        )
            else:
                st_llm_model_name = llm_form_panel.text_input(
                    tr("Model Name"),
                    value=llm_model_name,
                    key=f"{llm_provider}_model_name_input",
                )
            # 输入框展示 Registry 默认值，但配置只保存真实的用户覆盖值。
            # 这样默认模型、Base URL 更新后，未自定义的用户能够自动跟随。
            _set_runtime_config(
                "app",
                llm_provider_spec.config_key("api_key"),
                st_llm_api_key,
            )
            _set_runtime_config(
                "app",
                llm_provider_spec.config_key("base_url"),
                normalize_provider_override(
                    st_llm_base_url,
                    llm_default_base_url,
                ),
            )
            _set_runtime_config(
                "app",
                llm_provider_spec.config_key("model_name"),
                normalize_provider_override(
                    st_llm_model_name,
                    llm_provider_spec.default_model,
                ),
            )

            # Provider 专用字段也由 Registry 声明。例如 Cloudflare AI Gateway
            # 需要 Account ID；以后新增类似字段时无需再在 Main.py 增加判断。
            for field in llm_provider_spec.extra_fields:
                field_config_key = llm_provider_spec.config_key(field.config_suffix)
                field_value = llm_form_panel.text_input(
                    tr(field.label_key),
                    value=(config.app.get(field_config_key, "") or field.default_value),
                    type="password" if field.secret else "default",
                    key=f"{llm_provider}_{field.config_suffix}_input",
                )
                _set_runtime_config(
                    "app",
                    field_config_key,
                    normalize_provider_override(
                        field_value,
                        field.default_value,
                    ),
                )

            if llm_form_panel.button(
                tr("Test LLM Connection"),
                key="test_llm_connection_button",
                use_container_width=True,
                type="secondary",
                icon=":material/network_check:",
            ):
                with config.try_runtime_config_lock() as lock_acquired:
                    if not lock_acquired:
                        llm_form_panel.warning(tr("Runtime Configuration Busy"))
                    else:
                        with llm_form_panel.spinner(tr("Testing LLM Connection")):
                            connection_ok, connection_error, connection_elapsed = (
                                llm.test_connection()
                            )

                if not lock_acquired:
                    connection_ok = None
                elif connection_ok:
                    llm_form_panel.success(
                        tr("LLM Connection Test Succeeded").format(
                            provider=llm_provider_labels[llm_provider],
                            model=st_llm_model_name or "-",
                            elapsed=f"{connection_elapsed:.2f}",
                        )
                    )
                else:
                    connection_error = format_llm_connection_error(
                        llm_provider,
                        st_llm_base_url,
                        connection_error,
                    )
                    llm_form_panel.error(
                        tr("LLM Connection Test Failed").format(error=connection_error)
                    )

        # 右侧面板 - API 密钥设置
        with right_config_panel:
            # 素材 Provider 按「搜索库存素材 / AI 生成视频 / AI 生成图片」
            # 分组，避免随着 Provider 增多后所有字段在一个长列表中混排。
            # 分组只调整展示层级，不改动已有配置键，旧用户升级后
            # 会继续读取原有 config.toml 值。
            with st.container(border=True):
                st.markdown(f"#### {tr('Stock Video APIs')}")
                st.caption(tr("Stock Video APIs Help"))

                pexels_api_key = _get_material_api_keys("pexels_api_keys")
                pexels_api_key = st.text_input(
                    tr("Pexels API Key"),
                    value=pexels_api_key,
                    type="password",
                    key="pexels_api_keys_input",
                )
                _save_material_api_keys("pexels_api_keys", pexels_api_key)

            with st.container(border=True):
                st.markdown(f"#### {tr('AI Video Generation APIs')}")
                st.caption(tr("AI Video Generation APIs Help"))

                # 视频生成 Provider 按赞助商优先展示，赞助商内部顺序
                # 与商务约定保持一致：秘塔、胜算云、火山引擎。
                st.markdown(f"**{tr('Metaso MiniMax H3')}**")
                metaso_api_key = st.text_input(
                    tr("Metaso MiniMax API Key"),
                    value=str(
                        config.app.get("metaso_minimax_api_key", "") or ""
                    ).strip(),
                    type="password",
                    help=tr("Metaso MiniMax API Key Help"),
                    key="metaso_minimax_api_key_input",
                )
                _set_runtime_config(
                    "app", "metaso_minimax_api_key", metaso_api_key.strip()
                )
                configured_metaso_base_url = str(
                    config.app.get(
                        "metaso_minimax_base_url",
                        metaso_minimax.DEFAULT_BASE_URL,
                    )
                    or metaso_minimax.DEFAULT_BASE_URL
                ).strip()
                metaso_base_url = st.text_input(
                    tr("Metaso MiniMax Base URL"),
                    value=(
                        ""
                        if configured_metaso_base_url == metaso_minimax.DEFAULT_BASE_URL
                        else configured_metaso_base_url
                    ),
                    placeholder=metaso_minimax.DEFAULT_BASE_URL,
                    key="metaso_minimax_base_url_input",
                )
                _set_runtime_config(
                    "app",
                    "metaso_minimax_base_url",
                    metaso_base_url.strip() or metaso_minimax.DEFAULT_BASE_URL,
                )
                configured_metaso_resolution = (
                    str(
                        config.app.get(
                            "metaso_minimax_resolution",
                            metaso_minimax.DEFAULT_RESOLUTION,
                        )
                    )
                    .strip()
                    .upper()
                )
                metaso_resolution_options = sorted(
                    metaso_minimax.SUPPORTED_RESOLUTIONS,
                    key=lambda value: value != metaso_minimax.DEFAULT_RESOLUTION,
                )
                resolution_is_valid = (
                    configured_metaso_resolution
                    in metaso_minimax.SUPPORTED_RESOLUTIONS
                )
                if not resolution_is_valid:
                    # 分辨率直接影响计费。手工配置错误时保留原值并要求用户
                    # 主动选择，不能在打开设置弹窗时静默改成价格更高的 2K。
                    st.error(
                        tr("Metaso MiniMax Invalid Resolution").format(
                            value=configured_metaso_resolution,
                            supported=", ".join(metaso_resolution_options),
                        )
                    )
                metaso_resolution = st.selectbox(
                    tr("Metaso MiniMax Resolution"),
                    options=metaso_resolution_options,
                    index=(
                        metaso_resolution_options.index(configured_metaso_resolution)
                        if resolution_is_valid
                        else None
                    ),
                    key="metaso_minimax_resolution_input",
                    help=tr("Metaso MiniMax Resolution Help"),
                    placeholder=tr("Select Metaso MiniMax Resolution"),
                )
                if metaso_resolution is not None:
                    _set_runtime_config(
                        "app", "metaso_minimax_resolution", metaso_resolution
                    )

                st.divider()
                st.markdown(f"**{tr('Shengsuan Cloud AI Video')}**")
                app_config_snapshot = config.snapshot_config_with_pending(config.app)
                if (
                    str(app_config_snapshot.get("llm_provider", "") or "").lower()
                    == "shengsuanyun"
                ):
                    # 大模型 Provider 已选胜算云时，视频生成直接复用
                    # 同一密钥，不再展示一个容易引起歧义的独立输入框。
                    st.caption(tr("Shengsuan Cloud API Key Reused"))
                else:
                    configured_loomloom_token = str(
                        app_config_snapshot.get("loomloom_api_token", "") or ""
                    ).strip()
                    loomloom_api_token = st.text_input(
                        tr("Shengsuan Cloud API Key"),
                        value=configured_loomloom_token,
                        type="password",
                        key="loomloom_api_token_input",
                        help=tr("Shengsuan Cloud API Key Help"),
                        placeholder=tr("Shengsuan Cloud API Key Placeholder"),
                    ).strip()
                    _set_runtime_config(
                        "app", "loomloom_api_token", loomloom_api_token
                    )

                st.divider()
                seedance_api_key_value = str(
                    config.app.get("volcengine_seedance_api_key", "") or ""
                ).strip()
                shared_ark_api_key = str(
                    config.app.get("volcengine_api_key", "") or ""
                ).strip()
                environment_ark_api_key = os.getenv(
                    "VOLCENGINE_ARK_API_KEY", ""
                ).strip()
                seedance_reuses_llm_key = bool(
                    not seedance_api_key_value
                    and not environment_ark_api_key
                    and shared_ark_api_key
                )
                seedance_title = f"**{tr('Volcano Engine Seedance')}**"
                if seedance_reuses_llm_key:
                    # 只有复用大模型密钥无法从当前输入框直接看出，保留该提示
                    # 可以避免用户误以为必须重复填写；普通配置状态不再赘述。
                    seedance_title += f" :blue[{tr('Reusing LLM API Key')}]"
                st.markdown(seedance_title)
                seedance_api_key = st.text_input(
                    tr("Volcano Engine Ark API Key"),
                    value=seedance_api_key_value,
                    type="password",
                    help=tr("Volcano Engine Ark API Key Help"),
                    key="volcengine_seedance_api_key_input",
                )
                _set_runtime_config(
                    "app", "volcengine_seedance_api_key", seedance_api_key.strip()
                )
                configured_seedance_model = str(
                    config.app.get(
                        "volcengine_seedance_model",
                        volcengine_seedance.DEFAULT_MODEL_ID,
                    )
                    or volcengine_seedance.DEFAULT_MODEL_ID
                ).strip()
                seedance_model = st.text_input(
                    tr("Volcano Engine Seedance Model"),
                    # 内置默认值通过 placeholder 展示，用户自定义的
                    # 模型或接入点 ID 仍作为真实值展示和保存。
                    value=(
                        ""
                        if configured_seedance_model
                        == volcengine_seedance.DEFAULT_MODEL_ID
                        else configured_seedance_model
                    ),
                    placeholder=volcengine_seedance.DEFAULT_MODEL_ID,
                    key="volcengine_seedance_model_input",
                )
                _set_runtime_config(
                    "app",
                    "volcengine_seedance_model",
                    seedance_model.strip() or volcengine_seedance.DEFAULT_MODEL_ID,
                )
                configured_seedance_base_url = str(
                    config.app.get(
                        "volcengine_seedance_base_url",
                        volcengine_seedance.DEFAULT_BASE_URL,
                    )
                    or volcengine_seedance.DEFAULT_BASE_URL
                ).strip()
                seedance_base_url = st.text_input(
                    tr("Volcano Engine Ark Base URL"),
                    value=(
                        ""
                        if configured_seedance_base_url
                        == volcengine_seedance.DEFAULT_BASE_URL
                        else configured_seedance_base_url
                    ),
                    placeholder=volcengine_seedance.DEFAULT_BASE_URL,
                    key="volcengine_seedance_base_url_input",
                )
                _set_runtime_config(
                    "app",
                    "volcengine_seedance_base_url",
                    seedance_base_url.strip() or volcengine_seedance.DEFAULT_BASE_URL,
                )

                st.divider()
                wavespeed_api_key = _get_material_api_keys("wavespeed_api_keys")
                st.markdown("**WaveSpeed**")
                wavespeed_api_key = st.text_input(
                    tr("WaveSpeed API Key"),
                    value=wavespeed_api_key,
                    type="password",
                    key="wavespeed_api_keys_input",
                )
                _save_material_api_keys("wavespeed_api_keys", wavespeed_api_key)

                st.divider()
                st.markdown("**Grok 旧版视频（xAI）**")
                grok_key = st.text_input("Grok API Key", value=str(config.app.get("grok_video_api_key", "") or ""), type="password", key="grok_video_api_key_input")
                _set_runtime_config("app", "grok_video_api_key", grok_key.strip())
                st.caption("在 console.x.ai 创建 API Key；模型固定为 grok-imagine-video。")
                st.divider()
                st.markdown("**OFox**")
                ofox_api_key = st.text_input(
                    tr("OFox API Key"),
                    value=str(config.app.get("ofox_api_key", "") or ""),
                    type="password",
                    key="ofox_api_key_input",
                )
                _set_runtime_config("app", "ofox_api_key", ofox_api_key.strip())
                ofox_model = st.text_input(
                    tr("OFox Text-to-Video Model"),
                    value=str(
                        config.app.get(
                            "ofox_text_to_video_model",
                            ofox.DEFAULT_MODEL_ID,
                        )
                        or ofox.DEFAULT_MODEL_ID
                    ),
                    key="ofox_text_to_video_model_input",
                )
                _set_runtime_config(
                    "app", "ofox_text_to_video_model", ofox_model.strip()
                )
                configured_ofox_base_url = str(
                    config.app.get("ofox_base_url", ofox.DEFAULT_BASE_URL)
                    or ofox.DEFAULT_BASE_URL
                ).strip()
                ofox_base_url = st.text_input(
                    tr("OFox Base URL"),
                    value=(
                        ""
                        if configured_ofox_base_url == ofox.DEFAULT_BASE_URL
                        else configured_ofox_base_url
                    ),
                    placeholder=ofox.DEFAULT_BASE_URL,
                    key="ofox_base_url_input",
                )
                _set_runtime_config(
                    "app",
                    "ofox_base_url",
                    ofox_base_url.strip() or ofox.DEFAULT_BASE_URL,
                )
                ofox_vendor_options = [
                    (tr("OFox Vendor BytePlus"), "byteplus"),
                    (tr("OFox Vendor Volcengine"), "volcengine"),
                    (tr("OFox Vendor Auto"), ""),
                ]
                configured_ofox_vendor = str(
                    config.app.get("ofox_provider", ofox.DEFAULT_PROVIDER_TYPE)
                    or ""
                ).strip()
                if configured_ofox_vendor not in {
                    value for _, value in ofox_vendor_options
                }:
                    # 用户在 config.toml 手工钉定了其它厂商名时保留该选择，
                    # 避免打开设置页就被下拉框覆盖回默认值。
                    ofox_vendor_options.append(
                        (configured_ofox_vendor, configured_ofox_vendor)
                    )
                selected_ofox_vendor = stable_selectbox(
                    tr("OFox Upstream Vendor"),
                    options=[value for _, value in ofox_vendor_options],
                    default_value=configured_ofox_vendor,
                    key="ofox_provider_select",
                    format_func=lambda value: dict(
                        (v, label) for label, v in ofox_vendor_options
                    )[value],
                    help=tr("OFox Upstream Vendor Help"),
                )
                _set_runtime_config("app", "ofox_provider", selected_ofox_vendor)

            with st.container(border=True):
                st.markdown(f"#### {tr('AI Image Generation APIs')}")
                st.caption(tr("AI Image Generation APIs Help"))
                st.markdown(f"**{tr('OpenAI Compatible Text-to-Image')}**")

                openai_image_base_url = st.text_input(
                    tr("OpenAI Image Base URL"),
                    value=str(config.app.get("openai_image_base_url", "") or ""),
                    placeholder="https://api.openai.com/v1",
                    key="openai_image_base_url_input",
                )
                _set_runtime_config(
                    "app", "openai_image_base_url", openai_image_base_url.strip()
                )

                openai_image_api_key = _get_material_api_keys(
                    "openai_image_api_keys"
                )
                openai_image_api_key = st.text_input(
                    tr("OpenAI Image API Key"),
                    value=openai_image_api_key,
                    type="password",
                    help=tr("OpenAI Image API Key Help"),
                    key="openai_image_api_keys_input",
                )
                _save_material_api_keys(
                    "openai_image_api_keys", openai_image_api_key
                )

                openai_image_model = st.text_input(
                    tr("OpenAI Image Model"),
                    value=str(config.app.get("openai_image_model", "") or ""),
                    placeholder="gpt-image-2",
                    key="openai_image_model_input",
                )
                _set_runtime_config(
                    "app", "openai_image_model", openai_image_model.strip()
                )
                # 只展示参考值，不将 OpenAI 官方端点写成默认配置。
                # 兼容服务的 Base URL 和模型 ID 没有统一值；留空不会让
                # 用户在未知情时误连官方付费接口，也不会覆盖旧配置。
                st.caption(tr("OpenAI Image Configuration Example"))

                with st.expander(
                    tr("OpenAI Image Advanced Settings"), expanded=False
                ):
                    openai_image_size = st.text_input(
                        tr("OpenAI Image Size"),
                        value=str(config.app.get("openai_image_size", "") or ""),
                        placeholder="1024x1536",
                        help=tr("OpenAI Image Size Help"),
                        key="openai_image_size_input",
                    )
                    _set_runtime_config(
                        "app", "openai_image_size", openai_image_size.strip()
                    )

                    openai_image_prompt_template = st.text_input(
                        tr("OpenAI Image Prompt Template"),
                        value=str(
                            config.app.get("openai_image_prompt_template", "") or ""
                        ),
                        placeholder="cinematic photo of {term}, photorealistic",
                        help=tr("OpenAI Image Prompt Template Help"),
                        key="openai_image_prompt_template_input",
                    )
                    _set_runtime_config(
                        "app",
                        "openai_image_prompt_template",
                        openai_image_prompt_template.strip(),
                    )

    _save_runtime_config()


# -----------------------------------------------------------------------------
# 主生成表单：文案、视频、音频与字幕面板
# -----------------------------------------------------------------------------


def _create_loomloom_script_backend():
    """从当前 WebUI/config.toml 配置创建批量文案客户端。"""
    app_config_snapshot = config.snapshot_config_with_pending(config.app)
    settings = loomloom.LoomLoomSettings.from_mapping(app_config_snapshot)
    return loomloom.LoomLoomScriptBackend(settings)


def _create_loomloom_video_backend():
    """使用项目默认 SkillBot 和当前有效凭证创建视频客户端。"""
    app_config_snapshot = config.snapshot_config_with_pending(config.app)
    settings = loomloom.video_settings_from_mapping(app_config_snapshot)
    return loomloom.LoomLoomVideoBackend(settings)


def _effective_loomloom_api_token():
    """读取 WebUI 尚未落盘或 config.toml 中的胜算云 API Key。"""
    app_config_snapshot = config.snapshot_config_with_pending(config.app)
    return loomloom.resolve_api_token(app_config_snapshot)


def _effective_script_generation_backend():
    """读取包含 WebUI 待保存修改的文案生成方式。"""
    app_config_snapshot = config.snapshot_config_with_pending(config.app)
    backend = str(
        app_config_snapshot.get("script_generation_backend", "local") or "local"
    ).strip()
    return backend if backend in {"local", "loomloom"} else "local"


def _loomloom_video_scene_prompts(video_terms, subject, scene_count):
    """按素材关键词生成有限数量的场景描述，供视频模型逐段生成素材。"""
    if isinstance(video_terms, str):
        terms = [
            term.strip() for term in re.split(r"[,，\n]", video_terms) if term.strip()
        ]
    elif isinstance(video_terms, list):
        terms = [
            str(term or "").strip() for term in video_terms if str(term or "").strip()
        ]
    else:
        terms = []
    fallback = str(subject or "").strip()
    if not terms and fallback:
        terms = [fallback]
    if not terms:
        return ()
    return tuple(
        (
            terms[index % len(terms)]
            if index < len(terms)
            else f"{terms[index % len(terms)]}; alternative camera angle {index + 1}"
        )
        for index in range(int(scene_count))
    )


def _loomloom_video_signature(batch, credential_fingerprint):
    """将全部计费输入和凭证摘要纳入签名，参数变化后强制重新报价。"""
    payload = {
        "inputRows": [dict(row) for row in batch.input_rows],
        "credentialFingerprint": str(credential_fingerprint or "").strip(),
    }
    serialized = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _current_loomloom_video_quote_context(params):
    """根据当前页面参数构建默认 SkillBot 的视频报价批次。"""
    token = _effective_loomloom_api_token()
    scene_count = int(st.session_state.get("loomloom_video_scene_count", 1) or 1)
    prompts = _loomloom_video_scene_prompts(
        params.video_terms,
        params.video_subject or params.video_script,
        scene_count,
    )
    if not token or not prompts:
        return None, ""
    try:
        batch = _create_loomloom_video_backend().prepare_video_batch(
            subject=params.video_subject or params.video_script,
            scene_prompts=prompts,
            aspect_ratio=str(
                params.video_aspect.value
                if isinstance(params.video_aspect, VideoAspect)
                else params.video_aspect
            ),
        )
    except (loomloom.LoomLoomError, ValueError):
        return None, ""
    fingerprint = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return batch, _loomloom_video_signature(batch, fingerprint)


def _render_loomloom_video_settings(params):
    """渲染默认视频 SkillBot 的报价、报价失效和付费确认流程。"""
    st.caption(tr("Shengsuan Cloud AI Video Help"))
    if (
        str(
            config.snapshot_config_with_pending(config.app).get("llm_provider", "")
            or ""
        ).lower()
        == "shengsuanyun"
    ):
        st.caption(tr("Shengsuan Cloud API Key Reused"))

    token = _effective_loomloom_api_token()

    scene_count = st.number_input(
        tr("AI Video Scene Count"),
        min_value=1,
        max_value=loomloom.MAX_VIDEO_SCENES,
        step=1,
        key="loomloom_video_scene_count",
    )
    _set_runtime_config("ui", "loomloom_video_scene_count", int(scene_count))
    batch, input_signature = _current_loomloom_video_quote_context(params)
    if not token:
        st.warning(tr("Shengsuan Cloud API Key Required"))

    if st.button(
        tr("Get LoomLoom Quote"),
        key="loomloom_quote_videos",
        use_container_width=True,
        type="secondary",
        icon=":material/request_quote:",
        disabled=not token or batch is None,
    ):
        try:
            quote_result = _create_loomloom_video_backend().quote(batch)
        except (loomloom.LoomLoomError, ValueError) as exc:
            logger.warning(f"failed to quote LoomLoom videos: error={exc}")
            st.error(str(exc))
        else:
            st.session_state["loomloom_video_batch"] = batch
            st.session_state["loomloom_video_quote"] = quote_result
            st.session_state["loomloom_video_input_signature"] = input_signature
            st.session_state["loomloom_video_client_request_id"] = (
                f"mpt-video-{uuid4()}"
            )
            st.session_state["loomloom_video_confirm_charge"] = False
            logger.info(
                "LoomLoom video quote ready: "
                f"tasks={quote_result.task_count}, currency={quote_result.currency}, "
                f"estimated_payable_t={quote_result.estimated_buyer_payable_t}"
            )

    quote_result = st.session_state.get("loomloom_video_quote")
    quoted_batch = st.session_state.get("loomloom_video_batch")
    if quote_result is not None and quoted_batch is not None:
        display_amount = (
            quote_result.estimated_buyer_payable_amount
            or f"{quote_result.estimated_buyer_payable_t} T"
        )
        st.success(
            tr(
                "AI Video Quote Summary Singular"
                if quote_result.task_count == 1
                else "AI Video Quote Summary"
            ).format(
                tasks=quote_result.task_count,
                amount=display_amount,
                currency=quote_result.currency,
            )
        )
        quote_is_current = (
            st.session_state.get("loomloom_video_input_signature") == input_signature
        )
        if not quote_is_current:
            st.warning(tr("LoomLoom Quote Changed Warning"))
        st.checkbox(
            tr("Confirm AI Video Charge"),
            key="loomloom_video_confirm_charge",
            help=tr("Confirm AI Video Charge Help"),
            disabled=not quote_is_current,
        )


def _loomloom_script_signature(
    *,
    subject,
    language,
    candidate_count,
    duration_seconds,
    style,
    credential_fingerprint,
):
    payload = {
        "subject": str(subject or "").strip(),
        "language": str(language or "auto").strip() or "auto",
        "candidateCount": int(candidate_count),
        "durationSeconds": int(duration_seconds),
        "style": str(style or "").strip(),
        "credentialFingerprint": str(credential_fingerprint or "").strip(),
    }
    serialized = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _render_local_script_generation(params):
    """保留 MoneyPrinterTurbo 原有的本地 LLM 脚本生成路径。"""
    if not st.button(
        tr("Generate Video Script and Keywords"),
        key="auto_generate_script",
        use_container_width=True,
        type="secondary",
        icon=":material/auto_awesome:",
    ):
        return

    if not params.video_subject:
        st.toast(tr("Please Enter the Video Subject First"))
        st.warning(tr("Please Enter the Video Subject First"))
        return

    with st.spinner(tr("Generating Video Script and Keywords")):

        def generate_script_and_terms(app_config_snapshot):
            script = llm.generate_script(
                video_subject=params.video_subject,
                language=params.video_language,
                paragraph_number=params.paragraph_number,
                video_script_prompt=params.video_script_prompt,
                custom_system_prompt=params.custom_system_prompt,
                app_config=app_config_snapshot,
            )
            terms = llm.generate_terms(
                params.video_subject,
                script,
                amount=8 if params.match_materials_to_script else 5,
                match_script_order=params.match_materials_to_script,
                app_config=app_config_snapshot,
            )
            return script, terms

        script, terms = _run_llm_read_operation(
            "generate_script_and_terms",
            generate_script_and_terms,
        )
        if "Error: " in script:
            st.error(tr(script))
        elif "Error: " in terms:
            st.error(tr(terms))
        else:
            st.session_state["video_script"] = script
            st.session_state["video_terms"] = ", ".join(terms)


def _render_loomloom_candidates():
    candidates = tuple(st.session_state.get("loomloom_script_candidates") or ())
    errors = tuple(st.session_state.get("loomloom_candidate_errors") or ())
    if errors:
        st.warning(
            tr("LoomLoom Candidate Errors").format(
                count=len(errors),
                details="; ".join(
                    f"#{error.row_index + 1}: {error.message}" for error in errors
                ),
            )
        )
    if not candidates:
        return

    selected_index = st.radio(
        tr("Choose Script Candidate"),
        options=list(range(len(candidates))),
        key="loomloom_selected_candidate",
        format_func=lambda index: (
            f"#{candidates[index].row_index + 1} {candidates[index].script[:80]}"
        ),
    )
    selected = candidates[selected_index]
    st.code(selected.script, language=None, wrap_lines=True)
    st.caption(", ".join(selected.video_terms))
    if st.button(
        tr("Use Selected Candidate"),
        key="loomloom_apply_candidate",
        type="primary",
        use_container_width=True,
    ):
        st.session_state["video_script"] = selected.script
        st.session_state["video_terms"] = ", ".join(selected.video_terms)
        st.toast(tr("LoomLoom Candidate Applied"))


def _handle_loomloom_poll_error(run_id, exc):
    """对脚本任务轮询错误做有限退避，确定性错误立即停止轮询。"""
    logger.warning(f"failed to poll LoomLoom run: run_id={run_id}, error={exc}")
    failure_count = int(st.session_state.get("loomloom_poll_failure_count", 0) or 0) + 1
    retryable = isinstance(exc, loomloom.LoomLoomAPIError) and exc.retryable
    if not retryable or failure_count >= LOOMLOOM_MAX_POLL_FAILURES:
        st.session_state["loomloom_run_error"] = str(exc)
        st.session_state["loomloom_poll_failure_count"] = 0
        st.session_state["loomloom_poll_retry_after"] = 0.0
        # 查询失败不等于远端付费任务失败。保留 run_id 并暂停自动轮询，让用户
        # 可以继续查询同一个任务；如果直接丢弃 ID 后重新提交，可能重复付费。
        st.session_state["loomloom_poll_paused"] = True
        st.rerun(scope="app")
        return

    retry_delay = min(2**failure_count, 30)
    st.session_state["loomloom_poll_failure_count"] = failure_count
    st.session_state["loomloom_poll_retry_after"] = time.monotonic() + retry_delay
    st.warning(
        tr("LoomLoom Poll Retry Warning").format(
            attempt=failure_count,
            max_attempts=LOOMLOOM_MAX_POLL_FAILURES,
        )
    )


@st.fragment(run_every="2s")
def _render_loomloom_run_progress():
    run_id = str(st.session_state.get("loomloom_run_id", "") or "").strip()
    if not run_id or st.session_state.get("loomloom_poll_paused", False):
        return
    retry_after = float(st.session_state.get("loomloom_poll_retry_after", 0.0) or 0.0)
    retry_wait_seconds = max(0, int(math.ceil(retry_after - time.monotonic())))
    if retry_wait_seconds > 0:
        st.info(
            tr("LoomLoom Poll Retry Pending").format(
                seconds=retry_wait_seconds,
            )
        )
        return
    try:
        backend = _create_loomloom_script_backend()
        run = backend.get_run(run_id)
    except loomloom.LoomLoomError as exc:
        _handle_loomloom_poll_error(run_id, exc)
        return

    st.session_state["loomloom_run_status"] = run.status
    if run.status == "completed":
        try:
            result = backend.get_script_results(run_id)
        except loomloom.LoomLoomError as exc:
            _handle_loomloom_poll_error(run_id, exc)
            return
        st.session_state["loomloom_poll_failure_count"] = 0
        st.session_state["loomloom_poll_retry_after"] = 0.0
        st.session_state["loomloom_poll_paused"] = False
        st.session_state["loomloom_script_candidates"] = result.candidates
        st.session_state["loomloom_candidate_errors"] = result.errors
        st.session_state["loomloom_selected_candidate"] = 0
        st.session_state["loomloom_run_id"] = ""
        st.rerun(scope="app")
        return
    if run.status in {"failed", "cancelled", "canceled"}:
        st.session_state["loomloom_run_error"] = run.first_error_message or run.status
        st.session_state["loomloom_run_id"] = ""
        st.session_state["loomloom_poll_paused"] = False
        st.rerun(scope="app")
        return

    st.session_state["loomloom_poll_failure_count"] = 0
    st.session_state["loomloom_poll_retry_after"] = 0.0
    st.info(
        tr("LoomLoom Run Progress").format(
            completed=run.completed_tasks,
            total=run.total_tasks,
        )
    )


def _render_loomloom_script_generation(params):
    st.caption(tr("LoomLoom Batch Script Generation Help"))
    effective_token = _effective_loomloom_api_token()
    if not effective_token:
        st.warning(tr("Shengsuan Cloud API Key Required"))

    candidate_col, duration_col = st.columns(2)
    candidate_count = candidate_col.number_input(
        tr("Script Candidate Count"),
        min_value=1,
        max_value=loomloom.MAX_SCRIPT_CANDIDATES,
        step=1,
        key="loomloom_candidate_count",
    )
    duration_seconds = duration_col.number_input(
        tr("Target Script Duration Seconds"),
        min_value=10,
        max_value=600,
        step=10,
        key="loomloom_script_duration_seconds",
    )
    _set_runtime_config("ui", "loomloom_candidate_count", int(candidate_count))
    _set_runtime_config(
        "ui", "loomloom_script_duration_seconds", int(duration_seconds)
    )
    input_signature = _loomloom_script_signature(
        subject=params.video_subject,
        language=params.video_language,
        candidate_count=candidate_count,
        duration_seconds=duration_seconds,
        style=params.video_script_prompt,
        credential_fingerprint=(
            hashlib.sha256(effective_token.encode("utf-8")).hexdigest()
            if effective_token
            else ""
        ),
    )

    if st.button(
        tr("Get LoomLoom Quote"),
        key="loomloom_quote_scripts",
        use_container_width=True,
        type="secondary",
        icon=":material/request_quote:",
        disabled=not effective_token or bool(st.session_state.get("loomloom_run_id")),
    ):
        if not params.video_subject:
            st.toast(tr("Please Enter the Video Subject First"))
            st.warning(tr("Please Enter the Video Subject First"))
        else:
            try:
                backend = _create_loomloom_script_backend()
                batch = backend.prepare_script_batch(
                    subject=params.video_subject,
                    candidate_count=int(candidate_count),
                    language=params.video_language,
                    duration_seconds=int(duration_seconds),
                    style=params.video_script_prompt,
                )
                quote_result = backend.quote(batch)
            except (loomloom.LoomLoomError, ValueError) as exc:
                logger.warning(f"failed to quote LoomLoom scripts: error={exc}")
                st.error(str(exc))
            else:
                st.session_state["loomloom_script_batch"] = batch
                st.session_state["loomloom_script_quote"] = quote_result
                st.session_state["loomloom_script_input_signature"] = input_signature
                st.session_state["loomloom_client_request_id"] = f"mpt-{uuid4()}"
                st.session_state["loomloom_run_id"] = ""
                st.session_state["loomloom_run_status"] = "quoted"
                st.session_state["loomloom_run_error"] = ""
                st.session_state["loomloom_poll_failure_count"] = 0
                st.session_state["loomloom_poll_retry_after"] = 0.0
                st.session_state["loomloom_poll_paused"] = False
                st.session_state["loomloom_script_candidates"] = ()
                st.session_state["loomloom_candidate_errors"] = ()
                st.session_state["loomloom_confirm_charge"] = False
                logger.info(
                    "LoomLoom script quote ready: "
                    f"tasks={quote_result.task_count}, currency={quote_result.currency}, "
                    f"estimated_payable_t={quote_result.estimated_buyer_payable_t}"
                )

    quote_result = st.session_state.get("loomloom_script_quote")
    batch = st.session_state.get("loomloom_script_batch")
    if quote_result is not None and batch is not None:
        display_amount = (
            quote_result.estimated_buyer_payable_amount
            or f"{quote_result.estimated_buyer_payable_t} T"
        )
        st.success(
            tr(
                "LoomLoom Quote Summary Singular"
                if quote_result.task_count == 1
                else "LoomLoom Quote Summary"
            ).format(
                tasks=quote_result.task_count,
                amount=display_amount,
                currency=quote_result.currency,
            )
        )
        quote_is_current = (
            st.session_state.get("loomloom_script_input_signature") == input_signature
        )
        if not quote_is_current:
            st.warning(tr("LoomLoom Quote Changed Warning"))
        confirm_charge = st.checkbox(
            tr("Confirm LoomLoom Charge"),
            key="loomloom_confirm_charge",
            disabled=not quote_is_current,
        )
        run_in_progress = bool(st.session_state.get("loomloom_run_id"))
        if st.button(
            tr("Run LoomLoom Batch"),
            key="loomloom_execute_scripts",
            use_container_width=True,
            type="primary",
            disabled=(not quote_is_current or not confirm_charge or run_in_progress),
        ):
            try:
                execution = _create_loomloom_script_backend().execute(
                    batch,
                    client_request_id=st.session_state["loomloom_client_request_id"],
                    listing_version_id=quote_result.listing_version_id,
                    confirm=True,
                )
            except (loomloom.LoomLoomError, ValueError) as exc:
                logger.warning(f"failed to execute LoomLoom scripts: error={exc}")
                st.error(str(exc))
            else:
                st.session_state["loomloom_run_id"] = execution.run_id
                st.session_state["loomloom_run_status"] = "running"
                st.session_state["loomloom_poll_paused"] = False
                # 一次报价只允许启动一次付费批次。后台状态只依赖 run_id，提交
                # 后即可丢弃报价与幂等请求 ID；失败后用户需要重新报价再重试。
                st.session_state["loomloom_script_batch"] = None
                st.session_state["loomloom_script_quote"] = None
                st.session_state["loomloom_script_input_signature"] = ""
                st.session_state["loomloom_client_request_id"] = ""
                logger.info(
                    f"LoomLoom script run submitted: run_id={execution.run_id}, "
                    f"tasks={len(batch.input_rows)}"
                )
                st.toast(tr("LoomLoom Run Submitted"))

    run_error = str(st.session_state.get("loomloom_run_error", "") or "").strip()
    if run_error:
        st.error(tr("LoomLoom Run Failed").format(error=run_error))
    run_id = str(st.session_state.get("loomloom_run_id", "") or "").strip()
    if run_id and st.session_state.get("loomloom_poll_paused", False):
        retry_col, stop_col = st.columns(2)
        if retry_col.button(
            tr("Resume LoomLoom Status Check"),
            key="loomloom_resume_status_check",
            use_container_width=True,
            type="secondary",
        ):
            st.session_state["loomloom_run_error"] = ""
            st.session_state["loomloom_poll_failure_count"] = 0
            st.session_state["loomloom_poll_retry_after"] = 0.0
            st.session_state["loomloom_poll_paused"] = False
            st.rerun(scope="app")
        if stop_col.button(
            tr("Stop Tracking LoomLoom Run"),
            key="loomloom_stop_tracking_run",
            use_container_width=True,
            type="secondary",
            help=tr("Stop Tracking LoomLoom Run Help"),
        ):
            # 这里只停止本地状态查询，不声称取消远端执行。用户确认放弃跟踪后
            # 才清理 run_id，下一次付费运行仍需重新报价和确认。
            st.session_state["loomloom_run_id"] = ""
            st.session_state["loomloom_run_error"] = ""
            st.session_state["loomloom_poll_paused"] = False
            st.rerun(scope="app")
    # 只有真实运行中的批次才启动两秒轮询，报价阶段和结果展示阶段不创建
    # 定时 fragment，避免用户停留在页面时产生无意义的网络请求和 rerun。
    if run_id and not st.session_state.get("loomloom_poll_paused", False):
        _render_loomloom_run_progress()
    _render_loomloom_candidates()


def _render_script_settings(panel, params):
    """渲染文案设置并更新生成参数。"""
    with panel:
        with st.container(border=True):
            st.write(tr("Video Script Settings"))
            # 标签行需要容纳“配置大模型”入口，因此无法继续使用 text_area
            # 内置标签。把标签和输入框收进同一个字段容器后，可覆盖内部间距，
            # 同时让该字段与页面上的其它表单控件保持一致的外部节奏。
            with st.container(key="video_subject_field"):
                with st.container(
                    key="video_subject_label_row",
                    horizontal=True,
                    vertical_alignment="center",
                    gap="small",
                ):
                    st.markdown(
                        tr("Video Subject"),
                        help=tr("Video Subject Help"),
                        width="content",
                    )
                    st.button(
                        tr("Configure LLM"),
                        key="open_llm_settings_from_subject",
                        type="tertiary",
                        on_click=_open_settings_dialog,
                        args=("llm",),
                    )
                params.video_subject = st.text_area(
                    tr("Video Subject"),
                    placeholder=tr("Video Subject Placeholder"),
                    height=96,
                    key="video_subject",
                    label_visibility="collapsed",
                ).strip()

            video_languages = [
                (tr("Auto Detect"), ""),
            ]
            for code in support_locales:
                video_languages.append((code, code))

            selected_language_code = stable_selectbox(
                tr("Script Language"),
                options=[value for _, value in video_languages],
                default_value=_saved_ui_choice(
                    "video_language",
                    [value for _, value in video_languages],
                    "",
                ),
                key="script_language_select",
                format_func=lambda value: dict(
                    (v, label) for label, v in video_languages
                )[value],
            )
            params.video_language = selected_language_code
            _set_runtime_config("ui", "video_language", params.video_language)

            # 使用带 key 的局部容器限定折叠入口样式，保持 expander 的原生交互，
            # 同时避免样式误伤页面顶部的“基础设置”等其他折叠区域。
            with st.container(key="advanced_settings_script"):
                with st.expander(tr("Advanced Script Settings"), expanded=False):
                    script_backend_options = ["local", "loomloom"]
                    script_backend_labels = {
                        "local": tr("Local LLM Script Generation"),
                        "loomloom": tr("Shengsuan Cloud Batch Script Generation"),
                    }
                    script_generation_backend = stable_selectbox(
                        tr("Script Generation Method"),
                        options=script_backend_options,
                        default_value=_effective_script_generation_backend(),
                        key="script_generation_backend_select",
                        format_func=lambda value: script_backend_labels[value],
                        help=tr("Script Generation Method Help"),
                    )
                    _set_runtime_config(
                        "app", "script_generation_backend", script_generation_backend
                    )

                    params.paragraph_number = st.slider(
                        tr("Script Paragraph Number"),
                        min_value=llm.MIN_SCRIPT_PARAGRAPH_NUMBER,
                        max_value=llm.MAX_SCRIPT_PARAGRAPH_NUMBER,
                        key="paragraph_number_input",
                    )
                    _set_runtime_config(
                        "ui", "paragraph_number", params.paragraph_number
                    )
                    params.video_script_prompt = st.text_area(
                        tr("Custom Script Requirements"),
                        height=100,
                        max_chars=llm.MAX_SCRIPT_PROMPT_LENGTH,
                        placeholder=tr("Custom Script Requirements Placeholder"),
                        key="video_script_prompt",
                    ).strip()
                    _set_runtime_config(
                        "ui", "video_script_prompt", params.video_script_prompt
                    )

                    system_prompt = st.text_area(
                        tr("Custom System Prompt"),
                        height=240,
                        max_chars=llm.MAX_SCRIPT_SYSTEM_PROMPT_LENGTH,
                        key="custom_system_prompt",
                    ).strip()
                    # 默认内容由服务层统一维护。界面虽然直接展示默认提示词，但只有
                    # 用户实际修改后才随任务传递，避免历史任务固化旧版本默认规则。
                    params.custom_system_prompt = (
                        ""
                        if system_prompt == llm.DEFAULT_SCRIPT_SYSTEM_PROMPT.strip()
                        else system_prompt
                    )
                    _set_runtime_config(
                        "ui", "custom_system_prompt", params.custom_system_prompt
                    )

                    restore_prompt_col, preview_prompt_col = st.columns(2)
                    if restore_prompt_col.button(
                        tr("Restore Default System Prompt"),
                        key="restore_default_system_prompt",
                        icon=":material/restart_alt:",
                        on_click=reset_script_system_prompt,
                        use_container_width=True,
                    ):
                        st.toast(tr("Default System Prompt Restored"))
                    if preview_prompt_col.button(
                        tr("Preview Final Prompt"),
                        key="preview_final_script_prompt",
                        icon=":material/preview:",
                        use_container_width=True,
                    ):
                        render_script_prompt_preview(
                            llm.build_script_prompt(
                                video_subject=params.video_subject,
                                language=params.video_language,
                                paragraph_number=params.paragraph_number,
                                video_script_prompt=params.video_script_prompt,
                                custom_system_prompt=params.custom_system_prompt,
                            )
                        )

            if _effective_script_generation_backend() == "loomloom":
                _render_loomloom_script_generation(params)
            else:
                _render_local_script_generation(params)
            params.video_script = st.text_area(
                tr("Video Script"),
                help=tr("Video Script Help"),
                height=180,
                key="video_script",
            )
            using_loomloom_scripts = (
                _effective_script_generation_backend() == "loomloom"
            )
            if using_loomloom_scripts:
                st.caption(tr("LoomLoom Video Terms Reuse Help"))
            elif st.button(
                tr("Generate Video Keywords"),
                key="auto_generate_terms",
                use_container_width=True,
                type="secondary",
                icon=":material/auto_awesome:",
            ):
                if not params.video_script:
                    # 视频关键词需要基于文案提取，文案为空时提前提示并跳过模型调用。
                    st.toast(tr("Please Enter the Video Subject"))
                    st.warning(tr("Please Enter the Video Subject"))
                else:
                    with st.spinner(tr("Generating Video Keywords")):
                        terms = _run_llm_read_operation(
                            "generate_terms",
                            lambda app_config_snapshot: llm.generate_terms(
                                params.video_subject,
                                params.video_script,
                                amount=8 if params.match_materials_to_script else 5,
                                match_script_order=params.match_materials_to_script,
                                app_config=app_config_snapshot,
                            ),
                        )
                        if "Error: " in terms:
                            st.error(tr(terms))
                        else:
                            st.session_state["video_terms"] = ", ".join(terms)

            params.video_terms = st.text_area(
                tr("Video Keywords"),
                help=tr("Video Keywords Help"),
                key="video_terms",
            )


def _render_compact_video_settings(panel, params):
    uploaded_files = []
    with panel:
        with st.container(border=True):
            st.write("素材基础设置")
            video_source_labels = {
                "pexels": tr("Pexels"),
                "pexels_image": "Pexels 图片",
                "local": tr("Local file"),
            }
            saved_video_source_name = str(
                config.app.get("video_source", "pexels") or "pexels"
            )
            allowed_video_sources = (
                VIDEO_SOURCE_GROUPS["stock_video"] + VIDEO_SOURCE_GROUPS["local"]
            )
            if saved_video_source_name not in allowed_video_sources:
                saved_video_source_name = "pexels"
            params.video_source = grouped_selectbox(
                "素材来源",
                groups=(
                    (tr("Stock Video"), VIDEO_SOURCE_GROUPS["stock_video"]),
                    (tr("Local Material"), VIDEO_SOURCE_GROUPS["local"]),
                ),
                default_value=saved_video_source_name,
                key="video_source_select",
                format_func=video_source_labels.get,
                settings_label=tr("Configure Material Sources"),
                on_settings=_open_material_settings_dialog,
            )
            _set_runtime_config("app", "video_source", params.video_source)

            if params.video_source == "local":
                local_file_types = sorted(
                    extension.removeprefix(".")
                    for extension in LOCAL_MATERIAL_EXTENSIONS
                )
                uploaded_files = st.file_uploader(
                    tr("Upload Local Files"),
                    type=local_file_types
                    + [file_type.upper() for file_type in local_file_types],
                    accept_multiple_files=True,
                    key="local_video_materials_uploader",
                )

    params.video_concat_mode = VideoConcatMode.sequential
    params.video_transition_mode = VideoTransitionMode.none
    params.video_clip_speed = _saved_ui_number("video_clip_speed", 1.0, 0.5, 2.0)
    params.video_count = _saved_ui_choice("video_count", [1, 2, 3, 4, 5], 1)
    return uploaded_files


def _render_video_settings(panel, params, compact=False):
    if compact:
        return _render_compact_video_settings(panel, params)
    """渲染视频设置并返回本次选择的本地素材。"""
    uploaded_files = []
    with panel:
        with st.container(border=True):
            st.write(tr("Video Settings"))
            video_concat_modes = [
                (tr("Sequential"), "sequential"),
                (tr("Random"), "random"),
            ]
            video_source_labels = {
                "pexels": tr("Pexels"),
                "pexels_image": "Pexels 图片",
                "local": tr("Local file"),
            }
            saved_video_source_name = str(
                config.app.get("video_source", "pexels") or "pexels"
            )
            allowed_video_sources = (
                VIDEO_SOURCE_GROUPS["stock_video"] + VIDEO_SOURCE_GROUPS["local"]
            )
            if saved_video_source_name not in allowed_video_sources:
                saved_video_source_name = "pexels"
            params.video_source = grouped_selectbox(
                tr("Video Source"),
                groups=(
                    (tr("Stock Video"), VIDEO_SOURCE_GROUPS["stock_video"]),
                    (tr("Local Material"), VIDEO_SOURCE_GROUPS["local"]),
                ),
                default_value=saved_video_source_name,
                key="video_source_select",
                format_func=video_source_labels.get,
                settings_label=tr("Configure Material Sources"),
                on_settings=_open_material_settings_dialog,
            )
            _set_runtime_config("app", "video_source", params.video_source)

            if params.video_source == "local":
                # Streamlit 的文件类型校验对扩展名大小写敏感，这里同时放行大小写两种形式。
                local_file_types = sorted(
                    extension.removeprefix(".")
                    for extension in LOCAL_MATERIAL_EXTENSIONS
                )
                uploaded_files = st.file_uploader(
                    tr("Upload Local Files"),
                    type=local_file_types
                    + [file_type.upper() for file_type in local_file_types],
                    accept_multiple_files=True,
                    key="local_video_materials_uploader",
                )

            # 文案顺序匹配会从关键词生成到最终合成全程保持叙事顺序，因此开启时
            # 顺序拼接是唯一符合实际执行逻辑的选项。同步控件值可避免界面仍显示
            # “随机拼接”，同时保留用户原选择，关闭后自动恢复。
            sync_script_order_concat_mode()
            selected_concat_mode = stable_selectbox(
                tr("Video Concat Mode"),
                options=[value for _, value in video_concat_modes],
                default_value=_saved_ui_choice(
                    "video_concat_mode",
                    [value for _, value in video_concat_modes],
                    VideoConcatMode.random.value,
                ),
                key="video_concat_mode_select",
                format_func=lambda value: dict(
                    (v, label) for label, v in video_concat_modes
                )[value],
                disabled=bool(st.session_state.get("match_materials_to_script", False)),
            )
            params.video_concat_mode = VideoConcatMode(selected_concat_mode)

            params.match_materials_to_script = st.checkbox(
                tr("Match Materials to Script Order"),
                help=tr("Match Materials to Script Order Help"),
                key="match_materials_to_script",
                on_change=sync_script_order_concat_mode,
            )
            _set_runtime_config(
                "app",
                "match_materials_to_script",
                params.match_materials_to_script,
            )
            # 顺序匹配开启时，sequential 是派生出的强制值，不应覆盖用户在关闭
            # 该功能时选择的拼接偏好；关闭后仍能恢复此前的 random/sequential。
            if not params.match_materials_to_script:
                _set_runtime_config(
                    "ui", "video_concat_mode", params.video_concat_mode.value
                )

            # 视频转场模式
            video_transition_modes = [
                (tr("None"), VideoTransitionMode.none.value),
                (tr("Shuffle"), VideoTransitionMode.shuffle.value),
                (tr("FadeIn"), VideoTransitionMode.fade_in.value),
                (tr("FadeOut"), VideoTransitionMode.fade_out.value),
                (tr("SlideIn"), VideoTransitionMode.slide_in.value),
                (tr("SlideOut"), VideoTransitionMode.slide_out.value),
                (tr("ZoomIn"), VideoTransitionMode.zoom_in.value),
                (tr("ZoomOut"), VideoTransitionMode.zoom_out.value),
            ]
            selected_transition_mode = stable_selectbox(
                tr("Video Transition Mode"),
                options=[value for _, value in video_transition_modes],
                default_value=_saved_ui_choice(
                    "video_transition_mode",
                    [value for _, value in video_transition_modes],
                    VideoTransitionMode.none.value,
                ),
                key="video_transition_mode_select",
                format_func=lambda value: dict(
                    (v, label) for label, v in video_transition_modes
                )[value],
            )
            params.video_transition_mode = VideoTransitionMode(selected_transition_mode)
            _set_runtime_config(
                "ui",
                "video_transition_mode",
                params.video_transition_mode.value,
            )

            video_aspect_ratios = [
                (tr("Portrait"), VideoAspect.portrait.value),
                (tr("Landscape"), VideoAspect.landscape.value),
            ]
            # Coverr 库 99% 是 16:9 横屏,默认竖屏会让画面被大量黑边包围。
            # 用 source-specific widget key 让每个 source 各自记忆 aspect 选择:
            #   - 首次切到 coverr → 默认 Landscape(index=1)
            #   - 其他 source 沿用 Portrait(index=0)
            #   - 用户在某 source 下手动改过 aspect,session_state 会记住,
            #     下次回到同一 source 时尊重用户选择,不会再被强制覆盖。
            default_aspect_index = 1 if params.video_source == "coverr" else 0
            video_aspect_values = [value for _, value in video_aspect_ratios]
            video_aspect_config_key = f"video_aspect_{params.video_source}"
            selected_aspect_ratio = stable_selectbox(
                tr("Video Ratio"),
                options=video_aspect_values,
                default_value=_saved_ui_choice(
                    video_aspect_config_key,
                    video_aspect_values,
                    video_aspect_ratios[default_aspect_index][1],
                ),
                key=f"video_aspect_for_{params.video_source}",
                format_func=lambda value: dict(
                    (v, label) for label, v in video_aspect_ratios
                )[value],
            )
            params.video_aspect = VideoAspect(selected_aspect_ratio)
            _set_runtime_config(
                "ui", video_aspect_config_key, params.video_aspect.value
            )

            video_fit_modes = [
                (tr("Fill and Crop"), VideoFitMode.cover.value),
                (tr("Fit with Black Bars"), VideoFitMode.contain.value),
            ]
            selected_fit_mode = stable_selectbox(
                tr("Video Fit Mode"),
                options=[value for _, value in video_fit_modes],
                default_value=_saved_ui_choice(
                    "video_fit_mode",
                    [value for _, value in video_fit_modes],
                    VideoFitMode.cover.value,
                ),
                key="video_fit_mode_select",
                format_func=lambda value: dict(
                    (v, label) for label, v in video_fit_modes
                )[value],
                help=tr("Video Fit Mode Help"),
            )
            params.video_fit_mode = VideoFitMode(selected_fit_mode)
            _set_runtime_config(
                "ui", "video_fit_mode", params.video_fit_mode.value
            )

            # MiniMax H3 的远端时长范围是 4～15 秒。选择秘塔时使用完整能力
            # 范围，既避免 2/3 秒被按 4 秒计费，也让 WebUI 与 CLI、服务层一致。
            video_clip_durations = (
                list(
                    range(
                        metaso_minimax.DEFAULT_MIN_DURATION_SECONDS,
                        metaso_minimax.DEFAULT_MAX_DURATION_SECONDS + 1,
                    )
                )
                if params.video_source == "metaso_minimax"
                else list(range(1, 16)) if params.video_source == "grok"
                else [2, 3, 4, 5, 6, 7, 8, 9, 10]
            )
            params.video_clip_duration = stable_selectbox(
                "单个素材展示/截取时长（秒）",
                options=video_clip_durations,
                default_value=_saved_ui_choice(
                    "video_clip_duration",
                    video_clip_durations,
                    5 if params.video_source == "metaso_minimax" else 3,
                ),
                key="video_clip_duration_select",
                help="图片素材按这个秒数展示；视频素材最多截取这个秒数；搜索素材和上传素材都会使用。",
            )
            _set_runtime_config(
                "ui", "video_clip_duration", params.video_clip_duration
            )
            clip_speed_key = localized_widget_key("video_clip_speed_slider")
            # session_state 可能来自旧任务、API 参数或旧版页面状态。控件创建前
            # 统一归一化，既保留合法选择，也确保 slider 始终收到 0.5～2.0
            # 范围内的有限浮点数。
            st.session_state[clip_speed_key] = utils.normalize_clip_speed(
                st.session_state.get(
                    clip_speed_key,
                    _saved_ui_number("video_clip_speed", 1.0, 0.5, 2.0),
                )
            )
            params.video_clip_speed = st.slider(
                "素材播放速度",
                min_value=0.5,
                max_value=2.0,
                step=0.05,
                format="%.2fx",
                key=clip_speed_key,
                help="作用到最终素材片段：上传视频、搜索视频、图片转成的视频片段都会跟随这个速度。",
            )
            _set_runtime_config("ui", "video_clip_speed", params.video_clip_speed)
            video_count_options = [1, 2, 3, 4, 5]
            params.video_count = stable_selectbox(
                "同时生成成片数量",
                options=video_count_options,
                default_value=_saved_ui_choice(
                    "video_count", video_count_options, 1
                ),
                key="video_count_select",
            )
            _set_runtime_config("ui", "video_count", params.video_count)

            video_codec_options = [
                (tr("Default Video Encoder"), DEFAULT_VIDEO_CODEC_OPTION),
                ("libx264 (CPU)", "libx264"),
                ("NVIDIA NVENC (h264_nvenc)", "h264_nvenc"),
                ("AMD AMF (h264_amf)", "h264_amf"),
                ("Intel QSV (h264_qsv)", "h264_qsv"),
                ("Windows MediaFoundation (h264_mf)", "h264_mf"),
                ("macOS VideoToolbox (h264_videotoolbox)", "h264_videotoolbox"),
            ]
            saved_video_codec = config.app.get(
                "video_codec", DEFAULT_VIDEO_CODEC_OPTION
            )
            saved_video_codec_values = [item[1] for item in video_codec_options]
            if saved_video_codec not in saved_video_codec_values:
                # 旧版本或手工配置可能留下无效值。UI 回到“默认”而不是替用户
                # 固定某个编码器，后端仍会按稳定策略解析为 libx264。
                saved_video_codec = DEFAULT_VIDEO_CODEC_OPTION
            selected_video_codec = stable_selectbox(
                tr("Video Encoder"),
                options=saved_video_codec_values,
                default_value=saved_video_codec,
                key="video_encoder_select",
                format_func=lambda value: dict(
                    (v, label) for label, v in video_codec_options
                )[value],
                help=tr("Video Encoder Help"),
            )
            if selected_video_codec == DEFAULT_VIDEO_CODEC_OPTION:
                # 默认模式不持久化具体编码器，让配置表达“跟随项目默认值”。
                _delete_runtime_config("app", "video_codec")
            else:
                _set_runtime_config("app", "video_codec", selected_video_codec)

    return uploaded_files


def _render_wavespeed_video_settings(params):
    """
    渲染 WaveSpeed 生成数量估算与计费确认。

    生成按条计费，提交前必须让用户看到大致会生成多少段。估算完全在本地
    完成：用配音时长估算区间除以片段时长得到需要覆盖的片段数。素材流程
    本身按需逐段生成、凑够所需时长即停，因此实际生成数以运行时为准，
    估算只用于量级提示，不参与任务执行。
    """
    clip_duration = max(int(params.video_clip_duration or 1), 1)
    video_count = max(int(params.video_count or 1), 1)
    estimated_range = _estimate_voiceover_duration_range(
        str(params.video_script or ""),
        params.voice_rate,
    )
    if estimated_range:
        min_clips = max(math.ceil(estimated_range[0] * video_count / clip_duration), 1)
        max_clips = max(
            math.ceil(estimated_range[1] * video_count / clip_duration), min_clips
        )
        st.warning(
            tr("WaveSpeed Billing Notice").format(min=min_clips, max=max_clips)
        )
    else:
        st.warning(tr("WaveSpeed Billing Notice Without Script"))
    st.checkbox(
        tr("Confirm WaveSpeed Charge"),
        key="wavespeed_confirm_charge",
        help=tr("Confirm WaveSpeed Charge Help"),
    )


def _render_seedance_video_settings(params):
    """展示预计付费任务数量，并要求用户明确确认方舟生成费用。"""
    clip_duration = max(int(params.video_clip_duration or 1), 1)
    video_count = max(int(params.video_count or 1), 1)
    estimated_range = _estimate_voiceover_duration_range(
        str(params.video_script or ""), params.voice_rate
    )
    if estimated_range:
        min_clips = max(math.ceil(estimated_range[0] * video_count / clip_duration), 1)
        max_clips = max(
            math.ceil(estimated_range[1] * video_count / clip_duration), min_clips
        )
        st.warning(
            tr("Volcano Engine Seedance Billing Notice").format(
                min=min_clips, max=max_clips
            )
        )
    else:
        st.warning(tr("Volcano Engine Seedance Billing Notice Without Script"))
    st.checkbox(
        tr("Confirm Volcano Engine Seedance Charge"),
        key="volcengine_seedance_confirm_charge",
        help=tr("Confirm Volcano Engine Seedance Charge Help"),
    )


def _render_grok_video_settings(params):
    resolution = stable_selectbox(
        "Grok 视频清晰度", options=["720p", "480p"],
        default_value=config.app.get("grok_resolution", "720p"),
        key="grok_resolution_select",
    )
    _set_runtime_config("app", "grok_resolution", resolution)
    st.caption("旧版 grok-imagine-video · 片段最长 15 秒 · 配音和字幕由本网站后期制作。")
    st.info("xAI 按生成秒数收费：720p $0.07/秒，480p $0.05/秒，最终以 xAI 账单为准。")
    st.checkbox("我确认使用 Grok 付费生成视频", key="grok_confirm_charge")


def _render_ofox_video_settings(params):
    """展示预计付费任务数量，并要求用户明确确认 OFox 生成费用。"""
    clip_duration = max(int(params.video_clip_duration or 1), 1)
    video_count = max(int(params.video_count or 1), 1)
    estimated_range = _estimate_voiceover_duration_range(
        str(params.video_script or ""), params.voice_rate
    )
    if estimated_range:
        min_clips = max(math.ceil(estimated_range[0] * video_count / clip_duration), 1)
        max_clips = max(
            math.ceil(estimated_range[1] * video_count / clip_duration), min_clips
        )
        st.warning(
            tr("OFox Billing Notice").format(min=min_clips, max=max_clips)
        )
    else:
        st.warning(tr("OFox Billing Notice Without Script"))
    st.checkbox(
        tr("Confirm OFox Charge"),
        key="ofox_confirm_charge",
        help=tr("Confirm OFox Charge Help"),
    )


def _render_metaso_minimax_video_settings(params):
    """展示预计付费任务数量，并要求用户确认秘塔 MiniMax 生成费用。"""
    clip_duration = max(int(params.video_clip_duration or 1), 1)
    video_count = max(int(params.video_count or 1), 1)
    voice_mode = st.session_state.get(
        localized_widget_key("voice_mode_control"),
        config.ui.get("voice_mode"),
    )
    if voice_mode == VOICE_MODE_UPLOAD:
        # 视频设置渲染在音频设置之前，此时无法可靠读取本轮新上传文件的实际
        # 时长。上传模式不再展示按脚本文字推算的数字，避免用户误以为一个
        # 5 秒音频也会按较长文案创建多个付费任务；运行时仍以文件真实时长为准。
        st.warning(
            tr("Metaso MiniMax Billing Notice Uploaded Audio").format(
                resolution=str(
                    config.app.get(
                        "metaso_minimax_resolution",
                        metaso_minimax.DEFAULT_RESOLUTION,
                    )
                    or metaso_minimax.DEFAULT_RESOLUTION
                ),
                duration=clip_duration,
                count=video_count,
            )
        )
    elif estimated_range := _estimate_voiceover_duration_range(
        str(params.video_script or ""), params.voice_rate
    ):
        min_clips = max(math.ceil(estimated_range[0] * video_count / clip_duration), 1)
        max_clips = max(
            math.ceil(estimated_range[1] * video_count / clip_duration), min_clips
        )
        st.warning(
            tr("Metaso MiniMax Billing Notice").format(
                min=min_clips,
                max=max_clips,
                resolution=str(
                    config.app.get(
                        "metaso_minimax_resolution",
                        metaso_minimax.DEFAULT_RESOLUTION,
                    )
                    or metaso_minimax.DEFAULT_RESOLUTION
                ),
            )
        )
    else:
        st.warning(tr("Metaso MiniMax Billing Notice Without Script"))
    st.checkbox(
        tr("Confirm Metaso MiniMax Charge"),
        key="metaso_minimax_confirm_charge",
        help=tr("Confirm Metaso MiniMax Charge Help"),
    )


def _estimate_voiceover_duration_range(
    text: str, voice_rate: float
) -> tuple[float, float] | None:
    """
    在本地估算完整配音时长，返回保守的上下界秒数。

    该估算只用于帮助用户在调用付费 TTS 前判断文案量级，不参与任务执行。
    中文、日文和韩文按字符速度估算，其它使用空格分词的语言按单词速度估算，
    再计入常见标点停顿。不同 Provider、音色和语气会造成实际偏差，因此界面
    必须展示区间而不是伪精确的单一结果。
    """
    normalized_text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized_text:
        return None

    script_chars = re.findall(
        r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]",
        normalized_text,
    )
    remaining_text = re.sub(
        r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]",
        " ",
        normalized_text,
    )
    words = re.findall(r"\b[\w]+(?:[-'’][\w]+)*\b", remaining_text, re.UNICODE)
    punctuation_count = len(re.findall(r"[,，.。!?！？;；:：]", normalized_text))

    # 4.2 字/秒和 2.6 词/秒接近日常解说语速；标点按 0.12 秒加入轻微停顿。
    # voice_rate 只作为估算修正项。部分生成式 TTS 不严格执行倍率，所以最终
    # 仍保留 ±15% 区间，避免让用户误以为该值等同于服务端真实结果。
    base_seconds = len(script_chars) / 4.2 + len(words) / 2.6 + punctuation_count * 0.12
    if base_seconds <= 0:
        return None

    normalized_rate = max(float(voice_rate or 1.0), 0.1)
    estimated_seconds = base_seconds / normalized_rate
    return (
        round(max(estimated_seconds * 0.85, 1.0), 1),
        round(max(estimated_seconds * 1.15, 1.0), 1),
    )


def _get_voice_preview_sample(voice_name: str) -> str:
    """返回适合当前音色的短试听文案，不使用用户的完整视频文案。"""
    # ElevenLabs 音色缺少明确语言字段时，根据展示名称中的越南语字符选择
    # 试听文案，避免用明显不匹配的语言判断音色效果。
    if voice.is_elevenlabs_voice(voice_name):
        parts = voice_name.split(":", 2)
        display = parts[2] if len(parts) >= 3 else ""
        vietnamese_chars = set("àáâãèéêìíòóôõùúýăđơưÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝĂĐƠƯ")
        if any(char in vietnamese_chars for char in display):
            return "Xin chào, đây là đoạn âm thanh thử nghiệm giọng nói."
    return tr("Voice Example")


def _voice_preview_fingerprint(
    *,
    preview_type: str,
    content: str,
    tts_server: str,
    voice_name: str,
    voice_rate: float,
    voice_volume: float,
    provider_signature: dict,
) -> str:
    """生成试听缓存指纹，任一配音参数变化后自动让旧试听结果失效。"""
    payload = {
        "preview_type": preview_type,
        "content": content,
        "tts_server": tts_server,
        "voice_name": voice_name,
        "voice_rate": voice_rate,
        "voice_volume": voice_volume,
        "provider_signature": provider_signature,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _credential_signature(value: str) -> str:
    """
    生成只用于缓存失效判断的凭证摘要。

    摘要不会写入配置、日志或任务文件。用户修改 API Key 后摘要会变化，从而
    强制重新调用当前配音服务，避免旧试听缓存让无效的新凭证看起来可用。
    """
    normalized_value = str(value or "")
    if not normalized_value:
        return ""
    return hashlib.sha256(normalized_value.encode("utf-8")).hexdigest()


def _get_voice_preview_provider_signature(tts_server: str) -> dict:
    """
    返回会影响试听结果的非敏感 Provider 配置。

    API Key 只以单向摘要参与缓存指纹，原始凭证不会进入缓存或日志。模型、
    服务地址、区域或凭证发生变化时都必须重新生成试听，否则界面可能继续播放
    旧 Provider 配置下的音频，让用户误判当前设置已经生效。
    """
    if tts_server == "azure-tts-v2":
        return {
            "speech_region": config.azure.get("speech_region", ""),
            "credential": _credential_signature(config.azure.get("speech_key", "")),
        }
    if tts_server == "siliconflow":
        return {
            "credential": _credential_signature(config.siliconflow.get("api_key", ""))
        }
    if tts_server == "gemini-tts":
        return {
            "credential": _credential_signature(config.app.get("gemini_api_key", ""))
        }
    if tts_server == "mimo-tts":
        return {"credential": _credential_signature(config.app.get("mimo_api_key", ""))}
    if tts_server == "minimax-tts":
        return {
            "base_url": voice.get_minimax_tts_endpoint(),
            "model_id": config.minimax_tts.get("model_id", ""),
            "voice_id": config.minimax_tts.get("voice_id", ""),
            "credential": _credential_signature(voice.get_minimax_tts_api_key()),
        }
    if tts_server == "elevenlabs":
        return {
            "model_id": config.elevenlabs.get("model_id", ""),
            "credential": _credential_signature(config.elevenlabs.get("api_key", "")),
        }
    if tts_server == "chatterbox":
        return {
            "base_url": config.chatterbox.get("base_url", ""),
            "model_id": config.chatterbox.get("model_id", ""),
            "credential": _credential_signature(config.chatterbox.get("api_key", "")),
        }
    return {}


def _synthesize_voice_preview(
    *,
    content: str,
    preview_type: str,
    selected_tts_server: str,
    voice_name: str,
    voice_rate: float,
    voice_volume: float,
) -> dict | None:
    """生成一次试听并转为内存缓存，临时文件不会跨会话长期保留。"""
    if selected_tts_server == "chatterbox":
        _sync_chatterbox_config_from_session_state()

    temp_dir = utils.storage_dir("temp", create=True)
    audio_file = os.path.join(temp_dir, f"tmp-voice-{str(uuid4())}.mp3")
    logger.info(
        f"generating {preview_type} voice preview: "
        f"voice={voice_name}, rate={voice_rate}, volume={voice_volume}, "
        f"text_length={len(content)}"
    )
    try:
        with config.try_runtime_config_lock() as lock_acquired:
            if not lock_acquired:
                return {"busy": True}
            sub_maker = voice.tts(
                text=content,
                voice_name=voice_name,
                voice_rate=voice_rate,
                voice_file=audio_file,
                voice_volume=voice_volume,
            )
        if not sub_maker or not os.path.exists(audio_file):
            logger.error(f"{preview_type} voice preview did not produce an audio file")
            return None

        with open(audio_file, "rb") as file:
            audio_bytes = file.read()
        if not audio_bytes:
            logger.error(f"voice preview audio file is empty: {audio_file}")
            return None

        duration = voice.get_audio_duration(audio_file)
        if (
            not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or duration <= 0
        ):
            logger.warning(
                f"voice preview duration is unavailable: "
                f"preview_type={preview_type}, voice={voice_name}"
            )
            duration = None

        return {
            "audio_bytes": audio_bytes,
            "mime_type": _detect_audio_mime(audio_file, audio_bytes),
            "duration": duration,
            "preview_type": preview_type,
            "sub_maker": sub_maker,
        }
    finally:
        # 浏览器播放器使用内存字节，文件读取完即可清理，避免频繁试听积累临时文件。
        try:
            os.remove(audio_file)
        except FileNotFoundError:
            pass
        except OSError as exc:
            # 清理失败不应覆盖真正的 TTS 响应或异常，但需要保留路径和系统错误，
            # 方便排查权限、只读文件系统等环境问题。
            logger.warning(
                f"failed to delete voice preview file {audio_file}: {str(exc)}"
            )


def _render_voice_preview(params, friendly_names, selected_tts_server, voice_name):
    """渲染低成本短试听、完整文案时长估算和按需完整配音预览。"""
    if not friendly_names:
        return

    script_content = str(params.video_script or "").strip()
    estimated_range = _estimate_voiceover_duration_range(
        script_content,
        params.voice_rate,
    )
    if estimated_range:
        st.caption(
            tr("Estimated Voiceover Duration").format(
                min=estimated_range[0],
                max=estimated_range[1],
            )
        )
    else:
        st.caption(tr("Voiceover Script Required"))

    sample_content = _get_voice_preview_sample(voice_name)
    provider_signature = _get_voice_preview_provider_signature(selected_tts_server)
    preview_columns = st.columns(2)
    short_preview_requested = preview_columns[0].button(
        tr("Play Voice"),
        key="play_voice_button",
        icon=":material/graphic_eq:",
        use_container_width=True,
    )
    full_preview_requested = preview_columns[1].button(
        tr("Generate Full Voiceover Preview"),
        key="generate_full_voiceover_preview_button",
        icon=":material/article:",
        help=tr("Full Voiceover Preview Cost Hint"),
        use_container_width=True,
        disabled=not bool(script_content),
    )

    preview_type = ""
    preview_content = ""
    if short_preview_requested:
        preview_type = "sample"
        preview_content = sample_content
    elif full_preview_requested:
        preview_type = "full"
        preview_content = script_content

    sample_fingerprint = _voice_preview_fingerprint(
        preview_type="sample",
        content=sample_content,
        tts_server=selected_tts_server,
        voice_name=voice_name,
        voice_rate=params.voice_rate,
        voice_volume=params.voice_volume,
        provider_signature=provider_signature,
    )
    full_fingerprint = (
        _voice_preview_fingerprint(
            preview_type="full",
            content=script_content,
            tts_server=selected_tts_server,
            voice_name=voice_name,
            voice_rate=params.voice_rate,
            voice_volume=params.voice_volume,
            provider_signature=provider_signature,
        )
        if script_content
        else ""
    )

    if preview_type:
        requested_fingerprint = (
            sample_fingerprint if preview_type == "sample" else full_fingerprint
        )
        cached_preview = st.session_state.get("voice_preview_audio")
        if (
            not cached_preview
            or cached_preview.get("fingerprint") != requested_fingerprint
        ):
            try:
                with st.spinner(tr("Synthesizing Voice")):
                    preview_result = _synthesize_voice_preview(
                        content=preview_content,
                        preview_type=preview_type,
                        selected_tts_server=selected_tts_server,
                        voice_name=voice_name,
                        voice_rate=params.voice_rate,
                        voice_volume=params.voice_volume,
                    )
            except Exception as exc:
                logger.exception(f"failed to generate {preview_type} voice preview")
                st.error(tr("Voice Preview Failed").format(error=str(exc)))
            else:
                if preview_result and preview_result.get("busy"):
                    st.warning(tr("Voice Preview Busy"))
                elif preview_result:
                    preview_result["fingerprint"] = requested_fingerprint
                    st.session_state["voice_preview_audio"] = preview_result
                else:
                    st.error(tr("Voice Preview No Audio"))

    cached_preview = st.session_state.get("voice_preview_audio")
    valid_fingerprints = {sample_fingerprint, full_fingerprint}
    if (
        cached_preview
        and cached_preview.get("fingerprint") in valid_fingerprints
        and cached_preview.get("audio_bytes")
    ):
        # 只在用户本次明确点击“试听音色”时自动播放。Streamlit 的其它控件
        # 也会触发页面 rerun；如果对缓存音频永久开启 autoplay，修改任意设置
        # 都可能让旧试听从头播放。完整试听继续保留手动播放，避免较长音频在
        # 生成完成后意外打断用户。
        should_autoplay = bool(
            short_preview_requested
            and cached_preview.get("preview_type") == "sample"
            and cached_preview.get("fingerprint") == sample_fingerprint
        )
        st.audio(
            cached_preview["audio_bytes"],
            format=cached_preview.get("mime_type", "audio/mp3"),
            autoplay=should_autoplay,
        )
        if cached_preview.get("preview_type") == "full":
            duration = cached_preview.get("duration")
            if isinstance(duration, (int, float)) and duration > 0:
                st.caption(
                    tr("Actual Voiceover Duration").format(duration=f"{duration:.1f}")
                )
            else:
                st.warning(tr("Voice Preview Duration Unavailable"))


def _get_reusable_full_voice_preview(params, voice_mode: str) -> dict | None:
    """
    返回与当前生成参数完全匹配的完整试听缓存。

    只复用完整文案试听，短音色样例永远不能进入正式任务。指纹统一覆盖文案、
    Provider、音色、语速、音量和非敏感配置摘要；任何参数变化都会自然回退到
    正常 TTS 流程。字幕时间轴和有效时长同样是必需条件，避免只复用音频后让
    Edge 字幕链路失去 SubMaker。
    """
    if voice_mode != VOICE_MODE_TTS:
        return None

    script_content = str(params.video_script or "").strip()
    selected_tts_server = config.ui.get("tts_server", "azure-tts-v1")
    if (
        not script_content
        or not params.voice_name
        # 正式视频会在 MoviePy 合成阶段统一应用配音音量；部分 Provider 又会
        # 在 TTS 阶段直接写入音量增益。非默认音量下复用试听可能造成二次增益，
        # 因此先保守回退原流程，避免为少量场景引入 Provider 特判。
        or not math.isclose(float(params.voice_volume), 1.0)
    ):
        return None

    expected_fingerprint = _voice_preview_fingerprint(
        preview_type="full",
        content=script_content,
        tts_server=selected_tts_server,
        voice_name=params.voice_name,
        voice_rate=params.voice_rate,
        voice_volume=params.voice_volume,
        provider_signature=_get_voice_preview_provider_signature(selected_tts_server),
    )
    cached_preview = st.session_state.get("voice_preview_audio")
    if (
        not cached_preview
        or cached_preview.get("fingerprint") != expected_fingerprint
        or cached_preview.get("preview_type") != "full"
        or not cached_preview.get("audio_bytes")
        or cached_preview.get("sub_maker") is None
    ):
        return None

    duration = cached_preview.get("duration")
    if (
        not isinstance(duration, (int, float))
        or not math.isfinite(duration)
        or duration <= 0
    ):
        return None

    return {
        "audio_bytes": bytes(cached_preview["audio_bytes"]),
        "duration": float(duration),
        "sub_maker": cached_preview["sub_maker"],
        "script": script_content,
        "voice_name": params.voice_name,
        "voice_rate": float(params.voice_rate),
        "voice_volume": float(params.voice_volume),
    }


def _sync_minimax_tts_api_key_input():
    """
    同步 MiniMax TTS 密码控件，并返回当前有效 Key。

    TTS 专用 Key 为空时允许复用 MiniMax LLM Key。共享 Key 只用于当前控件和
    请求，不自动复制到 [minimax_tts]，避免同一凭证在配置文件中重复维护。
    """
    widget_key = "minimax_tts_api_key_input"
    configured_key = str(config.minimax_tts.get("api_key", "") or "").strip()
    shared_key = str(
        config.app.get("minimax_api_key", "") or os.getenv("MINIMAX_API_KEY", "") or ""
    ).strip()
    effective_key = configured_key or shared_key
    had_widget_state = widget_key in st.session_state
    entered_key = str(st.session_state.get(widget_key, "") or "").strip()

    if not entered_key and effective_key:
        # 浏览器重连可能重放空密码状态。恢复已配置凭证，防止空值覆盖配置，
        # 同时确保当前 rerun 的试听请求可以直接使用有效 Key。
        st.session_state[widget_key] = effective_key
        entered_key = effective_key
        if had_widget_state:
            logger.debug("restored MiniMax TTS API key after empty session replay")
    elif not had_widget_state:
        st.session_state[widget_key] = effective_key
        entered_key = effective_key

    if entered_key and entered_key != effective_key:
        _set_runtime_config("minimax_tts", "api_key", entered_key)

    return entered_key


def _get_cached_minimax_voices(api_key: str, endpoint: str) -> list[dict[str, str]]:
    """按站点和凭证摘要读取当前会话中的 MiniMax 音色查询结果。"""
    cache = st.session_state.get("minimax_tts_voice_catalog_cache", {})
    cache_key = f"{endpoint}|{_credential_signature(api_key)}"
    cached_voices = cache.get(cache_key, [])
    return cached_voices if isinstance(cached_voices, list) else []


def _cache_minimax_voices(
    api_key: str,
    endpoint: str,
    voices: list[dict[str, str]],
):
    """缓存主动查询到的音色，避免普通控件 rerun 后重复请求 MiniMax。"""
    cache = st.session_state.setdefault("minimax_tts_voice_catalog_cache", {})
    cache_key = f"{endpoint}|{_credential_signature(api_key)}"
    cache[cache_key] = voices


def _render_minimax_tts_settings() -> tuple[list[str], dict[str, str]]:
    """渲染 MiniMax TTS 配置，并返回统一音色选择器使用的选项和文案。"""
    effective_api_key = _sync_minimax_tts_api_key_input()
    effective_api_key = st.text_input(
        tr("MiniMax TTS API Key"),
        type="password",
        key="minimax_tts_api_key_input",
    ).strip()

    dedicated_key = str(config.minimax_tts.get("api_key", "") or "").strip()
    minimax_tts_endpoints = [voice.MINIMAX_TTS_GLOBAL_URL, voice.MINIMAX_TTS_CN_URL]
    effective_endpoint = voice.get_minimax_tts_endpoint()
    if effective_endpoint not in minimax_tts_endpoints:
        effective_endpoint = voice.MINIMAX_TTS_GLOBAL_URL
    minimax_tts_base_url = stable_selectbox(
        tr("MiniMax TTS Endpoint"),
        options=minimax_tts_endpoints,
        default_value=effective_endpoint,
        key="minimax_tts_endpoint_select",
        # 复用 LLM Key 时必须跟随 LLM 所在区域，避免界面允许选择一个实际
        # 不会生效的地址；填写独立 TTS Key 后即可单独选择站点。
        disabled=not dedicated_key,
    )
    if dedicated_key:
        _set_runtime_config("minimax_tts", "base_url", minimax_tts_base_url)

    configured_model = config.minimax_tts.get(
        "model_id", voice.MINIMAX_TTS_DEFAULT_MODEL
    )
    if configured_model not in voice.MINIMAX_TTS_MODELS:
        configured_model = voice.MINIMAX_TTS_DEFAULT_MODEL
    minimax_tts_model = stable_selectbox(
        tr("MiniMax TTS Model"),
        options=list(voice.MINIMAX_TTS_MODELS),
        default_value=configured_model,
        key="minimax_tts_model_select",
    )
    _set_runtime_config("minimax_tts", "model_id", minimax_tts_model)

    if st.button(
        tr("Load MiniMax Voices"),
        key="load_minimax_voices_button",
        icon=":material/refresh:",
        use_container_width=True,
    ):
        try:
            available_voices = voice.get_minimax_voice_catalog(
                api_key=effective_api_key,
                endpoint=minimax_tts_base_url,
                voice_type="all",
            )
        except Exception as exc:
            # 这里必须把异常暴露给用户并记录日志。账号区域不匹配、Key 权限不足
            # 或网络失败都很常见，静默返回空列表会让用户误以为账号没有音色。
            logger.warning(f"load MiniMax voices failed: {exc}")
            st.error(tr("MiniMax Voices Load Failed").format(error=str(exc)))
        else:
            _cache_minimax_voices(
                effective_api_key,
                minimax_tts_base_url,
                available_voices,
            )
            st.success(tr("MiniMax Voices Loaded").format(count=len(available_voices)))

    available_voices = _get_cached_minimax_voices(
        effective_api_key,
        minimax_tts_base_url,
    )
    voice_labels = {
        f"minimax:{item['voice_id']}": (
            f"{item['voice_name']} ({item['voice_id']})"
            if item["voice_name"] != item["voice_id"]
            else item["voice_id"]
        )
        for item in available_voices
    }
    configured_voice_id = str(
        config.minimax_tts.get("voice_id", voice.MINIMAX_TTS_DEFAULT_VOICE)
        or voice.MINIMAX_TTS_DEFAULT_VOICE
    ).strip()
    configured_voice = f"minimax:{configured_voice_id}"
    # 尚未点击获取音色、接口暂时不可用或配置使用列表外克隆音色时，仍保留
    # 当前 Voice ID，确保原有生成流程不依赖远端音色查询结果。
    voice_labels.setdefault(configured_voice, configured_voice_id)
    return list(voice_labels), voice_labels


def _sync_elevenlabs_api_key_input():
    """
    同步 ElevenLabs 密码控件、持久化配置和环境变量，并返回当前有效 Key。

    Streamlit 在浏览器标签页连接到重启后的服务时，可能重放一个空的密码控件
    状态。这个空值无法与用户主动清空可靠区分，因此当配置文件或环境变量仍有
    Key 时，优先恢复有效值，防止空状态覆盖配置并确保本次 rerun 能立即加载
    音色。需要彻底删除 Key 时应修改配置文件或环境变量，避免重连误判。
    """
    widget_key = "elevenlabs_api_key_input"
    configured_key = str(config.elevenlabs.get("api_key", "") or "").strip()
    env_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    effective_key = configured_key or env_key
    had_widget_state = widget_key in st.session_state
    entered_key = str(st.session_state.get(widget_key, "") or "").strip()

    if not entered_key and effective_key:
        # 重连后的空状态不能覆盖有效凭证，同时必须在渲染音色列表之前恢复，
        # 否则配置文件虽然没有被清空，当前页面仍会使用空 Key 请求 ElevenLabs。
        st.session_state[widget_key] = effective_key
        entered_key = effective_key
        if had_widget_state:
            logger.debug("restored ElevenLabs API key after empty session replay")
    elif not had_widget_state:
        # 先初始化再创建控件，避免同时传 value 和 session_state 触发 Streamlit
        # 的默认值冲突警告；没有任何 Key 时初始化为空即可。
        st.session_state[widget_key] = entered_key

    if entered_key and entered_key != effective_key:
        # 用户主动输入的新值才落入 config.toml。环境变量作为有效值回填时不会
        # 被复制到文件，容器或部署平台注入的密钥仍只保留在运行环境中。
        for cache_key in list(st.session_state.keys()):
            if str(cache_key).startswith("elevenlabs_voices_"):
                del st.session_state[cache_key]
        _set_runtime_config("elevenlabs", "api_key", entered_key)

    return entered_key


def _render_elevenlabs_api_key_input(label_key):
    """
    渲染 ElevenLabs TTS 与配乐共用的唯一 API Key 输入状态。

    同一页面若为 TTS 和配乐分别使用两个 widget key，Streamlit 会各自保留旧值，
    后渲染的输入框还会覆盖共享配置。这里统一使用一个 key，并集中处理环境变量
    回填、配置更新和音色缓存失效，确保界面显示与后台任务始终读取同一个值。
    """
    _sync_elevenlabs_api_key_input()
    return st.text_input(
        tr(label_key),
        type="password",
        key="elevenlabs_api_key_input",
    ).strip()


def _sync_fish_audio_api_key_input():
    """Restore a saved Fish Audio key before Streamlit can replay an empty widget."""
    widget_key = "fish_audio_api_key_input"
    configured_key = str(config.fish_audio.get("api_key", "") or "").strip()
    env_key = os.getenv("FISH_API_KEY", "").strip()
    effective_key = configured_key or env_key
    had_widget_state = widget_key in st.session_state
    entered_key = str(st.session_state.get(widget_key, "") or "").strip()

    if not entered_key and effective_key:
        st.session_state[widget_key] = effective_key
        entered_key = effective_key
        if had_widget_state:
            logger.debug("restored Fish Audio API key after empty session replay")
    elif not had_widget_state:
        st.session_state[widget_key] = entered_key

    if entered_key and entered_key != effective_key:
        _set_runtime_config("fish_audio", "api_key", entered_key)

    return entered_key


def _render_background_music_settings(params, elevenlabs_api_key_rendered=False):
    """渲染背景音乐来源与音量设置，并返回本次待保存的上传文件。"""
    uploaded_bgm_file = None
    previous_bgm_type = st.session_state.get("last_rendered_bgm_type")
    st.divider()
    bgm_options = [
        (tr("No Background Music"), ""),
        (tr("Random Background Music"), "random"),
        (tr("Custom Background Music"), "custom"),
        (tr("Sonilo Background Music"), "sonilo"),
        (tr("ElevenLabs Background Music"), "elevenlabs"),
    ]
    selected_bgm_type = stable_selectbox(
        tr("Background Music Source"),
        options=[value for _, value in bgm_options],
        default_value=_saved_ui_choice(
            "bgm_type",
            [value for _, value in bgm_options],
            "random",
        ),
        key="bgm_type_select",
        format_func=lambda value: dict((v, label) for label, v in bgm_options)[value],
    )
    params.bgm_type = selected_bgm_type
    _set_runtime_config("ui", "bgm_type", params.bgm_type)
    if params.bgm_type == "sonilo":
        configured_key = str(config.app.get("sonilo_api_key", "") or "").strip()
        effective_key = configured_key or os.getenv("SONILO_API_KEY", "").strip()
        entered_key = st.text_input(
            tr("Sonilo API Key"),
            value=effective_key,
            type="password",
            key="sonilo_api_key_input",
        ).strip()
        # 用户要求已配置的 Key 直接回填到密码输入框。配置值优先于环境变量；
        # 仅当用户确实修改输入或本来就使用配置时写回，避免把环境变量中的 Key
        # 在无操作的情况下复制进 config.toml。
        if configured_key or entered_key != effective_key:
            _set_runtime_config("app", "sonilo_api_key", entered_key)
    elif params.bgm_type == "elevenlabs":
        if elevenlabs_api_key_rendered:
            # TTS 区域已经渲染共享输入框时不再创建第二个 widget，避免两个独立
            # session_state 值互相覆盖。说明文字帮助用户定位上方的共用配置。
            st.caption(tr("ElevenLabs API Key Help"))
        else:
            _render_elevenlabs_api_key_input("ElevenLabs Music API Key")

    bgm_volume_options = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    params.bgm_volume = stable_selectbox(
        tr("Background Music Volume"),
        options=bgm_volume_options,
        default_value=_saved_ui_choice("bgm_volume", bgm_volume_options, 0.2),
        key="bgm_volume_select",
        format_func=lambda value: f"{int(value * 100)}%",
        disabled=not params.bgm_type,
    )
    _set_runtime_config("ui", "bgm_volume", params.bgm_volume)
    bgm_enabled = bgm_service.should_use_bgm(params.bgm_type, params.bgm_volume)

    if params.bgm_type == "custom":
        uploaded_bgm_file = st.file_uploader(
            tr("Upload Background Music"),
            type=[
                extension.removeprefix(".")
                for extension in bgm_service.SUPPORTED_BGM_EXTENSIONS
            ],
            accept_multiple_files=False,
            key="custom_bgm_uploader",
            help=tr("Upload Background Music Help"),
            # Streamlit 默认会在控件上展示全局 200MB 上限。这里必须与服务层
            # 30MB 硬限制保持一致，避免界面允许选择、提交时才被服务端拒绝。
            max_upload_size=bgm_service.MAX_BGM_UPLOAD_BYTES // (1024 * 1024),
        )
        if uploaded_bgm_file is not None and bgm_enabled:
            try:
                safe_name = bgm_service.sanitize_upload_filename(uploaded_bgm_file.name)
                # Streamlit 在调整音量等任意控件后都会重新执行页面。使用内容哈希
                # 区分上传文件，并在当前会话内缓存完整解码结果，既不能只凭同名、
                # 同大小文件误用旧结果，也避免每次 rerun 都重复调用 FFmpeg。
                validation_key = (
                    safe_name,
                    uploaded_bgm_file.size,
                    hashlib.sha256(uploaded_bgm_file.getbuffer()).hexdigest(),
                )
                cached_validation = st.session_state.get("custom_bgm_validation")
                if (
                    not cached_validation
                    or cached_validation.get("key") != validation_key
                ):
                    try:
                        bgm_service.validate_bgm_upload(
                            uploaded_bgm_file.name, uploaded_bgm_file
                        )
                    except bgm_service.BgmUploadError as exc:
                        cached_validation = {
                            "key": validation_key,
                            "error": str(exc),
                            "error_type": "upload",
                        }
                        # 同一个文件指纹的失败结果会进入会话缓存，因此这里只在
                        # 首次真实执行校验时记录一次，避免普通控件 rerun 刷屏。
                        logger.warning(
                            "WebUI background music validation rejected: "
                            f"name={safe_name}, error={str(exc)}"
                        )
                    except bgm_service.BgmServiceError as exc:
                        cached_validation = {
                            "key": validation_key,
                            "error": str(exc),
                            "error_type": "service",
                        }
                        logger.error(
                            "WebUI background music validation failed: "
                            f"name={safe_name}, error={str(exc)}"
                        )
                    else:
                        cached_validation = {
                            "key": validation_key,
                            "error": "",
                            "error_type": "",
                        }
                    st.session_state["custom_bgm_validation"] = cached_validation

                if cached_validation.get("error"):
                    if cached_validation.get("error_type") == "service":
                        raise bgm_service.BgmServiceError(cached_validation["error"])
                    raise bgm_service.BgmUploadError(cached_validation["error"])
            except bgm_service.BgmUploadError:
                # 非法文件不能沿用上一次有效上传的名称，否则任务参数可能仍指向
                # 历史 BGM。保留 UploadedFile 返回值，让用户点击生成时仍会被最终
                # 服务端校验拦截，而不是静默生成一条没有背景音乐的视频。
                params.bgm_file = ""
                st.error(tr("Invalid Background Music"))
            except bgm_service.BgmServiceError:
                params.bgm_file = ""
                st.error(tr("Background Music Validation Failed"))
            else:
                # 完整解码校验通过后才展示播放器和“已就绪”。文件仍只在点击
                # 生成时持久化，用户仅预览或随后移除文件不会污染 storage/bgm。
                uploaded_mime_type = str(getattr(uploaded_bgm_file, "type", "") or "")
                preview_mime_type = (
                    uploaded_mime_type
                    if uploaded_mime_type.startswith("audio/")
                    else mimetypes.guess_type(safe_name)[0] or "audio/mpeg"
                )
                st.audio(uploaded_bgm_file, format=preview_mime_type)
                st.info(f"{tr('Background Music Ready')}: {safe_name}")
                params.bgm_file = safe_name

        # Streamlit 会在条件控件暂时不渲染时清理其 widget state。
        # 从其它 BGM 来源切回时用已持久化值恢复；同一来源下
        # 用户主动清空时 previous_bgm_type 不变，因此不会被旧值反弹。
        if previous_bgm_type != "custom":
            st.session_state["custom_bgm_file_input"] = _saved_ui_text(
                "custom_bgm_file"
            )
        custom_bgm_file = st.text_input(
            tr("Custom Background Music File"),
            key="custom_bgm_file_input",
            disabled=uploaded_bgm_file is not None,
        )
        _set_runtime_config(
            "ui", "custom_bgm_file", custom_bgm_file.strip()
        )
        if uploaded_bgm_file is None and custom_bgm_file and bgm_enabled:
            # 文件名由服务层映射到 storage/bgm 或 resource/songs 后校验，
            # UI 不接受两个白名单目录之外的任意路径。
            params.bgm_file = custom_bgm_file.strip()
        elif not bgm_enabled:
            # 上传控件继续保留用户已选择的文件，调高音量后的下一次 rerun 会自动
            # 完整校验；当前任务参数必须清空，避免 0 音量任务保存或解析该文件。
            params.bgm_file = ""

    if params.bgm_type == "sonilo":
        if previous_bgm_type != "sonilo":
            st.session_state["sonilo_bgm_prompt_input"] = _saved_ui_text(
                "sonilo_bgm_prompt",
                max_length=sonilo_service.MAX_PROMPT_LENGTH,
            )
        params.video_music_prompt = st.text_input(
            tr("Sonilo Music Prompt"),
            key="sonilo_bgm_prompt_input",
            max_chars=sonilo_service.MAX_PROMPT_LENGTH,
            help=tr("Sonilo Music Prompt Help"),
        ).strip()
        _set_runtime_config(
            "ui", "sonilo_bgm_prompt", params.video_music_prompt
        )
        if params.video_count > 1:
            st.warning(tr("Sonilo Multiple Videos Warning"))
        if st.button(
            tr("Test Sonilo Connection"),
            key="test_sonilo_connection_button",
            use_container_width=True,
        ):
            try:
                sonilo_service.test_connection()
            except sonilo_service.SoniloError as exc:
                logger.warning(f"Sonilo connection test failed: {exc}")
                st.error(tr("Sonilo Connection Test Failed").format(error=str(exc)))
            else:
                st.success(tr("Sonilo Connection Test Succeeded"))
    elif params.bgm_type == "elevenlabs":
        if previous_bgm_type != "elevenlabs":
            st.session_state["elevenlabs_music_prompt_input"] = _saved_ui_text(
                "elevenlabs_music_prompt",
                max_length=elevenlabs_music_service.MAX_PROMPT_LENGTH,
            )
        params.video_music_prompt = st.text_input(
            tr("ElevenLabs Music Prompt"),
            key="elevenlabs_music_prompt_input",
            max_chars=elevenlabs_music_service.MAX_PROMPT_LENGTH,
            help=tr("ElevenLabs Music Prompt Help"),
        ).strip()
        _set_runtime_config(
            "ui", "elevenlabs_music_prompt", params.video_music_prompt
        )
        if params.video_count > 1:
            st.warning(tr("ElevenLabs Multiple Videos Warning"))
        if st.button(
            tr("Test ElevenLabs Connection"),
            key="test_elevenlabs_music_connection_button",
            use_container_width=True,
        ):
            try:
                elevenlabs_music_service.test_connection()
            except elevenlabs_music_service.ElevenLabsPaidPlanRequiredError:
                st.error(tr("ElevenLabs Paid Plan Required"))
            except elevenlabs_music_service.ElevenLabsMusicError as exc:
                logger.warning(f"ElevenLabs connection test failed: {exc}")
                st.error(tr("ElevenLabs Connection Test Failed").format(error=str(exc)))
            else:
                st.success(tr("ElevenLabs Connection Test Succeeded"))
    if params.bgm_type == "sonilo" and bgm_enabled and not sonilo_service.is_enabled():
        # 音量为 0 时任务层不会生成或混合 Sonilo 配乐，因此无需提示 Key；
        # 该判断与任务入口共用服务层规则，避免界面提示和实际执行条件分叉。
        st.warning(tr("Sonilo API Key Required"))
    elif (
        params.bgm_type == "elevenlabs"
        and bgm_enabled
        and not elevenlabs_music_service.is_enabled()
    ):
        st.warning(tr("ElevenLabs API Key Required"))
    st.session_state["last_rendered_bgm_type"] = params.bgm_type
    return uploaded_bgm_file


def _render_audio_settings(
    panel,
    params,
    *,
    preview_script=None,
    preview_voice_name=None,
):
    """渲染音频设置并返回上传音频与当前配音模式。"""
    with panel:
        with st.container(border=True):
            st.write(tr("Audio Settings"))

            # 配音方式是音频设置的一级状态，负责明确区分自动配音、用户上传和无配音。
            # 旧配置没有 voice_mode 时，根据原 tts_server 的无配音哨兵保持兼容。
            saved_tts_server = config.ui.get("tts_server", "azure-tts-v1")
            saved_voice_mode = config.ui.get("voice_mode")
            if saved_voice_mode not in {
                VOICE_MODE_TTS,
                VOICE_MODE_UPLOAD,
                VOICE_MODE_NONE,
            }:
                saved_voice_mode = (
                    VOICE_MODE_NONE
                    if saved_tts_server == voice.NO_VOICE_NAME
                    else VOICE_MODE_TTS
                )
            voice_mode_options = [VOICE_MODE_TTS, VOICE_MODE_UPLOAD, VOICE_MODE_NONE]
            voice_mode_labels = {
                VOICE_MODE_TTS: tr("Automatic Voiceover"),
                VOICE_MODE_UPLOAD: tr("Upload Voiceover"),
                VOICE_MODE_NONE: tr("No Voiceover"),
            }
            voice_mode = stable_segmented_control(
                tr("Voiceover Mode"),
                options=voice_mode_options,
                default_value=saved_voice_mode,
                key="voice_mode_control",
                format_func=lambda value: voice_mode_labels[value],
                width="stretch",
            )
            _set_runtime_config("ui", "voice_mode", voice_mode)
            st.caption(tr("Voiceover Workflow Hint"))
            tts_mode_enabled = voice_mode == VOICE_MODE_TTS
            if voice_mode != VOICE_MODE_UPLOAD:
                params.audio_timing_recognition_enabled = False
                _set_runtime_config("ui", "audio_timing_recognition_enabled", False)

            # Provider 下拉只负责选择自动配音服务；无配音已经由上方模式控制，
            # 不再作为 TTS Provider 混入列表，避免两个入口表达同一状态。
            tts_servers = [
                ("azure-tts-v1", "Azure TTS V1"),
                ("azure-tts-v2", "Azure TTS V2"),
                ("siliconflow", "SiliconFlow TTS"),
                ("gemini-tts", "Google Gemini TTS"),
                ("mimo-tts", "Xiaomi MiMo TTS"),
                ("minimax-tts", "MiniMax TTS"),
                ("elevenlabs", "ElevenLabs TTS"),
                ("chatterbox", "Chatterbox TTS"),
                ("fish_audio", "Fish Audio TTS"),
            ]

            tts_server_values = [server_value for server_value, _ in tts_servers]
            if saved_tts_server not in tts_server_values:
                saved_tts_server = "azure-tts-v1"

            if tts_mode_enabled:
                tts_server_widget_key = localized_widget_key("tts_server_select")
                tts_server_config_state_key = "tts_server_select_config_value_v3"
                last_tts_server_config = st.session_state.get(
                    tts_server_config_state_key
                )
                current_tts_server_state = st.session_state.get(tts_server_widget_key)
                if (
                    current_tts_server_state != saved_tts_server
                    and (
                        last_tts_server_config is None
                        or current_tts_server_state == last_tts_server_config
                    )
                ):
                    # A browser tab can reconnect after restart with an old
                    # selectbox value. If the tab is merely replaying the old
                    # config value, prefer the new persisted config; if the
                    # user actively chose a different value, keep that choice.
                    st.session_state[tts_server_widget_key] = saved_tts_server
                st.session_state[tts_server_config_state_key] = saved_tts_server

                selected_tts_server = stable_selectbox(
                    tr("Voiceover Service"),
                    options=tts_server_values,
                    default_value=saved_tts_server,
                    key="tts_server_select",
                    format_func=lambda value: dict(
                        (v, label) for v, label in tts_servers
                    )[value],
                )
            else:
                # 非自动配音模式不渲染 TTS 控件，但保留上次选择，切回后可以继续使用。
                selected_tts_server = saved_tts_server

            _set_runtime_config("ui", "tts_server", selected_tts_server)

            # 服务说明紧跟 Provider 选择，先告诉用户需要准备什么，再进入音色和
            # 凭证配置。没有说明的 Provider 不渲染空提示块。
            if tts_mode_enabled:
                provider_tips = get_tts_provider_tips(selected_tts_server)
                if provider_tips:
                    st.info(provider_tips)

            # MiniMax 只复用下方通用“配音声音”选择器。Provider 配置函数负责
            # 刷新远端音色并返回友好文案，不再额外渲染 Voice ID 和音色下拉框。
            minimax_voices = []
            minimax_voice_labels = {}
            if tts_mode_enabled and selected_tts_server == "minimax-tts":
                minimax_voices, minimax_voice_labels = _render_minimax_tts_settings()

            # 根据选择的TTS服务器获取声音列表
            filtered_voices = []
            saved_voice_name = config.ui.get("voice_name", "")
            elevenlabs_api_key_rendered = False

            if not tts_mode_enabled:
                # 上传音频和无配音模式不加载远程音色，减少无意义的网络请求和界面噪音。
                filtered_voices = []
            elif selected_tts_server == "siliconflow":
                # 获取硅基流动的声音列表
                filtered_voices = voice.get_siliconflow_voices()
            elif selected_tts_server == "gemini-tts":
                # 获取Gemini TTS的声音列表
                filtered_voices = voice.get_gemini_voices()
            elif selected_tts_server == "mimo-tts":
                # 获取 Xiaomi MiMo TTS 的预置音色列表
                filtered_voices = voice.get_mimo_voices()
            elif selected_tts_server == "minimax-tts":
                filtered_voices = minimax_voices
            elif selected_tts_server == "elevenlabs":
                # 音色列表位于 Key 输入框之前渲染，必须先统一恢复重连状态并读取
                # 配置/环境变量，否则页面会用空 Key 加载并缓存空音色列表。
                saved_elevenlabs_api_key = _sync_elevenlabs_api_key_input()
                cache_key = f"elevenlabs_voices_{saved_elevenlabs_api_key}"
                if cache_key not in st.session_state:
                    st.session_state[cache_key] = voice.get_elevenlabs_voices(
                        saved_elevenlabs_api_key
                    )
                filtered_voices = st.session_state[cache_key]
            elif selected_tts_server == "chatterbox":
                # 自托管 Chatterbox 服务的预置音色（来自 [chatterbox] voices 配置）
                _sync_chatterbox_config_from_session_state()
                filtered_voices = voice.get_chatterbox_voices()
            elif selected_tts_server == "fish_audio":
                filtered_voices = voice.get_fish_audio_voices()
            else:
                # 获取Azure的声音列表
                all_voices = voice.get_all_azure_voices(filter_locals=None)

                # 根据选择的TTS服务器筛选声音
                for v in all_voices:
                    if selected_tts_server == "azure-tts-v2":
                        # V2版本的声音名称中包含"v2"
                        if "V2" in v:
                            filtered_voices.append(v)
                    else:
                        # V1版本的声音名称中不包含"v2"
                        if "V2" not in v:
                            filtered_voices.append(v)

                if selected_tts_server == "azure-tts-v1":
                    available_voice_regions = [
                        region
                        for region in AZURE_TTS_V1_REGION_ORDER
                        if _filter_azure_tts_v1_voices_by_region(
                            filtered_voices, region
                        )
                    ]
                    if available_voice_regions:
                        saved_voice_region = config.ui.get(
                            "azure_tts_v1_voice_region",
                            AZURE_TTS_V1_DEFAULT_REGION,
                        )
                        if saved_voice_region not in available_voice_regions:
                            saved_voice_region = (
                                AZURE_TTS_V1_DEFAULT_REGION
                                if AZURE_TTS_V1_DEFAULT_REGION
                                in available_voice_regions
                                else available_voice_regions[0]
                            )
                        selected_voice_region = stable_selectbox(
                            "声音地区",
                            options=available_voice_regions,
                            default_value=saved_voice_region,
                            key="azure_tts_v1_voice_region_select",
                        )
                        _set_runtime_config(
                            "ui", "azure_tts_v1_voice_region", selected_voice_region
                        )
                        filtered_voices = _filter_azure_tts_v1_voices_by_region(
                            filtered_voices, selected_voice_region
                        )

            def _friendly(v):
                if voice.is_no_voice(v):
                    return tr("No Voice Selected")
                if voice.is_elevenlabs_voice(v):
                    parts = v.split(":", 2)
                    return parts[2] if len(parts) >= 3 else v
                if voice.is_chatterbox_voice(v):
                    name = v.split(":", 1)[1] if ":" in v else v
                    return name.replace("-Female", "").replace("-Male", "")
                if voice.is_minimax_voice(v):
                    return minimax_voice_labels.get(v, v.split(":", 1)[1])
                if voice.is_fish_audio_voice(v):
                    parts = v.split(":", 2)
                    display_name = parts[2] if len(parts) >= 3 else v
                    return (
                        display_name.replace("Female", tr("Female"))
                        .replace("Male", tr("Male"))
                    )
                return (
                    v.replace("Female", tr("Female"))
                    .replace("Male", tr("Male"))
                    .replace("Neural", "")
                )

            friendly_names = {v: _friendly(v) for v in filtered_voices}

            # Gemini 旧目录把推测的性别放在值里（例如 Charon-Male）。按基础
            # voice name 映射到新的官方风格值，升级后继续保留用户原来的音色。
            if (
                selected_tts_server == "gemini-tts"
                and saved_voice_name not in friendly_names
            ):
                saved_gemini_voice = voice.parse_gemini_voice_name(saved_voice_name)
                saved_voice_name = next(
                    (
                        candidate
                        for candidate in filtered_voices
                        if voice.parse_gemini_voice_name(candidate)
                        == saved_gemini_voice
                    ),
                    saved_voice_name,
                )

            saved_voice_name_index = 0

            # 检查保存的声音是否在当前筛选的声音列表中
            if saved_voice_name in friendly_names:
                saved_voice_name_index = list(friendly_names.keys()).index(
                    saved_voice_name
                )
            elif (
                selected_tts_server == "azure-tts-v1"
                and AZURE_TTS_V1_DEFAULT_VOICE in friendly_names
            ):
                saved_voice_name_index = list(friendly_names.keys()).index(
                    AZURE_TTS_V1_DEFAULT_VOICE
                )
            else:
                # 如果不在，则根据当前UI语言选择一个默认声音
                for i, v in enumerate(filtered_voices):
                    if v.lower().startswith(st.session_state["ui_language"].lower()):
                        saved_voice_name_index = i
                        break

            # 如果没有找到匹配的声音，使用第一个声音
            if saved_voice_name_index >= len(friendly_names) and friendly_names:
                saved_voice_name_index = 0

            # 确保有声音可选
            if tts_mode_enabled and friendly_names:
                voice_name = stable_selectbox(
                    tr("Voiceover Voice"),
                    options=list(friendly_names.keys()),
                    default_value=list(friendly_names.keys())[saved_voice_name_index],
                    key=f"speech_synthesis_select_{selected_tts_server}",
                    format_func=lambda value: friendly_names.get(
                        value,
                        str(value).removeprefix("minimax:"),
                    ),
                    # MiniMax 支持用户直接输入列表外的克隆或生成音色 ID；其它
                    # Provider 维持原选择器行为，不扩大本次修改的影响范围。
                    accept_new_options=selected_tts_server == "minimax-tts",
                )

                if selected_tts_server == "minimax-tts":
                    custom_voice_id = str(voice_name or "").strip()
                    if custom_voice_id and not voice.is_minimax_voice(custom_voice_id):
                        voice_name = f"minimax:{custom_voice_id}"
                    if voice.is_minimax_voice(voice_name):
                        _set_runtime_config(
                            "minimax_tts",
                            "voice_id",
                            voice_name.split(":", 1)[1],
                        )

                params.voice_name = voice_name
                if not voice.is_no_voice(voice_name):
                    # 占位 sentinel 仅用于非自动模式的禁用展示，不覆盖用户上一次
                    # 真正选择的音色，切回自动配音后可以恢复原设置。
                    _set_runtime_config("ui", "voice_name", voice_name)
            elif tts_mode_enabled:
                # 如果没有声音可选，显示提示信息
                st.warning(
                    tr(
                        "No voices available for the selected TTS server. Please select another server."
                    )
                )
                voice_name = ""
                params.voice_name = ""
                _set_runtime_config("ui", "voice_name", "")
            else:
                # 非自动配音模式不显示音色控件，只复用保存值维持参数结构稳定。
                voice_name = saved_voice_name or voice.NO_VOICE_NAME
                params.voice_name = voice_name

            # 当选择V2版本或者声音是V2声音时，显示服务区域和API key输入框
            if tts_mode_enabled and (
                selected_tts_server == "azure-tts-v2"
                or (voice_name and voice.is_azure_v2_voice(voice_name))
            ):
                saved_azure_speech_region = config.azure.get("speech_region", "")
                saved_azure_speech_key = config.azure.get("speech_key", "")
                azure_speech_region = st.text_input(
                    tr("Speech Region"),
                    value=saved_azure_speech_region,
                    key="azure_speech_region_input",
                )
                azure_speech_key = st.text_input(
                    tr("Speech Key"),
                    value=saved_azure_speech_key,
                    type="password",
                    key="azure_speech_key_input",
                )
                _set_runtime_config("azure", "speech_region", azure_speech_region)
                _set_runtime_config("azure", "speech_key", azure_speech_key)

            if tts_mode_enabled and selected_tts_server == "gemini-tts":
                # Gemini TTS 与 Gemini LLM 共用同一份密钥；在音频面板提供直接入口，
                # 用户无需先切换 LLM Provider 才能完成语音配置。
                gemini_tts_api_key = st.text_input(
                    tr("Gemini API Key"),
                    value=config.app.get("gemini_api_key", ""),
                    type="password",
                    key="gemini_tts_api_key_input",
                )
                _set_runtime_config("app", "gemini_api_key", gemini_tts_api_key)

            # 当选择硅基流动时，显示API key输入框和说明信息
            if tts_mode_enabled and (
                selected_tts_server == "siliconflow"
                or (voice_name and voice.is_siliconflow_voice(voice_name))
            ):
                saved_siliconflow_api_key = config.siliconflow.get("api_key", "")

                siliconflow_api_key = st.text_input(
                    tr("SiliconFlow API Key"),
                    value=saved_siliconflow_api_key,
                    type="password",
                    key="siliconflow_api_key_input",
                )

                _set_runtime_config("siliconflow", "api_key", siliconflow_api_key)

            # 当选择 Xiaomi MiMo TTS 时，复用 MiMo LLM provider 的 API Key。
            # 这样用户如果同时使用 MiMo 生成文案和语音，只需要维护一份密钥。
            if tts_mode_enabled and (
                selected_tts_server == "mimo-tts"
                or (voice_name and voice.is_mimo_voice(voice_name))
            ):
                saved_mimo_api_key = config.app.get("mimo_api_key", "")

                mimo_api_key = st.text_input(
                    tr("MiMo API Key"),
                    value=saved_mimo_api_key,
                    type="password",
                    key="mimo_tts_api_key_input",
                )

                _set_runtime_config("app", "mimo_api_key", mimo_api_key)

            # ElevenLabs API key section
            if tts_mode_enabled and (
                selected_tts_server == "elevenlabs"
                or (voice_name and voice.is_elevenlabs_voice(voice_name))
            ):
                _render_elevenlabs_api_key_input(
                    "ElevenLabs API Key",
                )
                elevenlabs_api_key_rendered = True

                _elevenlabs_models = [
                    "eleven_multilingual_v2",
                    "eleven_flash_v2_5",
                    "eleven_v3",
                ]
                saved_elevenlabs_model = config.elevenlabs.get(
                    "model_id", "eleven_multilingual_v2"
                )
                if saved_elevenlabs_model not in _elevenlabs_models:
                    saved_elevenlabs_model = "eleven_multilingual_v2"
                elevenlabs_model = stable_selectbox(
                    tr("ElevenLabs Model"),
                    options=_elevenlabs_models,
                    default_value=saved_elevenlabs_model,
                    key="elevenlabs_model_select",
                )
                _set_runtime_config("elevenlabs", "model_id", elevenlabs_model)

            # Fish Audio API settings section
            if tts_mode_enabled and (
                selected_tts_server == "fish_audio"
                or (voice_name and voice.is_fish_audio_voice(voice_name))
            ):
                _sync_fish_audio_api_key_input()
                fish_audio_api_key = st.text_input(
                    tr("Fish Audio API Key"),
                    type="password",
                    key="fish_audio_api_key_input",
                ).strip()
                _set_runtime_config("fish_audio", "api_key", fish_audio_api_key)

                _fish_audio_models = [
                    "s2.1-pro-free",
                    "s2.1-pro",
                    "s2-pro",
                ]
                saved_fish_model = (
                    config.fish_audio.get("model", "s2.1-pro-free")
                    if hasattr(config, "fish_audio") and isinstance(config.fish_audio, dict)
                    else "s2.1-pro-free"
                )
                if saved_fish_model not in _fish_audio_models:
                    saved_fish_model = "s2.1-pro-free"
                fish_model = stable_selectbox(
                    tr("Fish Audio Model"),
                    options=_fish_audio_models,
                    default_value=saved_fish_model,
                    key="fish_audio_model_select",
                )
                _set_runtime_config("fish_audio", "model", fish_model)

            # Chatterbox API settings section (self-hosted, OpenAI-compatible)
            if tts_mode_enabled and (
                selected_tts_server == "chatterbox"
                or (voice_name and voice.is_chatterbox_voice(voice_name))
            ):
                chatterbox_base_url = st.text_input(
                    tr("Chatterbox Base URL"),
                    value=config.chatterbox.get("base_url")
                    or DEFAULT_CHATTERBOX_BASE_URL,
                    key="chatterbox_base_url_input",
                    placeholder=tr("Chatterbox Base URL Placeholder"),
                )
                _set_runtime_config(
                    "chatterbox", "base_url", (chatterbox_base_url or "").strip()
                )

                chatterbox_api_key = st.text_input(
                    tr("Chatterbox API Key"),
                    value=config.chatterbox.get("api_key", ""),
                    type="password",
                    key="chatterbox_api_key_input",
                )
                _set_runtime_config("chatterbox", "api_key", chatterbox_api_key)

                chatterbox_model = st.text_input(
                    tr("Chatterbox Model"),
                    value=config.chatterbox.get("model_id") or DEFAULT_CHATTERBOX_MODEL,
                    key="chatterbox_model_input",
                )
                _set_runtime_config(
                    "chatterbox",
                    "model_id",
                    (chatterbox_model or DEFAULT_CHATTERBOX_MODEL).strip(),
                )

                _saved_chatterbox_voices = (
                    _parse_chatterbox_voices(config.chatterbox.get("voices"))
                    or DEFAULT_CHATTERBOX_VOICES
                )
                if isinstance(_saved_chatterbox_voices, list):
                    _saved_chatterbox_voices = ", ".join(_saved_chatterbox_voices)
                chatterbox_voices = st.text_input(
                    tr("Chatterbox Voices"),
                    value=str(_saved_chatterbox_voices or ""),
                    key="chatterbox_voices_input",
                    placeholder=tr("Chatterbox Voices Placeholder"),
                )
                _set_runtime_config(
                    "chatterbox",
                    "voices",
                    _parse_chatterbox_voices(chatterbox_voices),
                )

            # 三种模式只渲染当前任务真正需要的控件。自动配音可调音量和语速；
            # 上传音频只需要文件和音量；无配音不再展示无效设置。
            params.voice_name = (
                voice.NO_VOICE_NAME if voice_mode == VOICE_MODE_NONE else voice_name
            )
            params.voice_volume = 1.0
            params.voice_rate = 1.0
            uploaded_audio_file = None
            voice_volume_options = [0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0, 5.0]
            voice_rate_options = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.8, 2.0]

            if tts_mode_enabled:
                voice_control_cols = st.columns(2)
                with voice_control_cols[0]:
                    params.voice_volume = stable_selectbox(
                        tr("Voiceover Volume"),
                        options=voice_volume_options,
                        default_value=_saved_ui_choice(
                            "voice_volume", voice_volume_options, 1.0
                        ),
                        key="voice_volume_select",
                        format_func=lambda value: f"{int(value * 100)}%",
                        help=tr("Voiceover Volume Help"),
                    )

                with voice_control_cols[1]:
                    params.voice_rate = stable_selectbox(
                        tr("Voiceover Speed"),
                        options=voice_rate_options,
                        default_value=_saved_ui_choice(
                            "voice_rate", voice_rate_options, 1.0
                        ),
                        key="voice_rate_select",
                        format_func=lambda value: f"{value:.1f}×",
                        help=tr("Voiceover Speed Help"),
                    )
                _set_runtime_config("ui", "voice_volume", params.voice_volume)
                _set_runtime_config("ui", "voice_rate", params.voice_rate)

                # 试听必须位于音量和语速控件之后，确保调用使用当前控件值。
                # 批量入口可以只覆盖试听所用的文案和音色，不会把某个
                # 任务的参数写回批量统一设置。
                preview_params = params
                effective_preview_voice = voice_name
                if preview_script is not None or preview_voice_name:
                    preview_params = params.model_copy(deep=True)
                    if preview_script is not None:
                        preview_params.video_script = str(preview_script or "")
                    if preview_voice_name in friendly_names:
                        effective_preview_voice = preview_voice_name
                        preview_params.voice_name = preview_voice_name
                _render_voice_preview(
                    preview_params,
                    friendly_names,
                    selected_tts_server,
                    effective_preview_voice,
                )
            elif voice_mode == VOICE_MODE_UPLOAD:
                custom_audio_file_types = sorted(
                    extension.removeprefix(".") for extension in CUSTOM_AUDIO_EXTENSIONS
                )
                uploaded_audio_file = st.file_uploader(
                    tr("Upload Voiceover File"),
                    type=custom_audio_file_types
                    + [file_type.upper() for file_type in custom_audio_file_types],
                    accept_multiple_files=False,
                    key="custom_audio_file_uploader",
                    help=tr("Upload Voiceover File Help"),
                )
                st.caption(tr("Uploaded Voiceover Timing Hint"))
                audio_timing_recognition_disabled = not bool(
                    uploaded_audio_file
                ) or not bool(str(params.video_script or "").strip())
                params.audio_timing_recognition_enabled = st.checkbox(
                    tr("Audio Timing Recognition"),
                    value=bool(
                        config.ui.get("audio_timing_recognition_enabled", False)
                    )
                    and not audio_timing_recognition_disabled,
                    key="audio_timing_recognition_checkbox",
                    disabled=audio_timing_recognition_disabled,
                    help=tr("Audio Timing Recognition Help"),
                )
                _set_runtime_config(
                    "ui",
                    "audio_timing_recognition_enabled",
                    params.audio_timing_recognition_enabled,
                )
                if audio_timing_recognition_disabled:
                    st.caption(tr("Audio Timing Recognition Disabled Hint"))
                elif params.audio_timing_recognition_enabled:
                    st.info(tr("Audio Timing Recognition Fallback Hint"))
                params.voice_volume = stable_selectbox(
                    tr("Voiceover Volume"),
                    options=voice_volume_options,
                    default_value=_saved_ui_choice(
                        "voice_volume", voice_volume_options, 1.0
                    ),
                    key="voice_volume_select",
                    format_func=lambda value: f"{int(value * 100)}%",
                    help=tr("Voiceover Volume Help"),
                )
                _set_runtime_config("ui", "voice_volume", params.voice_volume)
                if uploaded_audio_file:
                    st.audio(uploaded_audio_file, format="audio/mp3")
                    st.info(
                        tr(
                            "Custom audio will be used directly. TTS synthesis will be skipped for this task."
                        )
                    )
            uploaded_bgm_file = _render_background_music_settings(
                params,
                elevenlabs_api_key_rendered=elevenlabs_api_key_rendered,
            )
    return uploaded_audio_file, uploaded_bgm_file, voice_mode, friendly_names


def _render_subtitle_settings(panel, params, *, preview_script=None):
    """渲染字幕设置并更新生成参数。"""
    with panel:
        with st.container(border=True):
            st.write(tr("Subtitle Settings"))
            st.session_state.setdefault(
                "subtitle_enabled_checkbox",
                _saved_ui_bool(
                    "subtitle_enabled",
                    DEFAULT_SUBTITLE_SETTINGS["subtitle_enabled"],
                ),
            )
            params.subtitle_enabled = st.checkbox(
                tr("Enable Subtitles"),
                key="subtitle_enabled_checkbox",
            )
            _set_runtime_config("ui", "subtitle_enabled", params.subtitle_enabled)
            subtitle_settings_disabled = not params.subtitle_enabled
            params.short_voiceover_subtitles = st.checkbox(
                "口播短字幕（每行不超过 9 个汉字）",
                key="short_voiceover_subtitles_checkbox",
                disabled=subtitle_settings_disabled,
                help="先把标点统一成句号，再按适合停顿的位置拆短句；只影响字幕，不改口播文案。",
            )

            uploaded_font = st.file_uploader(
                "添加字幕字体",
                type=["ttf", "ttc"],
                key="subtitle_font_uploader",
                disabled=subtitle_settings_disabled,
                help="支持 TTF、TTC，单个文件不超过 100 MB。字体只保存在本机。",
            )
            if uploaded_font is not None:
                upload_digest = hashlib.sha256(uploaded_font.getvalue()).hexdigest()
                if st.session_state.get("subtitle_font_upload_digest") != upload_digest:
                    try:
                        saved_font = font_library.save_uploaded_font(
                            uploaded_font, font_dir
                        )
                    except ValueError as exc:
                        st.session_state["subtitle_font_upload_error"] = str(exc)
                        st.session_state.pop("subtitle_font_upload_notice", None)
                    else:
                        get_all_fonts.clear()
                        _set_stable_widget_value("font_name_select", saved_font.name)
                        st.session_state["subtitle_font_upload_digest"] = upload_digest
                        st.session_state["subtitle_font_upload_notice"] = (
                            f"已添加并选中：{font_library.font_display_name(saved_font.name)}"
                        )
                        st.session_state.pop("subtitle_font_upload_error", None)
            if st.session_state.get("subtitle_font_upload_error"):
                st.warning(st.session_state["subtitle_font_upload_error"])
            elif st.session_state.get("subtitle_font_upload_notice"):
                st.success(st.session_state["subtitle_font_upload_notice"])

            font_names = get_all_fonts()
            saved_font_name = config.ui.get(
                "font_name", DEFAULT_SUBTITLE_SETTINGS["font_name"]
            )
            saved_font_name_index = 0
            if saved_font_name in font_names:
                saved_font_name_index = font_names.index(saved_font_name)
            params.font_name = stable_selectbox(
                tr("Font"),
                options=font_names,
                default_value=font_names[saved_font_name_index] if font_names else "",
                key="font_name_select",
                format_func=font_library.font_display_name,
                disabled=subtitle_settings_disabled,
            )
            _set_runtime_config("ui", "font_name", params.font_name)

            subtitle_positions = [
                (tr("Top"), "top"),
                (tr("Center"), "center"),
                (tr("Bottom"), "bottom"),
                (tr("Custom"), "custom"),
            ]
            saved_subtitle_position = config.ui.get(
                "subtitle_position", DEFAULT_SUBTITLE_SETTINGS["subtitle_position"]
            )
            saved_position_index = 2
            for i, (_, pos_value) in enumerate(subtitle_positions):
                if pos_value == saved_subtitle_position:
                    saved_position_index = i
                    break
            selected_subtitle_position = stable_selectbox(
                tr("Position"),
                options=[value for _, value in subtitle_positions],
                default_value=subtitle_positions[saved_position_index][1],
                key="subtitle_position_select",
                format_func=lambda value: dict(
                    (v, label) for label, v in subtitle_positions
                )[value],
                disabled=subtitle_settings_disabled,
            )
            params.subtitle_position = selected_subtitle_position
            _set_runtime_config("ui", "subtitle_position", params.subtitle_position)

            if params.subtitle_position == "custom":
                saved_custom_position = config.ui.get(
                    "custom_position", DEFAULT_SUBTITLE_SETTINGS["custom_position"]
                )
                try:
                    normalized_custom_position = min(
                        100.0,
                        max(
                            0.0,
                            float(
                                st.session_state.get(
                                    "custom_position_input", saved_custom_position
                                )
                            ),
                        ),
                    )
                except (TypeError, ValueError):
                    normalized_custom_position = float(saved_custom_position)
                st.session_state["custom_position_input"] = (
                    normalized_custom_position
                )
                params.custom_position = st.slider(
                    "字幕垂直位置（0 顶部 · 50 居中 · 100 底部）",
                    min_value=0.0,
                    max_value=100.0,
                    step=1.0,
                    key="custom_position_input",
                    disabled=subtitle_settings_disabled,
                )
                _set_runtime_config("ui", "custom_position", params.custom_position)

            # 非中文语言的颜色标签通常比中文更长。为颜色选择器保留适当宽度，
            # 避免标签换行，同时仍给字号滑块保留足够的可操作空间。
            font_cols = st.columns([0.42, 0.58])
            with font_cols[0]:
                saved_text_fore_color = config.ui.get(
                    "text_fore_color", DEFAULT_SUBTITLE_SETTINGS["text_fore_color"]
                )
                st.session_state.setdefault("font_color_picker", saved_text_fore_color)
                params.text_fore_color = st.color_picker(
                    tr("Font Color"),
                    key="font_color_picker",
                    disabled=subtitle_settings_disabled,
                )
                _set_runtime_config("ui", "text_fore_color", params.text_fore_color)

            with font_cols[1]:
                saved_font_size = config.ui.get(
                    "font_size", DEFAULT_SUBTITLE_SETTINGS["font_size"]
                )
                st.session_state.setdefault("font_size_slider", saved_font_size)
                params.font_size = st.slider(
                    tr("Font Size"),
                    30,
                    100,
                    key="font_size_slider",
                    disabled=subtitle_settings_disabled,
                )
                _set_runtime_config("ui", "font_size", params.font_size)

            stroke_cols = st.columns([0.42, 0.58])
            with stroke_cols[0]:
                st.session_state.setdefault(
                    "stroke_color_picker",
                    _saved_ui_color(
                        "stroke_color", DEFAULT_SUBTITLE_SETTINGS["stroke_color"]
                    ),
                )
                params.stroke_color = st.color_picker(
                    tr("Stroke Color"),
                    key="stroke_color_picker",
                    disabled=subtitle_settings_disabled,
                )
                _set_runtime_config("ui", "stroke_color", params.stroke_color)
            with stroke_cols[1]:
                st.session_state.setdefault(
                    "stroke_width_slider",
                    _saved_ui_number(
                        "stroke_width",
                        DEFAULT_SUBTITLE_SETTINGS["stroke_width"],
                        0.0,
                        10.0,
                    ),
                )
                params.stroke_width = st.slider(
                    tr("Stroke Width"),
                    0.0,
                    10.0,
                    key="stroke_width_slider",
                    disabled=subtitle_settings_disabled,
                )
                _set_runtime_config("ui", "stroke_width", params.stroke_width)

            # 背景开关的本地化名称普遍比颜色标签更长，因此让开关占据略多空间。
            subtitle_bg_cols = st.columns([0.55, 0.45])
            saved_subtitle_background_enabled = config.ui.get(
                "subtitle_background_enabled",
                DEFAULT_SUBTITLE_SETTINGS["subtitle_background_enabled"],
            )
            st.session_state.setdefault(
                "subtitle_background_enabled_checkbox",
                saved_subtitle_background_enabled,
            )
            with subtitle_bg_cols[0]:
                subtitle_background_enabled = st.checkbox(
                    tr("Enable Subtitle Background"),
                    key="subtitle_background_enabled_checkbox",
                    disabled=subtitle_settings_disabled,
                )
            _set_runtime_config(
                "ui",
                "subtitle_background_enabled",
                subtitle_background_enabled,
            )

            # 背景颜色和圆角样式都从属于字幕背景开关。子控件始终保留在页面中，
            # 父开关关闭时统一禁用，避免一个控件消失而另一个控件禁用造成布局跳动。
            # 颜色值仍保存在 UI 配置中，重新启用背景后可以恢复用户之前的选择；
            # 传给生成服务的参数则设为 False，确保关闭状态不会实际渲染背景。
            saved_subtitle_background_color = config.ui.get(
                "subtitle_background_color",
                DEFAULT_SUBTITLE_SETTINGS["subtitle_background_color"],
            )
            st.session_state.setdefault(
                "subtitle_background_color_picker",
                saved_subtitle_background_color,
            )
            with subtitle_bg_cols[1]:
                selected_subtitle_background_color = st.color_picker(
                    tr("Subtitle Background Color"),
                    key="subtitle_background_color_picker",
                    disabled=subtitle_settings_disabled
                    or not subtitle_background_enabled,
                )
            _set_runtime_config(
                "ui",
                "subtitle_background_color",
                selected_subtitle_background_color,
            )
            params.text_background_color = (
                selected_subtitle_background_color
                if subtitle_background_enabled
                else False
            )

            saved_rounded_subtitle_background = config.ui.get(
                "rounded_subtitle_background",
                DEFAULT_SUBTITLE_SETTINGS["rounded_subtitle_background"],
            )
            # 背景关闭时，圆角背景没有可渲染的底色。这里禁用控件但保留原配置，
            # 用户下次重新开启字幕背景后，可以继续使用之前保存的圆角偏好。
            rounded_background_disabled = (
                subtitle_settings_disabled or not subtitle_background_enabled
            )
            st.session_state.setdefault(
                "rounded_subtitle_background_checkbox",
                saved_rounded_subtitle_background,
            )
            selected_rounded_subtitle_background = st.checkbox(
                tr("Rounded Subtitle Background"),
                help=tr("Rounded Subtitle Background Help"),
                disabled=rounded_background_disabled,
                key="rounded_subtitle_background_checkbox",
            )
            params.rounded_subtitle_background = (
                selected_rounded_subtitle_background
                if subtitle_background_enabled
                else False
            )
            if not subtitle_settings_disabled and subtitle_background_enabled:
                _set_runtime_config(
                    "ui",
                    "rounded_subtitle_background",
                    selected_rounded_subtitle_background,
                )

            if video.subtitle_colors_are_indistinguishable(params):
                # 同色配置仍然是合法的用户选择，因此只在字幕设置区域就近提示，
                # 不阻止生成。用户可以根据实际视觉需求决定是否继续。
                st.warning(tr("Subtitle Colors Are Indistinguishable"))

            subtitle_preview_text = (
                str(preview_script or "")
                if preview_script is not None
                else (params.video_script or params.video_subject)
            )
            selected_font_path = font_library.resolve_font_path(
                params.font_name, font_dir
            )
            if (
                params.subtitle_enabled
                and subtitle_preview_text
                and not video.subtitle_font_supports_text(
                    selected_font_path, subtitle_preview_text
                )
            ):
                st.warning(tr("Subtitle Font Does Not Support Text"))

            if params.subtitle_enabled:
                preview_text_mode = stable_selectbox(
                    "预览文案",
                    options=["first_caption", "custom"],
                    default_value="first_caption",
                    key="subtitle_preview_text_mode",
                    format_func=lambda value: {
                        "first_caption": "第一条字幕",
                        "custom": "自定义预览文字",
                    }[value],
                )
                if preview_text_mode == "custom":
                    st.session_state.setdefault(
                        "subtitle_preview_custom_text", "字幕效果预览"
                    )
                    preview_source_text = st.text_input(
                        "自定义预览文字",
                        key="subtitle_preview_custom_text",
                        max_chars=60,
                    )
                else:
                    preview_source_text = preview_service.preview_caption_text(
                        subtitle_preview_text,
                        params.video_subject,
                        max_length=18,
                    ) or "字幕效果预览"

                if params.short_voiceover_subtitles:
                    formatted_preview = subtitle.format_short_voiceover_subtitles(
                        preview_source_text
                    )
                    preview_source_text = next(
                        (
                            line.strip()
                            for line in formatted_preview.splitlines()
                            if line.strip()
                        ),
                        preview_source_text,
                    )

                preview_signature = (
                    preview_service.subtitle_style_preview_signature(
                        params, preview_source_text
                    )
                )

                refresh_preview = st.button(
                    "更新字幕预览",
                    key="refresh_subtitle_preview_button",
                    icon=":material/refresh:",
                    use_container_width=True,
                )
                try:
                    current_preview_image = (
                        preview_service.render_subtitle_style_preview(
                            params=params,
                            subtitle_text=preview_source_text,
                            font_path=selected_font_path,
                        )
                    )
                except Exception as exc:
                    logger.warning(f"subtitle style preview failed: {exc}")
                    st.warning("字幕效果预览暂时无法生成，请检查字体文件。")
                else:
                    if refresh_preview:
                        st.session_state["subtitle_preview_applied"] = True
                        st.session_state["subtitle_preview_signature"] = (
                            preview_signature
                        )
                        st.session_state["subtitle_preview_image"] = (
                            current_preview_image
                        )
                    applied_signature = st.session_state.get(
                        "subtitle_preview_signature"
                    )
                    preview_is_current = applied_signature == preview_signature
                    if st.session_state.get("subtitle_preview_applied") and preview_is_current:
                        st.success("预览已更新 · 当前字幕设置将用于成片。")
                    elif st.session_state.get("subtitle_preview_applied"):
                        st.info("字幕设置已变化，请点击“更新字幕预览”确认新效果。")
                    else:
                        st.caption("调整设置后点击“更新字幕预览”确认效果；生成视频会使用当前设置。")

                    displayed_preview = (
                        st.session_state.get("subtitle_preview_image")
                        if preview_is_current
                        else current_preview_image
                    )
                    with st.expander("字幕效果预览", expanded=True):
                        st.caption(
                            "规则：这里只显示一条样例字幕；短字幕最多 9 个汉字，画面最多显示两行，超出内容会以省略号提示。"
                        )
                        st.image(
                            displayed_preview,
                            caption="字幕效果预览",
                            use_container_width=False,
                        )

            if st.button(
                tr("Restore Default Subtitle Settings"),
                key="restore_default_subtitle_settings",
                icon=":material/restart_alt:",
                on_click=reset_subtitle_settings,
                use_container_width=True,
            ):
                st.toast(tr("Default Subtitle Settings Restored"))


def _effective_first_material_api_key(config_key):
    app_config_snapshot = config.snapshot_config_with_pending(config.app)
    api_keys = app_config_snapshot.get(config_key, [])
    if isinstance(api_keys, str):
        api_keys = [api_keys]
    for api_key in api_keys or []:
        clean_key = str(api_key or "").strip()
        if clean_key:
            return clean_key
    return ""


def _render_preview_cards():
    preview_state = st.session_state.get("pexels_effect_preview")
    if not preview_state:
        return

    cards = preview_state.get("cards") or []
    query = html.escape(str(preview_state.get("query") or ""))
    caption_text = html.escape(str(preview_state.get("caption") or ""))
    card_class = _preview_card_class(preview_state.get("orientation"))
    if not cards:
        st.info("没有找到可预览的 Pexels 画面")
        return

    with st.expander(f"首帧预览 · Pexels · {query}", expanded=False):
        columns = st.columns(3)
        for index, card in enumerate(cards):
            image_url = html.escape(str(card.get("image_url") or ""))
            page_url = html.escape(str(card.get("page_url") or "https://www.pexels.com"))
            creator = html.escape(str(card.get("creator") or "Pexels"))
            duration = card.get("duration")
            duration_label = f"{duration}s" if duration else "Pexels"
            duration_label = html.escape(str(duration_label))
            with columns[index % len(columns)]:
                st.markdown(
                    f"""
                    <a href="{page_url}" target="_blank" class="{card_class}">
                      <img src="{image_url}" alt="Pexels preview frame" />
                      <span class="mpt-preview-subtitle">{caption_text}</span>
                      <span class="mpt-preview-meta">{creator} · {duration_label}</span>
                    </a>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown(
            '<a href="https://www.pexels.com" target="_blank">图片由 Pexels 提供</a>',
            unsafe_allow_html=True,
        )


def _render_local_effect_preview():
    preview_state = st.session_state.get("local_effect_preview")
    if not preview_state or not preview_state.get("image_bytes"):
        return

    source_name = str(preview_state.get("source_name") or "本地素材")
    with st.expander(f"首帧预览 · 本地素材 · {source_name}", expanded=True):
        st.image(
            preview_state["image_bytes"],
            caption=f"当前画面与字幕效果 · {source_name}",
            use_container_width=False,
        )


def _preview_card_class(orientation):
    orientation = str(orientation or "").strip().lower()
    if orientation == "square":
        return "mpt-preview-card mpt-preview-card--square"
    if orientation == "landscape":
        return "mpt-preview-card mpt-preview-card--landscape"
    return "mpt-preview-card"


def _complete_video_script_signature(script):
    return hashlib.sha1(str(script or "").encode("utf-8")).hexdigest()


def _complete_workflow_script_signature(script):
    return st.session_state.get(
        "complete_video_authoritative_script_signature"
    ) or _complete_video_script_signature(script)


def _uploaded_file_bytes(upload):
    if hasattr(upload, "content"):
        return bytes(upload.content)
    if hasattr(upload, "getvalue"):
        return bytes(upload.getvalue())
    position = None
    try:
        position = upload.tell()
        upload.seek(0)
    except (AttributeError, OSError):
        pass
    try:
        return bytes(upload.read())
    finally:
        if position is not None:
            upload.seek(position)


def _serialize_script_segments(segments):
    return [
        {"index": item.index, "title": item.title, "text": item.text}
        for item in segments
    ]


def _segments_from_state(key="complete_video_explicit_segments"):
    values = st.session_state.get(key, []) or []
    try:
        return tuple(
            segmented_script.ScriptSegment(
                index=int(item["index"]),
                title=str(item.get("title") or ""),
                text=str(item["text"]),
            )
            for item in values
        )
    except (KeyError, TypeError, ValueError):
        return ()


def _material_input_signature(files, segments):
    digest = hashlib.sha256()
    for segment in segments:
        digest.update(f"{segment.index}\0{segment.title}\0{segment.text}\0".encode("utf-8"))
    for upload in files or []:
        digest.update(str(getattr(upload, "name", "material")).encode("utf-8"))
        digest.update(hashlib.sha256(_uploaded_file_bytes(upload)).digest())
    return digest.hexdigest()


def _run_local_visual_matching(
    files,
    segments,
    progress=None,
    match_progress=None,
):
    ordered = material_upload.sort_uploads_by_filename_number(files or [])
    cache_root = Path(utils.storage_dir("cache", create=True)) / "local-vision"
    staging_root = Path(utils.storage_dir("temp", create=True))
    staging_dir = staging_root / f"visual-match-{uuid4().hex}"
    staging_dir.mkdir(parents=True)
    try:
        paths = []
        for index, upload in enumerate(ordered, start=1):
            safe_name = material_upload.sanitize_material_filename(
                str(getattr(upload, "name", f"material-{index}"))
            )
            stage_path = staging_dir / safe_name
            stage_path.write_bytes(_uploaded_file_bytes(upload))
            paths.append(stage_path)

        def report(event):
            if event.stage == "analysis" and progress:
                progress(
                    event.current,
                    event.total,
                    event.filename,
                    event.cache_hit,
                )
            elif event.stage == "matching" and match_progress:
                match_progress(event.current, event.total)

        result = material_matching_workflow.match_persisted_materials(
            paths,
            segments,
            cache_root=cache_root,
            progress=report,
        )
        return result, result.name_by_id
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _apply_explicit_matching_params(
    params,
    *,
    segment_key="complete_video_explicit_segments",
    match_key="complete_video_material_matches",
    strategy_key="complete_video_material_match_strategy",
):
    segments = _segments_from_state(segment_key)
    if not segments:
        return
    params.script_segments = [
        ScriptSegmentParams(index=item.index, title=item.title, text=item.text)
        for item in segments
    ]
    params.video_script = "\n\n".join(item.text for item in segments)
    params.video_subject = params.video_script[:40]
    params.material_matches = [
        MaterialMatchParams.model_validate(item)
        for item in (st.session_state.get(match_key, []) or [])
    ]
    params.material_match_strategy = st.session_state.get(
        strategy_key, "filename_order"
    )
    params.match_materials_to_script = True
    params.audio_timing_recognition_enabled = True
    params.video_concat_mode = VideoConcatMode.sequential


def _is_complete_video_step_ready(step_name, script_signature=None):
    if not st.session_state.get(step_name):
        return False
    if script_signature is None:
        return True
    return st.session_state.get(f"{step_name}_script_signature") == script_signature


def _mark_complete_video_step_ready(step_name, script_signature=None):
    st.session_state[step_name] = True
    if script_signature is not None:
        st.session_state[f"{step_name}_script_signature"] = script_signature


def _reset_complete_video_workflow_for_script(script):
    script_signature = _complete_video_script_signature(script)
    previous_signature = st.session_state.get("complete_video_current_script_signature")
    if previous_signature == script_signature:
        return script_signature

    st.session_state["complete_video_current_script_signature"] = script_signature
    for step_name in (
        "complete_video_script_analyzed",
        "complete_video_materials_matched",
        "complete_video_audio_checked",
        "complete_video_preview_ready",
    ):
        st.session_state.pop(step_name, None)
        st.session_state.pop(f"{step_name}_script_signature", None)
    st.session_state.pop("complete_video_script_segment_count", None)
    st.session_state.pop("complete_video_script_segment_mode", None)
    st.session_state.pop("complete_video_storyboard_rows", None)
    st.session_state.pop("complete_video_explicit_segments", None)
    st.session_state.pop("complete_video_material_matches", None)
    st.session_state.pop("complete_video_material_match_rows", None)
    st.session_state.pop("complete_video_material_match_signature", None)
    return script_signature


def _get_complete_video_workflow_issues(
    params, mode, uploaded_files, uploaded_audio_file, voice_mode
):
    script = str(params.video_script or "").strip()
    script_signature = _complete_workflow_script_signature(script)
    issues = []
    if not script:
        issues.append("填写口播文案")
    if not _is_complete_video_step_ready(
        "complete_video_script_analyzed", script_signature
    ):
        issues.append("点击“识别文案”")

    has_uploaded_materials = bool(
        uploaded_files or st.session_state.get("local_video_materials", [])
    )
    if mode == "upload":
        if not has_uploaded_materials:
            issues.append("上传编号图片或视频素材")
        explicit_segments = _segments_from_state()
        if explicit_segments:
            current_material_count = len(uploaded_files or [])
            if current_material_count != len(explicit_segments):
                issues.append("让口播段数与素材数一致")
            elif not _is_complete_video_step_ready(
                "complete_video_materials_matched", script_signature
            ):
                issues.append("确认本地素材对应关系")
    elif not _is_complete_video_step_ready(
        "complete_video_materials_matched", script_signature
    ):
        issues.append("点击“一键识别并搜索素材”")

    if voice_mode == VOICE_MODE_UPLOAD and not uploaded_audio_file:
        issues.append("上传配音文件")
    if not _is_complete_video_step_ready(
        "complete_video_audio_checked", script_signature
    ):
        issues.append("确认配音字幕设置")
    if not _is_complete_video_step_ready(
        "complete_video_preview_ready", script_signature
    ):
        issues.append("完成首帧预览")
    return issues


def _split_batch_voiceover_scripts(raw_text):
    text = str(raw_text or "").strip()
    if not text:
        return []
    normalized = re.sub(r"\r\n?", "\n", text)
    normalized = re.sub(r"\n\s*(?:---+|###|##)\s*\n", "\n\n", normalized)
    chunks = [
        chunk.strip()
        for chunk in re.split(r"\n\s*\n+", normalized)
        if chunk.strip()
    ]
    if len(chunks) <= 1:
        numbered_chunks = re.split(
            r"(?m)^\s*(?:第?\d+[\.、:：]|[\-\*]\s+)",
            normalized,
        )
        chunks = [chunk.strip() for chunk in numbered_chunks if chunk.strip()]
    return chunks


def _render_effect_preview_controls(params, mode, uploaded_files):
    persisted_materials = st.session_state.get("local_video_materials", [])
    has_local_materials = bool(uploaded_files or persisted_materials)
    preview_strategy = preview_service.select_first_frame_preview_strategy(
        mode=mode,
        video_source=params.video_source,
        has_local_materials=has_local_materials,
    )
    preview_button = st.button(
        "生成首帧预览",
        use_container_width=True,
        type="secondary",
        key="preview_effect_frames_button",
        icon=":material/image_search:",
    )
    if preview_button:
        if preview_strategy == "local":
            subtitle_text = preview_service.preview_caption_text(
                params.video_script,
                params.video_subject,
                max_length=34,
            )
            if params.short_voiceover_subtitles and subtitle_text:
                formatted_preview = subtitle.format_short_voiceover_subtitles(
                    subtitle_text
                )
                subtitle_text = next(
                    (
                        line.strip()
                        for line in formatted_preview.splitlines()
                        if line.strip()
                    ),
                    subtitle_text,
                )
            selected_font_path = os.path.join(font_dir, params.font_name)
            try:
                preview_result = preview_service.render_local_first_frame_preview(
                    uploaded_files=uploaded_files,
                    persisted_materials=persisted_materials,
                    params=params,
                    subtitle_text=subtitle_text,
                    font_path=selected_font_path,
                )
            except Exception as exc:
                logger.warning(f"local first-frame preview failed: {exc}")
                st.error(f"本地素材首帧预览失败：{exc}")
            else:
                if preview_result:
                    st.session_state["local_effect_preview"] = preview_result
                    st.session_state.pop("pexels_effect_preview", None)
                    _mark_complete_video_step_ready(
                        "complete_video_preview_ready",
                        _complete_workflow_script_signature(params.video_script),
                    )
                else:
                    st.warning("请先上传至少一张图片或一个视频素材")
        else:
            api_key = _effective_first_material_api_key("pexels_api_keys")
            if not api_key:
                st.error(tr("Please Enter the Pexels API Key"))
            else:
                query = preview_service.build_preview_query(
                    params.video_terms,
                    params.video_subject,
                    params.video_script,
                )
                if not query:
                    st.warning(tr("Video Script and Subject Cannot Both Be Empty"))
                else:
                    orientation = _get_pexels_material_orientation(params)
                    with st.spinner("正在生成效果预览"):
                        try:
                            if preview_strategy == "pexels_image":
                                cards = preview_service.fetch_pexels_image_preview_items(
                                    query,
                                    api_key=api_key,
                                    orientation=orientation,
                                    limit=PREVIEW_FRAME_COUNT,
                                )
                            else:
                                cards = preview_service.fetch_pexels_preview_items(
                                    query,
                                    api_key=api_key,
                                    orientation=orientation,
                                    limit=PREVIEW_FRAME_COUNT,
                                )
                        except Exception as exc:
                            logger.warning(f"Pexels effect preview failed: {exc}")
                            st.error(f"效果预览失败：{exc}")
                        else:
                            st.session_state["pexels_effect_preview"] = {
                                "query": query,
                                "caption": preview_service.preview_caption_text(
                                    params.video_script,
                                    params.video_subject,
                                ),
                                "orientation": orientation,
                                "cards": cards,
                            }
                            if cards:
                                subtitle_text = preview_service.preview_caption_text(
                                    params.video_script,
                                    params.video_subject,
                                    max_length=34,
                                )
                                if params.short_voiceover_subtitles and subtitle_text:
                                    formatted_preview = (
                                        subtitle.format_short_voiceover_subtitles(
                                            subtitle_text
                                        )
                                    )
                                    subtitle_text = next(
                                        (
                                            line.strip()
                                            for line in formatted_preview.splitlines()
                                            if line.strip()
                                        ),
                                        subtitle_text,
                                    )
                                selected_font_path = font_library.resolve_font_path(
                                    params.font_name, font_dir
                                )
                                try:
                                    st.session_state["local_effect_preview"] = (
                                        preview_service.render_remote_first_frame_preview(
                                            image_url=cards[0]["image_url"],
                                            source_name=f"Pexels · {cards[0].get('creator') or '素材'}",
                                            params=params,
                                            subtitle_text=subtitle_text,
                                            font_path=selected_font_path,
                                        )
                                    )
                                except Exception as exc:
                                    logger.warning(
                                        f"Pexels final-style first-frame preview failed: {exc}"
                                    )
                                _mark_complete_video_step_ready(
                                    "complete_video_preview_ready",
                                    _complete_video_script_signature(
                                        params.video_script
                                    ),
                                )
                            if not cards:
                                st.warning("没有找到可预览的 Pexels 画面")

    _render_local_effect_preview()
    _render_preview_cards()


def _prime_complete_video_mode_defaults(mode):
    source = COMPLETE_VIDEO_MODE_DEFAULT_SOURCES.get(mode, "pexels")
    fit_mode = COMPLETE_VIDEO_MODE_DEFAULT_FIT_MODES.get(
        mode, VideoFitMode.cover.value
    )
    st.session_state[localized_widget_key("video_source_select")] = source
    st.session_state[localized_widget_key("video_fit_mode_select")] = fit_mode
    st.session_state["match_materials_to_script"] = mode in {"search", "mixed"}
    _set_runtime_config("app", "video_source", source)
    _set_runtime_config("ui", "video_fit_mode", fit_mode)
    _set_runtime_config(
        "app", "match_materials_to_script", mode in {"search", "mixed"}
    )


def _render_voiceover_script_workspace(params):
    with st.container(border=True, key="complete_video_voiceover_script_box"):
        st.write("口播文案")
        params.video_script = st.text_area(
            "把你的口播文案粘贴到这里",
            help="这里是完整成片的主输入，不再需要填写视频主题或视频关键词。",
            height=260,
            key="video_script",
        ).strip()
        if params.video_script:
            params.video_subject = params.video_script[:40]
        else:
            params.video_subject = ""

        st.caption(
            "字幕会基于这份口播文案生成；素材搜索会按你在下一步选择的方式分段。"
        )


def _get_selected_material_match_mode():
    selected = st.session_state.get("complete_video_material_match_mode")
    if selected in material_plan.MATERIAL_MATCH_MODES:
        return selected
    return None


def _render_material_match_mode_select(key, *, label="素材对应口播"):
    options = list(material_plan.MATERIAL_MATCH_MODES)
    state_key = localized_widget_key(key)
    selected_match_mode = _get_selected_material_match_mode()
    if selected_match_mode and st.session_state.get(state_key) not in options:
        st.session_state[state_key] = selected_match_mode

    selected = st.selectbox(
        label,
        options=options,
        index=None,
        key=state_key,
        format_func=MATERIAL_MATCH_MODE_LABELS.get,
        placeholder="请选择素材分段规则",
        help="先选择素材怎么对应口播；没有选择时不会识别文案或搜索素材。",
    )
    if selected in options:
        st.session_state["complete_video_material_match_mode"] = selected
        st.caption(MATERIAL_MATCH_MODE_HELP.get(selected, ""))
    else:
        st.info("先选择素材怎么对应口播，再识别文案。")
    return selected


def _get_material_shot_count():
    return max(1, int(st.session_state.get("complete_video_shot_count", 6) or 6))


def _render_material_shot_count_input():
    shot_count = st.number_input(
        "分镜镜头数",
        min_value=1,
        max_value=200,
        value=_get_material_shot_count(),
        step=1,
        key="complete_video_shot_count_input",
        help="你希望把完整口播拆成多少个镜头，就填多少。口播文本会连续切分并守恒。",
    )
    st.session_state["complete_video_shot_count"] = int(shot_count)
    return int(shot_count)


def _segments_to_storyboard_rows(segments):
    return [
        {
            "镜头序号": segment.index,
            "镜头标题": segment.title or segment.summary,
            "口播文本": segment.text,
        }
        for segment in segments
    ]


def _render_storyboard_rows(rows):
    if not rows:
        return
    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True,
        column_order=["镜头序号", "镜头标题", "口播文本"],
    )


def _get_pexels_material_orientation(params):
    material_aspect = getattr(params, "material_aspect", None)
    if material_aspect:
        return VideoAspect(material_aspect).name
    return VideoAspect(params.video_aspect).name


def _render_pexels_material_orientation_select(params):
    selected = stable_selectbox(
        "素材原始比例",
        options=list(PEXELS_MATERIAL_ORIENTATION_LABELS),
        default_value=_saved_ui_choice(
            "pexels_material_orientation",
            list(PEXELS_MATERIAL_ORIENTATION_LABELS),
            "auto",
        ),
        key="pexels_material_orientation_select",
        format_func=PEXELS_MATERIAL_ORIENTATION_LABELS.get,
        help="只影响 Pexels 搜索到的素材原始比例，不改变最终成片画布比例。比如成片 9:16，可以选择 1:1 素材并让它居中显示。",
    )
    _set_runtime_config("ui", "pexels_material_orientation", selected)
    params.material_aspect = None if selected == "auto" else VideoAspect(selected)
    return selected


def _render_voiceover_estimate_hint(script: str):
    if not str(script or "").strip():
        return
    voice_rate = st.session_state.get(localized_widget_key("voice_rate_select"))
    if voice_rate is None:
        voice_rate = config.ui.get("voice_rate", 1.0)
    estimate = voiceover_estimate.estimate_voiceover_text(
        script,
        voice_rate=float(voice_rate or 1.0),
    )
    estimate_text = voiceover_estimate.format_voiceover_estimate(estimate)
    st.markdown(
        (
            "<div class='voiceover-estimate-hint'>"
            f"{html.escape(estimate_text).replace(chr(10), '<br>')}"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def _render_voiceover_script_workspace(params):
    with st.container(border=True, key="complete_video_voiceover_script_box"):
        st.write("口播文案")
        voiceover_document = st.file_uploader(
            "上传口播 TXT（可选）",
            type=["txt"],
            key="complete_video_script_file",
            help="上传后会自动读取到下方口播框，仍可继续编辑；支持 UTF-8 和常见中文 GBK/GB18030 编码。",
        )
        imported_voiceover_notice = ""
        if voiceover_document is not None:
            voiceover_payload = _uploaded_file_bytes(voiceover_document)
            voiceover_digest = hashlib.sha256(voiceover_payload).hexdigest()
            if (
                st.session_state.get("complete_video_script_file_digest")
                != voiceover_digest
            ):
                try:
                    imported_voiceover = segmented_script.read_segmented_document(
                        voiceover_document.name, voiceover_payload
                    ).strip()
                except (OSError, ValueError) as exc:
                    st.error(f"口播 TXT 读取失败：{exc}")
                else:
                    st.session_state["video_script"] = imported_voiceover
                    st.session_state["complete_video_script_file_digest"] = (
                        voiceover_digest
                    )
                    imported_voiceover_notice = (
                        f"已读取 {voiceover_document.name}，可在下方继续修改。"
                    )
        input_mode = st.radio(
            "分段方式",
            options=["explicit", "automatic"],
            format_func={
                "explicit": "使用我已经分好的镜头（推荐）",
                "automatic": "按规则自动拆分",
            }.get,
            horizontal=True,
            key="complete_video_segment_input_mode",
        )
        segment_document = None
        if input_mode == "explicit":
            segment_document = st.file_uploader(
                "上传分段文档（可选）",
                type=["txt", "md", "docx"],
                key="complete_video_segment_document",
                help=(
                    "可按连续数字自动识别分镜，例如“1、2、3”、“分镜01、镜头02”，"
                    "不限制数字前的文字；原有的“### 镜头N｜标题”和“【镜头01】”"
                    "格式也继续支持。这里只做本地解析，不调用大语言模型。"
                ),
            )
        params.video_script = st.text_area(
            "把口播文案或已分段内容粘贴到这里",
            help="已分段模式会严格使用镜头标题和口播文本，不会让模型重新分段。",
            height=260,
            key="video_script",
        ).strip()
        if imported_voiceover_notice:
            st.success(imported_voiceover_notice)
        source_text = params.video_script
        if segment_document is not None:
            try:
                source_text = segmented_script.read_segmented_document(
                    segment_document.name,
                    _uploaded_file_bytes(segment_document),
                )
            except (OSError, ValueError) as exc:
                st.error(f"分段文档读取失败：{exc}")
                source_text = ""
        if segment_document is None:
            _render_voiceover_estimate_hint(params.video_script)
        else:
            _render_voiceover_estimate_hint(source_text)
        script_signature = _reset_complete_video_workflow_for_script(source_text)
        st.session_state["complete_video_authoritative_script_signature"] = (
            script_signature
        )
        params.video_subject = source_text[:40] if source_text else ""

        st.caption("字幕、素材匹配、配音和预览都会以这份口播文案为主线。")
        selected_match_mode = None
        shot_count = None
        if input_mode == "automatic":
            selected_match_mode = _render_material_match_mode_select(
                "script_material_match_mode_select",
                label="素材分段规则",
            )
            if selected_match_mode == "approx_45":
                shot_count = _render_material_shot_count_input()
        analyze_button = st.button(
            "识别我的分段" if input_mode == "explicit" else "识别文案",
            key="analyze_voiceover_script_button",
            type="primary",
            use_container_width=True,
            disabled=not bool(source_text) or (
                input_mode == "automatic" and not selected_match_mode
            ),
        )
        # Automatic-mode guard remains equivalent to:
        # disabled=not bool(params.video_script) or not selected_match_mode
        if analyze_button:
            try:
                if input_mode == "explicit":
                    explicit_segments = segmented_script.parse_segmented_text(source_text)
                    segments = material_plan.from_script_segments(explicit_segments)
                    st.session_state["complete_video_explicit_segments"] = (
                        _serialize_script_segments(explicit_segments)
                    )
                    segment_mode = "explicit"
                else:
                    segments = material_plan.split_script_for_materials(
                        source_text,
                        mode=selected_match_mode,
                        shot_count=shot_count,
                    )
                    if shot_count is not None and len(segments) != shot_count:
                        raise ValueError(
                            f"当前文案只能形成 {len(segments)} 个非空分镜，"
                            f"不能生成请求的 {shot_count} 个分镜"
                        )
                    st.session_state["complete_video_explicit_segments"] = (
                        _serialize_script_segments(segments)
                    )
                    segment_mode = selected_match_mode
                st.session_state["complete_video_script_segment_count"] = len(segments)
                st.session_state["complete_video_script_segment_mode"] = segment_mode
                st.session_state["complete_video_storyboard_rows"] = (
                    _segments_to_storyboard_rows(segments)
                )
                _mark_complete_video_step_ready(
                    "complete_video_script_analyzed", script_signature
                )
                st.session_state.pop("complete_video_materials_matched", None)
                st.session_state.pop("complete_video_audio_checked", None)
                st.session_state.pop("complete_video_preview_ready", None)
            except ValueError as exc:
                st.error(f"分段格式无法识别：{exc}")
        if _is_complete_video_step_ready(
            "complete_video_script_analyzed", script_signature
        ):
            segment_mode = st.session_state.get(
                "complete_video_script_segment_mode", selected_match_mode
            )
            segment_mode_label = (
                "使用你的分段（未调用大语言模型）"
                if segment_mode == "explicit"
                else MATERIAL_MATCH_MODE_LABELS.get(segment_mode, "未选择规则")
            )
            st.success(
                f"文案已识别：按“{segment_mode_label}”规则，预计需要 {st.session_state.get('complete_video_script_segment_count', 0)} 个画面素材片段。"
            )
            _render_storyboard_rows(
                st.session_state.get("complete_video_storyboard_rows", [])
            )
        elif source_text:
            st.info("请先点击“识别文案”，再进入素材匹配。")

        _apply_explicit_matching_params(params)


def _render_local_material_preview(uploaded_files):
    files = list(uploaded_files or [])
    if not files and st.session_state.get("local_video_materials"):
        files = [
            Path(str(entry.get("url") or ""))
            for entry in st.session_state.get("local_video_materials", [])
            if str(entry.get("url") or "").strip()
            and os.path.isfile(str(entry.get("url") or ""))
        ]
    if not files:
        st.info("上传素材后，这里会按文件名中的序号显示首批素材顺序。")
        return

    try:
        ordered_files = material_upload.sort_uploads_by_filename_number(files)
    except Exception:
        ordered_files = files

    with st.expander("上传素材顺序预览", expanded=True):
        columns = st.columns(4)
        for index, file in enumerate(ordered_files[:12], start=1):
            suffix = Path(getattr(file, "name", "")).suffix.lower()
            with columns[(index - 1) % len(columns)]:
                material_caption = f"{index}. {getattr(file, 'name', 'material')}"
                if suffix in {".jpg", ".jpeg", ".png"}:
                    st.image(
                        file,
                        caption=material_caption,
                        use_container_width=True,
                    )
                else:
                    st.caption(material_caption)
                    st.video(file)
        if len(ordered_files) > 12:
            st.caption(f"还有 {len(ordered_files) - 12} 个素材会继续按序号使用。")


def _render_local_visual_matching(params, uploaded_files):
    segments = _segments_from_state()
    if not segments:
        st.info("如需画面语义匹配，请先在第 1 步识别你已经分好的镜头。")
        return
    files = list(uploaded_files or [])
    signature = _material_input_signature(files, segments)
    previous_signature = st.session_state.get("complete_video_material_match_signature")
    if previous_signature and previous_signature != signature:
        st.session_state.pop("complete_video_material_matches", None)
        st.session_state.pop("complete_video_material_match_rows", None)
        st.session_state.pop("complete_video_materials_matched", None)

    segment_count = len(segments)
    material_count = len(files)
    pool = material_plan.summarize_material_pool(segment_count, material_count)
    count_columns = st.columns(4)
    count_columns[0].metric("实际分镜数", pool.segment_count)
    count_columns[1].metric("已上传素材数", pool.material_count)
    count_columns[2].metric("已选用素材数", pool.selected_count)
    count_columns[3].metric("未使用素材数", pool.unused_count)
    if not pool.ready:
        st.warning(f"素材不足：当前还缺少 {pool.missing_count} 份素材，暂不能分析或生成。")
        st.button(
            "分析并匹配画面",
            key="analyze_and_match_local_materials_button",
            disabled=True,
            use_container_width=True,
        )
        return
    st.success(
        f"素材数量可用：{segment_count} 个口播段，将从 {material_count} 个素材中选用 {segment_count} 个。"
    )
    strategy = st.radio(
        "画面对应方式",
        options=["local_vision", "filename_order"],
        format_func={
            "local_vision": "本地多模态模型分析画面并匹配",
            "filename_order": "直接按文件名序号对应（不调用模型）",
        }.get,
        horizontal=True,
        key="complete_video_material_match_strategy",
    )
    if strategy == "filename_order":
        if st.button(
            "确认按文件名顺序",
            key="confirm_filename_material_order_button",
            type="primary",
            use_container_width=True,
        ):
            st.session_state["complete_video_material_matches"] = []
            ordered_files = material_upload.sort_uploads_by_filename_number(files)
            st.session_state["complete_video_material_match_rows"] = [
                {
                    "镜头": segment.index,
                    "标题": segment.title,
                    "素材": getattr(file, "name", "material"),
                    "置信度": "手动顺序",
                    "原因": "按文件名序号",
                }
                for segment, file in zip(
                    segments,
                    ordered_files,
                )
            ]
            st.session_state["complete_video_unused_materials"] = [
                getattr(file, "name", "material")
                for file in ordered_files[segment_count:]
            ]
            st.session_state["complete_video_material_match_signature"] = signature
            _mark_complete_video_step_ready(
                "complete_video_materials_matched",
                _complete_workflow_script_signature(params.video_script),
            )
    else:
        settings = local_vision.configured_settings()
        health = local_vision.check_local_vision(settings)
        if not health.service_available:
            st.warning("本地模型服务尚未启动。请启动 Ollama 后再检查。")
        elif not health.model_present:
            st.warning(f"本地缺少模型 {settings.model_name}，请先下载后再分析。")
        else:
            st.caption(f"本地模型已就绪：{settings.model_name}。素材不会上传到外部大语言模型。")
        if st.button(
            "分析并匹配画面",
            key="analyze_and_match_local_materials_button",
            type="primary",
            use_container_width=True,
            disabled=not (health.service_available and health.model_present),
        ):
            progress_bar = st.progress(0, text="准备分析本地素材")

            def update_progress(current, total, filename, cache_hit):
                label = "复用缓存" if cache_hit else "正在分析"
                progress_bar.progress(
                    int(current / max(1, total) * 90),
                    text=f"{label} {current}/{total}：{filename}",
                )

            def update_match_progress(current, total):
                progress_bar.progress(
                    90 + int(current / max(1, total) * 9),
                    text=f"正在匹配批次 {current}/{total}",
                )

            try:
                result, names = _run_local_visual_matching(
                    files,
                    segments,
                    progress=update_progress,
                    match_progress=update_match_progress,
                )
            except Exception as exc:
                logger.warning(f"local visual matching failed: {exc}")
                st.error(f"画面分析失败：{exc}")
            else:
                matches = result.matches
                serialized = [
                    {
                        "segment_index": item.segment_index,
                        "material_id": item.material_id,
                        "confidence": item.confidence,
                        "reason": item.reason,
                        "source": item.source,
                    }
                    for item in matches
                ]
                rows = [
                    {
                        "镜头": item.segment_index,
                        "标题": segments[item.segment_index - 1].title,
                        "素材": names.get(item.material_id, item.material_id[:10]),
                        "置信度": f"{item.confidence:.0%}",
                        "来源": item.source,
                        "原因": item.reason,
                    }
                    for item in matches
                ]
                st.session_state["complete_video_material_matches"] = serialized
                st.session_state["complete_video_material_match_rows"] = rows
                st.session_state["complete_video_material_match_names"] = names
                st.session_state["complete_video_unused_materials"] = [
                    names.get(material_id, material_id[:10])
                    for material_id in result.unused_material_ids
                ]
                st.session_state["complete_video_material_match_signature"] = signature
                _mark_complete_video_step_ready(
                    "complete_video_materials_matched",
                    _complete_workflow_script_signature(params.video_script),
                )
                progress_bar.progress(100, text="分析和匹配完成")

    rows = st.session_state.get("complete_video_material_match_rows", []) or []
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
        if strategy == "local_vision" and len(rows) > 1:
            swap_cols = st.columns(3)
            first = swap_cols[0].selectbox(
                "交换镜头 A",
                options=[item.index for item in segments],
                key="material_match_swap_first",
            )
            second = swap_cols[1].selectbox(
                "交换镜头 B",
                options=[item.index for item in segments],
                index=1,
                key="material_match_swap_second",
            )
            if swap_cols[2].button(
                "交换两个素材",
                key="swap_local_material_matches_button",
                use_container_width=True,
            ):
                current = tuple(
                    material_matcher.MaterialMatch(**item)
                    for item in st.session_state.get(
                        "complete_video_material_matches", []
                    )
                )
                swapped = material_matcher.swap_matches(current, first, second)
                names = st.session_state.get(
                    "complete_video_material_match_names", {}
                )
                st.session_state["complete_video_material_matches"] = [
                    {
                        "segment_index": item.segment_index,
                        "material_id": item.material_id,
                        "confidence": item.confidence,
                        "reason": item.reason,
                        "source": item.source,
                    }
                    for item in swapped
                ]
                st.session_state["complete_video_material_match_rows"] = [
                    {
                        "镜头": item.segment_index,
                        "标题": segments[item.segment_index - 1].title,
                        "素材": names.get(item.material_id, item.material_id[:10]),
                        "置信度": f"{item.confidence:.0%}",
                        "来源": item.source,
                        "原因": item.reason,
                    }
                    for item in swapped
                ]
                st.rerun()
        sources = [str(row.get("来源") or "") for row in rows]
        summary_columns = st.columns(4)
        summary_columns[0].metric("AI 第一候选", sources.count("ai_primary"))
        summary_columns[1].metric("低置信度分配", sources.count("ai_secondary"))
        summary_columns[2].metric("自动补齐", sources.count("automatic_fill"))
        summary_columns[3].metric(
            "待人工复核",
            sources.count("ai_secondary") + sources.count("automatic_fill"),
        )
    unused = st.session_state.get("complete_video_unused_materials", []) or []
    if unused:
        with st.expander(f"未使用候选（{len(unused)}）", expanded=False):
            for filename in unused:
                st.caption(str(filename))
    _apply_explicit_matching_params(params)


def _render_mixed_local_material_uploader():
    with st.container(border=True, key="mixed_local_materials_box"):
        st.write("优先使用的本地素材")
        st.caption("可上传编号图片或视频；生成时会先按文件名序号使用这些素材，不够的段落再用 Pexels 补齐。")
        local_file_types = sorted(
            extension.removeprefix(".") for extension in LOCAL_MATERIAL_EXTENSIONS
        )
        return st.file_uploader(
            "上传混合素材",
            type=local_file_types + [file_type.upper() for file_type in local_file_types],
            accept_multiple_files=True,
            key="mixed_local_materials_uploader",
        )


def _render_material_canvas_controls(params):
    with st.container(border=True, key="material_canvas_controls"):
        st.write("画面规则")
        st.caption("这些设置会统一作用到本次成片的素材画面，避免每段都重复配置。")
        cols = st.columns(5)
        with cols[0]:
            params.visual_background_mode = stable_selectbox(
                "空白背景",
                options=list(MATERIAL_BACKGROUND_LABELS),
                default_value=_saved_ui_choice(
                    "visual_background_mode",
                    list(MATERIAL_BACKGROUND_LABELS),
                    "black",
                ),
                key="visual_background_mode_select",
                format_func=MATERIAL_BACKGROUND_LABELS.get,
            )
            _set_runtime_config(
                "ui", "visual_background_mode", params.visual_background_mode
            )
        with cols[1]:
            params.visual_position = stable_selectbox(
                "画面位置",
                options=list(MATERIAL_POSITION_LABELS),
                default_value=_saved_ui_choice(
                    "visual_position",
                    list(MATERIAL_POSITION_LABELS),
                    "center",
                ),
                key="visual_position_select",
                format_func=MATERIAL_POSITION_LABELS.get,
            )
            _set_runtime_config("ui", "visual_position", params.visual_position)
        with cols[2]:
            params.image_motion_mode = stable_selectbox(
                "图片动效",
                options=list(MATERIAL_IMAGE_MOTION_LABELS),
                default_value=_saved_ui_choice(
                    "image_motion_mode",
                    list(MATERIAL_IMAGE_MOTION_LABELS),
                    "zoom_in",
                ),
                key="image_motion_mode_select",
                format_func=MATERIAL_IMAGE_MOTION_LABELS.get,
            )
            _set_runtime_config("ui", "image_motion_mode", params.image_motion_mode)
        with cols[3]:
            params.image_zoom_strength = stable_selectbox(
                "放大强度",
                options=list(MATERIAL_IMAGE_ZOOM_STRENGTH_LABELS),
                default_value=_saved_ui_choice(
                    "image_zoom_strength",
                    list(MATERIAL_IMAGE_ZOOM_STRENGTH_LABELS),
                    "noticeable",
                ),
                key="image_zoom_strength_select",
                format_func=MATERIAL_IMAGE_ZOOM_STRENGTH_LABELS.get,
                disabled=params.image_motion_mode == "none",
            )
            _set_runtime_config("ui", "image_zoom_strength", params.image_zoom_strength)
        with cols[4]:
            st.metric("默认素材备选", MATERIAL_CANDIDATES_PER_SEGMENT)

def _render_material_canvas_controls_v2(params):
    with st.container(border=True, key="material_canvas_controls_v2"):
        st.write("镜头节奏与运动")
        st.caption(
            "图片默认使用平滑推镜：按所选强度放大，缓慢启动并自然收住。"
        )
        row_one = st.columns(4)
        with row_one[0]:
            visual_timing_options = {
                "auto": ("自动跟随口播段落", 10),
                "fast_2": ("固定 2 秒快切", 2),
                "standard_3": ("固定 3 秒", 3),
                "steady_5": ("固定 5 秒", 5),
            }
            visual_timing_mode = stable_selectbox(
                "画面节奏",
                options=list(visual_timing_options),
                default_value=_saved_ui_choice(
                    "visual_timing_mode",
                    list(visual_timing_options),
                    "auto",
                ),
                key="visual_timing_mode_select",
                format_func=lambda value: visual_timing_options[value][0],
                help="自动模式会给每段素材更长的展示上限，避免和“素材对应口播”的分段逻辑冲突；需要快切时再选固定秒数。",
            )
            _set_runtime_config("ui", "visual_timing_mode", visual_timing_mode)
            params.video_clip_duration = 10
            if visual_timing_mode != "auto":
                params.video_clip_duration = visual_timing_options[
                    visual_timing_mode
                ][1]
            _set_runtime_config("ui", "video_clip_duration", params.video_clip_duration)
        with row_one[1]:
            params.visual_position = stable_selectbox(
                "主画面位置",
                options=list(MATERIAL_POSITION_LABELS),
                default_value=_saved_ui_choice(
                    "visual_position",
                    list(MATERIAL_POSITION_LABELS),
                    "center",
                ),
                key="visual_position_select",
                format_func=MATERIAL_POSITION_LABELS.get,
            )
            _set_runtime_config("ui", "visual_position", params.visual_position)
        with row_one[2]:
            params.image_motion_mode = stable_selectbox(
                "图片动效",
                options=list(MATERIAL_IMAGE_MOTION_LABELS),
                default_value=_saved_ui_choice(
                    "image_motion_mode",
                    list(MATERIAL_IMAGE_MOTION_LABELS),
                    "zoom_in",
                ),
                key="image_motion_mode_select",
                format_func=MATERIAL_IMAGE_MOTION_LABELS.get,
            )
            _set_runtime_config("ui", "image_motion_mode", params.image_motion_mode)
        with row_one[3]:
            params.image_zoom_strength = stable_selectbox(
                "放大强度",
                options=list(MATERIAL_IMAGE_ZOOM_STRENGTH_LABELS),
                default_value=_saved_ui_choice(
                    "image_zoom_strength",
                    list(MATERIAL_IMAGE_ZOOM_STRENGTH_LABELS),
                    "noticeable",
                ),
                key="image_zoom_strength_select",
                format_func=MATERIAL_IMAGE_ZOOM_STRENGTH_LABELS.get,
                disabled=params.image_motion_mode == "none",
                help="首帧保持 100%，镜头结束时平滑到所选比例。",
            )
            _set_runtime_config("ui", "image_zoom_strength", params.image_zoom_strength)


def _selected_video_generation_mode(*, scope):
    options = ["balanced", "compatibility"]
    widget_key = localized_widget_key(
        f"video_generation_mode_{scope}_select"
    )
    selected = st.session_state.get(widget_key)
    if selected not in options:
        selected = _saved_ui_choice(
            "video_generation_mode", options, "balanced"
        )
    return selected


def _render_video_generation_mode_control(params, *, scope):
    labels = {
        "balanced": tr("Balanced Acceleration (Recommended)"),
        "compatibility": tr("Compatibility Mode"),
    }
    params.video_generation_mode = stable_selectbox(
        tr("Video Generation Mode"),
        options=list(labels),
        default_value=_selected_video_generation_mode(scope=scope),
        key=f"video_generation_mode_{scope}_select",
        format_func=labels.get,
        help=(
            "均衡加速会优先使用更快的本地视频流水线，遇到不支持的素材或效果时会自动切换兼容模式。"
        ),
    )
    _set_runtime_config(
        "ui", "video_generation_mode", params.video_generation_mode
    )


def _render_export_video_aspect_control(params):
    aspect_labels = {
        VideoAspect.portrait.value: "竖屏 9:16",
        VideoAspect.landscape.value: "横屏 16:9",
        VideoAspect.square.value: "方形 1:1",
    }
    config_key = f"video_aspect_{params.video_source}"
    selected = stable_selectbox(
        "最终画面比例",
        options=list(aspect_labels),
        default_value=_saved_ui_choice(
            config_key,
            list(aspect_labels),
            VideoAspect.portrait.value,
        ),
        key="video_aspect_export_select",
        format_func=aspect_labels.get,
        help="这里选择最终导出视频的画布比例；素材会按画面填充设置适配到该比例。",
    )
    params.video_aspect = VideoAspect(selected)
    _set_runtime_config("ui", config_key, params.video_aspect.value)


def _render_complete_video_canvas_controls(params):
    with st.container(border=True, key="complete_video_canvas_controls"):
        st.write("成片画布")
        st.caption("这里的设置会同时用于字幕预览和最终导出。")
        canvas_cols = st.columns(3)
        with canvas_cols[0]:
            _render_export_video_aspect_control(params)
        with canvas_cols[1]:
            fit_modes = [
                ("铺满画面（轻微裁切）", VideoFitMode.cover.value),
                ("完整显示（保留全图）", VideoFitMode.contain.value),
            ]
            fit_values = [value for _, value in fit_modes]
            selected_fit_mode = stable_selectbox(
                "画面填充方式",
                options=fit_values,
                default_value=_saved_ui_choice(
                    "video_fit_mode",
                    fit_values,
                    VideoFitMode.cover.value,
                ),
                key="video_fit_mode_select",
                format_func=lambda value: dict((v, label) for label, v in fit_modes)[
                    value
                ],
                help="铺满画面会从边缘轻微裁切；完整显示会保留整张图片。",
            )
            params.video_fit_mode = VideoFitMode(selected_fit_mode)
            _set_runtime_config("ui", "video_fit_mode", params.video_fit_mode.value)
        with canvas_cols[2]:
            params.visual_background_mode = stable_selectbox(
                "留白背景",
                options=list(MATERIAL_BACKGROUND_LABELS),
                default_value=_saved_ui_choice(
                    "visual_background_mode",
                    list(MATERIAL_BACKGROUND_LABELS),
                    "blur",
                ),
                key="visual_background_mode_select",
                format_func=MATERIAL_BACKGROUND_LABELS.get,
                help="选择完整显示时，建议使用模糊背景，避免出现生硬黑边。",
            )
            _set_runtime_config(
                "ui", "visual_background_mode", params.visual_background_mode
            )


def _render_export_settings_controls(params):
    with st.container(border=True, key="complete_video_export_settings"):
        st.write("导出设置")
        _render_video_generation_mode_control(params, scope="single")
        video_count_options = [1, 2, 3, 4, 5]
        params.video_count = stable_selectbox(
            "一次导出成片数",
            options=video_count_options,
            default_value=_saved_ui_choice("video_count", video_count_options, 1),
            key="video_count_select",
            help="这是一次生成几条完整视频，不是每个片段下载几个素材。通常先保持 1。",
        )
        _set_runtime_config("ui", "video_count", params.video_count)
        st.caption(
            f"批量生成说明：本次会在同一个任务里连续生成 {params.video_count} 条完整视频，输出为 final-1.mp4、final-2.mp4 等。"
        )


def _render_material_segment_board(params, mode, segments, uploaded_files):
    if mode == "upload":
        item_count = len(uploaded_files or [])
    else:
        item_count = len(segments or [])
    with st.expander(f"分段素材表 · 共 {item_count} 项", expanded=False):
        if mode == "upload":
            files = material_upload.sort_uploads_by_filename_number(uploaded_files or [])
            if not files:
                st.info("上传编号图片或视频后，这里会按序号显示素材使用顺序。")
                return
            row_limit_label = st.selectbox(
                "显示数量",
                options=["5条", "10条", "全部"],
                index=0,
                key="material_segment_row_limit",
            )
            row_limit = {"5条": 5, "10条": 10, "全部": len(files)}[
                row_limit_label
            ]
            rows = [
                {
                    "序号": index,
                    "口播片段": "按上传素材顺序",
                    "素材来源": "上传素材",
                    "当前素材": getattr(file, "name", "material"),
                    "画面规则": MATERIAL_POSITION_LABELS.get(
                        params.visual_position, "画面居中"
                    ),
                }
                for index, file in enumerate(files[:row_limit], start=1)
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
            if len(files) > row_limit:
                st.caption(f"还有 {len(files) - row_limit} 个素材会继续按序号使用。")
            return

        if not segments:
            st.info("填写口播文案后，这里会生成每段口播对应的素材占位。")
            return

        source_label = {
            "search": "Pexels 搜索",
            "mixed": "上传优先，不足再搜索",
        }.get(mode, "自动")
        row_limit_label = st.selectbox(
            "显示数量",
            options=["5条", "10条", "全部"],
            index=0,
            key="material_segment_row_limit",
        )
        row_limit = {"5条": 5, "10条": 10, "全部": len(segments)}[
            row_limit_label
        ]
        rows = [
            {
                "序号": segment.index,
                "口播片段": segment.summary,
                "素材来源": source_label,
                "当前素材": "默认自动匹配",
                "操作": "不满意时展开替换",
            }
            for segment in segments[:row_limit]
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
        if len(segments) > row_limit:
            st.caption(f"还有 {len(segments) - row_limit} 段会按同样规则自动匹配。")


def _render_material_segment_review(
    params,
    segments,
    scene,
    visual_style,
    mood,
    asset_type,
    default_terms_by_index=None,
):
    if not segments:
        return {}

    overrides = {}
    default_terms_by_index = default_terms_by_index or {}
    preview_limit = min(len(segments), 8)
    with st.expander("按需替换素材与关键词", expanded=False):
        st.caption(
            "默认每段先使用 1 个素材。只有某段画面不满意时，再勾选该段修改关键词并预览 3 个备选。"
        )
        for segment in segments[:preview_limit]:
            keyword = material_plan.build_default_keyword(
                segment,
                scene=scene,
                visual_style=visual_style,
                mood=mood,
                asset_type=asset_type,
            )
            needs_change = st.checkbox(
                f"{segment.index}. {segment.summary}",
                key=f"material_segment_change_{segment.index}",
            )
            if not needs_change:
                continue

            st.text_input(
                "中文关键词",
                value=keyword["cn"],
                key=f"material_segment_cn_{segment.index}",
                disabled=True,
            )
            english_query = st.text_input(
                "英文搜索词",
                value=default_terms_by_index.get(
                    segment.index,
                    f"{keyword['en_hint']} {segment.summary}".strip(),
                ),
                key=f"material_segment_en_{segment.index}",
            ).strip()
            if english_query:
                overrides[segment.index] = english_query

            if st.button(
                "预览这一段",
                key=f"material_segment_preview_{segment.index}",
                use_container_width=True,
                type="secondary",
            ):
                _preview_one_material_segment(params, segment, english_query)

        if len(segments) > preview_limit:
            st.caption(f"其余 {len(segments) - preview_limit} 段默认按同样规则自动匹配。")

    return overrides


def _preview_one_material_segment(params, segment, query):
    if params.video_source not in {"pexels", "pexels_image"}:
        st.warning("当前分段预览先支持 Pexels 视频；图片素材会在生成时按同样关键词查找。")
        return
    api_key = _effective_first_material_api_key("pexels_api_keys")
    if not api_key:
        st.error(tr("Please Enter the Pexels API Key"))
        return
    if not query:
        st.warning("请先填写英文搜索词。")
        return

    try:
        orientation = _get_pexels_material_orientation(params)
        if params.video_source == "pexels_image":
            cards = preview_service.fetch_pexels_image_preview_items(
                query,
                api_key=api_key,
                orientation=orientation,
                limit=3,
            )
        else:
            cards = preview_service.fetch_pexels_preview_items(
                query,
                api_key=api_key,
                orientation=orientation,
                limit=3,
            )
    except Exception as exc:
        logger.warning(f"Pexels segment preview failed: {exc}")
        st.error(f"素材预览失败：{exc}")
        return

    st.session_state["pexels_effect_preview"] = {
        "query": query,
        "caption": segment.text,
        "orientation": orientation,
        "cards": cards,
    }
    _render_preview_cards()


def _render_global_material_overview(params, segments, segment_terms):
    if params.video_source not in {"pexels", "pexels_image"}:
        return
    if not segments or not segment_terms:
        return

    overview_button = st.button(
        "全局素材总览",
        key="global_material_overview_button",
        type="secondary",
        use_container_width=True,
        icon=":material/grid_view:",
    )
    if overview_button:
        api_key = _effective_first_material_api_key("pexels_api_keys")
        if not api_key:
            st.error(tr("Please Enter the Pexels API Key"))
        else:
            orientation = _get_pexels_material_orientation(params)
            overview_cards = []
            with st.spinner("正在预览所有分段默认素材"):
                for segment, query in zip(segments, segment_terms):
                    try:
                        if params.video_source == "pexels_image":
                            cards = preview_service.fetch_pexels_image_preview_items(
                                query,
                                api_key=api_key,
                                orientation=orientation,
                                limit=1,
                            )
                        else:
                            cards = preview_service.fetch_pexels_preview_items(
                                query,
                                api_key=api_key,
                                orientation=orientation,
                                limit=1,
                            )
                    except Exception as exc:
                        logger.warning(
                            f"Pexels global material overview failed: {exc}"
                        )
                        cards = []
                    overview_cards.append(
                        {
                            "segment": segment,
                            "query": query,
                            "orientation": orientation,
                            "card": cards[0] if cards else None,
                        }
                    )
            st.session_state["global_material_overview_cards"] = overview_cards

    overview_cards = st.session_state.get("global_material_overview_cards", [])
    if not overview_cards:
        return

    with st.expander("全局素材总览 · 默认素材首帧", expanded=True):
        st.caption("每个分段默认显示 1 个素材；视频展示首帧，图片展示图片。")
        columns = st.columns(4)
        for index, item in enumerate(overview_cards):
            segment = item.get("segment")
            card = item.get("card") or {}
            card_class = _preview_card_class(item.get("orientation"))
            query = html.escape(str(item.get("query") or ""))
            image_url = html.escape(str(card.get("image_url") or ""))
            page_url = html.escape(str(card.get("page_url") or "https://www.pexels.com"))
            creator = html.escape(str(card.get("creator") or "Pexels"))
            duration = card.get("duration")
            duration_label = f"首帧 · {duration}s" if duration else "图片"
            segment_label = html.escape(
                f"{getattr(segment, 'index', index + 1)}. {getattr(segment, 'summary', '')}"
            )
            with columns[index % len(columns)]:
                if image_url:
                    st.markdown(
                        f"""
                        <a href="{page_url}" target="_blank" class="{card_class}">
                          <img src="{image_url}" alt="Pexels material overview" />
                          <span class="mpt-preview-subtitle">{segment_label}</span>
                          <span class="mpt-preview-meta">{duration_label} · {creator}</span>
                          <span class="mpt-preview-meta">{query}</span>
                        </a>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.caption(segment_label)
                    st.warning("未找到默认素材")


def _render_material_planning_controls(params, mode):
    if mode not in {"search", "mixed"}:
        return []

    with st.container(border=True, key="complete_video_material_planning_box"):
        st.write("素材匹配")
        cols = st.columns(3)
        with cols[0]:
            match_mode = _render_material_match_mode_select(
                "material_match_mode_select",
                label="素材对应口播",
            )
        with cols[1]:
            style = stable_selectbox(
                "素材风格",
                options=list(material_plan.MATERIAL_SEARCH_STYLES),
                default_value="real_life",
                key="material_search_style_select",
                format_func=MATERIAL_SEARCH_STYLE_LABELS.get,
            )
        with cols[2]:
            asset_type = stable_selectbox(
                "素材类型",
                options=list(material_plan.MATERIAL_ASSET_TYPES),
                default_value="auto",
                key="material_asset_type_select",
                format_func=MATERIAL_ASSET_TYPE_LABELS.get,
            )

        if asset_type == "image":
            params.video_source = "pexels_image"
            st.session_state[localized_widget_key("video_source_select")] = "pexels_image"
            _set_runtime_config("app", "video_source", "pexels_image")
        elif asset_type == "video" and params.video_source == "pexels_image":
            params.video_source = "pexels"
            st.session_state[localized_widget_key("video_source_select")] = "pexels"
            _set_runtime_config("app", "video_source", "pexels")

        segments = []
        if match_mode:
            segments = material_plan.split_script_for_materials(
                params.video_script or params.video_subject,
                mode=match_mode,
                shot_count=_get_material_shot_count(),
            )
        review_level = material_plan.estimate_material_review_level(len(segments))
        params.match_materials_to_script = True
        _set_runtime_config("app", "match_materials_to_script", True)
        params.video_concat_mode = VideoConcatMode.sequential

        metric_cols = st.columns(3)
        metric_cols[0].metric("预计素材段数", len(segments))
        metric_cols[1].metric("每段默认备选", MATERIAL_CANDIDATES_PER_SEGMENT)
        metric_cols[2].metric("人工展开", "按需")
        if review_level == "long":
            st.warning("文案较长，建议先默认生成，再只替换不满意的片段。")
        elif review_level == "medium":
            st.info("段落较多，页面默认只展示前 8 段摘要，避免过长。")

        if segments:
            with st.expander("分段摘要", expanded=False):
                _render_storyboard_rows(_segments_to_storyboard_rows(segments[:8]))
                if len(segments) > 8:
                    st.caption(f"还有 {len(segments) - 8} 段会自动匹配素材。")
        else:
            st.info("先填写口播文案，系统会自动生成素材段落。")

        overrides = _render_material_segment_review(params, segments, style, asset_type)
        custom_terms = material_plan.collect_custom_search_terms(segments, overrides)
        if custom_terms:
            params.video_terms = ", ".join(custom_terms)
            st.session_state["video_terms"] = params.video_terms

        return segments


def _render_material_planning_controls_v2(params, mode):
    if mode not in {"search", "mixed"}:
        return []

    with st.container(border=True, key="complete_video_material_planning_box_v2"):
        st.write("素材匹配")
        base_cols = st.columns(2)
        with base_cols[0]:
            match_mode = _render_material_match_mode_select(
                "material_match_mode_select",
                label="素材对应口播",
            )
        with base_cols[1]:
            asset_type = stable_selectbox(
                "素材类型",
                options=list(material_plan.MATERIAL_ASSET_TYPES),
                default_value="auto",
                key="material_asset_type_select",
                format_func=MATERIAL_ASSET_TYPE_LABELS.get,
            )

        with st.expander("Pexels 搜索筛选", expanded=True):
            filter_cols = st.columns(4)
            with filter_cols[0]:
                search_scene = stable_selectbox(
                    "素材场景",
                    options=list(material_plan.MATERIAL_SEARCH_SCENES),
                    default_value="daily_life",
                    key="material_search_scene_select",
                    format_func=MATERIAL_SEARCH_SCENE_LABELS.get,
                )
            with filter_cols[1]:
                visual_style = stable_selectbox(
                    "画面风格",
                    options=list(material_plan.MATERIAL_VISUAL_STYLES),
                    default_value="real_life",
                    key="material_visual_style_select",
                    format_func=MATERIAL_VISUAL_STYLE_LABELS.get,
                )
            with filter_cols[2]:
                search_mood = stable_selectbox(
                    "情绪调性",
                    options=list(material_plan.MATERIAL_SEARCH_MOODS),
                    default_value="neutral",
                    key="material_mood_select",
                    format_func=MATERIAL_MOOD_LABELS.get,
                )
            with filter_cols[3]:
                _render_pexels_material_orientation_select(params)

        script_signature = _complete_workflow_script_signature(params.video_script)
        script_ready = _is_complete_video_step_ready(
            "complete_video_script_analyzed", script_signature
        )
        if not script_ready:
            st.info("请先到“口播文案”点击“识别文案”，再搜索素材。")
        match_button = st.button(
            "一键识别并搜索素材",
            key="match_materials_from_script_button",
            type="primary",
            use_container_width=True,
            disabled=not script_ready or not match_mode,
        )

        if asset_type == "image":
            params.video_source = "pexels_image"
            st.session_state[localized_widget_key("video_source_select")] = "pexels_image"
            _set_runtime_config("app", "video_source", "pexels_image")
        elif asset_type == "video" and params.video_source == "pexels_image":
            params.video_source = "pexels"
            st.session_state[localized_widget_key("video_source_select")] = "pexels"
            _set_runtime_config("app", "video_source", "pexels")

        segments = []
        if match_mode:
            segments = material_plan.split_script_for_materials(
                params.video_script or params.video_subject,
                mode=match_mode,
                shot_count=_get_material_shot_count(),
            )
        review_level = material_plan.estimate_material_review_level(len(segments))
        params.match_materials_to_script = True
        _set_runtime_config("app", "match_materials_to_script", True)
        params.video_concat_mode = VideoConcatMode.sequential

        metric_cols = st.columns(3)
        metric_cols[0].metric("预计素材段数", len(segments))
        metric_cols[1].metric("每段默认备选", MATERIAL_CANDIDATES_PER_SEGMENT)
        metric_cols[2].metric("人工展开", "按需")
        if review_level == "long":
            st.warning("文案较长，建议先默认生成，再只替换不满意的片段。")
        elif review_level == "medium":
            st.info("段落较多，页面默认只展示前 8 段摘要，避免过长。")

        if segments:
            with st.expander("分段摘要", expanded=False):
                _render_storyboard_rows(_segments_to_storyboard_rows(segments[:8]))
                if len(segments) > 8:
                    st.caption(f"还有 {len(segments) - 8} 段会自动匹配素材。")
        else:
            st.info("先填写口播文案，系统会自动生成素材段落。")

        segment_terms = material_plan.build_segment_search_terms(
            segments,
            scene=search_scene,
            visual_style=visual_style,
            mood=search_mood,
            asset_type=asset_type,
        )
        default_terms_by_index = {
            segment.index: term for segment, term in zip(segments, segment_terms)
        }
        overrides = _render_material_segment_review(
            params,
            segments,
            search_scene,
            visual_style,
            search_mood,
            asset_type,
            default_terms_by_index,
        )
        if overrides:
            segment_terms = material_plan.build_segment_search_terms(
                segments,
                scene=search_scene,
                visual_style=visual_style,
                mood=search_mood,
                asset_type=asset_type,
                overrides=overrides,
            )
        if segment_terms:
            params.video_terms = ", ".join(segment_terms)
            st.session_state["video_terms"] = params.video_terms
            _render_global_material_overview(params, segments, segment_terms)
            if match_button:
                _mark_complete_video_step_ready(
                    "complete_video_materials_matched", script_signature
                )
        if _is_complete_video_step_ready(
            "complete_video_materials_matched", script_signature
        ):
            st.success("素材已按当前文案生成关键词并完成默认匹配。")

        return segments


def _render_batch_voiceover_workspace_legacy(params):
    st.subheader("批量口播")
    st.caption(
        "批量模式用于多条独立口播各生成一条视频。第一版使用统一素材搜索、统一系统配音和统一字幕设置；需要逐条上传素材或配音时，用单条精修。"
    )
    raw_scripts = st.text_area(
        "批量口播文案",
        height=260,
        key="batch_voiceover_scripts",
        help="每条口播用空行、---、### 或编号分隔。",
    )
    scripts = st.session_state.get("batch_voiceover_items", [])
    if st.button(
        "批量识别口播任务",
        key="batch_analyze_scripts_button",
        type="primary",
        use_container_width=True,
    ):
        scripts = [
            {"index": index, "script": script, "summary": script[:36]}
            for index, script in enumerate(
                _split_batch_voiceover_scripts(raw_scripts), start=1
            )
        ]
        st.session_state["batch_voiceover_items"] = scripts

    if not scripts:
        st.info("先粘贴多条口播文案并点击“批量识别口播任务”。")
        return False

    with st.container(border=True, key="batch_shared_settings_box"):
        st.write("批量统一设置")
        cols = st.columns(3)
        with cols[0]:
            batch_asset_type = stable_selectbox(
                "素材类型",
                options=["video", "image"],
                default_value="video",
                key="batch_material_asset_type_select",
                format_func={"video": "Pexels 视频", "image": "Pexels 图片"}.get,
            )
        with cols[1]:
            batch_match_mode = stable_selectbox(
                "素材对应口播",
                options=list(material_plan.MATERIAL_MATCH_MODES),
                default_value="approx_45",
                key="batch_material_match_mode_select",
                format_func=MATERIAL_MATCH_MODE_LABELS.get,
            )
        with cols[2]:
            st.metric("每条口播输出", "1 条视频")

        params.video_source = "pexels_image" if batch_asset_type == "image" else "pexels"
        params.match_materials_to_script = True
        params.video_concat_mode = VideoConcatMode.sequential
        params.video_count = 1
        if params.video_source in {"pexels", "pexels_image"}:
            _render_pexels_material_orientation_select(params)
        _render_material_canvas_controls_v2(params)
        audio_cols = st.columns(2)
        (
            uploaded_audio_file,
            uploaded_bgm_file,
            voice_mode,
            _voice_catalog,
        ) = _render_audio_settings(audio_cols[0], params)
        _render_subtitle_settings(audio_cols[1], params)
        if voice_mode == VOICE_MODE_UPLOAD:
            st.warning("批量口播暂不支持统一上传配音；请切回系统配音，或用单条精修逐条处理。")

    rows = []
    ready_items = []
    for item in scripts:
        segments = material_plan.split_script_for_materials(
            item["script"],
            mode=batch_match_mode,
        )
        ready = bool(item["script"].strip()) and voice_mode != VOICE_MODE_UPLOAD
        if ready:
            ready_items.append(item)
        rows.append(
            {
                "序号": item["index"],
                "口播开头": item["summary"],
                "字数": len(item["script"]),
                "预计素材段": len(segments),
                "状态": "可生成" if ready else "待处理",
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)

    with st.expander("按条展开调整关键词", expanded=False):
        for item in scripts[:20]:
            st.text_input(
                f"{item['index']}. 英文搜索关键词（可选）",
                value="",
                key=f"batch_task_terms_{item['index']}",
                placeholder="留空则按文案自动生成",
            )
        if len(scripts) > 20:
            st.caption(f"还有 {len(scripts) - 20} 条将使用自动关键词。")

    can_submit = bool(ready_items) and voice_mode != VOICE_MODE_UPLOAD
    submit_batch = st.button(
        f"生成全部已准备任务（{len(ready_items)} 条）",
        key="batch_generate_ready_tasks_button",
        type="primary",
        use_container_width=True,
        disabled=not can_submit,
    )
    if not submit_batch:
        return False

    if params.video_source in {"pexels", "pexels_image"} and not config.app.get(
        "pexels_api_keys", ""
    ):
        st.error(tr("Please Enter the Pexels API Key"))
        return False

    _save_runtime_config()
    for item in ready_items:
        task_id = str(uuid4())
        batch_params = params.model_copy(deep=True)
        batch_params.video_script = item["script"]
        batch_params.video_subject = item["summary"]
        batch_params.video_count = 1
        override_terms = st.session_state.get(f"batch_task_terms_{item['index']}", "")
        if str(override_terms or "").strip():
            batch_params.video_terms = str(override_terms).strip()
        _add_active_generation_task(task_id, subject=batch_params.video_subject)
        webui_task.submit_generation(
            task_id=task_id,
            params=batch_params,
            capture_logs=not config.ui.get("hide_log", False),
        )
    st.success(f"已提交 {len(ready_items)} 条独立口播视频任务。")
    return True


def _batch_task_script_key(index):
    return f"batch_task_{index}_script"


def _batch_task_materials_key(index):
    return f"batch_task_{index}_materials"


def _batch_task_shot_count_key(index):
    return f"batch_task_{index}_shot_count"


def _batch_task_voice_key(index):
    return f"batch_task_{index}_voice_name"


def _batch_task_segments_key(index):
    return f"batch_task_{index}_explicit_segments"


def _batch_task_matches_key(index):
    return f"batch_task_{index}_material_matches"


def _render_batch_local_matching(index, segments, uploaded_materials):
    segment_key = _batch_task_segments_key(index)
    match_key = _batch_task_matches_key(index)
    strategy_key = f"batch_task_{index}_material_match_strategy"
    signature_key = f"batch_task_{index}_material_match_signature"
    rows_key = f"batch_task_{index}_material_match_rows"
    unused_key = f"batch_task_{index}_unused_materials"
    files = list(uploaded_materials or [])
    pool = material_plan.summarize_material_pool(len(segments), len(files))
    count_columns = st.columns(4)
    count_columns[0].metric("实际分镜数", pool.segment_count)
    count_columns[1].metric("已上传素材数", pool.material_count)
    count_columns[2].metric("已选用素材数", pool.selected_count)
    count_columns[3].metric("未使用素材数", pool.unused_count)
    if not pool.ready:
        st.warning(
            f"任务 {index}：{len(segments)} 个口播段，当前 {len(files)} 个素材，"
            f"还缺少 {pool.missing_count} 份。"
        )
        st.button(
            "分析并匹配该任务画面",
            key=f"batch_task_{index}_analyze_materials",
            use_container_width=True,
            disabled=True,
        )
        return False
    signature = _material_input_signature(files, segments)
    if st.session_state.get(signature_key) not in {None, signature}:
        st.session_state.pop(match_key, None)
        st.session_state.pop(rows_key, None)
    strategy = st.radio(
        "该任务画面对应方式",
        options=["local_vision", "filename_order"],
        format_func={
            "local_vision": "本地模型分析匹配",
            "filename_order": "按文件名序号",
        }.get,
        horizontal=True,
        key=strategy_key,
    )
    confirmed = st.session_state.get(signature_key) == signature
    if strategy == "filename_order":
        if st.button(
            "确认该任务文件顺序",
            key=f"batch_task_{index}_confirm_filename_order",
            use_container_width=True,
        ):
            st.session_state[match_key] = []
            ordered_files = material_upload.sort_uploads_by_filename_number(files)
            st.session_state[rows_key] = [
                {
                    "镜头": segment.index,
                    "素材": getattr(file, "name", "material"),
                    "原因": "按文件名序号",
                }
                for segment, file in zip(
                    segments,
                    ordered_files,
                )
            ]
            st.session_state[unused_key] = [
                getattr(file, "name", "material")
                for file in ordered_files[len(segments) :]
            ]
            st.session_state[signature_key] = signature
            confirmed = True
    else:
        settings = local_vision.configured_settings()
        health = local_vision.check_local_vision(settings)
        if not health.service_available or not health.model_present:
            st.caption(f"本地模型未就绪：{health.error or health.guidance}")
        if st.button(
            "分析并匹配该任务画面",
            key=f"batch_task_{index}_analyze_materials",
            use_container_width=True,
            disabled=not (health.service_available and health.model_present),
        ):
            progress = st.progress(0, text=f"任务 {index} 正在分析素材")
            try:
                result, names = _run_local_visual_matching(
                    files,
                    segments,
                    progress=lambda current, total, filename, cache_hit: progress.progress(
                        int(current / max(1, total) * 85),
                        text=f"任务 {index} · {current}/{total} · {filename}",
                    ),
                    match_progress=lambda current, total: progress.progress(
                        85 + int(current / max(1, total) * 14),
                        text=f"任务 {index} · 匹配批次 {current}/{total}",
                    ),
                )
            except Exception as exc:
                logger.warning(f"batch task {index} local visual matching failed: {exc}")
                st.error(
                    f"任务 {index} 画面分析失败：{exc}。"
                    "已完成的画面分析会保留，可直接重试，"
                    "或切换为“按文件名序号”。"
                )
            else:
                matches = result.matches
                st.session_state[match_key] = [
                    {
                        "segment_index": item.segment_index,
                        "material_id": item.material_id,
                        "confidence": item.confidence,
                        "reason": item.reason,
                        "source": item.source,
                    }
                    for item in matches
                ]
                st.session_state[rows_key] = [
                    {
                        "镜头": item.segment_index,
                        "素材": names.get(item.material_id, item.material_id[:10]),
                        "置信度": f"{item.confidence:.0%}",
                        "来源": item.source,
                        "原因": item.reason,
                    }
                    for item in matches
                ]
                st.session_state[unused_key] = [
                    names.get(material_id, material_id[:10])
                    for material_id in result.unused_material_ids
                ]
                st.session_state[signature_key] = signature
                progress.progress(100, text=f"任务 {index} 匹配完成")
                confirmed = True
    rows = st.session_state.get(rows_key, []) or []
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
        sources = [str(row.get("来源") or "") for row in rows]
        summary_columns = st.columns(4)
        summary_columns[0].metric("AI 第一候选", sources.count("ai_primary"))
        summary_columns[1].metric("低置信度分配", sources.count("ai_secondary"))
        summary_columns[2].metric("自动补齐", sources.count("automatic_fill"))
        summary_columns[3].metric(
            "待人工复核",
            sources.count("ai_secondary") + sources.count("automatic_fill"),
        )
    unused = st.session_state.get(unused_key, []) or []
    if unused:
        with st.expander(f"未使用候选（{len(unused)}）", expanded=False):
            for filename in unused:
                st.caption(str(filename))
    # Keep state keys explicit so every batch row remains isolated.
    st.session_state[segment_key] = _serialize_script_segments(segments)
    return confirmed


def _resolve_batch_shot_count(
    *, material_source, uploaded_material_count, requested_shot_count
):
    resolver = getattr(material_plan, "resolve_batch_shot_count", None)
    if resolver is not None:
        return resolver(
            material_source=material_source,
            uploaded_material_count=uploaded_material_count,
            requested_shot_count=requested_shot_count,
        )
    count = int(requested_shot_count or 1)
    if not 1 <= count <= 200:
        raise ValueError("requested_shot_count must be between 1 and 200")
    return count


def _batch_queue_task_is_finished(entry):
    task_id = entry.get("task_id")
    if not task_id:
        return False
    try:
        task = sm.state.get_task(task_id) or {}
    except Exception as exc:
        logger.warning(f"failed to read batch queue task state: {task_id}, {exc}")
        return False

    state = _normalize_task_state(task.get("state"))
    return state in {
        const.TASK_STATE_COMPLETE,
        const.TASK_STATE_FAILED,
        const.TASK_STATE_PAUSED,
        const.TASK_STATE_ALIGNMENT_REQUIRED,
        const.TASK_STATE_GENERATION_BLOCKED,
    } or bool(task.get("videos"))


def _pause_batch_queue_entry(entry):
    task_id = entry.get("task_id")
    if not task_id:
        return False
    if entry.get("status") == "queued":
        params = entry.get("params")
        if params is None:
            return False
        task_artifacts.write_task_request(task_id, params)
        sm.state.update_task(
            task_id,
            state=const.TASK_STATE_PAUSED,
            progress=0,
            video_subject=entry.get("label") or task_id,
        )
        entry["status"] = "paused"
        return True
    result = webui_task.request_pause(task_id)
    if result == "paused":
        entry["status"] = "paused"
    return result in {"paused", "pause_requested", "complete"}


def _resume_batch_queue_entry(entry):
    task_id = entry.get("task_id")
    if not task_id:
        return False
    try:
        webui_task.resume_generation(task_id)
    except ValueError as exc:
        st.error(str(exc))
        return False
    entry["status"] = "running"
    return True


def _advance_batch_voiceover_queue():
    queue_entries = st.session_state.get("batch_voiceover_queue_entries", [])
    if not queue_entries:
        return

    running_exists = False
    for entry in queue_entries:
        if entry.get("status") != "running":
            continue
        if _batch_queue_task_is_finished(entry):
            task = sm.state.get_task(entry.get("task_id")) or {}
            state = _normalize_task_state(task.get("state"))
            if state == const.TASK_STATE_PROCESSING and task.get("pause_requested"):
                state = const.TASK_STATE_PAUSE_REQUESTED
            if state == const.TASK_STATE_FAILED:
                entry["status"] = "failed"
            elif state == const.TASK_STATE_PAUSED:
                entry["status"] = "paused"
            elif state == const.TASK_STATE_ALIGNMENT_REQUIRED:
                entry["status"] = "alignment_required"
            elif state == const.TASK_STATE_GENERATION_BLOCKED:
                entry["status"] = "generation_mode_blocked"
            else:
                entry["status"] = "complete"
        else:
            running_exists = True

    if running_exists:
        st.session_state["batch_voiceover_queue_entries"] = queue_entries
        return

    for entry in queue_entries:
        if entry.get("status") != "queued":
            continue
        task_id = entry["task_id"]
        params_for_task = entry.get("params")
        if params_for_task is None:
            entry["status"] = "failed"
            continue
        try:
            _add_active_generation_task(task_id, subject=entry.get("label"))
            webui_task.submit_generation(
                task_id=task_id,
                params=params_for_task,
                capture_logs=not config.ui.get("hide_log", False),
            )
            entry["status"] = "running"
        except Exception as exc:
            _remove_active_generation_task(task_id)
            logger.error(f"failed to submit queued batch task: {task_id}, {exc}")
            entry["status"] = "failed"
        break

    st.session_state["batch_voiceover_queue_entries"] = queue_entries


@st.fragment(run_every="2s")
def _render_batch_task_progress():
    _advance_batch_voiceover_queue()
    task_ids = st.session_state.get("batch_submitted_task_ids", [])
    if not task_ids:
        return

    queue_entries = st.session_state.get("batch_voiceover_queue_entries", [])
    queue_status_by_task_id = {
        entry.get("task_id"): entry.get("status") for entry in queue_entries
    }
    with st.container(border=True, key="batch_task_progress_box"):
        st.write("批量任务进度")
        st.caption("批量任务会加入队列按顺序生成，后台一次只运行一个任务，避免卡顿或失败。")
        for item in task_ids:
            task_id = item.get("task_id")
            label = item.get("label") or task_id
            queue_status = queue_status_by_task_id.get(task_id, item.get("status"))
            try:
                task = sm.state.get_task(task_id) or {}
            except Exception as exc:
                logger.warning(f"failed to read batch task progress: {task_id}, {exc}")
                task = {}
            state = _normalize_task_state(task.get("state"))
            if state == const.TASK_STATE_PROCESSING and task.get("pause_requested"):
                state = const.TASK_STATE_PAUSE_REQUESTED
            progress = max(0, min(100, int(task.get("progress", 0) or 0)))
            if queue_status == "queued":
                status = "等待中"
            elif queue_status == "paused":
                status = tr("Task Status Paused")
            elif queue_status == "failed":
                status = tr("Task Status Failed")
            elif queue_status == "alignment_required":
                status = "字幕待对齐"
            elif queue_status == "complete":
                status = tr("Task Status Complete")
            else:
                status = _task_state_label(state, bool(task.get("videos")))
            st.caption(f"{label} · {status}")
            st.progress(progress, text=_task_progress_text(task))
            action_cols = st.columns(2)
            if queue_status == "running" and task.get("pause_requested"):
                action_cols[0].button(
                    tr("Task Pausing"),
                    key=f"pause_batch_task_{task_id}",
                    use_container_width=True,
                    disabled=True,
                )
            elif queue_status in {"queued", "running"}:
                if action_cols[0].button(
                    tr("Pause Task"),
                    key=f"pause_batch_task_{task_id}",
                    use_container_width=True,
                    disabled=bool(task.get("pause_requested")),
                ):
                    entry = next(
                        (
                            candidate
                            for candidate in queue_entries
                            if candidate.get("task_id") == task_id
                        ),
                        None,
                    )
                    if entry and _pause_batch_queue_entry(entry):
                        st.session_state["batch_voiceover_queue_entries"] = queue_entries
                        st.rerun(scope="app")
            elif queue_status in {"paused", "failed", "alignment_required"}:
                if action_cols[0].button(
                    tr("Resume Task"),
                    key=f"resume_batch_task_{task_id}",
                    use_container_width=True,
                ):
                    entry = next(
                        (
                            candidate
                            for candidate in queue_entries
                            if candidate.get("task_id") == task_id
                        ),
                        None,
                    )
                    if entry and _resume_batch_queue_entry(entry):
                        st.session_state["batch_voiceover_queue_entries"] = queue_entries
                        st.rerun(scope="app")
            if action_cols[1].button(
                tr("Regenerate Task"),
                key=f"restore_batch_task_{task_id}",
                use_container_width=True,
                disabled=queue_status == "running",
            ):
                _queue_task_restore(task_id)


def _render_batch_first_frame_preview(
    params,
    *,
    task_index,
    script_text,
    asset_source,
    asset_type,
):
    preview_button = st.button(
        "生成所选任务首帧预览",
        key="batch_first_frame_preview_button",
        icon=":material/image_search:",
        use_container_width=True,
        disabled=not bool(script_text),
    )
    if preview_button:
        subtitle_text = preview_service.preview_caption_text(
            script_text, script_text[:40], max_length=34
        )
        if params.short_voiceover_subtitles and subtitle_text:
            formatted_preview = subtitle.format_short_voiceover_subtitles(
                subtitle_text
            )
            subtitle_text = next(
                (
                    line.strip()
                    for line in formatted_preview.splitlines()
                    if line.strip()
                ),
                subtitle_text,
            )
        selected_font_path = font_library.resolve_font_path(
            params.font_name, font_dir
        )
        try:
            if asset_source == "grouped_upload":
                task_materials = st.session_state.get(
                    _batch_task_materials_key(task_index), []
                ) or []
                preview_result = preview_service.render_local_first_frame_preview(
                    uploaded_files=task_materials,
                    persisted_materials=[],
                    params=params,
                    subtitle_text=subtitle_text,
                    font_path=selected_font_path,
                )
                if preview_result is None:
                    st.warning(f"请先为任务 {task_index} 上传至少一个素材。")
                    return
            else:
                api_key = _effective_first_material_api_key("pexels_api_keys")
                if not api_key:
                    st.error(tr("Please Enter the Pexels API Key"))
                    return
                query = preview_service.build_preview_query("", "", script_text)
                orientation = _get_pexels_material_orientation(params)
                if asset_type == "image":
                    cards = preview_service.fetch_pexels_image_preview_items(
                        query,
                        api_key=api_key,
                        orientation=orientation,
                        limit=1,
                    )
                else:
                    cards = preview_service.fetch_pexels_preview_items(
                        query,
                        api_key=api_key,
                        orientation=orientation,
                        limit=1,
                    )
                if not cards:
                    st.warning("没有找到可用于首帧预览的 Pexels 素材。")
                    return
                card = cards[0]
                preview_result = preview_service.render_remote_first_frame_preview(
                    image_url=card["image_url"],
                    source_name=f"Pexels · {card.get('creator') or '素材'}",
                    params=params,
                    subtitle_text=subtitle_text,
                    font_path=selected_font_path,
                )
        except Exception as exc:
            logger.warning(f"batch first-frame preview failed: {exc}")
            st.error(f"任务 {task_index} 首帧预览失败：{exc}")
        else:
            preview_result["task_index"] = int(task_index)
            st.session_state["batch_first_frame_preview"] = preview_result

    preview_state = st.session_state.get("batch_first_frame_preview")
    if preview_state and preview_state.get("task_index") == int(task_index):
        renderer_label = {
            "balanced": "均衡模式真实字幕",
            "compatibility": "兼容模式字幕",
            "none": "无字幕",
        }.get(preview_state.get("subtitle_renderer"), "当前字幕")
        with st.expander(
            f"任务 {task_index} 首帧预览 · {renderer_label}", expanded=True
        ):
            st.image(
                preview_state["image_bytes"],
                caption=f"任务 {task_index} · {preview_state.get('source_name', '首帧')}",
                use_container_width=False,
            )


def _render_batch_voiceover_workspace(params):
    restored_params = st.session_state.pop("persistent_batch_restored_params", None)
    if restored_params:
        restored = VideoParams.model_validate(restored_params)
        safe_restored = generation_presets.project_preset_params(restored)
        _apply_restored_params(safe_restored, preserve_task_inputs=True)
        for field_name, value in safe_restored.items():
            if hasattr(params, field_name):
                setattr(params, field_name, value)
    st.subheader("批量口播")
    st.caption(
        "先确定本批次需要几个任务，再逐条展开配置。每条任务独立排队生成，不会和单条精修状态冲突。"
    )
    _render_video_generation_mode_control(params, scope="batch")
    setup_cols = st.columns([1, 2])
    with setup_cols[0]:
        task_count = stable_selectbox(
            "本批次任务数",
            options=list(range(1, 21)),
            default_value=3,
            key="batch_task_count_select",
        )
    with setup_cols[1]:
        create_cards = st.button(
            "创建批量任务",
            key="create_batch_task_cards_button",
            type="primary",
            use_container_width=True,
        )
    if create_cards:
        st.session_state.pop("persistent_batch_id", None)
        st.session_state["batch_voiceover_task_cards"] = [
            {"index": index} for index in range(1, int(task_count) + 1)
        ]
        st.session_state["batch_submitted_task_ids"] = []

    cards = st.session_state.get("batch_voiceover_task_cards", [])
    if not cards:
        st.info("先选择任务数量并点击“创建批量任务”。")
        _render_batch_task_progress()
        return False

    with st.container(border=True, key="batch_shared_settings_box"):
        st.write("批量统一设置")
        preview_task_index = stable_selectbox(
            "预览任务",
            options=[card["index"] for card in cards],
            default_value=cards[0]["index"],
            key="batch_preview_task_select",
            format_func=lambda index: f"任务 {index}",
            help="字幕效果和完整配音预览会使用这条任务的文案与音色。",
        )
        preview_script = str(
            st.session_state.get(_batch_task_script_key(preview_task_index), "")
            or ""
        ).strip()
        preview_segments = _segments_from_state(
            _batch_task_segments_key(preview_task_index)
        )
        if preview_segments:
            preview_script = "\n\n".join(item.text for item in preview_segments)
        preview_voice_name = st.session_state.get(
            localized_widget_key(_batch_task_voice_key(preview_task_index)),
            params.voice_name,
        )
        if preview_script:
            st.caption(f"当前预览：任务 {preview_task_index}")
        else:
            st.caption(f"请先填写任务 {preview_task_index} 的口播文案，再预览完整配音。")
        cols = st.columns(3)
        with cols[0]:
            batch_asset_source = stable_selectbox(
                "批量素材来源",
                options=["pexels", "grouped_upload"],
                default_value="pexels",
                key="batch_material_source_select",
                format_func={
                    "pexels": "Pexels 自动搜索",
                    "grouped_upload": "按任务上传素材",
                }.get,
            )
        with cols[1]:
            batch_asset_type = stable_selectbox(
                "素材类型",
                options=["video", "image"],
                default_value="video",
                key="batch_material_asset_type_select",
                format_func={"video": "视频", "image": "图片"}.get,
            )
        with cols[2]:
            batch_match_mode = stable_selectbox(
                "素材对应口播",
                options=list(material_plan.MATERIAL_MATCH_MODES),
                default_value="approx_45",
                key="batch_material_match_mode_select",
                format_func=MATERIAL_MATCH_MODE_LABELS.get,
            )
        params.video_source = (
            "local"
            if batch_asset_source == "grouped_upload"
            else ("pexels_image" if batch_asset_type == "image" else "pexels")
        )
        params.match_materials_to_script = True
        params.video_concat_mode = VideoConcatMode.sequential
        params.video_count = 1
        _render_complete_video_canvas_controls(params)
        _render_material_canvas_controls_v2(params)
        audio_cols = st.columns(2)
        (
            uploaded_audio_file,
            uploaded_bgm_file,
            voice_mode,
            batch_voice_catalog,
        ) = _render_audio_settings(
            audio_cols[0],
            params,
            preview_script=preview_script,
            preview_voice_name=preview_voice_name,
        )
        _render_subtitle_settings(
            audio_cols[1], params, preview_script=preview_script
        )
        _render_batch_first_frame_preview(
            params,
            task_index=preview_task_index,
            script_text=preview_script,
            asset_source=batch_asset_source,
            asset_type=batch_asset_type,
        )
        if voice_mode == VOICE_MODE_UPLOAD:
            st.warning("批量任务暂不支持统一上传配音。请使用系统配音，或切回单条精修逐条上传配音。")
        elif voice_mode == VOICE_MODE_TTS and batch_voice_catalog:
            st.caption("配音服务、语速和音量整批共用；每条任务可在任务卡片中单独选择音色。")

    generation_preset_panel.render_generation_preset_panel(
        params, context="batch"
    )

    local_file_types = sorted(
        extension.removeprefix(".") for extension in LOCAL_MATERIAL_EXTENSIONS
    )
    rows = []
    ready_items = []
    durable_drafts = []
    for card in cards:
        index = card["index"]
        script_key = _batch_task_script_key(index)
        materials_key = _batch_task_materials_key(index)
        persisted_materials_key = f"batch_task_{index}_persisted_uploads"
        shot_count_key = _batch_task_shot_count_key(index)
        task_voice_name = params.voice_name
        task_materials = st.session_state.get(materials_key, []) or st.session_state.get(
            persisted_materials_key, []
        ) or []
        explicit_segments = ()
        segments = []
        segment_count_valid = True
        match_confirmed = True
        task_segment_mode = "automatic"
        with st.expander(
            f"任务 {index}",
            expanded=st.session_state.get("batch_expanded_task_index") == index,
        ):
            task_segment_mode = st.radio(
                "该任务分段方式",
                options=["automatic", "explicit"],
                format_func={
                    "explicit": "使用已分好的镜头",
                    "automatic": "按镜头数自动拆分",
                }.get,
                horizontal=True,
                key=f"batch_task_{index}_segment_mode",
            )
            script_document = st.file_uploader(
                "上传该任务口播 TXT（可选）",
                type=["txt"],
                key=f"batch_task_{index}_script_file",
                help=(
                    "上传后会自动读取到下方口播框，仍可继续编辑；"
                    "支持 UTF-8 和常见中文 GBK/GB18030 编码。"
                ),
            )
            imported_script_notice = ""
            if script_document is not None:
                script_payload = _uploaded_file_bytes(script_document)
                script_digest = hashlib.sha256(script_payload).hexdigest()
                digest_key = f"batch_task_{index}_script_file_digest"
                if st.session_state.get(digest_key) != script_digest:
                    try:
                        imported_script = segmented_script.read_segmented_document(
                            script_document.name, script_payload
                        ).strip()
                    except (OSError, ValueError) as exc:
                        st.error(f"任务 {index} 口播 TXT 读取失败：{exc}")
                    else:
                        st.session_state[script_key] = imported_script
                        st.session_state[digest_key] = script_digest
                        imported_script_notice = (
                            f"已读取 {script_document.name}，可在下方继续修改。"
                        )
            segment_document = None
            if task_segment_mode == "explicit":
                segment_document = st.file_uploader(
                    "上传该任务分段文档（可选）",
                    type=["txt", "md", "docx"],
                    key=f"batch_task_{index}_segment_document",
                )
            script_text = st.text_area(
                "口播文案或已分段内容",
                height=180,
                key=script_key,
            ).strip()
            if imported_script_notice:
                st.success(imported_script_notice)
            segment_source = script_text
            if segment_document is not None:
                try:
                    segment_source = segmented_script.read_segmented_document(
                        segment_document.name,
                        _uploaded_file_bytes(segment_document),
                    )
                except (OSError, ValueError) as exc:
                    st.error(f"任务 {index} 分段文档读取失败：{exc}")
                    segment_source = ""
            if task_segment_mode == "explicit" and segment_source:
                try:
                    explicit_segments = segmented_script.parse_segmented_text(
                        segment_source
                    )
                except ValueError as exc:
                    st.error(f"任务 {index} 分段格式无法识别：{exc}")
                else:
                    st.session_state[_batch_task_segments_key(index)] = (
                        _serialize_script_segments(explicit_segments)
                    )
                    script_text = "\n\n".join(
                        item.text for item in explicit_segments
                    )
                    st.success(
                        f"已识别 {len(explicit_segments)} 个分镜；未调用大语言模型分段。"
                    )
                    _render_storyboard_rows(
                        _segments_to_storyboard_rows(
                            material_plan.from_script_segments(explicit_segments)
                        )
                    )
            if voice_mode == VOICE_MODE_TTS and batch_voice_catalog:
                default_voice_name = (
                    params.voice_name
                    if params.voice_name in batch_voice_catalog
                    else next(iter(batch_voice_catalog))
                )
                task_voice_name = stable_selectbox(
                    "该任务音色",
                    options=list(batch_voice_catalog),
                    default_value=default_voice_name,
                    key=_batch_task_voice_key(index),
                    format_func=batch_voice_catalog.get,
                )
            if task_segment_mode == "automatic":
                requested_count = st.number_input(
                    "分镜镜头数",
                    min_value=1,
                    max_value=200,
                    value=int(st.session_state.get(shot_count_key, 6) or 6),
                    step=1,
                    key=shot_count_key,
                    help="每个批量任务可以单独设置；文案会按这个数量连续拆分。",
                )
                if int(requested_count) > 60:
                    st.warning("超过 60 个分镜时，本地素材分析和匹配可能需要更长时间；系统不会减少分镜数。")
            if batch_asset_source == "grouped_upload":
                newly_uploaded_materials = st.file_uploader(
                    "上传该任务素材",
                    type=local_file_types
                    + [file_type.upper() for file_type in local_file_types],
                    accept_multiple_files=True,
                    key=materials_key,
                    help="这里上传的素材只属于当前任务。",
                )
                if newly_uploaded_materials:
                    task_materials = newly_uploaded_materials
                    st.session_state.pop(persisted_materials_key, None)
                st.caption(
                    f"已上传 {len(task_materials or [])} 个素材；"
                    "分镜数以本任务设置或已识别分镜为准。"
                )
            else:
                st.text_input(
                    "英文搜索关键词（可选）",
                    value="",
                    key=f"batch_task_terms_{index}",
                    placeholder="留空则按口播文案自动生成",
                )
            shot_count = _resolve_batch_shot_count(
                material_source=batch_asset_source,
                uploaded_material_count=len(task_materials or []),
                requested_shot_count=st.session_state.get(shot_count_key, 6),
            )
            segments = (
                material_plan.from_script_segments(explicit_segments)
                if explicit_segments
                else []
            )
            if not segments and script_text and shot_count:
                segments = material_plan.split_script_for_materials(
                    script_text,
                    mode=batch_match_mode,
                    shot_count=shot_count,
                )
                if len(segments) != shot_count:
                    segment_count_valid = False
                    st.error(
                        f"任务 {index}：当前文案只能形成 {len(segments)} 个非空分镜，"
                        f"不能生成请求的 {shot_count} 个分镜。"
                    )
            if segments:
                st.session_state[_batch_task_segments_key(index)] = (
                    _serialize_script_segments(segments)
                )
            if batch_asset_source == "grouped_upload" and segments and segment_count_valid:
                match_confirmed = _render_batch_local_matching(
                    index, segments, task_materials
                )
        raw_script_text = str(st.session_state.get(script_key, "") or "").strip()
        if task_segment_mode != "explicit":
            script_text = raw_script_text
        uploaded_materials = st.session_state.get(materials_key, []) or st.session_state.get(
            persisted_materials_key, []
        ) or []
        has_materials = batch_asset_source != "grouped_upload" or bool(uploaded_materials)
        has_voice = voice_mode != VOICE_MODE_TTS or bool(task_voice_name)
        ready = (
            bool(script_text)
            and has_materials
            and has_voice
            and match_confirmed
            and segment_count_valid
            and bool(segments)
            and voice_mode != VOICE_MODE_UPLOAD
        )
        if ready:
            ready_items.append(
                {
                    "index": index,
                    "script": script_text,
                    "summary": script_text[:36],
                    "materials": uploaded_materials,
                    "segments": segments,
                    "explicit_segments": explicit_segments,
                    "material_matches": list(
                        st.session_state.get(_batch_task_matches_key(index), []) or []
                    ),
                    "material_match_strategy": st.session_state.get(
                        f"batch_task_{index}_material_match_strategy",
                        "filename_order",
                    ),
                    "voice_name": task_voice_name,
                }
            )
        draft_params = params.model_copy(deep=True)
        draft_params.video_script = script_text
        draft_params.video_subject = script_text[:36] or f"任务 {index}"
        draft_params.video_count = 1
        draft_params.voice_name = task_voice_name
        draft_params.script_segments = [
            ScriptSegmentParams(
                index=segment.index,
                title=segment.title,
                text=segment.text,
            )
            for segment in segments
        ]
        draft_params.material_match_strategy = st.session_state.get(
            f"batch_task_{index}_material_match_strategy", "filename_order"
        )
        durable_drafts.append(
            batch_workspace.BatchDraftTask(
                index=index,
                params=draft_params,
                segments=tuple(draft_params.script_segments),
                uploads=tuple(
                    batch_workspace.UploadPayload(
                        name=str(getattr(file, "name", f"material-{position}")),
                        content=_uploaded_file_bytes(file),
                    )
                    for position, file in enumerate(uploaded_materials, start=1)
                ),
                match_strategy=draft_params.material_match_strategy,
            )
        )
        rows.append(
            {
                "任务": index,
                "口播": script_text[:24] if script_text else "未填写口播",
                "素材": len(uploaded_materials)
                if batch_asset_source == "grouped_upload"
                else "Pexels",
                "预计素材段": len(segments),
                "状态": "可生成" if ready else "待配置",
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)

    durable_started = batch_workspace.render_batch_workspace(
        params,
        drafts=durable_drafts,
        title=f"批量口播 · {len(cards)} 个任务",
    )

    can_submit = bool(ready_items) and voice_mode != VOICE_MODE_UPLOAD
    submit_batch = st.button(
        f"生成全部可生成任务（{len(ready_items)} 条）",
        key="batch_generate_ready_tasks_button",
        type="primary",
        use_container_width=True,
        disabled=not can_submit,
    )
    if submit_batch:
        if params.video_source in {"pexels", "pexels_image"} and not config.app.get(
            "pexels_api_keys", ""
        ):
            st.error(tr("Please Enter the Pexels API Key"))
        else:
            _save_runtime_config()
            submitted = []
            queue_entries = []
            for item in ready_items:
                task_id = str(uuid4())
                batch_params = params.model_copy(deep=True)
                batch_params.video_script = item["script"]
                batch_params.video_subject = item["summary"]
                batch_params.video_count = 1
                batch_params.voice_name = item["voice_name"]
                if item.get("segments"):
                    batch_params.video_script = "\n\n".join(
                        segment.text for segment in item["segments"]
                    )
                    batch_params.video_subject = batch_params.video_script[:40]
                    batch_params.script_segments = [
                        ScriptSegmentParams(
                            index=segment.index,
                            title=segment.title,
                            text=segment.text,
                        )
                        for segment in item["segments"]
                    ]
                    batch_params.material_matches = [
                        MaterialMatchParams.model_validate(match)
                        for match in item.get("material_matches", [])
                    ]
                    batch_params.material_match_strategy = item.get(
                        "material_match_strategy", "filename_order"
                    )
                    batch_params.audio_timing_recognition_enabled = True
                    batch_params.match_materials_to_script = True
                    batch_params.video_concat_mode = VideoConcatMode.sequential
                override_terms = st.session_state.get(
                    f"batch_task_terms_{item['index']}", ""
                )
                if params.video_source in {"pexels", "pexels_image"}:
                    segment_terms = material_plan.build_segment_search_terms(
                        item["segments"],
                        asset_type=batch_asset_type,
                    )
                    base_term = str(override_terms or "").strip()
                    if base_term:
                        segment_terms = [
                            f"{base_term} {term}".strip() for term in segment_terms
                        ]
                    batch_params.video_terms = segment_terms
                if params.video_source == "local":
                    local_videos_dir = os.path.join(
                        utils.task_dir(task_id), "uploaded-materials"
                    )
                    batch_params.video_materials = []
                    for file in material_upload.sort_uploads_by_filename_number(
                        item["materials"]
                    ):
                        try:
                            file_path = _build_uploaded_file_path(
                                file,
                                local_videos_dir,
                                LOCAL_MATERIAL_EXTENSIONS,
                                "batch-material",
                            )
                        except ValueError:
                            st.error(tr("Unsupported Upload File Type"))
                            return False
                        with open(file_path, "wb") as output:
                            output.write(file.getbuffer())
                        m = MaterialInfo()
                        m.provider = "local"
                        m.url = file_path
                        batch_params.video_materials.append(m)
                label = f"任务 {item['index']} · {item['summary']}"
                queue_entries.append(
                    {
                        "task_id": task_id,
                        "label": label,
                        "params": batch_params,
                        "status": "queued",
                    }
                )
                submitted.append(
                    {
                        "task_id": task_id,
                        "label": label,
                    }
                )
                # Persist every queued row immediately.  This makes regeneration
                # and resume independent of Streamlit session memory.
                task_artifacts.write_task_request(task_id, batch_params)
            st.session_state["batch_submitted_task_ids"] = submitted
            st.session_state["batch_voiceover_queue_entries"] = queue_entries
            st.success(f"已加入 {len(submitted)} 条任务，后台会按队列顺序生成。")
            _render_batch_task_progress()
            return True

    _render_batch_task_progress()
    return durable_started


def _render_complete_video_workspace(params):
    st.subheader("完整视频生成")
    entry_mode = st.segmented_control(
        "完整视频入口",
        options=list(COMPLETE_VIDEO_ENTRY_LABELS),
        format_func=COMPLETE_VIDEO_ENTRY_LABELS.get,
        key="complete_video_entry_mode",
        default="single",
    )
    if entry_mode == "batch":
        return _render_batch_voiceover_workspace(params)

    # 字幕设置和首帧预览位于导出设置之前。先从稳定控件状态恢复生成模式，
    # 确保均衡模式预览在导出选项渲染前就选择最终成片所用的渲染器。
    params.video_generation_mode = _selected_video_generation_mode(
        scope="single"
    )

    mode = st.segmented_control(
        "成片方式",
        options=list(COMPLETE_VIDEO_MODE_LABELS),
        format_func=COMPLETE_VIDEO_MODE_LABELS.get,
        key="complete_video_mode",
        default="upload",
    )
    mode = mode or "upload"
    previous_mode = st.session_state.get("complete_video_mode_previous")
    if previous_mode != mode:
        _prime_complete_video_mode_defaults(mode)
        st.session_state["complete_video_mode_previous"] = mode
    if mode in {"search", "mixed"}:
        st.session_state["match_materials_to_script"] = True
        _set_runtime_config("app", "match_materials_to_script", True)

    mode_help = {
        "upload": "适合你已经准备好编号图片或视频的口播成片。",
        "search": "适合只提供口播文案，由系统按段落查找 Pexels 视频或图片。",
        "mixed": "适合先用你上传的素材，不够的片段再用 Pexels 补齐。",
    }
    st.caption(mode_help.get(mode, ""))

    # 画布控件位于素材来源控件之前，因此先从当前会话/配置恢复来源，
    # 让每个来源仍然各自记住自己的成片比例。
    params.video_source = str(
        st.session_state.get(
            localized_widget_key("video_source_select"),
            config.app.get("video_source", params.video_source),
        )
        or params.video_source
    )
    _render_complete_video_canvas_controls(params)

    (
        complete_video_script_tab,
        complete_video_material_tab,
        complete_video_audio_tab,
        complete_video_export_tab,
    ) = st.tabs(["1 · 口播文案", "2 · 素材与画面", "3 · 配音字幕音乐", "4 · 预览导出"])

    with complete_video_script_tab:
        _render_voiceover_script_workspace(params)

    with complete_video_material_tab:
        uploaded_files = _render_video_settings(st.container(), params, compact=True)
        _render_material_canvas_controls_v2(params)
        if mode == "mixed":
            uploaded_files = _render_mixed_local_material_uploader()
        segments = _render_material_planning_controls_v2(params, mode)
        _render_material_segment_board(params, mode, segments, uploaded_files)
        if mode in {"upload", "mixed"}:
            _render_local_material_preview(uploaded_files)
        if mode == "upload":
            _render_local_visual_matching(params, uploaded_files)

    with complete_video_audio_tab:
        audio_cols = st.columns(2)
        (
            uploaded_audio_file,
            uploaded_bgm_file,
            voice_mode,
            _voice_catalog,
        ) = _render_audio_settings(audio_cols[0], params)
        _render_subtitle_settings(audio_cols[1], params)
        script_signature = _complete_workflow_script_signature(params.video_script)
        audio_ready = voice_mode != VOICE_MODE_UPLOAD or bool(uploaded_audio_file)
        audio_check_button = st.button(
            "确认配音字幕设置",
            key="confirm_audio_subtitle_workflow_button",
            type="primary",
            use_container_width=True,
            disabled=not bool(params.video_script) or not audio_ready,
        )
        if audio_check_button:
            _mark_complete_video_step_ready(
                "complete_video_audio_checked", script_signature
            )
        if _is_complete_video_step_ready(
            "complete_video_audio_checked", script_signature
        ):
            st.success("配音和字幕设置已确认。")
        elif voice_mode == VOICE_MODE_UPLOAD and not uploaded_audio_file:
            st.info("上传配音模式需要先上传配音文件，再确认配音字幕设置。")

    with complete_video_export_tab:
        _render_export_settings_controls(params)
        _render_local_material_preview(uploaded_files)
        generation_submitted = _render_generation_controls(
            params,
            mode,
            uploaded_files,
            uploaded_audio_file,
            uploaded_bgm_file,
            voice_mode,
        )

    return generation_submitted


def _render_generation_controls(
    params, mode, uploaded_files, uploaded_audio_file, uploaded_bgm_file, voice_mode
):
    """
    校验生成依赖、提交任务，并渲染日志与成片结果。

    返回本次页面执行是否成功提交了新任务。提交前已经请求非阻塞保存，调用方
    据此跳过页面末尾的重复请求。主脚本必须及时结束，定时 Fragment 才能持续
    刷新进度和任务日志。
    """
    _apply_explicit_matching_params(params)
    restore_upload_requirements = st.session_state.get(
        "task_restore_upload_requirements", {}
    )
    regeneration_source_task_id = st.session_state.get(
        "regeneration_source_task_id", ""
    )
    regeneration_reusable_inputs = st.session_state.get(
        "regeneration_reusable_inputs", {}
    )
    reuse_original_inputs = bool(
        st.session_state.get("regeneration_reuse_original_inputs", False)
    )
    has_local_materials = bool(
        uploaded_files
        or st.session_state.get("local_video_materials", [])
        or (
            reuse_original_inputs
            and regeneration_reusable_inputs.get("video_materials")
        )
    )
    has_custom_audio = bool(
        uploaded_audio_file
        or (
            reuse_original_inputs
            and regeneration_reusable_inputs.get("custom_audio_file")
        )
    )
    unmet_restore_requirements = _get_unmet_restore_upload_requirements(
        restore_upload_requirements,
        video_source=params.video_source,
        voice_name=params.voice_name or "",
        has_local_materials=has_local_materials,
        has_custom_audio=has_custom_audio,
        voice_mode=voice_mode,
    )
    if "local_materials" in unmet_restore_requirements:
        st.warning(tr("Task Restore Local Materials Warning"))
    if "custom_audio" in unmet_restore_requirements:
        st.warning(tr("Task Restore Custom Audio Warning"))
    if restore_upload_requirements and not unmet_restore_requirements:
        # 用户已重新上传文件，或主动切换了素材来源/音色。此时历史任务的上传依赖
        # 已经得到明确处理，清除标记，避免后续普通生成继续显示旧提示。
        st.session_state.pop("task_restore_upload_requirements", None)

    generation_preset_panel.render_generation_preset_panel(
        params, context="single"
    )
    _render_settings_transfer(params)
    _render_effect_preview_controls(params, mode, uploaded_files)
    workflow_issues = _get_complete_video_workflow_issues(
        params, mode, uploaded_files, uploaded_audio_file, voice_mode
    )
    with st.container(border=True, key="complete_video_workflow_check"):
        st.write("流程检查")
        st.caption(
            f"本次会生成 {params.video_count} 条完整视频；这是同一个任务里的多条成片，不是每段素材数量。"
        )
        if workflow_issues:
            st.warning("生成前还需要完成：" + " / ".join(workflow_issues))
        else:
            st.success("所有模块已检查，可以生成完整视频。")

    generate_button_label = (
        tr("Generate Video")
        if int(params.video_count or 1) == 1
        else f"生成 {params.video_count} 条完整视频"
    )
    start_button = st.button(
        generate_button_label,
        use_container_width=True,
        type="primary",
        key="generate_video_button",
        disabled=bool(workflow_issues),
        on_click=_prepare_generation_task,
    )
    render_onboarding_tour()
    if start_button:
        _save_runtime_config()
        task_id = st.session_state.get("pending_generation_task_id") or str(uuid4())
        _add_active_generation_task(
            task_id,
            subject=params.video_subject or params.video_script or task_id,
        )
        if not params.video_subject and not params.video_script:
            _remove_active_generation_task(task_id)
            st.error(tr("Video Script and Subject Cannot Both Be Empty"))
            st.stop()

        if params.video_source not in [
            "pexels",
            "pexels_image",
            "local",
        ]:
            _remove_active_generation_task(task_id)
            st.error(tr("Please Select a Valid Video Source"))
            st.stop()

        if params.video_source in {"pexels", "pexels_image"} and not config.app.get(
            "pexels_api_keys", ""
        ):
            _remove_active_generation_task(task_id)
            st.error(tr("Please Enter the Pexels API Key"))
            st.stop()

        loomloom_video_request = None

        if (
            params.bgm_type == "sonilo"
            and bgm_service.should_use_bgm(params.bgm_type, params.bgm_volume)
            and not sonilo_service.is_enabled()
        ):
            _remove_active_generation_task(task_id)
            st.error(tr("Sonilo API Key Required"))
            st.stop()

        if (
            params.bgm_type == "elevenlabs"
            and bgm_service.should_use_bgm(params.bgm_type, params.bgm_volume)
            and not elevenlabs_music_service.is_enabled()
        ):
            _remove_active_generation_task(task_id)
            st.error(tr("ElevenLabs API Key Required"))
            st.stop()

        if params.video_source == "local" and not has_local_materials:
            # 本地素材为空时继续执行会先产生 TTS/字幕，最后才在素材预处理阶段失败。
            # 在任务启动前拦截，可以避免无意义的 API 调用和中间文件。
            _remove_active_generation_task(task_id)
            st.error(tr("Please Upload Local Materials First"))
            st.stop()

        if voice_mode == VOICE_MODE_UPLOAD and not uploaded_audio_file:
            # 上传音频是用户显式选择的配音方式，缺少文件时不能静默退回 TTS。
            # 在任务启动前拦截，避免产生与用户选择不一致的成片。
            if not (
                reuse_original_inputs
                and regeneration_reusable_inputs.get("custom_audio_file")
            ):
                _remove_active_generation_task(task_id)
                st.error(tr("Please Upload Voiceover File First"))
                st.stop()

        if "custom_audio" in unmet_restore_requirements:
            # 历史自定义音频不能自动回填。用户尚未重新上传且也没有主动更换音色时，
            # 必须阻止静默退回 TTS，否则重新生成的结果会与原任务语音不一致。
            _remove_active_generation_task(task_id)
            st.error(tr("Task Restore Custom Audio Warning"))
            st.stop()

        if regeneration_source_task_id and reuse_original_inputs:
            replaced_fields = set()
            if uploaded_files or params.video_source != "local":
                replaced_fields.add("video_materials")
            if uploaded_audio_file or voice_mode != VOICE_MODE_UPLOAD:
                replaced_fields.add("custom_audio_file")
            try:
                params = webui_task.prepare_regeneration_params(
                    regeneration_source_task_id,
                    task_id,
                    params,
                    regeneration_reusable_inputs,
                    replaced_fields=replaced_fields,
                )
            except (OSError, ValueError) as exc:
                _remove_active_generation_task(task_id)
                logger.warning(
                    f"failed to reuse original task inputs: "
                    f"source_task_id={regeneration_source_task_id}, error={exc}"
                )
                st.error(tr("Task Restore Failed"))
                st.stop()

        if uploaded_bgm_file and bgm_service.should_use_bgm(
            params.bgm_type, params.bgm_volume
        ):
            try:
                saved_bgm_name = bgm_service.save_bgm_upload(
                    uploaded_bgm_file.name, uploaded_bgm_file
                )
            except bgm_service.BgmUploadError as exc:
                _remove_active_generation_task(task_id)
                logger.warning(f"WebUI background music upload rejected: {str(exc)}")
                st.error(tr("Invalid Background Music"))
                st.stop()
            except bgm_service.BgmServiceError as exc:
                _remove_active_generation_task(task_id)
                logger.error(f"WebUI background music upload failed: {str(exc)}")
                st.error(tr("Background Music Validation Failed"))
                st.stop()
            # 保存成功后只把文件名写入任务参数。视频服务会在两个 BGM 白名单
            # 目录中重新解析，避免把服务器绝对路径持久化或展示给用户。
            params.bgm_file = saved_bgm_name
        elif uploaded_bgm_file:
            # 0 音量时视频服务不会使用任何 BGM，因此不再把已经预览的上传文件
            # 持久化到 storage。用户之后调高音量时可直接再次点击生成完成保存。
            params.bgm_file = ""

        if uploaded_audio_file:
            task_dir = utils.task_dir(task_id)
            try:
                custom_audio_path = _build_uploaded_file_path(
                    uploaded_audio_file,
                    task_dir,
                    CUSTOM_AUDIO_EXTENSIONS,
                    "custom-audio",
                )
            except ValueError:
                _remove_active_generation_task(task_id)
                st.error(tr("Unsupported Upload File Type"))
                st.stop()
            with open(custom_audio_path, "wb") as f:
                f.write(uploaded_audio_file.getbuffer())
            params.custom_audio_file = custom_audio_path

        if uploaded_files:
            # Keep uploads inside their owning task so editable regeneration can
            # copy them safely without depending on a shared mutable directory.
            local_videos_dir = os.path.join(
                utils.task_dir(task_id), "uploaded-materials"
            )
            # 每次重新上传时都以本次选择的素材为准，避免旧素材不断重复追加。
            params.video_materials = []
            persisted_local_materials = []
            for file in uploaded_files:
                try:
                    file_path = _build_uploaded_file_path(
                        file,
                        local_videos_dir,
                        LOCAL_MATERIAL_EXTENSIONS,
                        "material",
                    )
                except ValueError:
                    _remove_active_generation_task(task_id)
                    st.error(tr("Unsupported Upload File Type"))
                    st.stop()
                with open(file_path, "wb") as f:
                    f.write(file.getbuffer())
                    m = MaterialInfo()
                    m.provider = "local"
                    m.url = file_path
                    params.video_materials.append(m)
                    persisted_local_materials.append(
                        {
                            "provider": m.provider,
                            "url": m.url,
                            "duration": m.duration,
                        }
                    )
            # 将已上传并保存到本地的视频素材写入会话，供后续只改文案时直接复用。
            st.session_state["local_video_materials"] = persisted_local_materials
        elif (
            params.video_source == "local" and st.session_state["local_video_materials"]
        ):
            # 当用户没有重新上传文件时，复用最近一次已经保存到磁盘的本地素材列表。
            params.video_materials = []
            for material_entry in st.session_state["local_video_materials"]:
                m = MaterialInfo()
                m.provider = material_entry.get("provider", "local")
                m.url = material_entry.get("url", "")
                m.duration = material_entry.get("duration", 0)
                if m.url:
                    params.video_materials.append(m)

        reusable_voice_preview = _get_reusable_full_voice_preview(
            params,
            voice_mode,
        )
        if reusable_voice_preview:
            # 试听缓存只存在当前 Streamlit 会话。提交前把音频写入目标任务目录，
            # 后台线程随后只读取任务自己的文件；即使页面 rerun、浏览器关闭或
            # 用户试听其它音色，也不会影响已经入队的生成任务。
            preview_audio_file = os.path.join(
                utils.task_dir(task_id),
                "audio.mp3",
            )
            with open(preview_audio_file, "wb") as file:
                file.write(reusable_voice_preview.pop("audio_bytes"))
            reusable_voice_preview["audio_file"] = preview_audio_file
            logger.info(
                f"reuse full voice preview for task: "
                f"task_id={task_id}, duration={reusable_voice_preview['duration']:.2f}s"
            )

        try:
            st.toast(tr("Generating Video"))
            logger.info(tr("Start Generating Video"))
            logger.info(utils.to_json(params))
            webui_task.submit_generation(
                task_id=task_id,
                params=params,
                capture_logs=not config.ui.get("hide_log", False),
                voice_preview=reusable_voice_preview,
                loomloom_video_request=loomloom_video_request,
                source_task_id=regeneration_source_task_id or None,
            )
            if loomloom_video_request is not None:
                # 一个报价只允许提交一次。后台请求自带稳定幂等 ID；提交成功后
                # 清除页面报价，下一次生成必须重新询价和确认。
                st.session_state["loomloom_video_batch"] = None
                st.session_state["loomloom_video_quote"] = None
                st.session_state["loomloom_video_input_signature"] = ""
                st.session_state["loomloom_video_client_request_id"] = ""
            st.session_state.pop("regeneration_source_task_id", None)
            st.session_state.pop("regeneration_reusable_inputs", None)
            st.session_state.pop("regeneration_reuse_original_inputs", None)
            st.session_state.pop("task_restore_upload_requirements", None)
        except Exception:
            _remove_active_generation_task(task_id)
            st.error(tr("Video Generation Failed"))
            st.stop()

        st.session_state["current_generation_task_id"] = task_id
        logger.info(f"WebUI generation task submitted: task_id={task_id}")

    _render_current_generation_task()
    return start_button


def _render_application():
    """按固定顺序渲染顶部栏、弹窗、生成表单和任务结果。"""
    _render_top_bar()

    if st.session_state.get("settings_dialog_open", False):
        _render_settings_dialog()

    restore_applied = _apply_pending_task_restore()
    restore_pending = restore_applied or bool(
        st.session_state.get("persistent_batch_restored_params")
    )
    preset_source, preset_payload = generation_preset_panel.take_startup_preset(
        st.session_state,
        restore_pending=restore_pending,
    )
    if preset_payload:
        _apply_restored_params(preset_payload, preserve_task_inputs=True)
        if preset_source == "import":
            st.success(tr("Settings Preset Imported"))
        elif preset_source == "named":
            name = st.session_state.pop("named_generation_preset_name", "")
            st.success(f"已应用参数预设：{name}" if name else "已应用参数预设")
        elif preset_source == "default":
            st.info("已为新任务应用默认参数预设")

    restore_candidate_id = st.session_state.get("task_restore_candidate_id")
    if restore_candidate_id:
        _render_task_restore_dialog(restore_candidate_id)
    restore_succeeded = st.session_state.pop("task_restore_succeeded", False)
    if restore_applied or restore_succeeded:
        st.success(tr("Task Configuration Loaded"))

    legacy_workflow_ids = {
        label: workflow_id for workflow_id, label in WORKFLOW_LABELS.items()
    }
    if "creation_workflow_mode" not in st.session_state and st.query_params.get("mode") == "projects":
        st.session_state["creation_workflow_mode"] = "project_import"
    saved_creation_mode = st.session_state.get("creation_workflow_mode")
    if saved_creation_mode in legacy_workflow_ids:
        st.session_state["creation_workflow_mode"] = legacy_workflow_ids[
            saved_creation_mode
        ]

    creation_mode = st.radio(
        "制作方式",
        list(WORKFLOW_LABELS),
        format_func=WORKFLOW_LABELS.get,
        horizontal=True,
        key="creation_workflow_mode",
    )
    if creation_mode == "project_import":
        from webui.project_panel import render
        render()
        return
    if creation_mode == "image_video":
        from webui.image_video_panel import render_image_video_panel
        render_image_video_panel()
        _save_runtime_config()
        return

    params = VideoParams(video_subject="")
    params.match_materials_to_script = bool(
        st.session_state.get("match_materials_to_script", False)
    )
    generation_submitted = _render_complete_video_workspace(params)

    # 生成分支在启动后台线程前已经请求过保存。普通控件交互继续请求非阻塞保存；
    # 如果后台任务正在使用配置，配置层会在任务结束时自动应用并落盘最新值。
    if not generation_submitted:
        _save_runtime_config()


_render_application()
