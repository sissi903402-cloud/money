"""Shared still-image motion presets used by every rendering path."""

from __future__ import annotations


ZOOM_AMOUNTS = {
    "noticeable": 0.10,
    "strong": 0.15,
    "maximum": 0.20,
}

ZOOM_OPTION_LABELS = {
    "noticeable": "明显自然·10%（推荐）",
    "strong": "强烈·15%",
    "maximum": "超强·20%",
}


def zoom_option_labels() -> dict[str, str]:
    return dict(ZOOM_OPTION_LABELS)


def zoom_amount(strength: str) -> float:
    try:
        return ZOOM_AMOUNTS[str(strength)]
    except KeyError as exc:
        raise ValueError(f"unsupported image zoom strength: {strength}") from exc


def zoom_scale(strength: str) -> float:
    return 1.0 + zoom_amount(strength)
