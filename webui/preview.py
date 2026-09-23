import re

import requests


PEXELS_VIDEO_SEARCH_URL = "https://api.pexels.com/videos/search"
PEXELS_IMAGE_SEARCH_URL = "https://api.pexels.com/v1/search"
DEFAULT_PREVIEW_LIMIT = 6


def _split_terms(value: str) -> list[str]:
    return [
        term.strip()
        for term in re.split(r"[,，\n]", str(value or ""))
        if term.strip()
    ]


def _compact_query(value: str, *, max_words: int = 7) -> str:
    words = re.findall(r"[\w\u4e00-\u9fff]+", str(value or ""))
    return " ".join(words[:max_words]).strip()


def build_preview_query(video_terms: str, video_subject: str, video_script: str) -> str:
    terms = _split_terms(video_terms)
    if terms:
        return terms[0]

    subject = _compact_query(video_subject)
    if subject:
        return subject

    return _compact_query(video_script)


def _preview_image_url(video_item: dict) -> str:
    for picture in video_item.get("video_pictures") or []:
        image_url = str(picture.get("picture") or "").strip()
        if image_url:
            return image_url
    return str(video_item.get("image") or "").strip()


def normalize_pexels_preview_items(payload: dict, *, limit: int) -> list[dict]:
    cards = []
    for item in payload.get("videos") or []:
        image_url = _preview_image_url(item)
        if not image_url:
            continue
        cards.append(
            {
                "id": str(item.get("id") or ""),
                "image_url": image_url,
                "page_url": str(item.get("url") or ""),
                "duration": item.get("duration"),
                "creator": str((item.get("user") or {}).get("name") or ""),
            }
        )
        if len(cards) >= limit:
            break
    return cards


def normalize_pexels_image_preview_items(payload: dict, *, limit: int) -> list[dict]:
    cards = []
    for item in payload.get("photos") or []:
        src = item.get("src") or {}
        image_url = str(
            src.get("large") or src.get("medium") or src.get("original") or ""
        ).strip()
        if not image_url:
            continue
        cards.append(
            {
                "id": str(item.get("id") or ""),
                "image_url": image_url,
                "page_url": str(item.get("url") or ""),
                "duration": None,
                "creator": str(item.get("photographer") or ""),
            }
        )
        if len(cards) >= limit:
            break
    return cards


def fetch_pexels_preview_items(
    query: str,
    *,
    api_key: str,
    orientation: str = "portrait",
    limit: int = DEFAULT_PREVIEW_LIMIT,
    session=requests,
) -> list[dict]:
    clean_query = str(query or "").strip()
    if not clean_query:
        return []

    safe_limit = max(1, min(int(limit or DEFAULT_PREVIEW_LIMIT), 12))
    response = session.get(
        PEXELS_VIDEO_SEARCH_URL,
        headers={"Authorization": str(api_key or "").strip()},
        params={
            "query": clean_query,
            "orientation": orientation,
            "per_page": safe_limit,
        },
        timeout=15,
    )
    response.raise_for_status()
    return normalize_pexels_preview_items(response.json(), limit=safe_limit)


def fetch_pexels_image_preview_items(
    query: str,
    *,
    api_key: str,
    orientation: str = "portrait",
    limit: int = DEFAULT_PREVIEW_LIMIT,
    session=requests,
) -> list[dict]:
    clean_query = str(query or "").strip()
    if not clean_query:
        return []

    safe_limit = max(1, min(int(limit or DEFAULT_PREVIEW_LIMIT), 12))
    response = session.get(
        PEXELS_IMAGE_SEARCH_URL,
        headers={"Authorization": str(api_key or "").strip()},
        params={
            "query": clean_query,
            "orientation": orientation,
            "per_page": safe_limit,
        },
        timeout=15,
    )
    response.raise_for_status()
    return normalize_pexels_image_preview_items(response.json(), limit=safe_limit)


def preview_caption_text(video_script: str, video_subject: str, *, max_length: int = 34) -> str:
    source = str(video_script or video_subject or "").strip()
    first_line = re.split(r"[。！？.!?\n]", source, maxsplit=1)[0].strip()
    if not first_line:
        return ""
    return first_line[:max_length]
