"""Local parser for user-authored, authoritative shot documents."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from xml.etree import ElementTree


_HEADER_RE = re.compile(
    r"(?m)^\s*(?:#{3,}\s*)?(?:【|\[)?\s*镜头\s*(\d+)\s*(?:】|\])?"
    r"\s*(?:[｜|:：—-]\s*(.*?))?\s*$"
)
_FLEXIBLE_HEADER_RE = re.compile(
    r"(?m)^\s*(?:#{1,6}\s*)?([^\d\r\n]*?)(\d+)\s*(?:】|\])?"
    r"\s*(?:[｜|:：—-]\s*(.*?))?\s*$"
)
_TITLE_LABEL_RE = re.compile(
    r"^\s*(?:(?:\\?\*){1,2})?\s*镜头标题\s*[：:]\s*"
    r"(?:(?:\\?\*){1,2})?\s*(.*?)\s*$"
)
_NARRATION_LABEL_RE = re.compile(
    r"^\s*(?:(?:\\?\*){1,2})?\s*口播文本\s*[：:]\s*"
    r"(?:(?:\\?\*){1,2})?\s*"
)
_WORD_NAMESPACE = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MAX_DOCUMENT_BYTES = 10 * 1024 * 1024


@dataclass(frozen=True)
class ScriptSegment:
    index: int
    title: str
    text: str


def _parse_block(
    index: int,
    title: str,
    body: str,
    *,
    require_narration_label: bool = True,
) -> ScriptSegment:
    lines = body.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines:
        title_match = _TITLE_LABEL_RE.match(lines[0])
        if title_match:
            title = title_match.group(1)
            lines.pop(0)
            while lines and not lines[0].strip():
                lines.pop(0)
    if not lines:
        raise ValueError(f"shot {index} is missing narration")
    first = _NARRATION_LABEL_RE.sub("", lines[0], count=1)
    if (
        require_narration_label
        and first == lines[0]
        and "口播文本" not in lines[0]
    ):
        raise ValueError(f"shot {index} is missing the narration label")
    lines[0] = first
    narration = "\n".join(lines).strip()
    if not narration:
        raise ValueError(f"shot {index} is missing narration")
    return ScriptSegment(
        index=index,
        title=title.strip() or f"镜头{index}",
        text=narration,
    )


def _find_flexible_headers(source: str) -> list[re.Match[str]]:
    candidates = list(_FLEXIBLE_HEADER_RE.finditer(source))
    best: list[re.Match[str]] = []
    for position, candidate in enumerate(candidates):
        if int(candidate.group(2)) != 1:
            continue
        sequence = [candidate]
        expected = 2
        for following in candidates[position + 1 :]:
            if int(following.group(2)) == expected:
                sequence.append(following)
                expected += 1
        if len(sequence) > len(best):
            best = sequence
    return best


def _flexible_header_title(match: re.Match[str], index: int) -> str:
    suffix = (match.group(3) or "").strip()
    if suffix:
        return suffix
    header = match.group(0).strip().lstrip("#").strip()
    if header.isdigit():
        return f"镜头{index}"
    return header


def parse_segmented_text(text: str) -> tuple[ScriptSegment, ...]:
    source = str(text or "").replace("\ufeff", "")
    strict_matches = list(_HEADER_RE.finditer(source))
    flexible_matches = _find_flexible_headers(source)
    use_flexible_headers = bool(flexible_matches) and len(flexible_matches) >= len(
        strict_matches
    )
    matches = flexible_matches if use_flexible_headers else strict_matches
    if not matches:
        raise ValueError(
            "no shot headers were found; expected a consecutive number sequence "
            "such as '1, 2, 3', '分镜01, 镜头02', '### 镜头1｜标题', or '【镜头01】'"
        )

    segments = []
    for position, match in enumerate(matches):
        index_group = 2 if use_flexible_headers else 1
        index = int(match.group(index_group))
        body_end = matches[position + 1].start() if position + 1 < len(matches) else len(source)
        title = (
            _flexible_header_title(match, index)
            if use_flexible_headers
            else (match.group(2) or "")
        )
        segments.append(
            _parse_block(
                index,
                title,
                source[match.end() : body_end],
                require_narration_label=not use_flexible_headers,
            )
        )

    indexes = [segment.index for segment in segments]
    if len(indexes) != len(set(indexes)):
        raise ValueError("shot numbers contain a duplicate")
    if indexes[0] != 1:
        raise ValueError("shot numbers must start at 1")
    expected = list(range(1, len(indexes) + 1))
    if indexes != expected:
        raise ValueError("shot numbers must be consecutive and in order")
    return tuple(segments)


def _read_docx(data: bytes) -> str:
    if len(data) > _MAX_DOCUMENT_BYTES:
        raise ValueError("Word document is too large")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > _MAX_DOCUMENT_BYTES:
                raise ValueError("Word document XML is too large")
            xml_data = archive.read(info)
        root = ElementTree.fromstring(xml_data)
    except (KeyError, OSError, zipfile.BadZipFile, ElementTree.ParseError) as exc:
        raise ValueError("invalid Word document") from exc

    paragraphs = []
    for paragraph in root.iter(f"{_WORD_NAMESPACE}p"):
        parts = [
            node.text or ""
            for node in paragraph.iter(f"{_WORD_NAMESPACE}t")
        ]
        paragraphs.append("".join(parts))
    return "\n".join(paragraphs)


def read_segmented_document(filename: str, data: bytes) -> str:
    suffix = Path(str(filename or "")).suffix.lower()
    if suffix in {".txt", ".md"}:
        try:
            return bytes(data).decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                return bytes(data).decode("gb18030")
            except UnicodeDecodeError as exc:
                raise ValueError(
                    "text document must use UTF-8 or GB18030 encoding"
                ) from exc
    if suffix == ".docx":
        return _read_docx(bytes(data))
    raise ValueError("supported segmented documents are .txt, .md, and .docx")


def validate_material_count(
    segments: Sequence[ScriptSegment], material_count: int
) -> None:
    segment_count = len(segments)
    count = max(0, int(material_count or 0))
    if segment_count != count:
        raise ValueError(
            f"count mismatch: {segment_count} segments but {count} materials; "
            "upload exactly one material for every segment"
        )
