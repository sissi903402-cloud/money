import io
import zipfile

import pytest

from app.services import segmented_script


def _shot(index: int, text: str | None = None) -> str:
    narration = text or f"第{index}段口播。"
    return (
        f"### 镜头{index}｜标题{index}\n\n"
        f"\\*\\*口播文本：\\*\\*{narration}"
    )


def test_parses_35_authoritative_shots_without_model_segmentation():
    source = "\r\n\r\n".join(_shot(index) for index in range(1, 36))

    segments = segmented_script.parse_segmented_text(source)

    assert len(segments) == 35
    assert segments[0] == segmented_script.ScriptSegment(1, "标题1", "第1段口播。")
    assert segments[-1].index == 35


def test_preserves_multiline_narration_and_spoken_punctuation():
    source = """### 镜头1｜两行
**口播文本：**第一行，“原样保留”。
第二行也保留！

### 镜头2｜下一段
口播文本：第二段？
"""

    segments = segmented_script.parse_segmented_text(source)

    assert segments[0].text == "第一行，“原样保留”。\n第二行也保留！"
    assert segments[1].text == "第二段？"


def test_parses_bracketed_shot_headers_with_separate_title_lines():
    source = """【镜头01】
镜头标题：生命终点的回望
口播文本：如果生命走到最后一站回头看这一辈子你会给自己什么答案
【镜头02】
镜头标题：聊聊余华的《活着》
口播文本：今天想和你聊聊余华的《活着》
"""

    segments = segmented_script.parse_segmented_text(source)

    assert segments == (
        segmented_script.ScriptSegment(
            1,
            "生命终点的回望",
            "如果生命走到最后一站回头看这一辈子你会给自己什么答案",
        ),
        segmented_script.ScriptSegment(
            2,
            "聊聊余华的《活着》",
            "今天想和你聊聊余华的《活着》",
        ),
    )


def test_parses_consecutive_shot_numbers_after_arbitrary_prefixes():
    source = """这是2026
随意命名的分镜01
第一段口播，数字前的文字不固定。
另一种镜头名称02
第二段口播。
"""

    segments = segmented_script.parse_segmented_text(source)

    assert segments == (
        segmented_script.ScriptSegment(
            1,
            "随意命名的分镜01",
            "第一段口播，数字前的文字不固定。",
        ),
        segmented_script.ScriptSegment(2, "另一种镜头名称02", "第二段口播。"),
    )


def test_parses_bare_consecutive_numbers_as_shot_headers():
    source = """1
第一段口播。
2
第二段口播。
3
第三段口播。
"""

    segments = segmented_script.parse_segmented_text(source)

    assert [segment.index for segment in segments] == [1, 2, 3]
    assert [segment.text for segment in segments] == [
        "第一段口播。",
        "第二段口播。",
        "第三段口播。",
    ]


def test_numeric_detection_does_not_require_narration_labels_after_shot_words():
    source = """镜头01
直接写第一段口播。
镜头02
直接写第二段口播。
"""

    segments = segmented_script.parse_segmented_text(source)

    assert [segment.text for segment in segments] == [
        "直接写第一段口播。",
        "直接写第二段口播。",
    ]


@pytest.mark.parametrize(
    "source, message",
    [
        (_shot(1) + "\n\n" + _shot(1), "duplicate"),
        (_shot(2) + "\n\n" + _shot(1), "start at 1"),
        (_shot(1) + "\n\n" + _shot(3), "consecutive"),
        ("### 镜头1｜空\n\n**口播文本：**", "narration"),
    ],
)
def test_rejects_invalid_numbering_and_missing_narration(source, message):
    with pytest.raises(ValueError, match=message):
        segmented_script.parse_segmented_text(source)


def test_reads_txt_and_markdown_as_utf8():
    payload = _shot(1).encode("utf-8")
    assert segmented_script.read_segmented_document("shots.txt", payload) == _shot(1)
    assert segmented_script.read_segmented_document("shots.md", payload) == _shot(1)


def test_read_chinese_voiceover_txt_accepts_common_gb18030_encoding():
    text = "如果生命走到最后一站，回头看这一辈子。"

    decoded = segmented_script.read_segmented_document(
        "voiceover.txt", text.encode("gb18030")
    )

    assert decoded == text


def test_reads_docx_after_concatenating_split_xml_runs():
    document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>### 镜头1｜</w:t></w:r><w:r><w:t>标题</w:t></w:r></w:p>
    <w:p><w:r><w:t>**口播</w:t></w:r><w:r><w:t>文本：**原文。</w:t></w:r></w:p>
  </w:body>
</w:document>"""
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr("word/document.xml", document_xml)

    text = segmented_script.read_segmented_document("shots.docx", payload.getvalue())
    segments = segmented_script.parse_segmented_text(text)

    assert segments == (segmented_script.ScriptSegment(1, "标题", "原文。"),)


def test_rejects_unsupported_or_malformed_documents():
    with pytest.raises(ValueError, match="supported"):
        segmented_script.read_segmented_document("shots.pdf", b"pdf")
    with pytest.raises(ValueError, match="Word"):
        segmented_script.read_segmented_document("shots.docx", b"broken")


def test_material_count_must_equal_segment_count():
    segments = segmented_script.parse_segmented_text(_shot(1) + "\n\n" + _shot(2))
    segmented_script.validate_material_count(segments, 2)
    with pytest.raises(ValueError, match="2 segments.*1 materials"):
        segmented_script.validate_material_count(segments, 1)
