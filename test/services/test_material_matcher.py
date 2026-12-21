from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from app.services.local_vision import LocalVisionSettings, VisualDescriptor
from app.services.material_matcher import (
    MaterialMatch,
    MaterialMatchError,
    MaterialMatchingUnavailable,
    match_material_pool,
    match_materials_to_segments,
    swap_matches,
)
from app.services.material_vision import MaterialAnalysis
from app.services.segmented_script import ScriptSegment


def _analysis(material_id: str, summary: str) -> MaterialAnalysis:
    return MaterialAnalysis(
        material_id=material_id,
        material_path=str(Path("materials") / f"{material_id}.jpg"),
        content_sha256=material_id,
        descriptor=VisualDescriptor(summary, (), (), "", (), "", ()),
        cache_key="cache",
        cache_hit=False,
        elapsed_seconds=0.1,
    )


def _response(content: str):
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"message": {"content": content}}
    return response


def _segments(count: int):
    return tuple(
        ScriptSegment(index, f"镜头{index}", f"第{index}段口播")
        for index in range(1, count + 1)
    )


def _analyses(count: int):
    return tuple(_analysis(f"material-{index:03d}", f"第{index}个画面") for index in range(1, count + 1))


def _ranking_responses(segment_count: int, material_count: int):
    responses = []
    for start in range(1, segment_count + 1, 4):
        lines = []
        for segment_index in range(start, min(start + 4, segment_count + 1)):
            primary = min(segment_index, material_count)
            alternatives = [
                primary,
                1 if primary != 1 else min(2, material_count),
                material_count,
            ]
            unique = list(dict.fromkeys(alternatives))
            lines.append(f"{segment_index}:" + ",".join(map(str, unique)))
        responses.append(_response("\n".join(lines)))
    return responses


def test_match_pool_batches_four_segments_and_uses_all_thirty_materials():
    session = Mock()
    session.post.side_effect = _ranking_responses(30, 30)

    result = match_material_pool(
        _segments(30),
        _analyses(30),
        LocalVisionSettings.from_mapping({}),
        session=session,
    )

    assert len(result.matches) == 30
    assert {match.material_id for match in result.matches} == {
        item.material_id for item in _analyses(30)
    }
    assert result.unused_material_ids == ()
    assert session.post.call_count == 8
    for call in session.post.call_args_list:
        prompt = call.kwargs["json"]["messages"][0]["content"]
        assert prompt.count('"segment_index"') <= 4
        assert prompt.count('"material_index"') <= 50
        assert "segment: candidate1,candidate2,candidate3" in prompt


def test_match_pool_with_surplus_returns_ordered_unused_materials():
    session = Mock()
    session.post.side_effect = _ranking_responses(30, 47)

    result = match_material_pool(
        _segments(30),
        _analyses(47),
        LocalVisionSettings.from_mapping({}),
        session=session,
    )

    assert len(result.matches) == 30
    assert len({match.material_id for match in result.matches}) == 30
    assert result.unused_material_ids == tuple(
        item.material_id for item in _analyses(47)[30:]
    )


def test_more_than_fifty_materials_uses_windows_then_refines_candidates():
    session = Mock()
    session.post.side_effect = [
        _response("1:1,2,3"),
        _response("1:51"),
        _response("1:51,1,2"),
    ]

    result = match_material_pool(
        _segments(1),
        _analyses(51),
        LocalVisionSettings.from_mapping({}),
        session=session,
    )

    assert result.matches[0].material_id == "material-051"
    assert session.post.call_count == 3
    for call in session.post.call_args_list:
        prompt = call.kwargs["json"]["messages"][0]["content"]
        assert prompt.count('"material_index"') <= 50


def test_partial_malformed_response_retries_only_failed_segment():
    session = Mock()
    session.post.side_effect = [
        _response("1:1,2\n2:not-a-number\n3:3,1"),
        _response("2:2,1"),
    ]

    result = match_material_pool(
        _segments(3),
        _analyses(3),
        LocalVisionSettings.from_mapping({}),
        session=session,
    )

    assert [match.material_id for match in result.matches] == [
        "material-001",
        "material-002",
        "material-003",
    ]
    assert session.post.call_count == 2
    retry_prompt = session.post.call_args_list[1].kwargs["json"]["messages"][0]["content"]
    assert retry_prompt.count('"segment_index"') == 1
    assert '"segment_index":2' in retry_prompt


def test_second_invalid_line_automatically_fills_only_that_segment():
    session = Mock()
    session.post.side_effect = [
        _response("1:1\n2:bad\n3:3"),
        _response("still bad"),
    ]

    result = match_material_pool(
        _segments(3),
        _analyses(3),
        LocalVisionSettings.from_mapping({}),
        session=session,
    )

    assert [match.source for match in result.matches] == [
        "ai_primary",
        "automatic_fill",
        "ai_primary",
    ]


def test_matching_checkpoint_resumes_batches_and_rejects_changed_signature(tmp_path):
    checkpoint = tmp_path / "matching.json"
    progress = []
    first_session = Mock()
    first_session.post.side_effect = _ranking_responses(5, 5)

    first = match_material_pool(
        _segments(5),
        _analyses(5),
        LocalVisionSettings.from_mapping({}),
        checkpoint_path=checkpoint,
        progress=lambda completed, total: progress.append((completed, total)),
        session=first_session,
    )
    resumed_session = Mock()
    resumed = match_material_pool(
        _segments(5),
        _analyses(5),
        LocalVisionSettings.from_mapping({}),
        checkpoint_path=checkpoint,
        session=resumed_session,
    )

    assert resumed == first
    assert resumed_session.post.call_count == 0
    assert progress == sorted(progress)
    changed_session = Mock()
    changed_session.post.side_effect = _ranking_responses(5, 6)
    match_material_pool(
        _segments(5),
        _analyses(6),
        LocalVisionSettings.from_mapping({}),
        checkpoint_path=checkpoint,
        session=changed_session,
    )
    assert changed_session.post.call_count == 2


def test_unavailable_local_model_is_recoverable_instead_of_fake_ai_results():
    session = Mock()
    session.post.side_effect = requests.ConnectionError("offline")

    with pytest.raises(MaterialMatchingUnavailable, match="文件顺序"):
        match_material_pool(
            _segments(1),
            _analyses(1),
            LocalVisionSettings.from_mapping({}),
            session=session,
        )


@pytest.fixture
def inputs():
    segments = (
        ScriptSegment(1, "回国", "他登上归国邮轮。"),
        ScriptSegment(2, "科研", "他投入火箭研究。"),
    )
    analyses = (_analysis("ship", "一艘邮轮"), _analysis("lab", "实验室"))
    return segments, analyses


def test_complete_permutation_and_low_confidence_are_preserved(inputs):
    session = Mock()
    session.post.return_value = _response(
        json.dumps(
            {
                "matches": [
                    {"segment_index": 1, "material_id": "ship", "confidence": 0.95, "reason": "邮轮"},
                    {"segment_index": 2, "material_id": "lab", "confidence": 0.2, "reason": "科研场景不明确"},
                ]
            },
            ensure_ascii=False,
        )
    )

    matches = match_materials_to_segments(
        *inputs, LocalVisionSettings.from_mapping({}), session=session
    )

    assert [match.material_id for match in matches] == ["ship", "lab"]
    assert matches[1].confidence == 0.2
    request = session.post.call_args.kwargs["json"]
    assert "他登上归国邮轮" in request["messages"][0]["content"]
    assert "一艘邮轮" in request["messages"][0]["content"]


def test_large_match_request_uses_compact_indices_and_bounded_output():
    segments = tuple(
        ScriptSegment(index, f"镜头{index}", f"第{index}段口播内容")
        for index in range(1, 36)
    )
    analyses = tuple(
        _analysis(f"{'a' * 60}{index:04d}", f"第{index}个画面")
        for index in range(1, 36)
    )
    session = Mock()
    session.post.return_value = _response(
        json.dumps(
            {
                "material_order": list(range(1, 36)),
                "confidences": [0.8] * 35,
            }
        )
    )

    matches = match_materials_to_segments(
        segments,
        analyses,
        LocalVisionSettings.from_mapping({}),
        session=session,
    )

    assert [item.material_id for item in matches] == [
        item.material_id for item in analyses
    ]
    request = session.post.call_args.kwargs["json"]
    prompt = request["messages"][0]["content"]
    assert analyses[0].material_id not in prompt
    assert request["options"]["num_predict"] <= 512
    assert request["think"] is False


@pytest.mark.parametrize(
    "rows",
    [
        [
            {"segment_index": 1, "material_id": "ship", "confidence": 1, "reason": ""},
            {"segment_index": 2, "material_id": "ship", "confidence": 1, "reason": ""},
        ],
        [{"segment_index": 1, "material_id": "ship", "confidence": 1, "reason": ""}],
        [
            {"segment_index": 1, "material_id": "unknown", "confidence": 1, "reason": ""},
            {"segment_index": 2, "material_id": "lab", "confidence": 1, "reason": ""},
        ],
    ],
)
def test_duplicate_missing_and_unknown_ids_are_rejected(inputs, rows):
    session = Mock()
    session.post.return_value = _response(json.dumps({"matches": rows}))

    with pytest.raises(MaterialMatchError, match="完整的一一对应"):
        match_materials_to_segments(
            *inputs, LocalVisionSettings.from_mapping({}), session=session
        )

    assert session.post.call_count == 3


def test_fenced_json_is_safely_extracted_without_retry(inputs):
    valid = {
        "matches": [
            {"segment_index": 1, "material_id": "ship", "confidence": 0.9, "reason": "邮轮"},
            {"segment_index": 2, "material_id": "lab", "confidence": 0.8, "reason": "实验室"},
        ]
    }
    session = Mock()
    session.post.return_value = _response(f"```json\n{json.dumps(valid)}\n```")

    matches = match_materials_to_segments(
        *inputs, LocalVisionSettings.from_mapping({}), session=session
    )

    assert len(matches) == 2
    assert session.post.call_count == 1


def test_explanatory_json_still_requires_a_complete_one_to_one_match(inputs):
    session = Mock()
    session.post.return_value = _response('Here is JSON: {"matches": []}')
    with pytest.raises(MaterialMatchError, match="完整的一一对应"):
        match_materials_to_segments(
            *inputs, LocalVisionSettings.from_mapping({}), session=session
        )
    assert session.post.call_count == 3


def test_two_malformed_json_responses_fall_back_to_plain_material_order(inputs):
    session = Mock()
    session.post.side_effect = [
        _response("not json"),
        _response("still not json"),
        _response("2, 1"),
    ]

    matches = match_materials_to_segments(
        *inputs, LocalVisionSettings.from_mapping({}), session=session
    )

    assert [item.material_id for item in matches] == ["lab", "ship"]
    assert session.post.call_count == 3
    third_request = session.post.call_args.kwargs["json"]
    assert "format" not in third_request
    assert "comma-separated" in third_request["messages"][0]["content"]


def test_plain_material_order_fallback_rejects_duplicate_indices(inputs):
    session = Mock()
    session.post.side_effect = [
        _response("not json"),
        _response("still not json"),
        _response("1, 1"),
    ]

    with pytest.raises(MaterialMatchError, match="完整的一一对应"):
        match_materials_to_segments(
            *inputs, LocalVisionSettings.from_mapping({}), session=session
        )

    assert session.post.call_count == 3


def test_swap_preserves_complete_permutation(inputs):
    session = Mock()
    session.post.return_value = _response(
        json.dumps(
            {
                "matches": [
                    {"segment_index": 1, "material_id": "ship", "confidence": 0.9, "reason": "邮轮"},
                    {"segment_index": 2, "material_id": "lab", "confidence": 0.8, "reason": "实验室"},
                ]
            }
        )
    )
    matches = match_materials_to_segments(
        *inputs, LocalVisionSettings.from_mapping({}), session=session
    )

    swapped = swap_matches(matches, 1, 2)

    assert [(item.segment_index, item.material_id) for item in swapped] == [(1, "lab"), (2, "ship")]
    assert {item.material_id for item in swapped} == {"ship", "lab"}
    assert [item.source for item in swapped] == ["manual", "manual"]


def test_manual_match_is_reserved_while_remaining_segments_are_assigned():
    session = Mock()
    session.post.return_value = _response("1:1,2\n2:1,2")
    manual = (
        MaterialMatch(
            segment_index=1,
            material_id="material-002",
            confidence=1.0,
            reason="用户指定",
            source="manual",
        ),
    )

    result = match_material_pool(
        _segments(2),
        _analyses(2),
        LocalVisionSettings.from_mapping({}),
        manual_matches=manual,
        session=session,
    )

    assert result.matches[0] == manual[0]
    assert result.matches[1].material_id == "material-001"
    assert result.matches[1].source == "ai_primary"
