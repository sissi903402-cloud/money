import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.models.schema import VideoParams
from app.services import task_artifacts
from app.services.segment_timeline import (
    CaptionInterval,
    SegmentInterval,
    SegmentTimeline,
)


class TestTaskArtifacts(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.task_dir = Path(self.temp_dir.name)
        self.task_dir_patch = patch(
            "app.services.task_artifacts.utils.task_dir",
            return_value=str(self.task_dir),
        )
        self.task_dir_patch.start()

    def tearDown(self):
        self.task_dir_patch.stop()
        self.temp_dir.cleanup()

    def test_patch_preserves_existing_script_fields(self):
        """补充素材来源时不能覆盖历史任务恢复依赖的文案、关键词和参数。"""
        original = {
            "script": "existing script",
            "search_terms": ["nature"],
            "params": {"video_source": "pixabay"},
        }
        task_artifacts.write_script_data("task-1", original)

        updated = task_artifacts.patch_script_data(
            "task-1",
            material_sources=[
                {
                    "provider": "pixabay",
                    "asset_id": "123",
                    "local_file": "vid-123.mp4",
                }
            ],
        )
        payload = json.loads((self.task_dir / "script.json").read_text())

        self.assertTrue(updated)
        self.assertEqual(payload["script"], original["script"])
        self.assertEqual(payload["search_terms"], original["search_terms"])
        self.assertEqual(payload["params"], original["params"])
        self.assertEqual(payload["material_sources"][0]["asset_id"], "123")
        self.assertEqual(list(self.task_dir.glob(".script.json.*.tmp")), [])

    def test_write_script_data_serializes_video_params(self):
        """原子写入替换旧实现后，仍需完整兼容任务主流程传入的 Pydantic 参数。"""
        params = VideoParams(
            video_subject="test subject",
            video_terms=["city", "night"],
        )

        task_artifacts.write_script_data(
            "task-params",
            {
                "script": "test script",
                "search_terms": ["city"],
                "params": params,
            },
        )
        payload = json.loads((self.task_dir / "script.json").read_text())

        self.assertEqual(payload["params"]["video_subject"], "test subject")
        self.assertEqual(payload["params"]["video_terms"], ["city", "night"])
        self.assertEqual(payload["params"]["video_source"], "pexels")

    def test_patch_missing_script_is_non_blocking(self):
        """独立调用素材下载时没有任务清单，应静默跳过而不是创建残缺 JSON。"""
        updated = task_artifacts.patch_script_data(
            "standalone",
            material_sources=[],
        )

        self.assertFalse(updated)
        self.assertFalse((self.task_dir / "script.json").exists())

    def test_patch_invalid_script_returns_false_without_overwrite(self):
        """历史 JSON 损坏时必须保留原文件、记录错误，并允许视频主流程继续。"""
        target = self.task_dir / "script.json"
        target.write_text("{invalid-json", encoding="utf-8")

        with patch.object(task_artifacts.logger, "warning") as warning:
            updated = task_artifacts.patch_script_data(
                "task-1",
                material_sources=[],
            )

        self.assertFalse(updated)
        self.assertEqual(target.read_text(encoding="utf-8"), "{invalid-json")
        self.assertTrue(warning.called)

    def test_task_request_round_trip_uses_versioned_non_secret_payload(self):
        params = VideoParams(
            video_subject="editable task",
            video_script="original copy",
            voice_name="fish_audio:voice-id:Reader",
        )

        target = task_artifacts.write_task_request(
            "task-1",
            params,
            stop_at="video",
            source_task_id="source-1",
        )
        payload = json.loads(target.read_text(encoding="utf-8"))
        restored = task_artifacts.read_task_request("task-1")

        self.assertEqual(payload["version"], 1)
        self.assertEqual(payload["stop_at"], "video")
        self.assertEqual(payload["source_task_id"], "source-1")
        self.assertEqual(payload["params"]["video_subject"], "editable task")
        self.assertNotIn("api_key", target.read_text(encoding="utf-8").lower())
        self.assertIsInstance(restored["params"], VideoParams)
        self.assertEqual(restored["params"].video_script, "original copy")
        self.assertEqual(list(self.task_dir.glob(".task-request.json.*.tmp")), [])

    def test_task_request_rejects_unknown_schema_version(self):
        (self.task_dir / "task-request.json").write_text(
            json.dumps({"version": 99, "stop_at": "video", "params": {}}),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "version"):
            task_artifacts.read_task_request("task-1")

    def test_pipeline_checkpoint_round_trip_replaces_previous_stage_atomically(self):
        task_artifacts.write_pipeline_checkpoint(
            "task-1",
            stage="audio",
            artifacts={"audio_file": "audio.mp3", "audio_duration": 12.5},
        )
        target = task_artifacts.write_pipeline_checkpoint(
            "task-1",
            stage="subtitle",
            artifacts={"subtitle_path": "subtitle.srt"},
        )

        self.assertEqual(
            task_artifacts.read_pipeline_checkpoint("task-1"),
            {
                "version": 1,
                "stage": "subtitle",
                "artifacts": {"subtitle_path": "subtitle.srt"},
            },
        )
        self.assertEqual(list(self.task_dir.glob(".pipeline-checkpoint.json.*.tmp")), [])
        self.assertEqual(target.name, "pipeline-checkpoint.json")

    def test_segment_timeline_round_trip_validates_audio_and_script_hashes(self):
        timeline = SegmentTimeline(
            version=1,
            audio_sha256="audio-hash",
            script_sha256="script-hash",
            audio_duration=1.0,
            alignment_strategy="asr_forced_alignment",
            coverage=0.98,
            segments=(SegmentInterval(1, "标题", "原文", 0.0, 1.0, (1,)),),
            captions=(CaptionInterval(1, "原文", 0.1, 0.9),),
        )

        target = task_artifacts.write_segment_timeline("task-1", timeline)
        restored = task_artifacts.read_segment_timeline(
            "task-1",
            expected_audio_sha256="audio-hash",
            expected_script_sha256="script-hash",
        )

        self.assertEqual(target.name, "segment-timeline.json")
        self.assertEqual(restored, timeline)
        with self.assertRaisesRegex(ValueError, "stale"):
            task_artifacts.read_segment_timeline(
                "task-1",
                expected_audio_sha256="changed",
                expected_script_sha256="script-hash",
            )

    def test_copy_reusable_inputs_copies_only_files_inside_source_task(self):
        root = self.task_dir
        source_dir = root / "source-task"
        target_dir = root / "target-task"
        source_dir.mkdir()
        original = source_dir / "uploads" / "clip.mp4"
        original.parent.mkdir()
        original.write_bytes(b"video")

        def task_dir(task_id=None):
            return str(root / task_id) if task_id else str(root)

        with patch.object(task_artifacts.utils, "task_dir", side_effect=task_dir):
            copied = task_artifacts.copy_reusable_task_inputs(
                "source-task",
                "target-task",
                [str(original)],
            )

        copied_path = Path(copied[0])
        self.assertEqual(copied_path.read_bytes(), b"video")
        self.assertEqual(copied_path.parent, target_dir / "reused-inputs")
        self.assertTrue(copied_path.is_relative_to(target_dir))

    def test_copy_reusable_inputs_rejects_path_outside_source_task(self):
        root = self.task_dir
        (root / "source-task").mkdir()
        outside = root / "outside.mp4"
        outside.write_bytes(b"outside")

        def task_dir(task_id=None):
            return str(root / task_id) if task_id else str(root)

        with patch.object(task_artifacts.utils, "task_dir", side_effect=task_dir):
            with self.assertRaisesRegex(ValueError, "source task"):
                task_artifacts.copy_reusable_task_inputs(
                    "source-task",
                    "target-task",
                    [str(outside)],
                )

    def test_material_analysis_cache_round_trip_is_atomic(self):
        cache_root = self.task_dir / "vision-cache"
        cache_key = "a" * 64
        target = task_artifacts.write_material_analysis_cache(
            cache_root,
            cache_key,
            {"material_id": "hash", "descriptor": {"summary": "画面"}},
        )

        self.assertEqual(
            task_artifacts.read_material_analysis_cache(cache_root, cache_key),
            {"material_id": "hash", "descriptor": {"summary": "画面"}},
        )
        self.assertEqual(target.name, f"{cache_key}.json")
        self.assertEqual(list(cache_root.glob(f".{cache_key}.json.*.tmp")), [])

    def test_material_selection_round_trip_is_versioned_and_atomic(self):
        target = task_artifacts.write_material_selection(
            "task-1",
            canonical_segment_signature="a" * 64,
            selected_material_ids=["b" * 64],
            unused_material_ids=["c" * 64],
            source_counts={"ai_primary": 1},
        )

        self.assertEqual(
            task_artifacts.read_material_selection("task-1"),
            {
                "version": 1,
                "canonical_segment_signature": "a" * 64,
                "selected_material_ids": ["b" * 64],
                "unused_material_ids": ["c" * 64],
                "source_counts": {"ai_primary": 1},
            },
        )
        self.assertEqual(target.name, "material-selection.json")
        self.assertEqual(list(self.task_dir.glob(".material-selection.json.*.tmp")), [])

    def test_subtitle_chunk_cache_round_trips_tokens_atomically(self):
        cache_id = "d" * 64
        payload = {
            "index": 2,
            "start": 30.0,
            "end": 60.0,
            "context_start": 29.0,
            "context_end": 61.0,
            "model_fingerprint": ["small", "cuda", "int8_float16"],
            "tokens": [
                {"text": "原文", "start": 30.2, "end": 30.8, "probability": 0.95}
            ],
            "elapsed_seconds": 1.25,
            "failure_reason": "",
        }

        target = task_artifacts.write_subtitle_asr_chunk(
            "task-1", cache_id, payload
        )

        restored = task_artifacts.read_subtitle_asr_chunk("task-1", cache_id)
        self.assertEqual(restored["version"], 1)
        self.assertEqual(restored["cache_id"], cache_id)
        self.assertEqual(restored["tokens"], payload["tokens"])
        self.assertEqual(target.name, f"{cache_id}.json")
        self.assertEqual(
            list(target.parent.glob(f".{cache_id}.json.*.tmp")), []
        )

    def test_subtitle_chunk_cache_rejects_traversal_and_non_finite_times(self):
        valid = {
            "index": 1,
            "start": 0.0,
            "end": 30.0,
            "context_start": 0.0,
            "context_end": 31.0,
            "model_fingerprint": ["small", "cuda", "int8_float16"],
            "tokens": [],
            "elapsed_seconds": 0.5,
            "failure_reason": "",
        }
        with self.assertRaisesRegex(ValueError, "cache key"):
            task_artifacts.write_subtitle_asr_chunk(
                "task-1", "../outside", valid
            )

        invalid = {
            **valid,
            "tokens": [{"text": "坏", "start": 1.0, "end": float("nan")}],
        }
        with self.assertRaisesRegex(ValueError, "token"):
            task_artifacts.write_subtitle_asr_chunk(
                "task-1", "e" * 64, invalid
            )

    def test_corrupt_subtitle_chunk_cache_is_ignored_without_deleting_siblings(self):
        first = "f" * 64
        second = "1" * 64
        base = {
            "start": 0.0,
            "end": 30.0,
            "context_start": 0.0,
            "context_end": 31.0,
            "model_fingerprint": ["small", "cuda", "int8_float16"],
            "tokens": [],
            "elapsed_seconds": 0.5,
            "failure_reason": "empty_asr_result",
        }
        first_path = task_artifacts.write_subtitle_asr_chunk(
            "task-1", first, {**base, "index": 2}
        )
        task_artifacts.write_subtitle_asr_chunk(
            "task-1", second, {**base, "index": 1}
        )
        first_path.write_text("{broken", encoding="utf-8")

        self.assertIsNone(task_artifacts.read_subtitle_asr_chunk("task-1", first))
        manifest = task_artifacts.subtitle_asr_manifest("task-1")
        self.assertEqual([item["cache_id"] for item in manifest], [second])
        self.assertTrue((first_path.parent / f"{second}.json").is_file())

    def test_subtitle_chunk_manifest_returns_valid_records_in_index_order(self):
        base = {
            "start": 0.0,
            "end": 30.0,
            "context_start": 0.0,
            "context_end": 31.0,
            "model_fingerprint": ["small", "cuda", "int8_float16"],
            "tokens": [],
            "elapsed_seconds": 0.5,
            "failure_reason": "",
        }
        for cache_id, index in (("2" * 64, 3), ("3" * 64, 1), ("4" * 64, 2)):
            task_artifacts.write_subtitle_asr_chunk(
                "task-1", cache_id, {**base, "index": index}
            )

        manifest = task_artifacts.subtitle_asr_manifest("task-1")

        self.assertEqual([item["index"] for item in manifest], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
