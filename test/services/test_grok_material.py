import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import requests

from app.config import config
from app.models.schema import MaterialInfo, VideoAspect, VideoParams
from app.services import material, grok, state as sm, task as task_service


class TestGrokMaterialIntegration(unittest.TestCase):
    @staticmethod
    def _item(term: str, url: str) -> MaterialInfo:
        return MaterialInfo(
            provider="grok",
            url=url,
            duration=5,
            source_info={
                "provider": "grok",
                "search_term": term,
                "asset_id": f"task-{term}",
            },
        )

    def test_on_demand_generation_stops_when_duration_is_covered(self):
        with (
            patch.object(
                grok,
                "generate_videos",
                side_effect=[
                    [self._item("one", "https://cdn.example.com/one.mp4")],
                    [self._item("two", "https://cdn.example.com/two.mp4")],
                ],
            ) as generate,
            patch.object(
                material,
                "save_video",
                side_effect=["/tmp/one.mp4", "/tmp/two.mp4"],
            ),
            patch.object(material, "_persist_material_sources") as persist,
        ):
            result = material.download_videos(
                task_id="grok-materials",
                search_terms=["one", "two", "three"],
                source="grok",
                audio_duration=10,
                max_clip_duration=5,
            )

        self.assertEqual(result, ["/tmp/one.mp4", "/tmp/two.mp4"])
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(persist.call_args.args[0], "grok-materials")
        self.assertEqual(len(persist.call_args.args[1]), 2)

    def test_failed_keyword_is_skipped_and_generation_continues(self):
        # 单个关键词被远端明确判失败（generate_videos 返回空列表）时应跳过该
        # 片段继续下一个关键词，而不是中止整条视频。
        with (
            patch.object(
                grok,
                "generate_videos",
                side_effect=[
                    [],
                    [self._item("two", "https://cdn.example.com/two.mp4")],
                    [self._item("three", "https://cdn.example.com/three.mp4")],
                ],
            ) as generate,
            patch.object(
                material,
                "save_video",
                side_effect=["/tmp/two.mp4", "/tmp/three.mp4"],
            ),
            patch.object(material, "_persist_material_sources"),
        ):
            result = material.download_videos(
                task_id="grok-skip-failed",
                search_terms=["one", "two", "three"],
                source="grok",
                audio_duration=10,
                max_clip_duration=5,
            )

        self.assertEqual(result, ["/tmp/two.mp4", "/tmp/three.mp4"])
        self.assertEqual(generate.call_count, 3)

    def test_non_positive_audio_duration_avoids_paid_submission(self):
        for audio_duration in (0, -1, -0.1):
            with self.subTest(audio_duration=audio_duration):
                with (
                    patch.object(grok, "generate_videos") as generate,
                    patch.object(material, "_persist_material_sources") as persist,
                ):
                    result = material.download_videos(
                        task_id="grok-no-audio",
                        search_terms=["one", "two"],
                        source="grok",
                        audio_duration=audio_duration,
                        max_clip_duration=5,
                    )

                self.assertEqual(result, [])
                generate.assert_not_called()
                persist.assert_called_once_with("grok-no-audio", [])

    def test_non_finite_or_invalid_audio_duration_fails_before_paid_submission(self):
        for audio_duration in (float("nan"), float("inf"), float("-inf"), None, "bad"):
            with self.subTest(audio_duration=audio_duration):
                with patch.object(grok, "generate_videos") as generate:
                    with self.assertRaises(grok.GrokError) as raised:
                        material.download_videos(
                            task_id="grok-invalid-audio",
                            search_terms=["one", "two"],
                            source="grok",
                            audio_duration=audio_duration,
                            max_clip_duration=5,
                        )

                self.assertIn("audio duration", str(raised.exception))
                generate.assert_not_called()

    def test_invalid_clip_duration_fails_before_paid_submission(self):
        for clip_duration in (0, -1, None, "bad", float("nan"), float("inf")):
            with self.subTest(clip_duration=clip_duration):
                with patch.object(grok, "generate_videos") as generate:
                    with self.assertRaises(grok.GrokError) as raised:
                        material.download_videos(
                            task_id="grok-invalid-clip",
                            search_terms=["one", "two"],
                            source="grok",
                            audio_duration=10,
                            max_clip_duration=clip_duration,
                        )

                self.assertIn("clip duration", str(raised.exception))
                generate.assert_not_called()

    def test_unconfirmed_task_stops_later_paid_submissions(self):
        with (
            patch.object(
                grok,
                "generate_videos",
                side_effect=grok.GrokUnconfirmedTaskError(
                    "unknown", task_id="vid-stuck"
                ),
            ) as generate,
            patch.object(material, "save_video") as save,
        ):
            with self.assertRaises(grok.GrokUnconfirmedTaskError):
                material.download_videos(
                    task_id="grok-unconfirmed",
                    search_terms=["one", "two"],
                    source="grok",
                    audio_duration=10,
                    max_clip_duration=5,
                )

        self.assertEqual(generate.call_count, 1)
        save.assert_not_called()

    def test_download_failure_stops_later_paid_submissions(self):
        first_item = self._item("one", "https://cdn.example.com/one.mp4")
        with (
            patch.object(
                grok, "generate_videos", return_value=[first_item]
            ) as generate,
            patch.object(material, "_save_generated_video_with_retry", return_value=""),
        ):
            with self.assertRaises(grok.GrokDownloadError) as raised:
                material.download_videos(
                    task_id="grok-download-failed",
                    search_terms=["one", "two"],
                    source="grok",
                    audio_duration=10,
                    max_clip_duration=5,
                )

        self.assertEqual(raised.exception.task_id, "task-one")
        self.assertEqual(generate.call_count, 1)

    def test_later_download_failure_preserves_prior_material_sources(self):
        first_item = self._item("one", "https://cdn.example.com/one.mp4")
        second_item = self._item("two", "https://cdn.example.com/two.mp4")
        with (
            patch.object(
                grok,
                "generate_videos",
                side_effect=[[first_item], [second_item]],
            ) as generate,
            patch.object(
                material,
                "_save_generated_video_with_retry",
                side_effect=["/tmp/one.mp4", ""],
            ),
            patch.object(material, "_persist_material_sources") as persist,
        ):
            with self.assertRaises(grok.GrokDownloadError) as raised:
                material.download_videos(
                    task_id="grok-partial-download",
                    search_terms=["one", "two", "three"],
                    source="grok",
                    audio_duration=15,
                    max_clip_duration=5,
                )

        self.assertEqual(raised.exception.task_id, "task-two")
        self.assertEqual(generate.call_count, 2)
        persisted_task_id, persisted_sources = persist.call_args.args
        self.assertEqual(persisted_task_id, "grok-partial-download")
        self.assertEqual(len(persisted_sources), 1)
        self.assertEqual(persisted_sources[0]["asset_id"], "task-one")

    def test_task_preflight_rejects_missing_grok_key_before_script_generation(self):
        params = VideoParams(
            video_subject="Grok preflight",
            video_source="grok",
        )
        memory_state = sm.MemoryState()
        with (
            patch.object(grok, "is_enabled", return_value=False),
            patch.object(task_service.sm, "state", memory_state),
            patch.object(task_service, "generate_script") as generate_script,
        ):
            result = task_service.start("grok-preflight", params, stop_at="materials")

        self.assertEqual(result["failed_stage"], "preflight")
        self.assertIn("Grok API key", result["error"])
        generate_script.assert_not_called()

    def test_task_records_grok_material_error_and_remote_task_id(self):
        params = VideoParams(
            video_subject="Grok material failure",
            video_source="grok",
        )
        memory_state = sm.MemoryState()
        error = grok.GrokUnconfirmedTaskError(
            "remote state unknown", task_id="vid-recover"
        )
        with (
            patch.object(task_service.sm, "state", memory_state),
            patch.object(task_service.material, "download_videos", side_effect=error),
        ):
            result = task_service.get_video_materials(
                task_id="grok-material-error",
                params=params,
                video_terms=["scene"],
                audio_duration=5,
            )

        self.assertIsNone(result)
        failed = memory_state.get_task("grok-material-error")
        self.assertEqual(failed["failed_stage"], "materials")
        self.assertEqual(failed["grok_task_id"], "vid-recover")

    def test_task_records_paid_task_id_when_generated_video_download_fails(self):
        params = VideoParams(
            video_subject="Grok download failure",
            video_source="grok",
        )
        memory_state = sm.MemoryState()
        error = grok.GrokDownloadError(
            "generated video download failed",
            task_id="vid-paid-result",
        )
        with (
            patch.object(task_service.sm, "state", memory_state),
            patch.object(task_service.material, "download_videos", side_effect=error),
        ):
            result = task_service.get_video_materials(
                task_id="grok-download-error",
                params=params,
                video_terms=["scene"],
                audio_duration=5,
            )

        self.assertIsNone(result)
        failed = memory_state.get_task("grok-download-error")
        self.assertEqual(failed["failed_stage"], "materials")
        self.assertEqual(failed["grok_task_id"], "vid-paid-result")


if __name__ == "__main__":
    unittest.main()
