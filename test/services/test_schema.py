import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.models.schema import VideoAspect, VideoFitMode, VideoParams


class TestVideoAspect(unittest.TestCase):
    def test_to_resolution_known_aspects(self):
        self.assertEqual(VideoAspect.landscape.to_resolution(), (1920, 1080))
        self.assertEqual(VideoAspect.portrait.to_resolution(), (1080, 1920))
        self.assertEqual(VideoAspect.square.to_resolution(), (1080, 1080))

    def test_to_resolution_rejects_unsupported_value(self):
        with self.assertRaises(ValueError):
            VideoAspect.to_resolution("4:5")


class TestVideoParams(unittest.TestCase):
    def test_material_match_sources_round_trip_and_legacy_default(self):
        sources = (
            "ai_primary",
            "ai_secondary",
            "automatic_fill",
            "manual",
            "filename_order",
        )
        params = VideoParams.model_validate(
            {
                "video_subject": "来源测试",
                "material_matches": [
                    {
                        "segment_index": index,
                        "material_id": str(index) * 64,
                        "confidence": 0.5,
                        "reason": source,
                        "source": source,
                    }
                    for index, source in enumerate(sources, start=1)
                ],
            }
        )
        restored = VideoParams.model_validate(params.model_dump(mode="json"))
        legacy = VideoParams.model_validate(
            {
                "video_subject": "旧任务",
                "material_matches": [
                    {
                        "segment_index": 1,
                        "material_id": "a" * 64,
                        "confidence": 0.5,
                        "reason": "旧数据",
                    }
                ],
            }
        )

        self.assertEqual(
            [match.source for match in restored.material_matches],
            list(sources),
        )
        self.assertEqual(legacy.material_matches[0].source, "filename_order")

    def test_explicit_segments_and_matches_round_trip(self):
        params = VideoParams.model_validate(
            {
                "video_subject": "钱学森",
                "script_segments": [
                    {"index": 1, "title": "归国", "text": "终于回家。"},
                    {"index": 2, "title": "科研", "text": "投入科研。"},
                ],
                "material_matches": [
                    {"segment_index": 1, "material_id": "a" * 64, "confidence": 0.9, "reason": "邮轮"},
                    {"segment_index": 2, "material_id": "b" * 64, "confidence": 0.8, "reason": "实验室"},
                ],
                "material_match_strategy": "local_vision",
            }
        )
        restored = VideoParams.model_validate(params.model_dump(mode="json"))

        self.assertEqual(restored.script_segments[0].title, "归国")
        self.assertEqual(restored.material_matches[1].segment_index, 2)
        self.assertEqual(restored.material_match_strategy, "local_vision")

    def test_legacy_params_have_empty_explicit_matching_fields(self):
        params = VideoParams(video_subject="legacy")
        self.assertEqual(params.script_segments, [])
        self.assertEqual(params.material_matches, [])
        self.assertEqual(params.material_match_strategy, "filename_order")
        self.assertEqual(params.video_generation_mode, "compatibility")

    def test_video_fit_mode_defaults_to_cover_and_validates_values(self):
        self.assertEqual(
            VideoParams(video_subject="Coffee").video_fit_mode,
            VideoFitMode.cover,
        )
        self.assertEqual(
            VideoParams(
                video_subject="Coffee", video_fit_mode="contain"
            ).video_fit_mode,
            VideoFitMode.contain,
        )
        with self.assertRaises(ValidationError):
            VideoParams(video_subject="Coffee", video_fit_mode="stretch")

    def test_visual_canvas_options_validate_known_values(self):
        params = VideoParams(
            video_subject="Coffee",
            visual_background_mode="blur",
            visual_position="top",
            image_motion_mode="zoom_in",
        )

        self.assertEqual(params.visual_background_mode, "blur")
        self.assertEqual(params.visual_position, "top")
        self.assertEqual(params.image_motion_mode, "zoom_in")
        with self.assertRaises(ValidationError):
            VideoParams(video_subject="Coffee", visual_background_mode="rainbow")
        with self.assertRaises(ValidationError):
            VideoParams(video_subject="Coffee", visual_position="left_corner")
        with self.assertRaises(ValidationError):
            VideoParams(video_subject="Coffee", image_motion_mode="spin")

    def test_image_zoom_strength_defaults_to_noticeable_and_validates_presets(self):
        self.assertEqual(
            VideoParams(video_subject="Coffee").image_zoom_strength,
            "noticeable",
        )
        for value in ("noticeable", "strong", "maximum"):
            with self.subTest(value=value):
                self.assertEqual(
                    VideoParams(
                        video_subject="Coffee", image_zoom_strength=value
                    ).image_zoom_strength,
                    value,
                )
        self.assertEqual(
            VideoParams(
                video_subject="Coffee", image_zoom_strength="natural"
            ).image_zoom_strength,
            "noticeable",
        )
        with self.assertRaises(ValidationError):
            VideoParams(video_subject="Coffee", image_zoom_strength="extreme")

    def test_rejects_non_positive_generation_counts(self):
        for field_name in ("video_clip_duration", "video_count"):
            for value in (0, -1, None):
                with self.subTest(field_name=field_name, value=value):
                    with self.assertRaises(ValidationError):
                        VideoParams(video_subject="Coffee", **{field_name: value})

    def test_accepts_positive_generation_counts(self):
        params = VideoParams(
            video_subject="Coffee", video_clip_duration=1, video_count=1
        )

        self.assertEqual(params.video_clip_duration, 1)
        self.assertEqual(params.video_count, 1)

    def test_audio_timing_recognition_defaults_off_and_can_be_enabled(self):
        self.assertFalse(
            VideoParams(video_subject="Coffee").audio_timing_recognition_enabled
        )
        self.assertTrue(
            VideoParams(
                video_subject="Coffee",
                audio_timing_recognition_enabled=True,
            ).audio_timing_recognition_enabled
        )

    def test_material_aspect_can_differ_from_final_video_aspect(self):
        params = VideoParams(
            video_subject="Coffee",
            video_aspect=VideoAspect.portrait,
            material_aspect=VideoAspect.square,
        )

        self.assertEqual(params.video_aspect, VideoAspect.portrait)
        self.assertEqual(params.material_aspect, VideoAspect.square)


if __name__ == "__main__":
    unittest.main()
