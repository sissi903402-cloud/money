import unittest
import os
import shutil
import sys
import tempfile
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock
from uuid import uuid4

# add project root to python path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.services import task as tm, task_artifacts
from app.models import const
from app.models.schema import MaterialInfo, VideoParams
from app.services.subtitle_alignment import (
    AlignedCaption,
    AlignmentReport,
    AlignmentResult,
)
from app.services.state import MemoryState, RedisState
from app.utils import utils

resources_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "resources")
RUN_INTEGRATION_TESTS = os.environ.get("MPT_RUN_INTEGRATION_TESTS", "").lower() in {
    "1",
    "true",
    "yes",
}


def _alignment_result(*, precise: bool, reason: str = "") -> AlignmentResult:
    return AlignmentResult(
        captions=(
            AlignedCaption("第一段。", 0.0, 1.0, "asr"),
            AlignedCaption("第二段。", 1.0, 2.0, "asr"),
        ),
        report=AlignmentReport(
            strategy=("asr_forced_alignment" if precise else "pause_weighted_fallback"),
            elapsed_seconds=0.1,
            coverage=1.0 if precise else 0.0,
            cache_hit=False,
            fallback_reason=reason,
        ),
    )


def _hybrid_alignment_result() -> AlignmentResult:
    return AlignmentResult(
        captions=(
            AlignedCaption("第一段。", 0.0, 1.0, "asr"),
            AlignedCaption("第二段。", 1.0, 2.0, "estimated"),
        ),
        report=AlignmentReport(
            strategy="hybrid_chunk_alignment",
            elapsed_seconds=0.1,
            coverage=0.5,
            cache_hit=False,
            total_chunks=2,
            precise_chunks=1,
            estimated_chunks=1,
            estimated_ranges=((1.0, 2.0),),
        ),
    )


class TestTaskService(unittest.TestCase):
    def setUp(self):
        # 发布 Future 注册表是进程级状态。测试间清理可以避免某个模拟 Future
        # 影响后续恢复测试，同时不会触碰真正线程池中的生产任务。
        with tm._cross_post_registry_lock:
            tm._cross_post_futures.clear()

    def tearDown(self):
        with tm._cross_post_registry_lock:
            tm._cross_post_futures.clear()

    def test_checkpoint_marks_pause_requested_task_paused_without_failure(self):
        state = MemoryState()
        task_id = "pause-at-audio"
        state.update_task(
            task_id,
            state=const.TASK_STATE_PAUSE_REQUESTED,
            progress=20,
            video_subject="Keep me",
        )
        with tempfile.TemporaryDirectory() as temp_dir, patch.object(
            tm.sm, "state", state
        ), patch.object(tm.utils, "task_dir", return_value=temp_dir):
            with self.assertRaises(tm.TaskPaused):
                tm.checkpoint_or_pause(
                    task_id,
                    stage=const.PIPELINE_STAGE_AUDIO,
                    progress=30,
                    artifacts={"audio_file": "audio.mp3"},
                )
            with patch.object(task_artifacts.utils, "task_dir", return_value=temp_dir):
                checkpoint = task_artifacts.read_pipeline_checkpoint(task_id)

        saved = state.get_task(task_id)
        self.assertEqual(saved["state"], const.TASK_STATE_PAUSED)
        self.assertEqual(saved["progress"], 30)
        self.assertEqual(saved["pipeline_stage"], const.PIPELINE_STAGE_AUDIO)
        self.assertEqual(saved["video_subject"], "Keep me")
        self.assertEqual(checkpoint["artifacts"]["audio_file"], "audio.mp3")
        self.assertNotIn("failed_stage", saved)

    def test_start_does_not_convert_task_paused_signal_to_failure(self):
        state = MemoryState()
        state.update_task(
            "paused-task", state=const.TASK_STATE_PAUSED, progress=30
        )
        with patch.object(tm.sm, "state", state), patch.object(
            tm, "_run_pipeline", side_effect=tm.TaskPaused("audio")
        ):
            with self.assertRaises(tm.TaskPaused):
                tm.start("paused-task", VideoParams(video_subject="pause"))

        self.assertEqual(
            state.get_task("paused-task")["state"], const.TASK_STATE_PAUSED
        )

    def test_late_pause_boundary_does_not_overwrite_completed_task(self):
        state = MemoryState()
        task_id = "already-complete"
        state.update_task(
            task_id,
            state=const.TASK_STATE_COMPLETE,
            progress=100,
            videos=["final.mp4"],
        )
        with tempfile.TemporaryDirectory() as temp_dir, patch.object(
            tm.sm, "state", state
        ), patch.object(tm.utils, "task_dir", return_value=temp_dir):
            tm.checkpoint_or_pause(
                task_id,
                stage=const.PIPELINE_STAGE_VIDEO,
                progress=99,
                artifacts={"videos": ["final.mp4"]},
            )

        saved = state.get_task(task_id)
        self.assertEqual(saved["state"], const.TASK_STATE_COMPLETE)
        self.assertEqual(saved["progress"], 100)

    def test_final_video_pause_resumes_after_last_completed_output(self):
        state = MemoryState()
        task_id = "pause-between-final-videos"
        state.update_task(
            task_id,
            state=const.TASK_STATE_PAUSE_REQUESTED,
            progress=50,
        )
        params = VideoParams(video_subject="two outputs", video_count=2)
        params.bgm_type = "random"
        generated_outputs = []

        def fake_generate_video(*, output_file, **_kwargs):
            generated_outputs.append(output_file)
            return True

        with tempfile.TemporaryDirectory() as temp_dir, patch.object(
            tm.sm, "state", state
        ), patch.object(tm.utils, "task_dir", return_value=temp_dir), patch.object(
            tm.video, "combine_videos"
        ), patch.object(tm.video, "generate_video", side_effect=fake_generate_video):
            with self.assertRaises(tm.TaskPaused):
                tm.generate_final_videos(
                    task_id,
                    params,
                    ["material.mp4"],
                    "audio.mp3",
                    "subtitle.srt",
                    4,
                )
            with patch.object(task_artifacts.utils, "task_dir", return_value=temp_dir):
                checkpoint = task_artifacts.read_pipeline_checkpoint(task_id)
            self.assertEqual(len(generated_outputs), 1)
            self.assertEqual(len(checkpoint["artifacts"]["partial_videos"]), 1)

            state.patch_task(
                task_id,
                state=const.TASK_STATE_PROCESSING,
                pause_requested=False,
            )
            videos, combined, _warnings = tm.generate_final_videos(
                task_id,
                params,
                ["material.mp4"],
                "audio.mp3",
                "subtitle.srt",
                4,
                resume_artifacts=checkpoint["artifacts"],
            )

        self.assertEqual(len(generated_outputs), 2)
        self.assertEqual(len(videos), 2)
        self.assertEqual(len(combined), 2)

    def test_resume_from_subtitle_checkpoint_skips_completed_stages(self):
        state = MemoryState()
        task_id = "resume-after-subtitle"
        state.update_task(task_id, state=const.TASK_STATE_PROCESSING, progress=40)
        params = VideoParams(
            video_subject="resume",
            video_script="saved script",
            video_source="local",
            subtitle_enabled=True,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            task_dir = Path(temp_dir)
            audio = task_dir / "audio.mp3"
            subtitle = task_dir / "subtitle.srt"
            material_file = task_dir / "material.mp4"
            final_file = task_dir / "final-1.mp4"
            combined_file = task_dir / "combined-1.mp4"
            for file in (audio, subtitle, material_file, final_file, combined_file):
                file.write_bytes(b"valid")
            with patch.object(tm.utils, "task_dir", return_value=temp_dir):
                task_artifacts.write_pipeline_checkpoint(
                    task_id,
                    stage=const.PIPELINE_STAGE_SUBTITLE,
                    artifacts={
                        "video_script": "saved script",
                        "video_terms": [],
                        "audio_file": str(audio),
                        "audio_duration": 3,
                        "sub_maker": {
                            "subs": ["saved script"],
                            "offset": [[0, 30000000]],
                        },
                        "subtitle_path": str(subtitle),
                    },
                )

                with patch.object(tm.sm, "state", state), patch.object(
                    tm.utils, "check_ffmpeg_ready", return_value=True
                ), patch.object(
                    tm, "generate_script", side_effect=AssertionError("script repeated")
                ), patch.object(
                    tm, "generate_audio", side_effect=AssertionError("audio repeated")
                ), patch.object(
                    tm,
                    "generate_subtitle",
                    side_effect=AssertionError("subtitle repeated"),
                ), patch.object(
                    tm, "get_video_materials", return_value=[str(material_file)]
                ), patch.object(
                    tm,
                    "generate_final_videos",
                    return_value=([str(final_file)], [str(combined_file)], []),
                ), patch.object(
                    tm.upload_post.upload_post_service,
                    "is_configured",
                    return_value=False,
                ):
                    result = tm._run_pipeline(
                        task_id, params, resume_from_checkpoint=True
                    )

        self.assertEqual(result["videos"], [str(final_file)])
        self.assertEqual(state.get_task(task_id)["state"], const.TASK_STATE_COMPLETE)

    def test_corrupt_audio_checkpoint_regenerates_from_audio_stage(self):
        state = MemoryState()
        task_id = "resume-corrupt-audio"
        state.update_task(task_id, state=const.TASK_STATE_PROCESSING, progress=20)
        params = VideoParams(
            video_subject="resume",
            video_script="saved script",
            video_source="local",
        )
        generated_audio = MagicMock(return_value=("new-audio.mp3", 3, None))
        with tempfile.TemporaryDirectory() as temp_dir, patch.object(
            tm.utils, "task_dir", return_value=temp_dir
        ):
            task_artifacts.write_pipeline_checkpoint(
                task_id,
                stage=const.PIPELINE_STAGE_AUDIO,
                artifacts={
                    "video_script": "saved script",
                    "video_terms": [],
                    "audio_file": str(Path(temp_dir) / "missing.mp3"),
                    "audio_duration": 3,
                },
            )
            with patch.object(tm.sm, "state", state), patch.object(
                tm.utils, "check_ffmpeg_ready", return_value=True
            ), patch.object(
                tm, "generate_script", side_effect=AssertionError("script repeated")
            ), patch.object(tm, "generate_audio", generated_audio), patch.object(
                tm, "generate_subtitle", return_value=""
            ):
                result = tm._run_pipeline(
                    task_id,
                    params,
                    stop_at="audio",
                    resume_from_checkpoint=True,
                )

        self.assertEqual(result["audio_file"], "new-audio.mp3")
        self.assertEqual(generated_audio.call_count, 1)

    def test_is_task_busy_covers_generation_and_cross_posting(self):
        """删除入口必须同时识别视频生成和跨平台发布的活跃状态。"""
        busy_tasks = (
            {"state": tm.const.TASK_STATE_PROCESSING},
            {
                "state": tm.const.TASK_STATE_COMPLETE,
                "cross_post_state": tm.const.CROSS_POST_STATE_PENDING,
            },
            {
                "state": tm.const.TASK_STATE_COMPLETE,
                "cross_post_state": tm.const.CROSS_POST_STATE_PROCESSING,
            },
        )
        for task in busy_tasks:
            with self.subTest(task=task):
                self.assertTrue(tm.is_task_busy(task))

        self.assertFalse(
            tm.is_task_busy(
                {
                    "state": tm.const.TASK_STATE_COMPLETE,
                    "cross_post_state": tm.const.CROSS_POST_STATE_COMPLETE,
                }
            )
        )
        self.assertFalse(tm.is_task_busy(None))

    def test_generate_script_forwards_advanced_prompt_options(self):
        """
        任务生成入口和 WebUI/API 共用 VideoParams。这里验证自动生成文案时，
        高级提示词参数会继续传到 LLM 服务层，避免只在 /scripts 接口生效。
        """
        params = VideoParams(
            video_subject="咖啡",
            video_script="",
            video_language="zh-CN",
            paragraph_number=2,
            video_script_prompt="语气轻松",
            custom_system_prompt="Only write short narration.",
        )

        with patch.object(
            tm.llm, "generate_script", return_value="生成的文案"
        ) as generate:
            result = tm.generate_script("task-id", params)

        self.assertEqual(result, "生成的文案")
        generate.assert_called_once_with(
            video_subject="咖啡",
            language="zh-CN",
            paragraph_number=2,
            video_script_prompt="语气轻松",
            custom_system_prompt="Only write short narration.",
        )

    def test_generate_final_videos_forwards_clip_speed_and_fit_mode(self):
        """任务编排层必须把画面速度和适配模式传给视频合成服务。"""
        params = VideoParams(
            video_subject="test",
            video_count=1,
            video_clip_speed=1.25,
            video_fit_mode="contain",
            visual_background_mode="blur",
            visual_position="top",
        )

        with (
            patch.object(tm.video, "combine_videos") as combine_videos,
            patch.object(tm.video, "generate_video"),
            patch.object(tm.sm.state, "update_task"),
        ):
            tm.generate_final_videos(
                task_id="clip-speed-task",
                params=params,
                downloaded_videos=["material.mp4"],
                audio_file="audio.mp3",
                subtitle_path="",
                audio_duration=5,
            )

        self.assertEqual(combine_videos.call_args.kwargs["clip_speed"], 1.25)
        self.assertEqual(
            combine_videos.call_args.kwargs["video_fit_mode"],
            params.video_fit_mode,
        )
        self.assertEqual(
            combine_videos.call_args.kwargs["visual_background_mode"], "blur"
        )
        self.assertEqual(combine_videos.call_args.kwargs["visual_position"], "top")

    def test_get_video_materials_prefers_uploaded_materials_before_search_results(self):
        params = VideoParams(video_subject="test", video_source="pexels")
        uploaded = MaterialInfo(provider="local", url="uploaded.mp4")
        processed = MaterialInfo(provider="local", url="processed-uploaded.mp4")
        params.video_materials = [uploaded]

        with (
            patch.object(tm.video, "preprocess_video", return_value=[processed]) as preprocess,
            patch.object(
                tm.material,
                "download_videos",
                return_value=["pexels-fill.mp4"],
            ) as download,
        ):
            result = tm.get_video_materials(
                "mixed-materials",
                params,
                ["office worker"],
                12,
            )

        self.assertEqual(result, ["processed-uploaded.mp4", "pexels-fill.mp4"])
        preprocess.assert_called_once()
        download.assert_called_once()

    def test_get_video_materials_allows_only_current_task_upload_directory(self):
        task_id = "task-owned-local-materials"
        params = VideoParams(video_subject="test", video_source="local")
        params.video_materials = [
            MaterialInfo(provider="local", url="task-upload.png")
        ]
        processed = MaterialInfo(provider="local", url="processed-task-upload.mp4")
        expected_dir = os.path.join(utils.task_dir(task_id), "uploaded-materials")

        def preprocess_with_task_root(
            *,
            materials,
            clip_duration,
            image_motion_mode,
            image_zoom_strength,
            allowed_material_dirs=None,
        ):
            self.assertEqual(allowed_material_dirs, [expected_dir])
            self.assertEqual(image_zoom_strength, "noticeable")
            return [processed]

        with patch.object(
            tm.video,
            "preprocess_video",
            side_effect=preprocess_with_task_root,
        ):
            result = tm.get_video_materials(task_id, params, [], 12)

        self.assertEqual(result, ["processed-task-upload.mp4"])

    def test_approved_local_matches_reorder_only_current_task_materials(self):
        task_id = "matched-owned-materials"
        with tempfile.TemporaryDirectory() as temp_dir:
            upload_dir = Path(temp_dir) / "uploaded-materials"
            upload_dir.mkdir()
            first = upload_dir / "first.jpg"
            second = upload_dir / "second.jpg"
            first.write_bytes(b"first")
            second.write_bytes(b"second")
            first_hash = tm._sha256_file(str(first))
            second_hash = tm._sha256_file(str(second))
            params = VideoParams.model_validate(
                {
                    "video_subject": "matched",
                    "video_source": "local",
                    "video_materials": [
                        {"provider": "local", "url": str(first)},
                        {"provider": "local", "url": str(second)},
                    ],
                    "script_segments": [
                        {"index": 1, "title": "一", "text": "第一段"},
                        {"index": 2, "title": "二", "text": "第二段"},
                    ],
                    "material_matches": [
                        {"segment_index": 1, "material_id": second_hash, "confidence": 0.9, "reason": "二"},
                        {"segment_index": 2, "material_id": first_hash, "confidence": 0.8, "reason": "一"},
                    ],
                    "material_match_strategy": "local_vision",
                }
            )
            with patch.object(tm.utils, "task_dir", return_value=temp_dir):
                ordered = tm.order_task_local_materials(task_id, params)

        self.assertEqual([item.url for item in ordered], [str(second), str(first)])

    def test_approved_matches_reject_cross_task_duplicate_omission_and_stale_hash(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            upload_dir = Path(temp_dir) / "uploaded-materials"
            upload_dir.mkdir()
            owned = upload_dir / "owned.jpg"
            owned.write_bytes(b"owned")
            outside = Path(temp_dir).parent / "outside-owned-test.jpg"
            outside.write_bytes(b"outside")
            base = {
                "video_subject": "matched",
                "video_source": "local",
                "script_segments": [{"index": 1, "title": "一", "text": "第一段"}],
                "material_matches": [{"segment_index": 1, "material_id": "0" * 64, "confidence": 1, "reason": ""}],
                "material_match_strategy": "local_vision",
            }
            try:
                with patch.object(tm.utils, "task_dir", return_value=temp_dir):
                    for urls, message in [
                        ([str(outside)], "当前任务"),
                        ([str(owned), str(owned)], "重复"),
                        ([str(owned)], "已变化"),
                    ]:
                        params = VideoParams.model_validate(
                            {**base, "video_materials": [{"provider": "local", "url": value} for value in urls]}
                        )
                        with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                            tm.order_task_local_materials("task", params)
            finally:
                outside.unlink(missing_ok=True)

    def test_prepare_timeline_uses_authoritative_script_segments(self):
        params = VideoParams.model_validate(
            {
                "video_subject": "segments",
                "script_segments": [
                    {"index": 1, "title": "甲", "text": "第一段。"},
                    {"index": 2, "title": "乙", "text": "第二段。"},
                ],
            }
        )
        alignment = _alignment_result(precise=True)
        with (
            patch.object(tm.segment_timeline, "build_segment_timeline") as build,
            patch.object(tm.task_artifacts, "write_segment_timeline", return_value="timeline.json"),
        ):
            build.return_value = MagicMock()
            result = tm.prepare_segment_timeline(
                "task", params, "第一段。\n\n第二段。", __file__, 2.0, "", alignment
            )

        boundaries = build.call_args.args[1]
        self.assertEqual([(item.index, item.title, item.text) for item in boundaries], [(1, "甲", "第一段。"), (2, "乙", "第二段。")])
        self.assertEqual(result["mode"], "precise")

    def test_prepare_timeline_preserves_safe_hybrid_mode(self):
        params = VideoParams(video_subject="hybrid")
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_path = os.path.join(temp_dir, "audio.mp3")
            Path(audio_path).write_bytes(b"audio")
            with (
                patch.object(tm.utils, "task_dir", return_value=temp_dir),
                patch.object(task_artifacts.utils, "task_dir", return_value=temp_dir),
            ):
                result = tm.prepare_segment_timeline(
                    "task",
                    params,
                    "第一段。\n\n第二段。",
                    audio_path,
                    2.0,
                    os.path.join(temp_dir, "subtitle.srt"),
                    _hybrid_alignment_result(),
                )

        self.assertEqual(result["mode"], "hybrid")

    def test_balanced_pipeline_accepts_safe_hybrid_timeline(self):
        params = VideoParams(
            video_subject="hybrid balanced",
            video_source="local",
            video_generation_mode="balanced",
            bgm_type="",
        )
        timeline = MagicMock(
            alignment_strategy="hybrid_chunk_alignment",
            segments=(MagicMock(), MagicMock()),
        )

        eligible, reason = tm.is_balanced_pipeline_eligible(
            params, ["one.jpg", "two.png"], timeline
        )

        self.assertTrue(eligible)
        self.assertEqual(reason, "eligible")

    def test_subtitle_chunk_progress_is_checkpointed_between_40_and_45(self):
        state = MemoryState()
        state.update_task("task", state=const.TASK_STATE_PROCESSING, progress=30)
        with tempfile.TemporaryDirectory() as temp_dir, patch.object(
            tm.utils, "task_dir", return_value=temp_dir
        ), patch.object(
            task_artifacts.utils, "task_dir", return_value=temp_dir
        ), patch.object(tm.sm, "state", state):
            callback = tm._subtitle_chunk_progress_callback(
                "task", "audio.mp3", 20.0, "subtitle.srt"
            )
            callback(
                tm.subtitle_alignment.ChunkProgress(
                    current=3,
                    total=5,
                    cache_hits=2,
                    precise=0,
                    hybrid=0,
                    estimated=0,
                    resumed=True,
                )
            )
            checkpoint = task_artifacts.read_pipeline_checkpoint("task")

        saved = state.get_task("task")
        self.assertEqual(saved["progress"], 43)
        self.assertEqual(saved["progress_current"], 3)
        self.assertEqual(saved["progress_total"], 5)
        self.assertTrue(saved["progress_resumed"])
        self.assertEqual(checkpoint["artifacts"]["audio_file"], "audio.mp3")

    def test_explicit_audio_timing_enables_precise_alignment_for_non_fish_voice(self):
        params = VideoParams(
            video_subject="aligned edge voice",
            voice_name="zh-CN-XiaoxiaoNeural-Female",
            subtitle_enabled=True,
            audio_timing_recognition_enabled=True,
        )
        with patch.object(
            tm.subtitle_alignment.AlignmentSettings,
            "from_mapping",
            return_value=MagicMock(mode="smart"),
        ):
            self.assertTrue(tm._should_use_smart_fish_alignment(params, "edge"))

    def test_get_video_materials_uses_material_aspect_for_remote_search(self):
        params = VideoParams(
            video_subject="test",
            video_source="pexels",
            video_aspect="9:16",
            material_aspect="1:1",
        )

        with patch.object(
            tm.material,
            "download_videos",
            return_value=["square-material.mp4"],
        ) as download:
            result = tm.get_video_materials(
                "square-materials",
                params,
                ["office worker"],
                12,
            )

        self.assertEqual(result, ["square-material.mp4"])
        self.assertEqual(download.call_args.kwargs["video_aspect"], "1:1")

    def test_generate_final_videos_uses_generated_sonilo_music(self):
        """Sonilo 必须针对每条拼接后的视频生成配乐，并传给最终混音。"""
        params = VideoParams(
            video_subject="test",
            video_count=1,
            bgm_type="sonilo",
            sonilo_bgm_prompt="warm acoustic",
        )

        with (
            patch.object(tm.video, "combine_videos"),
            patch.object(
                tm.sonilo,
                "generate_bgm",
                side_effect=lambda **kwargs: kwargs["output_path"],
            ) as generate_bgm,
            patch.object(tm.video, "generate_video") as generate_video,
            patch.object(tm.sm.state, "update_task"),
        ):
            _, _, warnings = tm.generate_final_videos(
                task_id="sonilo-task",
                params=params,
                downloaded_videos=["material.mp4"],
                audio_file="audio.mp3",
                subtitle_path="",
                audio_duration=5,
            )

        self.assertEqual(warnings, [])
        self.assertEqual(generate_bgm.call_args.kwargs["video_duration"], 5)
        self.assertEqual(generate_bgm.call_args.kwargs["prompt"], "warm acoustic")
        self.assertTrue(
            generate_video.call_args.kwargs["bgm_file_override"].endswith(
                "sonilo-bgm-1.m4a"
            )
        )

    def test_generate_final_videos_uses_generated_elevenlabs_music(self):
        """ElevenLabs 应复用视频配乐编排，并使用通用风格提示词。"""
        params = VideoParams(
            video_subject="test",
            video_count=1,
            bgm_type="elevenlabs",
            video_music_prompt="gentle documentary",
        )

        with (
            patch.object(tm.video, "combine_videos"),
            patch.object(
                tm.elevenlabs_music,
                "generate_bgm",
                side_effect=lambda **kwargs: kwargs["output_path"],
            ) as generate_bgm,
            patch.object(tm.video, "generate_video") as generate_video,
            patch.object(tm.sm.state, "update_task"),
        ):
            _, _, warnings = tm.generate_final_videos(
                task_id="elevenlabs-task",
                params=params,
                downloaded_videos=["material.mp4"],
                audio_file="audio.mp3",
                subtitle_path="",
                audio_duration=5,
            )

        self.assertEqual(warnings, [])
        self.assertEqual(generate_bgm.call_args.kwargs["video_duration"], 5)
        self.assertEqual(generate_bgm.call_args.kwargs["prompt"], "gentle documentary")
        self.assertTrue(
            generate_video.call_args.kwargs["bgm_file_override"].endswith(
                "elevenlabs-bgm-1.mp3"
            )
        )

    def test_generate_final_videos_falls_back_on_elevenlabs_failure(self):
        """ElevenLabs 暂时失败时必须保留无配乐视频和结构化警告。"""
        params = VideoParams(video_subject="test", bgm_type="elevenlabs")

        with (
            patch.object(tm.video, "combine_videos"),
            patch.object(
                tm.elevenlabs_music,
                "generate_bgm",
                side_effect=tm.elevenlabs_music.ElevenLabsMusicError(
                    "temporary outage"
                ),
            ),
            patch.object(tm.video, "generate_video") as generate_video,
            patch.object(tm.sm.state, "update_task"),
        ):
            final_paths, _, warnings = tm.generate_final_videos(
                task_id="elevenlabs-fallback",
                params=params,
                downloaded_videos=["material.mp4"],
                audio_file="audio.mp3",
                subtitle_path="",
                audio_duration=5,
            )

        self.assertEqual(len(final_paths), 1)
        self.assertEqual(
            warnings,
            [{"code": "elevenlabs_bgm_failed", "video_index": 1}],
        )
        self.assertEqual(generate_video.call_args.kwargs["bgm_file_override"], "")

    def test_generate_final_videos_falls_back_without_bgm_on_sonilo_failure(self):
        """第三方配乐失败时应完成视频并返回可见警告，而不是丢弃所有产物。"""
        params = VideoParams(video_subject="test", bgm_type="sonilo")

        with (
            patch.object(tm.video, "combine_videos"),
            patch.object(
                tm.sonilo,
                "generate_bgm",
                side_effect=tm.sonilo.SoniloError("temporary outage"),
            ),
            patch.object(tm.video, "generate_video") as generate_video,
            patch.object(tm.sm.state, "update_task"),
        ):
            final_paths, _, warnings = tm.generate_final_videos(
                task_id="sonilo-fallback",
                params=params,
                downloaded_videos=["material.mp4"],
                audio_file="audio.mp3",
                subtitle_path="",
                audio_duration=5,
            )

        self.assertEqual(len(final_paths), 1)
        self.assertEqual(warnings, [{"code": "sonilo_bgm_failed", "video_index": 1}])
        self.assertEqual(generate_video.call_args.kwargs["bgm_file_override"], "")

    def test_generate_final_videos_skips_sonilo_when_volume_is_zero(self):
        """0 音量必须完全跳过 Sonilo 生成，并显式禁用残留背景音乐。"""
        params = VideoParams(
            video_subject="test",
            bgm_type="sonilo",
            bgm_volume=0.0,
            bgm_file="stale-custom-bgm.mp3",
        )

        with (
            patch.object(tm.video, "combine_videos"),
            patch.object(tm.sonilo, "generate_bgm") as generate_bgm,
            patch.object(tm.video, "generate_video", return_value=True) as generate,
            patch.object(tm.sm.state, "update_task"),
        ):
            final_paths, _, warnings = tm.generate_final_videos(
                task_id="sonilo-zero-volume",
                params=params,
                downloaded_videos=["material.mp4"],
                audio_file="audio.mp3",
                subtitle_path="",
                audio_duration=5,
            )

        self.assertEqual(len(final_paths), 1)
        self.assertEqual(warnings, [])
        generate_bgm.assert_not_called()
        self.assertEqual(generate.call_args.kwargs["bgm_file_override"], "")

    def test_generate_final_videos_warns_when_sonilo_mix_fails(self):
        """Sonilo 生成成功但最终混音失败时，任务必须保留视频并返回警告。"""
        params = VideoParams(video_subject="test", bgm_type="sonilo")

        with (
            patch.object(tm.video, "combine_videos"),
            patch.object(
                tm.sonilo,
                "generate_bgm",
                side_effect=lambda **kwargs: kwargs["output_path"],
            ),
            patch.object(tm.video, "generate_video", return_value=False) as generate,
            patch.object(tm.sm.state, "update_task"),
        ):
            final_paths, _, warnings = tm.generate_final_videos(
                task_id="sonilo-mix-fallback",
                params=params,
                downloaded_videos=["material.mp4"],
                audio_file="audio.mp3",
                subtitle_path="",
                audio_duration=5,
            )

        self.assertEqual(len(final_paths), 1)
        self.assertEqual(warnings, [{"code": "sonilo_bgm_failed", "video_index": 1}])
        self.assertTrue(generate.call_args.kwargs["bgm_file_override"].endswith(".m4a"))

    def test_run_pipeline_fails_fast_when_ffmpeg_is_not_ready(self):
        """完整视频流水线必须在 LLM/TTS/素材服务之前先确认 FFmpeg 可用。"""
        params = VideoParams(video_subject="test")
        state = MemoryState()
        with (
            patch.object(tm.utils, "check_ffmpeg_ready", return_value=False),
            patch.object(tm, "generate_script") as generate_script,
            patch.object(tm, "generate_audio") as generate_audio,
            patch.object(tm, "get_video_materials") as get_materials,
            patch.object(tm.sm, "state", state),
        ):
            result = tm.start("ffmpeg-missing", params)

        generate_script.assert_not_called()
        generate_audio.assert_not_called()
        get_materials.assert_not_called()
        self.assertEqual(result["state"], tm.const.TASK_STATE_FAILED)
        self.assertEqual(result["failed_stage"], "preflight")
        self.assertIn("ffmpeg", result["error"])

    def test_run_pipeline_skips_ffmpeg_check_for_script_stage(self):
        """脚本阶段不涉及音频/视频合成，不应因为缺少 FFmpeg 而被拒绝。"""
        params = VideoParams(video_subject="test")
        state = MemoryState()
        with (
            patch.object(tm.utils, "check_ffmpeg_ready", return_value=False) as check,
            patch.object(tm, "generate_script", return_value="脚本") as generate_script,
            patch.object(tm.sm, "state", state),
        ):
            result = tm.start("ffmpeg-missing-script-stage", params, stop_at="script")

        check.assert_not_called()
        generate_script.assert_called_once()
        self.assertEqual(result, {"script": "脚本"})

    def test_run_pipeline_skips_ffmpeg_check_for_terms_stage(self):
        """搜索词阶段同样不需要 FFmpeg，不应触发探测。"""
        params = VideoParams(video_subject="test")
        state = MemoryState()
        with (
            patch.object(tm.utils, "check_ffmpeg_ready", return_value=False) as check,
            patch.object(tm, "generate_script", return_value="脚本"),
            patch.object(tm, "generate_terms", return_value=["term"]),
            patch.object(tm, "save_script_data"),
            patch.object(tm.sm, "state", state),
        ):
            result = tm.start("ffmpeg-missing-terms-stage", params, stop_at="terms")

        check.assert_not_called()
        self.assertEqual(result, {"script": "脚本", "terms": ["term"]})

    def test_run_pipeline_proceeds_past_ffmpeg_preflight_when_ready(self):
        """FFmpeg 可用时探测不应阻塞后续脚本生成。"""
        params = VideoParams(video_subject="test")
        state = MemoryState()
        with (
            patch.object(tm.utils, "check_ffmpeg_ready", return_value=True) as check,
            patch.object(tm, "generate_script", return_value="脚本") as generate_script,
            patch.object(tm.sm, "state", state),
        ):
            result = tm.start("ffmpeg-ready", params, stop_at="script")

        # 即使 script 阶段不强制要求 FFmpeg，这里也验证探测函数被跳过调用，
        # 与"仅在 script/terms 之外阶段才检查"的约定保持一致。
        check.assert_not_called()
        generate_script.assert_called_once()
        self.assertEqual(result, {"script": "脚本"})

    def test_start_rejects_missing_sonilo_key_before_costly_pipeline_steps(self):
        """完整任务缺少 Sonilo Key 时不能先调用 LLM、TTS 或素材服务。"""
        params = VideoParams(video_subject="test", bgm_type="sonilo")
        state = MemoryState()
        with (
            patch.object(tm.sonilo, "is_enabled", return_value=False),
            patch.object(tm, "generate_script") as generate_script,
            patch.object(tm, "generate_audio") as generate_audio,
            patch.object(tm, "get_video_materials") as get_materials,
            patch.object(tm.sm, "state", state),
        ):
            result = tm.start("missing-sonilo-key", params)

        generate_script.assert_not_called()
        generate_audio.assert_not_called()
        get_materials.assert_not_called()
        failed_task = state.get_task("missing-sonilo-key")
        self.assertEqual(result, failed_task)
        self.assertEqual(failed_task["state"], tm.const.TASK_STATE_FAILED)
        self.assertEqual(failed_task["failed_stage"], "preflight")
        self.assertIn("API key", failed_task["error"])

    def test_start_does_not_require_sonilo_key_when_volume_is_zero(self):
        """0 音量不会使用 Sonilo，因此缺少 Key 时仍应进入正常任务流水线。"""
        params = VideoParams(
            video_subject="test",
            bgm_type="sonilo",
            bgm_volume=0.0,
        )
        state = MemoryState()
        with (
            patch.object(tm.sonilo, "is_enabled", return_value=False),
            patch.object(tm, "generate_script", return_value="") as generate_script,
            patch.object(tm.sm, "state", state),
        ):
            result = tm.start("zero-volume-without-key", params)

        generate_script.assert_called_once_with("zero-volume-without-key", params)
        self.assertEqual(result["failed_stage"], "script")

    def test_loomloom_material_failure_keeps_remote_run_id(self):
        """远端运行已创建后失败，任务状态必须保留 LoomLoom run ID。"""
        params = VideoParams(video_subject="AI 办公", video_source="loomloom")
        settings = tm.loomloom.LoomLoomSettings(
            base_url="https://example.test/loom/v1",
            api_token="test-token",
            market_listing_id=tm.loomloom.DEFAULT_SCRIPT_MARKET_LISTING_ID,
        )
        batch = tm.loomloom.LoomLoomVideoBatch(
            input_rows=(
                {
                    "scenePrompt": "office worker",
                    "aspectRatio": "9:16",
                    "sceneIndex": "1",
                },
            ),
        )
        request = tm.loomloom.LoomLoomConfirmedVideoRequest(
            settings=settings,
            batch=batch,
            listing_version_id="version-1",
            client_request_id="mpt-video-1",
        )
        backend = MagicMock()
        backend.execute.return_value = tm.loomloom.LoomLoomExecution(
            run_id="run-1",
            transaction_id="transaction-1",
            transaction_status="running",
            listing_version_id="version-1",
        )
        backend.wait_for_run.side_effect = tm.loomloom.LoomLoomRunError(
            "remote run timeout"
        )
        state = MemoryState()
        state.update_task(
            "loomloom-material-timeout",
            state=tm.const.TASK_STATE_PROCESSING,
            progress=40,
        )

        with (
            patch.object(tm.sm, "state", state),
            patch.object(
                tm.loomloom,
                "LoomLoomVideoBackend",
                return_value=backend,
            ),
        ):
            result = tm.get_video_materials(
                "loomloom-material-timeout",
                params,
                ["office worker"],
                10,
                loomloom_video_request=request,
            )

        self.assertIsNone(result)
        failed_task = state.get_task("loomloom-material-timeout")
        self.assertEqual(failed_task["state"], tm.const.TASK_STATE_FAILED)
        self.assertEqual(failed_task["failed_stage"], "materials")
        self.assertEqual(failed_task["loomloom_run_id"], "run-1")
        self.assertEqual(failed_task["loomloom_listing_version_id"], "version-1")

    def test_loomloom_state_failure_does_not_abandon_paid_remote_run(self):
        """状态后端不可用时仍需等待并下载已经开始计费的远端任务。"""
        params = VideoParams(video_subject="AI 办公", video_source="loomloom")
        settings = tm.loomloom.LoomLoomSettings(
            base_url="https://example.test/loom/v1",
            api_token="test-token",
            market_listing_id=tm.loomloom.DEFAULT_VIDEO_MARKET_LISTING_ID,
        )
        request = tm.loomloom.LoomLoomConfirmedVideoRequest(
            settings=settings,
            batch=tm.loomloom.LoomLoomVideoBatch(
                input_rows=(
                    {
                        "scenePrompt": "office worker",
                        "aspectRatio": "9:16",
                        "sceneIndex": "1",
                    },
                )
            ),
            listing_version_id="version-1",
            client_request_id="mpt-video-state-failure",
        )
        backend = MagicMock()
        backend.execute.return_value = tm.loomloom.LoomLoomExecution(
            run_id="paid-run-1",
            transaction_id="transaction-1",
            transaction_status="running",
            listing_version_id="version-1",
        )
        backend.download_video_results.return_value = ("clip.mp4",)
        unavailable_state = MagicMock()
        unavailable_state.patch_task.side_effect = RuntimeError("Redis unavailable")

        with (
            patch.object(tm.sm, "state", unavailable_state),
            patch.object(
                tm.loomloom,
                "LoomLoomVideoBackend",
                return_value=backend,
            ),
            patch.object(tm.time, "sleep") as sleep,
        ):
            result = tm.get_video_materials(
                "loomloom-state-failure",
                params,
                ["office worker"],
                10,
                loomloom_video_request=request,
            )

        self.assertEqual(result, ["clip.mp4"])
        self.assertEqual(
            unavailable_state.patch_task.call_count,
            tm._LOOMLOOM_STATE_WRITE_ATTEMPTS,
        )
        self.assertEqual(
            sleep.call_count,
            tm._LOOMLOOM_STATE_WRITE_ATTEMPTS - 1,
        )
        backend.wait_for_run.assert_called_once_with("paid-run-1")
        backend.download_video_results.assert_called_once()

    def test_mark_task_failed_preserves_a_specific_service_failure(self):
        """服务层已记录具体错误时，编排层不能再用通用错误覆盖它。"""
        state = MemoryState()
        state.update_task(
            "specific-service-failure",
            state=tm.const.TASK_STATE_FAILED,
            progress=40,
            failed_stage="materials",
            error="remote run timed out",
            loomloom_run_id="run-1",
        )

        with patch.object(tm.sm, "state", state):
            result = tm._mark_task_failed(
                "specific-service-failure",
                "materials",
                "failed to prepare video materials",
            )

        self.assertEqual(result["error"], "remote run timed out")
        self.assertEqual(result["loomloom_run_id"], "run-1")

    def test_start_rejects_missing_elevenlabs_key_before_pipeline_steps(self):
        """完整任务缺少 ElevenLabs Key 时必须在任何付费步骤前失败。"""
        params = VideoParams(video_subject="test", bgm_type="elevenlabs")
        state = MemoryState()
        with (
            patch.object(tm.elevenlabs_music, "is_enabled", return_value=False),
            patch.object(tm, "generate_script") as generate_script,
            patch.object(tm, "generate_audio") as generate_audio,
            patch.object(tm.sm, "state", state),
        ):
            result = tm.start("missing-elevenlabs-key", params)

        generate_script.assert_not_called()
        generate_audio.assert_not_called()
        self.assertEqual(result["state"], tm.const.TASK_STATE_FAILED)
        self.assertEqual(result["failed_stage"], "preflight")
        self.assertIn("ElevenLabs", result["error"])

    def test_start_rejects_free_elevenlabs_plan_before_pipeline_steps(self):
        """已确认的免费套餐不能先消耗 LLM、TTS 或素材服务额度。"""
        params = VideoParams(video_subject="test", bgm_type="elevenlabs")
        state = MemoryState()
        with (
            patch.object(tm.elevenlabs_music, "is_enabled", return_value=True),
            patch.object(
                tm.elevenlabs_music,
                "validate_generation_access",
                side_effect=(
                    tm.elevenlabs_music.ElevenLabsPaidPlanRequiredError(
                        "ElevenLabs Music API requires a paid plan"
                    )
                ),
            ) as validate_access,
            patch.object(tm, "generate_script") as generate_script,
            patch.object(tm, "generate_audio") as generate_audio,
            patch.object(tm.sm, "state", state),
        ):
            result = tm.start("free-elevenlabs-plan", params)

        validate_access.assert_called_once_with()
        generate_script.assert_not_called()
        generate_audio.assert_not_called()
        self.assertEqual(result["failed_stage"], "preflight")
        self.assertIn("paid plan", result["error"])

    def test_start_rejects_oversized_elevenlabs_prompt_before_account_check(self):
        """API/CLI 绕过 WebUI 时，超长提示词也必须在昂贵步骤前被拒绝。"""
        params = VideoParams(
            video_subject="test",
            bgm_type="elevenlabs",
            video_music_prompt="x" * 1001,
        )
        state = MemoryState()
        with (
            patch.object(tm.elevenlabs_music, "is_enabled", return_value=True),
            patch.object(
                tm.elevenlabs_music, "validate_generation_access"
            ) as validate_access,
            patch.object(tm, "generate_script") as generate_script,
            patch.object(tm.sm, "state", state),
        ):
            result = tm.start("oversized-elevenlabs-prompt", params)

        validate_access.assert_not_called()
        generate_script.assert_not_called()
        self.assertEqual(result["failed_stage"], "preflight")
        self.assertIn("1000", result["error"])

    def test_generate_terms_uses_script_order_mode_when_enabled(self):
        """
        默认模式不受影响；只有用户显式开启素材按文案顺序匹配时，任务层才
        要求 LLM 生成有序关键词，并适当增加关键词数量以覆盖更多脚本片段。
        """
        params = VideoParams(
            video_subject="城市通勤",
            video_script="",
            match_materials_to_script=True,
        )

        with patch.object(
            tm.llm, "generate_terms", return_value=["city", "train"]
        ) as generate:
            result = tm.generate_terms("task-id", params, "先城市，再地铁")

        self.assertEqual(result, ["city", "train"])
        generate.assert_called_once_with(
            video_subject="城市通勤",
            video_script="先城市，再地铁",
            amount=8,
            match_script_order=True,
        )

    def test_start_stops_before_materials_when_term_provider_fails(self):
        """
        关键词 Provider 失败后，任务必须立即结束，不能继续生成音频或下载素材。

        这里从任务入口覆盖完整的错误传播路径，避免未来只修服务层返回类型，
        却又在任务编排层把空列表转换成其它真值后继续执行外部请求。
        """
        params = VideoParams(
            video_subject="startup story",
            video_script="A short startup story.",
        )
        state = MemoryState()

        with (
            patch.object(
                tm.llm,
                "_generate_response",
                return_value="Error: invalid API key",
            ),
            patch.object(tm, "generate_audio") as generate_audio,
            patch.object(tm, "get_video_materials") as get_video_materials,
            patch.object(tm.sm, "state", state),
        ):
            result = tm.start("term-provider-error", params)

        generate_audio.assert_not_called()
        get_video_materials.assert_not_called()
        failed_task = state.get_task("term-provider-error")
        self.assertEqual(result, failed_task)
        self.assertEqual(failed_task["state"], tm.const.TASK_STATE_FAILED)
        self.assertEqual(failed_task["failed_stage"], "terms")
        self.assertTrue(failed_task["error"])

    def test_generate_audio_uses_custom_file_inside_task_directory(self):
        task_id = "test-custom-audio-safe"
        task_dir = utils.task_dir(task_id)
        custom_audio_file = os.path.join(task_dir, "custom-audio.mp3")
        with open(custom_audio_file, "wb") as audio:
            audio.write(b"fake audio")

        params = VideoParams(
            video_subject="custom audio",
            video_script="",
            custom_audio_file=custom_audio_file,
            voice_name="test-voice",
        )

        try:
            with (
                patch.object(tm.voice, "tts") as tts,
                patch.object(tm.voice, "get_audio_duration", return_value=7),
            ):
                audio_file, audio_duration, sub_maker = tm.generate_audio(
                    task_id, params, "script"
                )
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)

        self.assertEqual(audio_file, os.path.realpath(custom_audio_file))
        self.assertEqual(audio_duration, 7)
        self.assertIsNone(sub_maker)
        tts.assert_not_called()

    def test_generate_audio_rejects_server_side_custom_file_by_default(self):
        task_id = "test-custom-audio-untrusted-server-side"
        task_dir = utils.task_dir(task_id)
        state = MemoryState()

        with tempfile.NamedTemporaryFile(suffix=".mp3") as server_audio:
            server_audio.write(b"fake audio")
            server_audio.flush()
            params = VideoParams(
                video_subject="custom audio",
                video_script="",
                custom_audio_file=server_audio.name,
                voice_name="test-voice",
            )

            try:
                with (
                    patch.object(tm.voice, "tts") as tts,
                    patch.object(tm.voice, "get_audio_duration") as get_duration,
                    patch.object(tm.sm, "state", state),
                ):
                    audio_file, audio_duration, result_sub_maker = tm.generate_audio(
                        task_id, params, "script"
                    )
            finally:
                shutil.rmtree(task_dir, ignore_errors=True)

        self.assertIsNone(audio_file)
        self.assertIsNone(audio_duration)
        self.assertIsNone(result_sub_maker)
        tts.assert_not_called()
        get_duration.assert_not_called()
        failed_task = state.get_task(task_id)
        self.assertEqual(failed_task["failed_stage"], "audio")
        self.assertIn("current task directory", failed_task["error"])

    def test_external_custom_audio_error_does_not_reveal_file_existence(self):
        task_id = "test-custom-audio-existence-oracle"
        task_dir = utils.task_dir(task_id)

        with tempfile.NamedTemporaryFile(suffix=".mp3") as server_audio:
            external_paths = [server_audio.name, f"{server_audio.name}.missing"]
            errors = []
            try:
                for external_path in external_paths:
                    with self.assertRaises(ValueError) as raised:
                        tm.resolve_custom_audio_file(task_id, external_path)
                    errors.append(str(raised.exception))
            finally:
                shutil.rmtree(task_dir, ignore_errors=True)

        self.assertEqual(errors[0], errors[1])
        self.assertIn("current task directory", errors[0])

    def test_generate_audio_accepts_server_side_custom_file_for_trusted_cli(self):
        task_id = "test-custom-audio-server-side"
        task_dir = utils.task_dir(task_id)

        with tempfile.NamedTemporaryFile(suffix=".mp3") as server_audio:
            server_audio.write(b"fake audio")
            server_audio.flush()
            params = VideoParams(
                video_subject="custom audio",
                video_script="",
                custom_audio_file=server_audio.name,
                voice_name="test-voice",
            )

            try:
                with (
                    patch.object(tm.voice, "tts") as tts,
                    patch.object(tm.voice, "get_audio_duration", return_value=6),
                ):
                    audio_file, audio_duration, result_sub_maker = tm.generate_audio(
                        task_id,
                        params,
                        "script",
                        allow_server_file_input=True,
                    )
            finally:
                shutil.rmtree(task_dir, ignore_errors=True)

        self.assertEqual(audio_file, os.path.realpath(server_audio.name))
        self.assertEqual(audio_duration, 6)
        self.assertIsNone(result_sub_maker)
        tts.assert_not_called()

    def test_generate_audio_rejects_missing_custom_file_without_tts(self):
        task_id = "test-custom-audio-missing"
        task_dir = utils.task_dir(task_id)
        missing_audio_file = os.path.join(task_dir, "missing.mp3")
        params = VideoParams(
            video_subject="custom audio",
            video_script="",
            custom_audio_file=missing_audio_file,
            voice_name="test-voice",
        )
        state = MemoryState()

        try:
            with (
                patch.object(tm.voice, "tts") as tts,
                patch.object(tm.sm, "state", state),
            ):
                audio_file, audio_duration, result_sub_maker = tm.generate_audio(
                    task_id, params, "script"
                )
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)

        self.assertIsNone(audio_file)
        self.assertIsNone(audio_duration)
        self.assertIsNone(result_sub_maker)
        tts.assert_not_called()
        failed_task = state.get_task(task_id)
        self.assertEqual(failed_task["failed_stage"], "audio")
        self.assertIn("does not exist", failed_task["error"])

    def test_generate_audio_prefers_file_duration_over_sub_maker(self):
        # Every fixture deliberately makes the file duration and the SubMaker
        # duration ceil to DIFFERENT integers. If someone "simplifies" them to
        # values that share a ceil, this test can no longer tell which source
        # the implementation used - it stops discriminating, silently.
        cases = (
            # The maintainer's own reproduction numbers from the PR discussion.
            (8.4, 7.8375, 9),
            # An exact-integer file duration: proves math.ceil() is really
            # used and rules out int()+1 style code that adds a spurious
            # second. The SubMaker value ceils to 7, so 8 can only come
            # from the file.
            (8.0, 6.2, 8),
            # File duration shorter than the SubMaker value: the only case
            # where this change makes audio_duration smaller than before (the
            # old code returned 8). The contract is "the file wins", not
            # "the larger value wins".
            (5.0, 7.8375, 5),
        )

        for file_duration, sub_maker_duration, expected in cases:
            with self.subTest(file_duration=file_duration):
                task_id = f"test-tts-audio-priority-{uuid4().hex}"
                task_dir = utils.task_dir(task_id)
                audio_path = os.path.join(task_dir, "audio.mp3")
                params = VideoParams(
                    video_subject="tts audio",
                    video_script="",
                    voice_name="test-voice",
                )
                sub_maker = MagicMock()

                def fake_duration(target, _file=file_duration, _sub=sub_maker_duration):
                    # Dispatch on argument type, never on call order: a
                    # sequence side_effect would still pass against an
                    # implementation that measured the SubMaker first, which
                    # is exactly the regression this test exists to catch.
                    return _file if isinstance(target, str) else _sub

                try:
                    with (
                        patch.object(tm.voice, "tts", return_value=sub_maker) as tts,
                        patch.object(
                            tm.voice, "get_audio_duration", side_effect=fake_duration
                        ) as get_duration,
                    ):
                        audio_file, audio_duration, result_sub_maker = tm.generate_audio(
                            task_id, params, "script"
                        )
                finally:
                    shutil.rmtree(task_dir, ignore_errors=True)

                self.assertEqual(audio_file, audio_path)
                self.assertEqual(audio_duration, expected)
                # Asserting the value alone would still pass an
                # implementation returning 9.0; the type assertion pins the
                # other side of the rounding contract, so a refactor cannot
                # drop math.ceil() and pass the float straight through.
                self.assertIsInstance(audio_duration, int)
                self.assertIs(result_sub_maker, sub_maker)
                tts.assert_called_once()
                # When file measurement succeeds the SubMaker must not be
                # measured at all: exactly one call, and that call's argument
                # is the audio file path. Both assertions together are what
                # prove the priority order.
                self.assertEqual(len(get_duration.call_args_list), 1)
                self.assertEqual(get_duration.call_args_list[0].args[0], audio_path)

    def test_generate_audio_falls_back_to_sub_maker_when_file_duration_is_zero(self):
        task_id = "test-tts-audio-fallback"
        task_dir = utils.task_dir(task_id)
        audio_path = os.path.join(task_dir, "audio.mp3")
        params = VideoParams(
            video_subject="tts audio",
            video_script="",
            voice_name="test-voice",
        )
        sub_maker = MagicMock()

        def fake_duration(target):
            # voice.get_audio_duration() returns 0.0 when file measurement
            # fails (missing file or decode error); only then may the
            # SubMaker word-boundary duration be used.
            return 0.0 if isinstance(target, str) else 7.8375

        try:
            with (
                patch.object(tm.voice, "tts", return_value=sub_maker),
                patch.object(
                    tm.voice, "get_audio_duration", side_effect=fake_duration
                ) as get_duration,
            ):
                audio_file, audio_duration, result_sub_maker = tm.generate_audio(
                    task_id, params, "script"
                )
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)

        self.assertEqual(audio_file, audio_path)
        self.assertEqual(audio_duration, 8)
        self.assertIsInstance(audio_duration, int)
        self.assertIs(result_sub_maker, sub_maker)
        self.assertEqual(len(get_duration.call_args_list), 2)
        self.assertEqual(get_duration.call_args_list[0].args[0], audio_path)
        self.assertIs(get_duration.call_args_list[1].args[0], sub_maker)

    def test_generate_audio_fails_when_file_and_sub_maker_durations_are_zero(self):
        # This change replaces the source of audio_duration, so the
        # pre-existing zero-duration guard must be proven to still fire
        # rather than be bypassed by the new file-measurement branch.
        task_id = "test-tts-audio-zero-duration"
        task_dir = utils.task_dir(task_id)
        params = VideoParams(
            video_subject="tts audio",
            video_script="",
            voice_name="test-voice",
        )
        sub_maker = MagicMock()

        try:
            with (
                patch.object(tm.voice, "tts", return_value=sub_maker),
                patch.object(tm.voice, "get_audio_duration", return_value=0.0),
                patch.object(tm, "_mark_task_failed") as mark_task_failed,
            ):
                audio_file, audio_duration, result_sub_maker = tm.generate_audio(
                    task_id, params, "script"
                )
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)

        self.assertIsNone(audio_file)
        self.assertIsNone(audio_duration)
        self.assertIsNone(result_sub_maker)
        mark_task_failed.assert_called_once_with(
            task_id, "audio", "generated audio duration is zero"
        )

    def test_generate_subtitle_uses_whisper_for_custom_audio_without_sub_maker(self):
        """
        自定义音频不会经过 TTS，所以没有 sub_maker。
        Whisper 可以直接从音频文件转写，此时不能被 sub_maker 为空的保护逻辑提前跳过。
        """
        task_id = "test-custom-audio-whisper-subtitle"
        task_dir = utils.task_dir(task_id)
        audio_file = os.path.join(task_dir, "custom-audio.mp3")
        Path(audio_file).write_bytes(b"fake audio")
        params = VideoParams(
            video_subject="custom audio",
            video_script="Hello world.",
            subtitle_enabled=True,
        )

        def fake_whisper_create(audio_file, subtitle_file):
            Path(subtitle_file).write_text(
                "1\n00:00:00,000 --> 00:00:01,000\nHello world.\n\n",
                encoding="utf-8",
            )

        try:
            with (
                patch.object(
                    tm.config,
                    "app",
                    dict(tm.config.app, subtitle_provider="whisper"),
                ),
                patch.object(
                    tm.subtitle, "create", side_effect=fake_whisper_create
                ) as create,
                patch.object(tm.subtitle, "correct") as correct,
            ):
                subtitle_path = tm.generate_subtitle(
                    task_id=task_id,
                    params=params,
                    video_script="Hello world.",
                    sub_maker=None,
                    audio_file=audio_file,
                )
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)

        self.assertTrue(subtitle_path.endswith("subtitle.srt"))
        create.assert_called_once_with(
            audio_file=audio_file, subtitle_file=subtitle_path
        )
        correct.assert_called_once_with(
            subtitle_file=subtitle_path, video_script="Hello world."
        )

    def test_generate_subtitle_skips_edge_provider_without_sub_maker(self):
        """
        Edge 字幕依赖 TTS 返回的 sub_maker 时间轴。
        自定义音频缺少该对象时应继续跳过，避免产生不可信的字幕时间轴。
        """
        task_id = "test-custom-audio-edge-no-submaker"
        task_dir = utils.task_dir(task_id)
        audio_file = os.path.join(task_dir, "custom-audio.mp3")
        Path(audio_file).write_bytes(b"fake audio")
        params = VideoParams(
            video_subject="custom audio",
            video_script="Hello world.",
            subtitle_enabled=True,
        )

        try:
            with (
                patch.object(
                    tm.config,
                    "app",
                    dict(tm.config.app, subtitle_provider="edge"),
                ),
                patch.object(tm.voice, "create_subtitle") as create_subtitle,
                patch.object(tm.subtitle, "create") as whisper_create,
            ):
                subtitle_path = tm.generate_subtitle(
                    task_id=task_id,
                    params=params,
                    video_script="Hello world.",
                    sub_maker=None,
                    audio_file=audio_file,
                )
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)

        self.assertEqual(subtitle_path, "")
        create_subtitle.assert_not_called()
        whisper_create.assert_not_called()

    def test_generate_subtitle_does_not_fallback_to_whisper_when_edge_fails(self):
        """
        Edge 没有生成字幕文件时应保留无字幕结果，不能自动下载 Whisper 模型。

        该场景可能由 TTS 时间轴与原始文案无法匹配触发。自动回退会让未选择
        Whisper 的用户意外下载数 GB 模型，因此必须验证 Whisper 完全不会被调用。
        """
        task_id = "test-edge-subtitle-without-output"
        task_dir = utils.task_dir(task_id)
        params = VideoParams(
            video_subject="edge subtitle",
            video_script="Hello world.",
            subtitle_enabled=True,
        )
        sub_maker = object()

        try:
            with (
                patch.object(
                    tm.config,
                    "app",
                    dict(tm.config.app, subtitle_provider="edge"),
                ),
                patch.object(tm.voice, "create_subtitle") as create_subtitle,
                patch.object(tm.subtitle, "create") as whisper_create,
                patch.object(tm.subtitle, "correct") as whisper_correct,
            ):
                subtitle_path = tm.generate_subtitle(
                    task_id=task_id,
                    params=params,
                    video_script="Hello world.",
                    sub_maker=sub_maker,
                    audio_file=os.path.join(task_dir, "audio.mp3"),
                )
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)

        self.assertEqual(subtitle_path, "")
        create_subtitle.assert_called_once()
        whisper_create.assert_not_called()
        whisper_correct.assert_not_called()

    def test_generate_subtitle_reflows_short_voiceover_subtitles_when_enabled(self):
        """短句口播字幕应在 SRT 生成后重排，不改变配音使用的原始文案。"""
        task_id = "test-edge-subtitle-short-voiceover"
        task_dir = utils.task_dir(task_id)
        params = VideoParams(
            video_subject="edge subtitle",
            video_script="这是一个非常重要的产品介绍",
            subtitle_enabled=True,
            short_voiceover_subtitles=True,
        )
        sub_maker = object()

        def fake_create_subtitle(text, sub_maker, subtitle_file):
            Path(subtitle_file).write_text(
                "1\n"
                "00:00:00,000 --> 00:00:04,000\n"
                f"{text}\n\n",
                encoding="utf-8",
            )

        try:
            with patch.object(
                tm.config,
                "app",
                dict(tm.config.app, subtitle_provider="edge"),
            ), patch.object(
                tm.voice, "create_subtitle", side_effect=fake_create_subtitle
            ) as create_subtitle:
                subtitle_path = tm.generate_subtitle(
                    task_id=task_id,
                    params=params,
                    video_script="这是一个非常重要的产品介绍",
                    sub_maker=sub_maker,
                    audio_file=os.path.join(task_dir, "audio.mp3"),
                )
                items = tm.subtitle.file_to_subtitles(subtitle_path)
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)

        create_subtitle.assert_called_once()
        self.assertEqual(
            [item[2] for item in items],
            ["这是一个非常重要的", "产品介绍"],
        )

    def test_generate_subtitle_routes_generated_fish_audio_to_smart_alignment(self):
        task_id = "test-fish-smart-subtitle"
        task_dir = utils.task_dir(task_id)
        audio_file = os.path.join(task_dir, "audio.mp3")
        Path(audio_file).write_bytes(b"audio")
        params = VideoParams(
            video_subject="fish",
            video_script="确认口播",
            voice_name="fish_audio:voice-id:旁白",
            subtitle_enabled=True,
            short_voiceover_subtitles=True,
        )

        def fake_smart(audio_file, script, subtitle_file, short_subtitles=False):
            Path(subtitle_file).write_text(
                "1\n00:00:00,000 --> 00:00:01,000\n确认口播\n\n",
                encoding="utf-8",
            )
            return MagicMock(
                report=MagicMock(
                    strategy="asr_forced_alignment",
                    elapsed_seconds=0.2,
                    coverage=1.0,
                    cache_hit=False,
                    fallback_reason="",
                )
            )

        try:
            with (
                patch.object(
                    tm.config,
                    "app",
                    dict(tm.config.app, subtitle_provider="edge"),
                ),
                patch.object(
                    tm.config, "subtitle_alignment", {"mode": "smart"}
                ),
                patch.object(
                    tm.subtitle_alignment,
                    "generate_fish_aligned_subtitle",
                    side_effect=fake_smart,
                ) as smart,
                patch.object(tm.voice, "create_subtitle") as legacy,
            ):
                subtitle_path = tm.generate_subtitle(
                    task_id,
                    params,
                    "确认口播",
                    object(),
                    audio_file,
                )
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)

        self.assertTrue(subtitle_path.endswith("subtitle.srt"))
        smart.assert_called_once_with(
            audio_file=audio_file,
            script="确认口播",
            subtitle_file=subtitle_path,
            short_subtitles=True,
        )
        legacy.assert_not_called()

    def test_smart_fish_alignment_routing_boundaries(self):
        fish = VideoParams(
            video_subject="fish",
            voice_name="fish_audio:voice-id:旁白",
            subtitle_enabled=True,
        )
        custom_audio = fish.model_copy(update={"custom_audio_file": "voice.mp3"})
        storyboard = fish.model_copy(update={"storyboard_project": {"shots": []}})
        non_fish = fish.model_copy(update={"voice_name": "zh-CN-XiaoxiaoNeural-Female"})

        with patch.object(tm.config, "subtitle_alignment", {"mode": "smart"}):
            self.assertTrue(tm._should_use_smart_fish_alignment(fish, "edge"))
            self.assertFalse(
                tm._should_use_smart_fish_alignment(custom_audio, "edge")
            )
            self.assertFalse(
                tm._should_use_smart_fish_alignment(storyboard, "edge")
            )
            self.assertFalse(
                tm._should_use_smart_fish_alignment(non_fish, "edge")
            )
            self.assertFalse(tm._should_use_smart_fish_alignment(fish, "whisper"))

        with patch.object(tm.config, "subtitle_alignment", {"mode": "off"}):
            self.assertFalse(tm._should_use_smart_fish_alignment(fish, "edge"))

    def test_generate_audio_prepares_alignment_for_fish_voice(self):
        task_id = "test-fish-alignment-prewarm"
        task_dir = utils.task_dir(task_id)
        params = VideoParams(
            video_subject="fish",
            voice_name="fish_audio:voice-id:旁白",
            voice_rate=1.0,
        )

        try:
            with (
                patch.object(
                    tm.config,
                    "app",
                    dict(tm.config.app, subtitle_provider="edge"),
                ),
                patch.object(tm.subtitle_alignment, "prepare_fish_alignment") as prepare,
                patch.object(tm.voice, "tts", return_value=object()),
                patch.object(tm.voice, "get_audio_duration", return_value=1.0),
            ):
                tm.generate_audio(task_id, params, "确认口播")
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)

        prepare.assert_called_once_with()

    def test_generate_audio_prepares_alignment_before_reusing_fish_preview(self):
        task_id = "test-fish-preview-alignment-prewarm"
        task_dir = utils.task_dir(task_id)
        audio_file = os.path.join(task_dir, "voice-preview.mp3")
        os.makedirs(task_dir, exist_ok=True)
        Path(audio_file).write_bytes(b"audio")
        params = VideoParams(
            video_subject="fish",
            voice_name="fish_audio:voice-id:旁白",
            voice_rate=1.0,
            voice_volume=1.0,
            subtitle_enabled=True,
        )
        preview = {
            "script": "确认口播",
            "voice_name": params.voice_name,
            "voice_rate": 1.0,
            "voice_volume": 1.0,
            "audio_file": audio_file,
            "duration": 1.0,
            "sub_maker": object(),
        }

        try:
            with (
                patch.object(
                    tm.config,
                    "app",
                    dict(tm.config.app, subtitle_provider="edge"),
                ),
                patch.object(
                    tm.subtitle_alignment, "prepare_fish_alignment"
                ) as prepare,
            ):
                result = tm.generate_audio(
                    task_id,
                    params,
                    "确认口播",
                    voice_preview=preview,
                )
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)

        self.assertEqual(result[0], audio_file)
        prepare.assert_called_once_with()

    def test_generate_audio_skips_alignment_preparation_when_ineligible(self):
        task_id = "test-fish-alignment-prewarm-exclusions"
        task_dir = utils.task_dir(task_id)
        base = VideoParams(
            video_subject="fish",
            voice_name="fish_audio:voice-id:旁白",
            voice_rate=1.0,
            subtitle_enabled=True,
        )

        try:
            for subtitle_provider, params in (
                ("whisper", base),
                ("edge", base.model_copy(update={"subtitle_enabled": False})),
            ):
                with (
                    self.subTest(
                        subtitle_provider=subtitle_provider,
                        subtitle_enabled=params.subtitle_enabled,
                    ),
                    patch.object(
                        tm.config,
                        "app",
                        dict(
                            tm.config.app,
                            subtitle_provider=subtitle_provider,
                        ),
                    ),
                    patch.object(
                        tm.subtitle_alignment, "prepare_fish_alignment"
                    ) as prepare,
                    patch.object(tm.voice, "tts", return_value=object()),
                    patch.object(
                        tm.voice, "get_audio_duration", return_value=1.0
                    ),
                ):
                    tm.generate_audio(task_id, params, "确认口播")
                    prepare.assert_not_called()
        finally:
            shutil.rmtree(task_dir, ignore_errors=True)

    def test_start_returns_each_intermediate_result(self):
        """
        API 的 script、terms、audio、subtitle 和 materials 模式共用同一条任务
        流水线。每个提前停止点都要返回对应产物，同时不能误执行后续阶段。
        """
        expected_results = {
            "script": {"script": "generated script"},
            "terms": {
                "script": "generated script",
                "terms": ["coffee", "morning"],
            },
            "audio": {"audio_file": "audio.mp3", "audio_duration": 5},
            "subtitle": {"subtitle_path": "subtitle.srt"},
            "materials": {"materials": ["clip.mp4"]},
        }

        for stop_at, expected in expected_results.items():
            with self.subTest(stop_at=stop_at):
                params = VideoParams(video_subject="Coffee")
                with (
                    patch.object(
                        tm, "generate_script", return_value="generated script"
                    ),
                    patch.object(
                        tm,
                        "generate_terms",
                        return_value=["coffee", "morning"],
                    ),
                    patch.object(tm, "save_script_data"),
                    patch.object(
                        tm,
                        "generate_audio",
                        return_value=("audio.mp3", 5, object()),
                    ),
                    patch.object(
                        tm,
                        "generate_subtitle",
                        return_value="subtitle.srt",
                    ),
                    patch.object(
                        tm,
                        "get_video_materials",
                        return_value=["clip.mp4"],
                    ),
                    patch.object(tm, "generate_final_videos") as generate_final,
                    patch.object(tm.sm.state, "update_task"),
                ):
                    result = tm.start(
                        f"intermediate-{stop_at}", params, stop_at=stop_at
                    )

                self.assertEqual(result, expected)
                generate_final.assert_not_called()

    def test_start_forwards_trusted_server_file_flag_to_audio_stage(self):
        params = VideoParams(video_subject="CLI custom audio")

        with (
            patch.object(tm.utils, "check_ffmpeg_ready", return_value=True),
            patch.object(tm, "generate_script", return_value="generated script"),
            patch.object(tm, "generate_terms", return_value=["audio"]),
            patch.object(tm, "save_script_data"),
            patch.object(
                tm,
                "generate_audio",
                return_value=("audio.mp3", 5, None),
            ) as generate_audio,
            patch.object(tm.sm.state, "update_task"),
        ):
            result = tm.start(
                "trusted-cli-audio",
                params,
                stop_at="audio",
                allow_server_file_input=True,
            )

        self.assertEqual(result, {"audio_file": "audio.mp3", "audio_duration": 5})
        generate_audio.assert_called_once_with(
            "trusted-cli-audio",
            params,
            "generated script",
            voice_preview=None,
            allow_server_file_input=True,
        )

    def test_start_completes_video_without_cross_posting(self):
        """
        完整任务在自动发布未配置时仍应稳定完成，并把所有中间产物写入最终
        状态。这里还覆盖 API 可能传入字符串拼接模式的兼容转换。
        """
        params = VideoParams(video_subject="Coffee")
        params.video_concat_mode = "sequential"

        with (
            patch.object(tm, "generate_script", return_value="generated script"),
            patch.object(tm, "generate_terms", return_value=["coffee"]),
            patch.object(tm, "save_script_data"),
            patch.object(
                tm,
                "generate_audio",
                return_value=("audio.mp3", 5, object()),
            ),
            patch.object(tm, "generate_subtitle", return_value="subtitle.srt"),
            patch.object(
                tm,
                "get_video_materials",
                return_value=["clip.mp4"],
            ),
            patch.object(
                tm,
                "generate_final_videos",
                return_value=(["final.mp4"], ["combined.mp4"], []),
            ),
            patch.object(
                tm.upload_post.upload_post_service,
                "is_configured",
                return_value=False,
            ),
            patch.object(tm.upload_post, "cross_post_video") as cross_post,
            patch.object(tm.sm.state, "update_task") as update_task,
        ):
            result = tm.start("complete-video", params)

        self.assertEqual(result["videos"], ["final.mp4"])
        self.assertEqual(result["combined_videos"], ["combined.mp4"])
        self.assertEqual(result["cross_post_results"], None)
        self.assertEqual(params.video_concat_mode, tm.VideoConcatMode.sequential)
        cross_post.assert_not_called()
        update_task.assert_called_with(
            "complete-video",
            state=tm.const.TASK_STATE_COMPLETE,
            progress=100,
            **result,
        )

    def test_start_marks_pipeline_failures(self):
        """
        音频、素材和最终视频任一关键产物缺失时都必须进入失败状态，不能把
        不完整任务误报为完成。三个场景复用相同 mock，仅替换故障阶段。
        """
        failure_cases = {
            "audio": (
                (None, None, None),
                ["clip.mp4"],
                (["final.mp4"], ["combined.mp4"], []),
            ),
            "materials": (
                ("audio.mp3", 5, object()),
                None,
                (["final.mp4"], ["combined.mp4"], []),
            ),
            "video": (("audio.mp3", 5, object()), ["clip.mp4"], ([], [], [])),
        }

        for stage, failure_results in failure_cases.items():
            with self.subTest(stage=stage):
                audio_result, materials_result, videos_result = failure_results
                params = VideoParams(video_subject="Coffee")
                state = MemoryState()
                with (
                    patch.object(
                        tm, "generate_script", return_value="generated script"
                    ),
                    patch.object(tm, "generate_terms", return_value=["coffee"]),
                    patch.object(tm, "save_script_data"),
                    patch.object(tm, "generate_audio", return_value=audio_result),
                    patch.object(tm, "generate_subtitle", return_value="subtitle.srt"),
                    patch.object(
                        tm,
                        "get_video_materials",
                        return_value=materials_result,
                    ),
                    patch.object(
                        tm,
                        "generate_final_videos",
                        return_value=videos_result,
                    ),
                    patch.object(tm.sm, "state", state),
                ):
                    result = tm.start(f"failed-{stage}", params)

                failed_task = state.get_task(f"failed-{stage}")
                self.assertEqual(result, failed_task)
                self.assertEqual(failed_task["state"], tm.const.TASK_STATE_FAILED)
                self.assertEqual(failed_task["failed_stage"], stage)
                self.assertTrue(failed_task["error"])

    def test_start_records_unexpected_pipeline_exception(self):
        """未预期异常也必须结束任务，并向 API 暴露原始异常类型和信息。"""
        params = VideoParams(video_subject="Coffee")
        state = MemoryState()

        with (
            patch.object(
                tm,
                "generate_script",
                side_effect=RuntimeError("provider connection reset"),
            ),
            patch.object(tm.sm, "state", state),
        ):
            result = tm.start("unexpected-failure", params)

        failed_task = state.get_task("unexpected-failure")
        self.assertEqual(result, failed_task)
        self.assertEqual(failed_task["state"], tm.const.TASK_STATE_FAILED)
        self.assertEqual(failed_task["failed_stage"], "pipeline")
        self.assertEqual(
            failed_task["error"],
            "RuntimeError: provider connection reset",
        )

    def test_start_generates_youtube_metadata_for_each_cross_post(self):
        """
        自动发布到 YouTube 时只生成一次元数据，但要把同一份字段传给每个
        成片，并在任务结果中保留每次上传成功或失败的独立结果。
        """
        params = VideoParams(
            video_subject="Coffee",
            video_language="en",
        )
        metadata = {
            "title": "Morning Coffee",
            "caption": "A better morning.",
            "hashtags": ["coffee", "shorts"],
        }
        service = tm.upload_post.upload_post_service
        state = MemoryState()

        def run_immediately(function, *args):
            future = Future()
            try:
                function(*args)
            except Exception as exc:
                future.set_exception(exc)
            else:
                future.set_result(None)
            return future

        with (
            patch.object(tm, "generate_script", return_value="generated script"),
            patch.object(tm, "generate_terms", return_value=["coffee"]),
            patch.object(tm, "save_script_data"),
            patch.object(
                tm,
                "generate_audio",
                return_value=("audio.mp3", 5, object()),
            ),
            patch.object(tm, "generate_subtitle", return_value="subtitle.srt"),
            patch.object(
                tm,
                "get_video_materials",
                return_value=["clip.mp4"],
            ),
            patch.object(
                tm,
                "generate_final_videos",
                return_value=(
                    ["final-1.mp4", "final-2.mp4"],
                    ["combined-1.mp4", "combined-2.mp4"],
                    [],
                ),
            ),
            patch.object(service, "is_configured", return_value=True),
            patch.object(type(service), "auto_upload", new_callable=PropertyMock, return_value=True),
            patch.object(type(service), "platforms", new_callable=PropertyMock, return_value=["youtube"]),
            patch.object(type(service), "youtube_privacy_status", new_callable=PropertyMock, return_value="unlisted"),
            patch.object(
                tm.llm,
                "generate_social_metadata",
                return_value=metadata,
            ) as generate_metadata,
            patch.object(
                tm.upload_post,
                "cross_post_video",
                side_effect=[
                    {"success": True},
                    {"success": False, "error": "upload failed"},
                ],
            ) as cross_post,
            patch.object(tm.sm, "state", state),
            patch.object(
                tm._cross_post_executor,
                "submit",
                side_effect=run_immediately,
            ),
        ):
            result = tm.start("youtube-cross-post", params)

        generate_metadata.assert_called_once_with(
            video_subject="Coffee",
            video_script="generated script",
            language="en",
            platform="youtube_shorts",
        )
        expected_extra = {
            "youtube_title": "Morning Coffee",
            "youtube_description": "A better morning.",
            "tags": ["coffee", "shorts"],
            "privacyStatus": "unlisted",
            "containsSyntheticMedia": True,
        }
        self.assertEqual(cross_post.call_count, 2)
        for call in cross_post.call_args_list:
            self.assertEqual(call.kwargs["youtube_extra"], expected_extra)
            self.assertEqual(call.kwargs["platforms"], ["youtube"])

        # start() 返回的是视频完成时的稳定快照；后台发布结果通过任务查询获取。
        self.assertEqual(result["cross_post_state"], tm.const.CROSS_POST_STATE_PENDING)
        self.assertIsNone(result["cross_post_results"])
        published_task = state.get_task("youtube-cross-post")
        self.assertEqual(published_task["state"], tm.const.TASK_STATE_COMPLETE)
        self.assertEqual(
            published_task["cross_post_state"], tm.const.CROSS_POST_STATE_FAILED
        )
        self.assertEqual(
            published_task["cross_post_results"],
            [
                {"success": True},
                {"success": False, "error": "upload failed"},
            ],
        )
        self.assertEqual(published_task["cross_post_error"], "upload failed")

    def test_start_returns_before_cross_post_worker_runs(self):
        """视频任务完成时只提交发布工作，不能在生成线程中同步上传。"""
        params = VideoParams(video_subject="Coffee")
        service = tm.upload_post.upload_post_service
        state = MemoryState()
        submitted = []

        def capture_submission(function, *args):
            submitted.append((function, args))
            return MagicMock(spec=Future)

        with (
            patch.object(tm, "generate_script", return_value="generated script"),
            patch.object(tm, "generate_terms", return_value=["coffee"]),
            patch.object(tm, "save_script_data"),
            patch.object(
                tm,
                "generate_audio",
                return_value=("audio.mp3", 5, object()),
            ),
            patch.object(tm, "generate_subtitle", return_value="subtitle.srt"),
            patch.object(tm, "get_video_materials", return_value=["clip.mp4"]),
            patch.object(
                tm,
                "generate_final_videos",
                return_value=(["final.mp4"], ["combined.mp4"], []),
            ),
            patch.object(service, "is_configured", return_value=True),
            patch.object(type(service), "auto_upload", new_callable=PropertyMock, return_value=True),
            patch.object(type(service), "platforms", new_callable=PropertyMock, return_value=["tiktok"]),
            patch.object(type(service), "youtube_privacy_status", new_callable=PropertyMock, return_value="private"),
            patch.object(tm.upload_post, "cross_post_video") as cross_post,
            patch.object(tm.sm, "state", state),
            patch.object(
                tm._cross_post_executor,
                "submit",
                side_effect=capture_submission,
            ) as submit,
        ):
            result = tm.start("deferred-cross-post", params)

        submit.assert_called_once()
        cross_post.assert_not_called()
        self.assertEqual(result["videos"], ["final.mp4"])
        self.assertEqual(result["cross_post_state"], tm.const.CROSS_POST_STATE_PENDING)
        completed_task = state.get_task("deferred-cross-post")
        self.assertEqual(completed_task["state"], tm.const.TASK_STATE_COMPLETE)
        self.assertEqual(completed_task["progress"], 100)

        worker, worker_args = submitted[0]
        with (
            patch.object(tm.sm, "state", state),
            patch.object(
                tm.upload_post,
                "cross_post_video",
                return_value={"success": True, "request_id": "upload-1"},
            ),
        ):
            worker(*worker_args)

        published_task = state.get_task("deferred-cross-post")
        self.assertEqual(published_task["videos"], ["final.mp4"])
        self.assertEqual(
            published_task["cross_post_state"], tm.const.CROSS_POST_STATE_COMPLETE
        )

    def test_cross_post_worker_failure_does_not_change_video_completion(self):
        """发布线程异常只能更新发布状态，不能破坏已完成的视频结果。"""
        state = MemoryState()
        state.update_task(
            "cross-post-worker-failure",
            state=tm.const.TASK_STATE_COMPLETE,
            progress=100,
            videos=["final.mp4"],
            cross_post_state=tm.const.CROSS_POST_STATE_PENDING,
        )

        with (
            patch.object(tm.sm, "state", state),
            patch.object(
                tm.llm,
                "generate_social_metadata",
                side_effect=RuntimeError("metadata provider unavailable"),
            ),
            patch.object(tm.upload_post, "cross_post_video") as cross_post,
        ):
            tm._run_cross_post(
                "cross-post-worker-failure",
                ("final.mp4",),
                "Coffee",
                "A short coffee story.",
                "en",
                ("youtube",),
                "private",
            )

        cross_post.assert_not_called()
        task = state.get_task("cross-post-worker-failure")
        self.assertEqual(task["state"], tm.const.TASK_STATE_COMPLETE)
        self.assertEqual(task["videos"], ["final.mp4"])
        self.assertEqual(task["cross_post_state"], tm.const.CROSS_POST_STATE_FAILED)
        self.assertIn("metadata provider unavailable", task["cross_post_error"])

    def test_start_returns_cross_post_scheduling_failure(self):
        """同步调度失败必须同时体现在任务状态和 start() 返回快照中。"""
        params = VideoParams(video_subject="Coffee")
        service = tm.upload_post.upload_post_service
        state = MemoryState()

        with (
            patch.object(tm, "generate_script", return_value="generated script"),
            patch.object(tm, "generate_terms", return_value=["coffee"]),
            patch.object(tm, "save_script_data"),
            patch.object(
                tm,
                "generate_audio",
                return_value=("audio.mp3", 5, object()),
            ),
            patch.object(tm, "generate_subtitle", return_value="subtitle.srt"),
            patch.object(tm, "get_video_materials", return_value=["clip.mp4"]),
            patch.object(
                tm,
                "generate_final_videos",
                return_value=(["final.mp4"], ["combined.mp4"], []),
            ),
            patch.object(service, "is_configured", return_value=True),
            patch.object(type(service), "auto_upload", new_callable=PropertyMock, return_value=True),
            patch.object(type(service), "platforms", new_callable=PropertyMock, return_value=["tiktok"]),
            patch.object(type(service), "youtube_privacy_status", new_callable=PropertyMock, return_value="private"),
            patch.object(tm.sm, "state", state),
            patch.object(tm._cross_post_slots, "acquire", return_value=False),
            patch.object(tm._cross_post_executor, "submit") as submit,
        ):
            result = tm.start("cross-post-queue-full-result", params)

        submit.assert_not_called()
        self.assertEqual(result["cross_post_state"], tm.const.CROSS_POST_STATE_FAILED)
        self.assertIn("queue is full", result["cross_post_error"])
        persisted_task = state.get_task("cross-post-queue-full-result")
        self.assertEqual(
            persisted_task["cross_post_state"], tm.const.CROSS_POST_STATE_FAILED
        )
        self.assertEqual(
            persisted_task["cross_post_error"],
            result["cross_post_error"],
        )

    def test_cross_post_schedule_failure_is_recorded_separately(self):
        """线程池拒绝新任务时应保留成片，并提供可查询的发布错误。"""
        state = MemoryState()
        slots = MagicMock()
        slots.acquire.return_value = True
        state.update_task(
            "cross-post-schedule-failure",
            state=tm.const.TASK_STATE_COMPLETE,
            progress=100,
            videos=["final.mp4"],
            cross_post_state=tm.const.CROSS_POST_STATE_PENDING,
        )

        with (
            patch.object(tm.sm, "state", state),
            patch.object(tm, "_cross_post_slots", slots),
            patch.object(
                tm._cross_post_executor,
                "submit",
                side_effect=RuntimeError("executor is shutting down"),
            ),
        ):
            scheduling_error = tm._schedule_cross_post(
                task_id="cross-post-schedule-failure",
                video_paths=["final.mp4"],
                params=VideoParams(video_subject="Coffee"),
                video_script="A short coffee story.",
                platforms=["tiktok"],
                youtube_privacy_status="private",
            )

        slots.release.assert_called_once_with()
        self.assertIn("executor is shutting down", scheduling_error)
        task = state.get_task("cross-post-schedule-failure")
        self.assertEqual(task["state"], tm.const.TASK_STATE_COMPLETE)
        self.assertEqual(task["videos"], ["final.mp4"])
        self.assertEqual(task["cross_post_state"], tm.const.CROSS_POST_STATE_FAILED)
        self.assertIn("executor is shutting down", task["cross_post_error"])

    def test_cross_post_worker_always_releases_queue_slot(self):
        """发布工作异常退出时也必须归还容量，避免后续发布永久被拒绝。"""
        slots = MagicMock()
        state = MemoryState()
        state.update_task(
            "task-id",
            state=tm.const.TASK_STATE_COMPLETE,
            progress=100,
            cross_post_state=tm.const.CROSS_POST_STATE_PENDING,
        )

        with (
            patch.object(tm, "_cross_post_slots", slots),
            patch.object(tm.sm, "state", state),
            patch.object(
                tm,
                "_run_cross_post",
                side_effect=RuntimeError("worker crashed"),
            ),
        ):
            tm._run_cross_post_with_slot("task-id")

        slots.release.assert_called_once_with()
        task = state.get_task("task-id")
        self.assertEqual(task["cross_post_state"], tm.const.CROSS_POST_STATE_FAILED)
        self.assertIn("worker crashed", task["cross_post_error"])

    def test_cross_post_state_backend_failure_is_logged_and_skips_upload(self):
        """首次状态写入失败时不能静默退出，也不能继续消耗发布额度。"""
        state = MagicMock()
        state.patch_task.side_effect = RuntimeError("redis unavailable")

        with (
            patch.object(tm.sm, "state", state),
            patch.object(tm.upload_post, "cross_post_video") as cross_post,
            patch.object(tm.logger, "exception") as log_exception,
            patch.object(tm.time, "sleep") as sleep,
        ):
            tm._run_cross_post(
                "state-backend-failure",
                ("final.mp4",),
                "Coffee",
                "A short coffee story.",
                "en",
                ("tiktok",),
                "private",
            )

        cross_post.assert_not_called()
        self.assertEqual(state.patch_task.call_count, 6)
        self.assertEqual(sleep.call_count, 4)
        self.assertEqual(log_exception.call_count, 2)
        self.assertTrue(
            all(
                "redis unavailable" in call.args[0]
                for call in log_exception.call_args_list
            )
        )

    def test_cross_post_state_update_retries_transient_backend_failure(self):
        """状态后端短暂失败一次后应继续发布，并最终保存完成状态。"""

        class FlakyMemoryState(MemoryState):
            def __init__(self):
                super().__init__()
                self.patch_calls = 0

            def patch_task(self, task_id, **kwargs):
                self.patch_calls += 1
                if self.patch_calls == 1:
                    raise RuntimeError("temporary redis outage")
                return super().patch_task(task_id, **kwargs)

        state = FlakyMemoryState()
        state.update_task(
            "transient-state-failure",
            state=tm.const.TASK_STATE_COMPLETE,
            progress=100,
            videos=["final.mp4"],
            cross_post_state=tm.const.CROSS_POST_STATE_PENDING,
        )

        with (
            patch.object(tm.sm, "state", state),
            patch.object(
                tm.upload_post,
                "cross_post_video",
                return_value={"success": True, "request_id": "upload-1"},
            ) as cross_post,
            patch.object(tm.time, "sleep") as sleep,
        ):
            tm._run_cross_post(
                "transient-state-failure",
                ("final.mp4",),
                "Coffee",
                "A short coffee story.",
                "en",
                ("tiktok",),
                "private",
            )

        sleep.assert_called_once_with(tm._CROSS_POST_STATE_RETRY_DELAY_SECONDS)
        cross_post.assert_called_once()
        task = state.get_task("transient-state-failure")
        self.assertEqual(task["cross_post_state"], tm.const.CROSS_POST_STATE_COMPLETE)
        self.assertIsNone(task["cross_post_error"])

    def test_cross_post_generates_caption_for_non_youtube_platforms(self):
        """
        TikTok/Instagram 发布同样要生成一次社交文案，并把 caption 作为所有
        成片共享的发布标题，而不是直接发送原始主题。
        """
        metadata = {
            "title": "Coffee Hook",
            "caption": "Watch this coffee ritual.",
            "hashtags": ["#coffee"],
        }
        state = MemoryState()
        cases = {
            "tiktok-first": (("tiktok", "instagram"), "tiktok"),
            "instagram-first": (("instagram", "tiktok"), "instagram_reels"),
        }

        for case_name, (platforms, expected_platform) in cases.items():
            with self.subTest(case=case_name):
                task_id = f"caption-{case_name}"
                state.update_task(
                    task_id,
                    state=tm.const.TASK_STATE_COMPLETE,
                    progress=100,
                    videos=["final.mp4"],
                    cross_post_state=tm.const.CROSS_POST_STATE_PENDING,
                )
                with (
                    patch.object(tm.sm, "state", state),
                    patch.object(
                        tm.llm,
                        "generate_social_metadata",
                        return_value=metadata,
                    ) as generate_metadata,
                    patch.object(
                        tm.upload_post,
                        "cross_post_video",
                        return_value={"success": True},
                    ) as cross_post,
                ):
                    tm._run_cross_post(
                        task_id,
                        ("final.mp4",),
                        "Coffee",
                        "A short coffee story.",
                        "en",
                        platforms,
                        "private",
                    )

                generate_metadata.assert_called_once_with(
                    video_subject="Coffee",
                    video_script="A short coffee story.",
                    language="en",
                    platform=expected_platform,
                )
                cross_post.assert_called_once()
                call = cross_post.call_args
                self.assertEqual(call.kwargs["title"], "Watch this coffee ritual.")
                self.assertEqual(call.kwargs["platforms"], list(platforms))
                self.assertIsNone(call.kwargs["youtube_extra"])
                task = state.get_task(task_id)
                self.assertEqual(
                    task["cross_post_state"], tm.const.CROSS_POST_STATE_COMPLETE
                )

    def test_cross_post_shares_metadata_between_youtube_fields_and_title(self):
        """YouTube 专属字段与共享发布标题必须来自同一次元数据调用。"""
        metadata = {
            "title": "Morning Coffee",
            "caption": "A better morning.",
            "hashtags": ["#coffee", "#shorts"],
        }
        state = MemoryState()
        state.update_task(
            "shared-youtube-metadata",
            state=tm.const.TASK_STATE_COMPLETE,
            progress=100,
            videos=["final-1.mp4", "final-2.mp4"],
            cross_post_state=tm.const.CROSS_POST_STATE_PENDING,
        )

        with (
            patch.object(tm.sm, "state", state),
            patch.object(
                tm.llm,
                "generate_social_metadata",
                return_value=metadata,
            ) as generate_metadata,
            patch.object(
                tm.upload_post,
                "cross_post_video",
                return_value={"success": True},
            ) as cross_post,
        ):
            tm._run_cross_post(
                "shared-youtube-metadata",
                ("final-1.mp4", "final-2.mp4"),
                "Coffee",
                "A short coffee story.",
                "en",
                ("youtube",),
                "unlisted",
            )

        generate_metadata.assert_called_once_with(
            video_subject="Coffee",
            video_script="A short coffee story.",
            language="en",
            platform="youtube_shorts",
        )
        expected_extra = {
            "youtube_title": "Morning Coffee",
            "youtube_description": "A better morning.",
            "tags": ["#coffee", "#shorts"],
            "privacyStatus": "unlisted",
            "containsSyntheticMedia": True,
        }
        self.assertEqual(cross_post.call_count, 2)
        for call in cross_post.call_args_list:
            self.assertEqual(call.kwargs["title"], "A better morning.")
            self.assertEqual(call.kwargs["youtube_extra"], expected_extra)

    def test_cross_post_empty_metadata_degrades_to_fallback_title(self):
        """元数据缺失或为空时逐级退回，最终保留旧的通用兜底标题。"""
        state = MemoryState()
        cases = {
            "legacy-string": ({}, "", "Check out this video! #shorts #viral"),
            "title-over-subject": (
                {"title": "Fallback Title", "caption": ""},
                "Coffee",
                "Fallback Title",
            ),
        }

        for case_name, (metadata, subject, expected_title) in cases.items():
            with self.subTest(case=case_name):
                task_id = f"fallback-title-{case_name}"
                state.update_task(
                    task_id,
                    state=tm.const.TASK_STATE_COMPLETE,
                    progress=100,
                    videos=["final.mp4"],
                    cross_post_state=tm.const.CROSS_POST_STATE_PENDING,
                )
                with (
                    patch.object(tm.sm, "state", state),
                    patch.object(
                        tm.llm,
                        "generate_social_metadata",
                        return_value=metadata,
                    ) as generate_metadata,
                    patch.object(
                        tm.upload_post,
                        "cross_post_video",
                        return_value={"success": True},
                    ) as cross_post,
                ):
                    tm._run_cross_post(
                        task_id,
                        ("final.mp4",),
                        subject,
                        "",
                        "",
                        ("tiktok",),
                        "private",
                    )

                generate_metadata.assert_called_once()
                cross_post.assert_called_once()
                self.assertEqual(cross_post.call_args.kwargs["title"], expected_title)

    def test_recover_interrupted_cross_posts_preserves_active_future(self):
        """启动恢复只处理遗留状态，当前进程仍持有的发布任务不能被误伤。"""
        state = MemoryState()
        for task_id in (
            "stale-pending",
            "active-processing",
            "inactive-current-owner",
            "remote-processing",
            "already-complete",
        ):
            cross_post_state = {
                "stale-pending": tm.const.CROSS_POST_STATE_PENDING,
                "active-processing": tm.const.CROSS_POST_STATE_PROCESSING,
                "inactive-current-owner": tm.const.CROSS_POST_STATE_PROCESSING,
                "remote-processing": tm.const.CROSS_POST_STATE_PROCESSING,
                "already-complete": tm.const.CROSS_POST_STATE_COMPLETE,
            }[task_id]
            state.update_task(
                task_id,
                state=tm.const.TASK_STATE_COMPLETE,
                progress=100,
                videos=["final.mp4"],
                cross_post_state=cross_post_state,
                cross_post_owner=(
                    "another-host:123:remote"
                    if task_id == "remote-processing"
                    else (
                        tm._cross_post_process_owner
                        if task_id == "inactive-current-owner"
                        else None
                    )
                ),
            )

        active_future = Future()
        tm._register_cross_post_future("active-processing", active_future)
        with patch.object(tm.sm, "state", state):
            recovered = tm.recover_interrupted_cross_posts(page_size=1)

        self.assertEqual(recovered, 2)
        stale_task = state.get_task("stale-pending")
        self.assertEqual(
            stale_task["cross_post_state"], tm.const.CROSS_POST_STATE_FAILED
        )
        self.assertEqual(
            stale_task["cross_post_error"], tm._INTERRUPTED_CROSS_POST_ERROR
        )
        self.assertEqual(
            state.get_task("active-processing")["cross_post_state"],
            tm.const.CROSS_POST_STATE_PROCESSING,
        )
        self.assertEqual(
            state.get_task("inactive-current-owner")["cross_post_state"],
            tm.const.CROSS_POST_STATE_FAILED,
        )
        self.assertEqual(
            state.get_task("remote-processing")["cross_post_state"],
            tm.const.CROSS_POST_STATE_PROCESSING,
        )
        self.assertEqual(
            state.get_task("already-complete")["cross_post_state"],
            tm.const.CROSS_POST_STATE_COMPLETE,
        )
        active_future.set_result(None)

    def test_cross_post_owner_uses_future_registry_for_current_process(self):
        """当前进程无活动 Future 时，同 PID 的新旧 owner 都应视为中断。"""
        stale_owner = f"{tm.socket.gethostname()}:{tm.os.getpid()}:old-instance"

        self.assertFalse(tm._is_cross_post_owner_alive(stale_owner))
        self.assertFalse(tm._is_cross_post_owner_alive(tm._cross_post_process_owner))

    def test_cross_post_owner_detection_handles_process_boundaries(self):
        """所有者探测应覆盖旧记录、其它主机和本机进程异常边界。"""
        hostname = tm.socket.gethostname()

        self.assertFalse(tm._is_cross_post_owner_alive(None))
        self.assertFalse(tm._is_cross_post_owner_alive("invalid-owner"))
        self.assertTrue(tm._is_cross_post_owner_alive("another-host:123:instance"))

        with (
            patch.object(tm.os, "name", "posix"),
            patch.object(tm.os, "kill", side_effect=ProcessLookupError),
        ):
            self.assertFalse(
                tm._is_cross_post_owner_alive(f"{hostname}:987654:dead-instance")
            )
        with (
            patch.object(tm.os, "name", "posix"),
            patch.object(tm.os, "kill", side_effect=PermissionError),
        ):
            self.assertTrue(
                tm._is_cross_post_owner_alive(f"{hostname}:987654:restricted")
            )
        with (
            patch.object(tm.os, "name", "posix"),
            patch.object(tm.os, "kill", side_effect=OSError("inspection failed")),
            patch.object(tm.logger, "warning") as log_warning,
        ):
            self.assertTrue(tm._is_cross_post_owner_alive(f"{hostname}:987654:unknown"))
        self.assertIn("inspection failed", log_warning.call_args.args[0])

        with (
            patch.object(tm.os, "name", "nt"),
            patch.object(tm, "_is_windows_process_alive", return_value=True) as probe,
        ):
            self.assertTrue(tm._is_cross_post_owner_alive(f"{hostname}:987654:windows"))
        probe.assert_called_once_with(987654)

    @unittest.skipUnless(os.name == "nt", "Windows process API test")
    def test_windows_process_probe_is_read_only_and_detects_liveness(self):
        """Windows CI 应真实验证只读进程探测，不允许回退到 os.kill。"""
        self.assertTrue(tm._is_windows_process_alive(os.getpid()))
        self.assertFalse(tm._is_windows_process_alive(2_147_483_647))

    def test_cross_post_terminal_check_converts_active_state_to_failure(self):
        """worker 已结束但状态仍活动时，最终回调必须补写失败终态。"""
        state = MemoryState()
        state.update_task(
            "unfinished-cross-post",
            state=tm.const.TASK_STATE_COMPLETE,
            progress=100,
            videos=["final.mp4"],
            cross_post_state=tm.const.CROSS_POST_STATE_PROCESSING,
        )

        with patch.object(tm.sm, "state", state):
            tm._ensure_cross_post_terminal_state("unfinished-cross-post")

        task = state.get_task("unfinished-cross-post")
        self.assertEqual(task["videos"], ["final.mp4"])
        self.assertEqual(task["cross_post_state"], tm.const.CROSS_POST_STATE_FAILED)
        self.assertIn("without persisting", task["cross_post_error"])

    def test_cross_post_recovery_reports_state_backend_failure(self):
        """启动恢复读取状态失败时应返回 None，允许 WebUI 后续 rerun 重试。"""
        state = MagicMock()
        state.get_all_tasks.side_effect = RuntimeError("redis unavailable")

        with (
            patch.object(tm.sm, "state", state),
            patch.object(tm.logger, "exception") as log_exception,
        ):
            recovered = tm.recover_interrupted_cross_posts()

        self.assertIsNone(recovered)
        self.assertIn("redis unavailable", log_exception.call_args.args[0])

    def test_cancelled_cross_post_future_releases_slot_and_records_failure(self):
        """排队 Future 被取消时也必须释放容量并写入失败终态。"""
        state = MemoryState()
        state.update_task(
            "cancelled-cross-post",
            state=tm.const.TASK_STATE_COMPLETE,
            progress=100,
            cross_post_state=tm.const.CROSS_POST_STATE_PENDING,
        )
        slots = MagicMock()
        future = Future()
        tm._register_cross_post_future("cancelled-cross-post", future)
        self.assertTrue(future.cancel())

        with (
            patch.object(tm.sm, "state", state),
            patch.object(tm, "_cross_post_slots", slots),
        ):
            tm._finalize_cross_post_future("cancelled-cross-post", future)

        slots.release.assert_called_once_with()
        self.assertFalse(tm._is_cross_post_active_in_process("cancelled-cross-post"))
        task = state.get_task("cancelled-cross-post")
        self.assertEqual(task["cross_post_state"], tm.const.CROSS_POST_STATE_FAILED)
        self.assertIn("cancelled", task["cross_post_error"])

    @unittest.skipUnless(
        os.getenv("MPT_TEST_REDIS_HOST"),
        "MPT_TEST_REDIS_HOST not set",
    )
    def test_real_redis_recovers_interrupted_cross_post_state(self):
        """真实 Redis 中的遗留发布状态必须在恢复后保留视频并进入失败终态。"""
        state = RedisState(
            host=os.environ["MPT_TEST_REDIS_HOST"],
            port=int(os.getenv("MPT_TEST_REDIS_PORT", "6379")),
            db=int(os.getenv("MPT_TEST_REDIS_DB", "15")),
        )
        task_id = f"ci-cross-post-recovery-{uuid4()}"
        state.update_task(
            task_id,
            state=tm.const.TASK_STATE_COMPLETE,
            progress=100,
            videos=["final.mp4"],
            cross_post_state=tm.const.CROSS_POST_STATE_PROCESSING,
            cross_post_owner="",
        )

        try:
            with patch.object(tm.sm, "state", state):
                recovered = tm.recover_interrupted_cross_posts(page_size=10)

            self.assertGreaterEqual(recovered, 1)
            task = state.get_task(task_id)
            self.assertEqual(task["videos"], ["final.mp4"])
            self.assertEqual(task["cross_post_state"], tm.const.CROSS_POST_STATE_FAILED)
            self.assertEqual(task["cross_post_error"], tm._INTERRUPTED_CROSS_POST_ERROR)
        finally:
            state.delete_task(task_id)

    def test_cross_post_future_exception_is_observed(self):
        """线程池自身抛出的异常必须进入日志，不能留在无人读取的 Future 中。"""
        future = Future()
        future.set_exception(RuntimeError("executor worker failed"))

        with patch.object(tm.logger, "error") as log_error:
            tm._finalize_cross_post_future("future-failure", future)

        log_error.assert_called_once()
        self.assertIn("executor worker failed", log_error.call_args.args[0])

    def test_cross_post_queue_full_rejects_only_publishing(self):
        """发布队列满载时必须保留成片，并且不能继续向线程池提交任务。"""
        state = MemoryState()
        state.update_task(
            "cross-post-queue-full",
            state=tm.const.TASK_STATE_COMPLETE,
            progress=100,
            videos=["final.mp4"],
            cross_post_state=tm.const.CROSS_POST_STATE_PENDING,
        )

        with (
            patch.object(tm.sm, "state", state),
            patch.object(
                tm._cross_post_slots,
                "acquire",
                return_value=False,
            ),
            patch.object(tm._cross_post_executor, "submit") as submit,
        ):
            scheduling_error = tm._schedule_cross_post(
                task_id="cross-post-queue-full",
                video_paths=["final.mp4"],
                params=VideoParams(video_subject="Coffee"),
                video_script="A short coffee story.",
                platforms=["tiktok"],
                youtube_privacy_status="private",
            )

        submit.assert_not_called()
        self.assertIn("queue is full", scheduling_error)
        task = state.get_task("cross-post-queue-full")
        self.assertEqual(task["state"], tm.const.TASK_STATE_COMPLETE)
        self.assertEqual(task["videos"], ["final.mp4"])
        self.assertEqual(task["cross_post_state"], tm.const.CROSS_POST_STATE_FAILED)
        self.assertIn("queue is full", task["cross_post_error"])

    @unittest.skipUnless(
        RUN_INTEGRATION_TESTS,
        "MPT_RUN_INTEGRATION_TESTS not set",
    )
    def test_task_local_materials(self):
        task_id = "00000000-0000-0000-0000-000000000000"
        video_materials = []
        for i in range(1, 4):
            video_materials.append(
                MaterialInfo(
                    provider="local",
                    url=os.path.join(resources_dir, f"{i}.png"),
                    duration=0,
                )
            )

        params = VideoParams(
            video_subject="金钱的作用",
            video_script="金钱不仅是交换媒介，更是社会资源的分配工具。它能满足基本生存需求，如食物和住房，也能提供教育、医疗等提升生活品质的机会。拥有足够的金钱意味着更多选择权，比如职业自由或创业可能。但金钱的作用也有边界，它无法直接购买幸福、健康或真诚的人际关系。过度追逐财富可能导致价值观扭曲，忽视精神层面的需求。理想的状态是理性看待金钱，将其作为实现目标的工具而非终极目的。",
            video_terms="money importance, wealth and society, financial freedom, money and happiness, role of money",
            video_aspect="9:16",
            video_concat_mode="random",
            video_transition_mode="None",
            video_clip_duration=3,
            video_count=1,
            video_source="local",
            video_materials=video_materials,
            video_language="",
            voice_name="zh-CN-XiaoxiaoNeural-Female",
            voice_volume=1.0,
            voice_rate=1.0,
            bgm_type="random",
            bgm_file="",
            bgm_volume=0.2,
            subtitle_enabled=True,
            subtitle_position="bottom",
            custom_position=70.0,
            font_name="MicrosoftYaHeiBold.ttc",
            text_fore_color="#FFFFFF",
            text_background_color=True,
            font_size=60,
            stroke_color="#000000",
            stroke_width=1.5,
            n_threads=2,
            paragraph_number=1,
        )
        result = tm.start(task_id=task_id, params=params)
        print(result)


    def test_start_stops_in_resumable_alignment_required_state(self):
        task_id = "alignment-required"
        params = VideoParams(
            video_subject="alignment",
            video_script="第一段。\n\n第二段。",
            voice_name="fish_audio:voice-id:旁白",
            video_source="local",
        )
        state = MemoryState()
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_path = os.path.join(temp_dir, "audio.mp3")
            Path(audio_path).write_bytes(b"audio")
            with (
                patch.object(tm.utils, "task_dir", return_value=temp_dir),
                patch.object(tm.utils, "check_ffmpeg_ready", return_value=True),
                patch.object(tm, "generate_script", return_value=params.video_script),
                patch.object(tm, "generate_terms", return_value=[]),
                patch.object(tm, "save_script_data"),
                patch.object(
                    tm, "generate_audio", return_value=(audio_path, 2.0, object())
                ),
                patch.object(
                    tm,
                    "generate_subtitle",
                    return_value=(
                        os.path.join(temp_dir, "subtitle.srt"),
                        _alignment_result(precise=False, reason="asr_timeout"),
                    ),
                ),
                patch.object(tm, "_should_use_smart_fish_alignment", return_value=True),
                patch.object(tm, "get_video_materials") as get_materials,
                patch.object(tm.sm, "state", state),
            ):
                result = tm.start(task_id, params)

            self.assertEqual(result["state"], const.TASK_STATE_ALIGNMENT_REQUIRED)
            self.assertEqual(result["action_required"], "retry_alignment")
            self.assertEqual(result["alignment_failure_reason"], "asr_timeout")
            self.assertEqual(result["progress"], 45)
            get_materials.assert_not_called()
            with patch.object(task_artifacts.utils, "task_dir", return_value=temp_dir):
                checkpoint = task_artifacts.read_pipeline_checkpoint(task_id)
            self.assertEqual(checkpoint["stage"], const.PIPELINE_STAGE_SUBTITLE)
            self.assertEqual(checkpoint["artifacts"]["audio_file"], audio_path)

    def test_explicit_estimated_timeline_opt_in_continues_with_warning(self):
        task_id = "estimated-timeline-opt-in"
        params = VideoParams(
            video_subject="alignment",
            video_script="第一段。\n\n第二段。",
            voice_name="fish_audio:voice-id:旁白",
            video_source="local",
            allow_estimated_timeline=True,
        )
        state = MemoryState()
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_path = os.path.join(temp_dir, "audio.mp3")
            Path(audio_path).write_bytes(b"audio")
            with (
                patch.object(tm.utils, "task_dir", return_value=temp_dir),
                patch.object(tm.utils, "check_ffmpeg_ready", return_value=True),
                patch.object(tm, "generate_script", return_value=params.video_script),
                patch.object(tm, "generate_terms", return_value=[]),
                patch.object(tm, "save_script_data"),
                patch.object(
                    tm, "generate_audio", return_value=(audio_path, 2.0, object())
                ),
                patch.object(
                    tm,
                    "generate_subtitle",
                    return_value=(
                        os.path.join(temp_dir, "subtitle.srt"),
                        _alignment_result(precise=False, reason="low_alignment_coverage"),
                    ),
                ),
                patch.object(tm, "_should_use_smart_fish_alignment", return_value=True),
                patch.object(tm, "get_video_materials", return_value=["clip.mp4"]),
                patch.object(
                    tm,
                    "generate_final_videos",
                    return_value=(["final.mp4"], ["combined.mp4"], []),
                ),
                patch.object(
                    tm.upload_post.upload_post_service,
                    "is_configured",
                    return_value=False,
                ),
                patch.object(tm.sm, "state", state),
            ):
                result = tm.start(task_id, params)

            self.assertEqual(result["videos"], ["final.mp4"])
            self.assertTrue(
                any(
                    item.get("code") == "estimated_timeline"
                    for item in result["warnings"]
                )
            )
            with patch.object(task_artifacts.utils, "task_dir", return_value=temp_dir):
                checkpoint = task_artifacts.read_pipeline_checkpoint(task_id)
            self.assertEqual(checkpoint["artifacts"]["timeline_mode"], "estimated")

    def test_precise_alignment_writes_canonical_timeline_checkpoint(self):
        task_id = "precise-segment-timeline"
        params = VideoParams(
            video_subject="alignment",
            video_script="第一段。\n\n第二段。",
            voice_name="fish_audio:voice-id:旁白",
            video_source="local",
        )
        state = MemoryState()
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_path = os.path.join(temp_dir, "audio.mp3")
            Path(audio_path).write_bytes(b"audio")
            with (
                patch.object(tm.utils, "task_dir", return_value=temp_dir),
                patch.object(tm.utils, "check_ffmpeg_ready", return_value=True),
                patch.object(tm, "generate_script", return_value=params.video_script),
                patch.object(tm, "generate_terms", return_value=[]),
                patch.object(tm, "save_script_data"),
                patch.object(
                    tm, "generate_audio", return_value=(audio_path, 2.0, object())
                ),
                patch.object(
                    tm,
                    "generate_subtitle",
                    return_value=(
                        os.path.join(temp_dir, "subtitle.srt"),
                        _alignment_result(precise=True),
                    ),
                ),
                patch.object(tm, "_should_use_smart_fish_alignment", return_value=True),
                patch.object(tm.sm, "state", state),
            ):
                result = tm.start(task_id, params, stop_at="timeline")

            self.assertEqual(result["timeline_mode"], "precise")
            self.assertTrue(os.path.isfile(result["segment_timeline_path"]))
            with patch.object(task_artifacts.utils, "task_dir", return_value=temp_dir):
                checkpoint = task_artifacts.read_pipeline_checkpoint(task_id)
            self.assertEqual(checkpoint["stage"], const.PIPELINE_STAGE_TIMELINE)

    def test_alignment_resume_reuses_audio_and_subtitle_checkpoint(self):
        task_id = "resume-alignment-only"
        params = VideoParams(
            video_subject="alignment",
            video_script="第一段。\n\n第二段。",
            voice_name="fish_audio:voice-id:旁白",
            video_source="local",
        )
        state = MemoryState()
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_path = os.path.join(temp_dir, "audio.mp3")
            subtitle_path = os.path.join(temp_dir, "subtitle.srt")
            Path(audio_path).write_bytes(b"audio")
            Path(subtitle_path).write_text("subtitle", encoding="utf-8")
            with patch.object(task_artifacts.utils, "task_dir", return_value=temp_dir):
                task_artifacts.write_pipeline_checkpoint(
                    task_id,
                    stage=const.PIPELINE_STAGE_SUBTITLE,
                    artifacts={
                        "video_script": params.video_script,
                        "video_terms": [],
                        "audio_file": audio_path,
                        "audio_duration": 2.0,
                        "sub_maker": None,
                        "subtitle_path": subtitle_path,
                    },
                )
            with (
                patch.object(tm.utils, "task_dir", return_value=temp_dir),
                patch.object(tm.utils, "check_ffmpeg_ready", return_value=True),
                patch.object(tm, "_should_use_smart_fish_alignment", return_value=True),
                patch.object(tm, "generate_audio") as generate_audio,
                patch.object(tm, "generate_subtitle") as generate_subtitle,
                patch.object(
                    tm.subtitle_alignment,
                    "generate_fish_aligned_subtitle",
                    return_value=_alignment_result(precise=True),
                ),
                patch.object(tm.sm, "state", state),
            ):
                result = tm.start(
                    task_id,
                    params,
                    stop_at="timeline",
                    resume_from_checkpoint=True,
                )

            self.assertEqual(result["timeline_mode"], "precise")
            generate_audio.assert_not_called()
            generate_subtitle.assert_not_called()

    def test_matched_local_materials_use_canonical_timeline_composition(self):
        params = VideoParams(
            video_subject="matched local",
            video_source="local",
            match_materials_to_script=True,
            bgm_type="",
        )
        timeline = MagicMock(audio_duration=4.0)
        with (
            patch.object(tm.utils, "task_dir", return_value="task-dir"),
            patch.object(tm.video, "combine_videos_with_timeline") as combine_timeline,
            patch.object(tm.video, "combine_videos") as combine_legacy,
            patch.object(tm.video, "generate_video", return_value=True),
            patch.object(tm, "checkpoint_or_pause"),
            patch.object(tm.sm.state, "patch_task"),
        ):
            tm.generate_final_videos(
                "matched-local",
                params,
                ["one.mp4", "two.mp4"],
                "audio.mp3",
                "subtitle.srt",
                4.0,
                segment_timeline=timeline,
            )

        combine_timeline.assert_called_once()
        self.assertIs(combine_timeline.call_args.kwargs["timeline"], timeline)
        combine_legacy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
