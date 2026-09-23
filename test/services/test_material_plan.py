import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.services import material_plan


class TestMaterialPlanService(unittest.TestCase):
    def test_specified_shot_count_mode_preserves_cleaned_script_exactly(self):
        script = (
            "第一句介绍产品核心效果。\n第二句补充使用场景。"
            "\\n第三句说明适合的人群。\r\n第四句引导用户继续观看。"
        )

        segments = material_plan.split_script_for_materials(
            script, mode="approx_45", shot_count=3
        )

        self.assertEqual([segment.index for segment in segments], [1, 2, 3])
        cleaned = "第一句介绍产品核心效果。第二句补充使用场景。第三句说明适合的人群。第四句引导用户继续观看。"
        self.assertEqual("".join(segment.text for segment in segments), cleaned)
        self.assertTrue(all(segment.text for segment in segments))
        self.assertTrue(all(segment.title for segment in segments))

    def test_specified_shot_count_prefers_natural_sentence_boundaries(self):
        script = "人物出现。时间变化。地点转换。动作升级。情绪反转。"

        segments = material_plan.split_script_for_materials(
            script, mode="approx_45", shot_count=5
        )

        self.assertEqual([segment.text for segment in segments], [
            "人物出现。",
            "时间变化。",
            "地点转换。",
            "动作升级。",
            "情绪反转。",
        ])

    def test_subtitle_line_mode_uses_short_voiceover_lines(self):
        segments = material_plan.split_script_for_materials(
            "这是一个非常重要的产品介绍，需要让观众一眼看懂。", mode="subtitle_line"
        )

        self.assertGreater(len(segments), 1)
        self.assertTrue(
            all(
                material_plan.count_chinese_chars(segment.text) <= 9
                for segment in segments
            )
        )

    def test_paragraph_mode_uses_non_empty_paragraphs(self):
        segments = material_plan.split_script_for_materials(
            "第一段内容。\n\n第二段内容。\n\n\n第三段内容。", mode="paragraph"
        )

        self.assertEqual([segment.text for segment in segments], ["第一段内容。", "第二段内容。", "第三段内容。"])

    def test_auto_mode_prefers_paragraphs_for_long_structured_script(self):
        script = "\n\n".join([f"第{i}段内容，说明一个独立画面。" for i in range(1, 5)])

        segments = material_plan.split_script_for_materials(script, mode="auto")

        self.assertEqual(len(segments), 4)
        self.assertEqual(segments[0].text, "第1段内容，说明一个独立画面。")

    def test_review_level_marks_long_jobs(self):
        self.assertEqual(material_plan.estimate_material_review_level(8), "normal")
        self.assertEqual(material_plan.estimate_material_review_level(9), "medium")
        self.assertEqual(material_plan.estimate_material_review_level(16), "long")

    def test_default_keyword_keeps_cn_and_en_hint_separate(self):
        segment = material_plan.MaterialSegment(
            index=1,
            text="城市里的人正在赶路。",
            summary="城市里的人正在赶路",
        )

        keyword = material_plan.build_default_keyword(
            segment, style="urban", asset_type="video"
        )

        self.assertEqual(keyword["cn"], "城市里的人正在赶路，城市街景，视频素材")
        self.assertEqual(keyword["en_hint"], "urban video scene")

    def test_default_keyword_combines_pexels_scene_visual_style_and_mood(self):
        segment = material_plan.MaterialSegment(
            index=1,
            text="commuting workers feel stressed",
            summary="commuting workers",
        )

        keyword = material_plan.build_default_keyword(
            segment,
            scene="commute",
            visual_style="handheld",
            mood="anxious",
            asset_type="video",
        )

        self.assertIn("通勤路上", keyword["cn"])
        self.assertIn("手机随拍感", keyword["cn"])
        self.assertIn("焦虑压迫", keyword["cn"])
        self.assertIn("视频素材", keyword["cn"])
        self.assertIn("commuting", keyword["en_hint"])
        self.assertIn("handheld", keyword["en_hint"])
        self.assertIn("anxious", keyword["en_hint"])
        self.assertIn("video", keyword["en_hint"])
        self.assertIn("scene", keyword["en_hint"])

    def test_segment_search_terms_use_defaults_and_per_segment_overrides(self):
        segments = [
            material_plan.MaterialSegment(index=1, text="one", summary="office worker"),
            material_plan.MaterialSegment(index=2, text="two", summary="family dinner"),
        ]

        terms = material_plan.build_segment_search_terms(
            segments,
            scene="office",
            visual_style="documentary",
            mood="professional",
            asset_type="image",
            overrides={2: "custom family kitchen photo"},
        )

        self.assertEqual(len(terms), 2)
        self.assertIn("office worker", terms[0])
        self.assertIn("office worker laptop desk", terms[0])
        self.assertIn("documentary realistic", terms[0])
        self.assertIn("professional trustworthy", terms[0])
        self.assertIn("photo", terms[0])
        self.assertEqual(terms[1], "custom family kitchen photo")

    def test_chinese_segment_search_terms_add_segment_specific_english_hints(self):
        segments = [
            material_plan.MaterialSegment(
                index=1,
                text="如果你觉得很不开心，我建议你一定要听完。",
                summary="如果你觉得很不开心",
            ),
            material_plan.MaterialSegment(
                index=2,
                text="也值得认真听一听。这位百岁老人看透人生后的通透。",
                summary="百岁老人看透人生",
            ),
            material_plan.MaterialSegment(
                index=3,
                text="与他人毫无关系。我们争不过岁月，也追不上时间。",
                summary="争不过岁月追不上时间",
            ),
        ]

        terms = material_plan.build_segment_search_terms(
            segments,
            scene="nature",
            visual_style="slow_healing",
            mood="inspiring",
            asset_type="image",
        )

        self.assertEqual(len(set(terms)), 3)
        self.assertIn("unhappy", terms[0])
        self.assertIn("elderly", terms[1])
        self.assertIn("time passing", terms[2])

    def test_collect_custom_search_terms_only_uses_manual_overrides(self):
        segments = [
            material_plan.MaterialSegment(index=1, text="一", summary="一"),
            material_plan.MaterialSegment(index=2, text="二", summary="二"),
        ]

        terms = material_plan.collect_custom_search_terms(
            segments,
            {1: "office worker talking", 2: "   "},
        )

        self.assertEqual(terms, ["office worker talking"])


if __name__ == "__main__":
    unittest.main()
