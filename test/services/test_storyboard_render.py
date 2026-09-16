import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from moviepy import VideoFileClip
from app.services.storyboard_render import align_shot_timeline, compose_frame, render_storyboard

class TestStoryboardRender(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
    def tearDown(self):
        self.tmp.cleanup()
    def srt(self, text):
        path = self.root / 'voice.srt'
        path.write_text(text, encoding='utf-8')
        return str(path)
    def test_alignment_crosses_cue_and_keeps_silence(self):
        path = self.srt('1\n00:00:00,200 --> 00:00:01,000\n你好，世界！\n\n2\n00:00:01,200 --> 00:00:02,000\n今天真好。\n')
        result = align_shot_timeline([{'narration':'你好'}, {'narration':'世界！今天真好'}], path, 2.4)
        self.assertAlmostEqual(result[0][1], .6)
        self.assertEqual(result[1][1], 2.4)
        self.assertEqual(result[0][0], 0)
    def test_rejects_mismatched_and_invalid_subtitles(self):
        path = self.srt('1\n00:00:00,000 --> 00:00:01,000\n不同文字\n')
        with self.assertRaisesRegex(ValueError, '字幕.*口播'):
            align_shot_timeline([{'narration':'你好'}], path, 1)
        path = self.srt('1\n00:00:00,000 --> 00:00:02,000\n你好\n')
        with self.assertRaisesRegex(ValueError, '时长'):
            align_shot_timeline([{'narration':'你好'}], path, 1)
    def test_fixed_square_window_and_zoom(self):
        pixels = np.full((1080,1080,3),255,dtype=np.uint8)
        pixels[100:980,100:980] = [255,0,0]
        source = Image.fromarray(pixels)
        start, end = compose_frame(source,0,.05), compose_frame(source,1,.05)
        self.assertEqual(start.shape, (1920,1080,3))
        np.testing.assert_array_equal(start[:420],end[:420])
        np.testing.assert_array_equal(start[1500:],end[1500:])
        self.assertTrue(np.any(start[420:1500] != end[420:1500]))
        np.testing.assert_array_equal(start[420:1500],pixels)
    def test_real_render_two_shots_duration_and_pixels(self):
        paths = []
        for name,color in [('a','red'),('b','blue')]:
            path = self.root / (name+'.png')
            Image.new('RGB',(200,200),color).save(path)
            paths.append(str(path))
        subtitle = self.srt('1\n00:00:00,000 --> 00:00:00,200\n甲\n\n2\n00:00:00,200 --> 00:00:00,400\n乙\n')
        output = str(self.root / 'render.mp4')
        self.assertEqual(render_storyboard([{'narration':'甲'},{'narration':'乙'}],paths,subtitle,.45,output),output)
        with VideoFileClip(output) as clip:
            self.assertEqual(clip.size,[1080,1920])
            self.assertGreaterEqual(clip.duration,.45)
            self.assertLess(clip.duration,.45+1/30+.01)
            self.assertGreater(clip.get_frame(.1)[960,540,0],240)
            self.assertGreater(clip.get_frame(.35)[960,540,2],240)

    def test_encoded_zoom_stays_inside_fixed_window(self):
        pixels = np.full((1080,1080,3),240,dtype=np.uint8)
        pixels[100:980,100:980] = [210,20,20]
        pixels[400:680,400:680] = [20,210,20]
        path = self.root / 'pattern.png'
        Image.fromarray(pixels).save(path)
        subtitle = self.srt('1\n00:00:00,000 --> 00:00:00,600\n测试\n')
        output = str(self.root / 'zoom.mp4')
        render_storyboard([{'narration':'测试'}],[str(path)],subtitle,.6,output)
        with VideoFileClip(output) as clip:
            start, end = clip.get_frame(0), clip.get_frame(.56)
            # Compression may change a few values; background must remain static.
            self.assertLess(np.abs(start[:400].astype(float)-end[:400]).mean(),1.5)
            self.assertLess(np.abs(start[1520:].astype(float)-end[1520:]).mean(),1.5)
            # At x=90 near the square edge, zoom reveals red formerly behind white.
            self.assertGreater(int(start[960,90,1])-int(end[960,90,1]),150)
            self.assertGreater(int(end[960,540,1]),190)

    def test_rejects_overlaps_empty_shots_and_subframe_shots(self):
        path = self.srt('1\n00:00:00,000 --> 00:00:00,600\n甲\n\n2\n00:00:00,500 --> 00:00:01,000\n乙\n')
        with self.assertRaisesRegex(ValueError,'重叠'):
            align_shot_timeline([{'narration':'甲乙'}],path,1)
        with self.assertRaisesRegex(ValueError,'非空口播'):
            align_shot_timeline([{'narration':''}],path,1)
        path = self.srt('1\n00:00:00,000 --> 00:00:00,010\n甲\n\n2\n00:00:00,010 --> 00:00:01,000\n乙\n')
        with self.assertRaisesRegex(ValueError,'不足一帧'):
            render_storyboard([{'narration':'甲'},{'narration':'乙'}],['a','b'],path,1,str(self.root/'bad.mp4'))
        self.assertFalse((self.root/'bad.mp4').exists())

    def test_reflow_preserves_text_time_and_readable_font_width(self):
        from PIL import ImageFont
        from app.services.storyboard_render import reflow_storyboard_subtitles
        narration = '今天我们聊一聊家里的小细节，厨房收拾干净以后，心情也跟着好了；杯子放在顺手的位置，明天早上就不用到处找。'
        path = self.srt('1\n00:00:00,200 --> 00:00:12,000\n'+narration+'\n')
        font_path = str(Path(__file__).resolve().parents[2]/'resource/fonts/MicrosoftYaHeiBold.ttc')
        reflow_storyboard_subtitles(path,font_path,76,3)
        blocks = Path(path).read_text(encoding='utf-8').strip().split('\n\n')
        self.assertGreater(len(blocks),3)
        font = ImageFont.truetype(font_path,76)
        self.assertEqual(''.join(b.splitlines()[2] for b in blocks),narration)
        for block in blocks:
            self.assertLessEqual(font.getlength(block.splitlines()[2])+6,972)
        self.assertIn('00:00:00,200 -->',blocks[0])
        self.assertIn('--> 00:00:12,000',blocks[-1])
        self.assertEqual(align_shot_timeline([{'narration':narration}],path,12),[(0.,12.)])

    def test_reflow_too_short_cue_keeps_original_file(self):
        from app.services.storyboard_render import reflow_storyboard_subtitles
        path = self.srt('1\n00:00:00,000 --> 00:00:00,001\n这是许多需要拆分的文字\n')
        original = Path(path).read_bytes()
        font_path = str(Path(__file__).resolve().parents[2]/'resource/fonts/MicrosoftYaHeiBold.ttc')
        with self.assertRaisesRegex(ValueError,'时长'):
            reflow_storyboard_subtitles(path,font_path,76,3,width=90)
        self.assertEqual(Path(path).read_bytes(),original)
