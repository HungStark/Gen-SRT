from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from subocr.core import Observation, Settings
from subocr.video import Cancelled, ScanStats, extract


class FakeEngine:
    def __init__(self, state, uncertain_at=(), cancel=None):
        self.state, self.uncertain_at, self.cancel = state, set(uncertain_at), cancel
        self.indices = []
        self.retry = None

    def read(self, image, cfg):
        index = int(image[0, 0, 0])
        if self.retry is not None:
            index, self.retry = self.retry, None
        elif index in self.uncertain_at:
            self.retry = index
        self.indices.append(index)
        if self.cancel is not None and len(self.indices) == 3:
            self.cancel.set()
        if index in self.uncertain_at:
            return Observation(uncertain=True)
        value = self.state(index)
        return value if isinstance(value, Observation) else Observation(value, .98)


class AdaptiveTests(unittest.TestCase):
    def scan(self, state, times=None, interval=.5, uncertain_at=(), cancel=None, algorithm='adaptive'):
        times = times if times is not None else [i * .04 for i in range(200)]
        stream = SimpleNamespace(duration=round((times[-1] + .04) * 1000) if times else 0,
                                 time_base=.001, average_rate=25, width=32, height=16)
        metadata = SimpleNamespace(streams=SimpleNamespace(video=[stream]))
        sequence = [(time, .04, np.full((16, 32, 3), index, dtype=np.uint8)) for index, time in enumerate(times)]
        cfg = Settings((0, 0, 32, 16), interval=interval, algorithm=algorithm, verify_subtitles=False)
        stats, event = ScanStats(), cancel if cancel is not None else threading.Event()
        engine = FakeEngine(state, uncertain_at, cancel)
        with patch('subocr.video.av.open', return_value=nullcontext(metadata)), patch('subocr.video.frames', return_value=iter(sequence)):
            cues = extract('fake.mp4', cfg, engine, event, stats=stats)
        return cues, stats, engine

    def test_stable_caption_and_blank_need_few_reads(self):
        for value in ('你好', ''):
            cues, stats, engine = self.scan(lambda index: value)
            self.assertLess(stats.ocr_calls, 20)
            self.assertEqual(stats.refinement_calls, 0)
            self.assertEqual(len(cues), bool(value))
            self.assertTrue(all(count == 1 for count in Counter(engine.indices).values()))
            if cues:
                self.assertAlmostEqual(cues[0].end, 8.)

    def test_captions_hidden_between_equal_five_second_endpoints(self):
        def state(index):
            return '你好' if index < 25 or index >= 75 else '再见'
        cues, stats, engine = self.scan(state)
        self.assertEqual([cue.text for cue in cues], ['你好', '再见', '你好'])
        self.assertLessEqual(abs(cues[0].end - 1.), .10001)
        self.assertLessEqual(abs(cues[1].end - 3.), .10001)
        self.assertLess(stats.ocr_calls, 40)
        self.assertGreater(stats.cache_hits, 0)
        self.assertTrue(all(count == 1 for count in Counter(engine.indices).values()))

    def test_blank_to_text_to_blank_and_repeated_caption(self):
        cues, _, _ = self.scan(lambda i: '你好' if 20 <= i < 55 or 80 <= i < 120 else '')
        self.assertEqual([cue.text for cue in cues], ['你好', '你好'])
        for cue, expected in zip(cues, [(.8, 2.2), (3.2, 4.8)]):
            self.assertLessEqual(abs(cue.start - expected[0]), .10001)
            self.assertLessEqual(abs(cue.end - expected[1]), .10001)

    def test_third_state_at_midpoint_splits_both_halves(self):
        cues, _, _ = self.scan(lambda i: '甲' if i < 4 else ('乙' if i < 8 else '丙'))
        self.assertEqual([cue.text for cue in cues], ['甲', '乙', '丙'])

    def test_single_character_change_in_long_caption_is_kept(self):
        cues, _, _ = self.scan(lambda i: '请所有同学立刻停止军训' if i < 80 else '请所有同学立刻开始军训')
        self.assertEqual(len(cues), 2)

    def test_uncertain_frame_does_not_close_caption(self):
        cues, stats, _ = self.scan(lambda i: '你好', uncertain_at=(13,))
        self.assertEqual(len(cues), 1)
        self.assertTrue(cues[0].review)
        self.assertAlmostEqual(cues[0].end, 8.)
        self.assertEqual(stats.retry_calls, 1)
        self.assertEqual(stats.uncertain_samples, 1)

    def test_offset_crop_uses_original_video_axis_for_reads_and_retries(self):
        stream = SimpleNamespace(duration=1, time_base=.1, average_rate=10, width=96, height=16)
        metadata = SimpleNamespace(streams=SimpleNamespace(video=[stream]))
        frame = np.zeros((16, 96, 3), dtype=np.uint8)
        cfg = Settings((8, 0, 64, 16), centered_subtitles=True, verify_subtitles=False)
        engine = Mock()
        engine.read.side_effect = [Observation(uncertain=True), Observation('你好', .99)]
        with patch('subocr.video.av.open', return_value=nullcontext(metadata)), \
                patch('subocr.video.frames', return_value=iter([(0, .1, frame)])):
            cues = extract('fake.mp4', cfg, engine, threading.Event())
        self.assertEqual([cue.text for cue in cues], ['你好'])
        self.assertEqual(engine.read.call_count, 2)
        for call in engine.read.call_args_list:
            self.assertEqual(call.args[0].shape, (16, 64, 3))
            self.assertEqual(call.kwargs['subtitle_center_x'], 40.)

    def test_range_includes_frame_visible_at_start_and_excludes_end(self):
        stream = SimpleNamespace(duration=6, time_base=.1, average_rate=10, width=32, height=16)
        metadata = SimpleNamespace(streams=SimpleNamespace(video=[stream]))
        sequence = [(index / 10, .1, np.full((16, 32, 3), index, dtype=np.uint8)) for index in range(6)]
        engine = FakeEngine(lambda index: '你好')
        cfg = Settings((0, 0, 32, 16), interval=0, verify_subtitles=False)
        with patch('subocr.video.av.open', return_value=nullcontext(metadata)), \
                patch('subocr.video.frames', return_value=iter(sequence)) as frames:
            cues = extract('fake.mp4', cfg, engine, threading.Event(), time_range=(.15, .4))
        frames.assert_called_once_with('fake.mp4', seek_to=.15)
        self.assertEqual(engine.indices, [1, 2, 3])
        self.assertEqual([(cue.start, cue.end, cue.text) for cue in cues], [(.15, .4, '你好')])

    def test_final_partial_interval_is_checked(self):
        times = [i * .04 for i in range(59)]
        cues, _, _ = self.scan(lambda i: '你好' if i < 55 else '', times)
        self.assertLessEqual(abs(cues[0].end - 2.2), .10001)

    def test_vfr_uses_timestamps_not_index_midpoint(self):
        times = [0, .04, .08, .12, .16, .2, .24, .6, .8, 1.2]
        cues, _, _ = self.scan(lambda i: '你好' if i >= 7 else '', times)
        self.assertEqual(cues[0].start, .6)

    def test_all_frame_mode_and_cancellation(self):
        _, stats, _ = self.scan(lambda i: '你好', interval=0, algorithm='linear')
        self.assertEqual(stats.ocr_calls, stats.decoded_frames)
        with self.assertRaises(Cancelled):
            self.scan(lambda i: '你好', cancel=threading.Event())

    def test_visual_confirmed_ocr_wobble_does_not_split_or_refine(self):
        mask = np.zeros((32, 384), dtype=bool)
        mask[6:26, 8:376:8] = True
        a = 'This film received creative support from Seko Ai'
        b = 'This flm received creative support from Seko Ai'
        cues, stats, _ = self.scan(lambda i: Observation(a if i % 2 else b, .99, visual_mask=mask))
        self.assertEqual(len(cues), 1)
        self.assertGreater(stats.stabilized_reads, 0)
        self.assertEqual(stats.refinement_calls, 0)

    def test_short_dropout_is_joined_but_a_clear_gap_is_kept(self):
        sentence = 'This film received creative support from Seko Ai'
        cues, stats, _ = self.scan(lambda i: sentence if i < 50 or 51 <= i < 120 else '', interval=0)
        self.assertEqual(len(cues), 1)
        self.assertEqual(stats.merged_duplicates, 1)
        self.assertTrue(cues[0].review)
        cues, _, _ = self.scan(lambda i: sentence if i < 50 or 55 <= i < 120 else '', interval=0)
        self.assertEqual(len(cues), 2)


if __name__ == "__main__":
    unittest.main()
