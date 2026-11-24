from dataclasses import asdict, replace
import copy
from contextlib import nullcontext
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from subocr.core import Cue, Line, Observation, Settings
from subocr.verification import (ReviewCandidate, SubtitleVerifier, risk_reason,
                                 reviews_to_data, validate_reviews, partition_imported, capture_style, validate_style)
from subocr.video import extract, ScanStats


class VerificationTests(unittest.TestCase):
    def test_capture_style_from_selected_real_text_and_compare_different_form(self):
        image = np.full((80, 320, 3), 20, dtype=np.uint8)
        cv2.putText(image, 'HELLO', (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        line = Line('HELLO', .99, (15, 20, 155, 60), accepted=True)
        cfg = Settings((0, 0, 320, 80))
        style = capture_style(image, [line], cfg)
        self.assertEqual(style['samples'], 1)
        self.assertGreater(style['contrast'], 100)
        self.assertGreater(style['red'], 200)
        self.assertGreater(style['stroke'], 0)
        combined = capture_style(image, [line], cfg, style)
        self.assertEqual(combined['samples'], 2)
        verifier = SubtitleVerifier(replace(cfg, subtitle_style=style))
        good = Observation('HELLO', .99, [line])
        verifier.observe(0, image, good)
        bogus_image = np.full((80, 320, 3), 100, dtype=np.uint8)
        bogus = Observation('BOGUS', .99, [Line('BOGUS', .99, (0, 0, 300, 75), accepted=True)])
        verifier.observe(2, bogus_image, bogus)
        reviews = []
        accepted = verifier.partition([Cue(0, 1, 'HELLO', .99), Cue(2, 3, 'BOGUS', .99)], reviews)
        self.assertEqual([cue.text for cue in accepted], ['HELLO'])
        self.assertIn('mẫu hình thức', reviews[0].reason)
        with self.assertRaises(ValueError):
            capture_style(image, [], cfg)
        invalid = dict(style, stroke=float('nan'))
        with self.assertRaises(ValueError):
            validate_style(invalid)

    def test_risky_numbers_and_short_han_are_retained_not_silently_discarded(self):
        for text in ('7', '13', '1 9', '酒', '好', '啊', '你好', 'I'):
            self.assertTrue(risk_reason(text), text)
        self.assertFalse(risk_reason('需要医疗帮助'))
        self.assertFalse(risk_reason('Hello subtitle world.'))
        cues = [Cue(0, .12, '好', .99), Cue(.2, .7, '7', .99), Cue(1, 2, '需要医疗帮助', .99)]
        verifier = SubtitleVerifier(Settings((0, 0, 200, 60)))
        reviews = []
        accepted = verifier.partition(cues, reviews)
        self.assertEqual([cue.text for cue in accepted], ['需要医疗帮助'])
        self.assertEqual([item.cue.text for item in reviews], ['好', '7'])
        self.assertEqual([item.cue.start for item in reviews], [0, .2])
        self.assertEqual(cues[0].text, '好')
        confirmed = replace(cues[0], edited=True)
        self.assertEqual(partition_imported([confirmed], []), [confirmed])
        off = SubtitleVerifier(Settings((0, 0, 200, 60), verify_subtitles=False))
        self.assertEqual(off.partition(cues, []), cues)

    def test_same_high_confidence_background_digit_gets_extra_frames_but_is_not_auto_approved(self):
        cfg = Settings((0, 0, 200, 60))
        image = np.zeros((60, 200, 3), dtype=np.uint8)
        cv2.putText(image, '7', (80, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        observation = Observation('7', .99, [Line('7', .99, (75, 15, 115, 50), accepted=True)])
        def read(*args):
            return observation
        metadata = SimpleNamespace(streams=SimpleNamespace(video=[SimpleNamespace(
            duration=1000, time_base=.001, average_rate=24, width=200, height=60)]))
        counts = []
        for enabled in (False, True):
            stats, reviews = ScanStats(), []
            sequence = [(i/24, 1/24, image) for i in range(24)]
            with patch('subocr.video.av.open', return_value=nullcontext(metadata)), \
                    patch('subocr.video.frames', return_value=iter(sequence)):
                cues = extract('fake', replace(cfg, verify_subtitles=enabled), SimpleNamespace(read=read),
                               threading.Event(), stats=stats, review_candidates=reviews)
            counts.append(stats.ocr_calls)
            if enabled:
                self.assertEqual(cues, [])
                self.assertEqual(len(reviews), 1)
                self.assertGreater(reviews[0].sample_count, 3)
                self.assertTrue(reviews[0].image_jpeg)
                self.assertEqual(validate_reviews(reviews_to_data(reviews), 1)[0].cue.text, '7')
            else:
                self.assertEqual(cues[0].text, '7')
        self.assertGreater(counts[1], counts[0])

    def test_valid_subtitle_is_not_replaced_by_a_suspicious_character(self):
        cues = [Cue(0, 1, '需要医疗帮助', .99), Cue(1, 1.125, '1', .69),
                Cue(1.2, 1.3, '酒', .79), Cue(2, 3, '他根本就不是人', .99)]
        reviews = []
        accepted = partition_imported(cues, reviews)
        self.assertEqual([cue.text for cue in accepted], ['需要医疗帮助', '他根本就不是人'])
        self.assertEqual([review.cue.text for review in reviews], ['1', '酒'])
        self.assertEqual([asdict(cue) for cue in accepted], [asdict(cues[0]), asdict(cues[-1])])

    def test_bad_review_metadata_is_rejected(self):
        rows = reviews_to_data([ReviewCandidate(Cue(.1, .2, '7', .99), 'Cần kiểm tra')])
        self.assertEqual(validate_reviews(rows, 1)[0].cue.text, '7')
        for field, value in [('sample_count', True), ('image_jpeg', 'bad-base64'), ('reason', 123)]:
            broken = copy.deepcopy(rows)
            broken[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_reviews(broken, 1)

    def test_brief_caption_is_kept_for_review_not_lost_and_confirmed_text_is_respected(self):
        cues = [Cue(0, .125, '呼叫总部福', .99), Cue(.2, .45, '呼叫总部', .99),
                Cue(.45, .7, 'A呼叫总部', .98), Cue(1, 2, '这里还有一名幸存者', .99)]
        reviews = []
        accepted = partition_imported(cues, reviews)
        self.assertEqual([cue.text for cue in accepted], ['这里还有一名幸存者'])
        self.assertEqual(len(reviews), 3)
        confirmed = replace(cues[0], edited=True)
        self.assertEqual(partition_imported([confirmed], []), [confirmed])
        rows = reviews_to_data([ReviewCandidate(Cue(.1, .2, '7', .99), 'Cần kiểm tra')])
        for field, value in [('start', -1), ('end', float('nan')), ('text', ''), ('edited', 'true')]:
            broken = copy.deepcopy(rows)
            broken[0]['cue'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_reviews(broken, 1)


if __name__ == '__main__':
    unittest.main()
