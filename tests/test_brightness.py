"""Source-pixel filtering, its actual OCR path and retry behavior."""
from dataclasses import replace
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from subocr.core import OcrEngine, Observation, Settings, prepare_ocr_image
from subocr.video import IntervalReader, Sample, ScanStats


class BrightnessTests(unittest.TestCase):
    def test_disabled_filter_is_unchanged_and_enabled_filter_does_not_mutate_source(self):
        image = np.array([[[20, 20, 20], [160, 160, 160], [200, 200, 200], [255, 255, 255]]], dtype=np.uint8)
        original = image.copy()
        cfg = Settings((0, 0, 4, 1))
        self.assertIs(prepare_ocr_image(image, cfg), image)
        filtered = prepare_ocr_image(image, replace(cfg, brightness_min=200))
        np.testing.assert_array_equal(filtered[0, :2], 0)
        np.testing.assert_array_equal(filtered[0, 2:], image[0, 2:])
        np.testing.assert_array_equal(image, original)
        np.testing.assert_array_equal(prepare_ocr_image(image, replace(cfg, brightness_min=0)), image)

    def test_enabled_brightness_combines_with_rgb_sample_before_ocr(self):
        image = np.array([[[0, 255, 255], [0, 230, 230], [255, 255, 255], [0, 130, 130]]], dtype=np.uint8)
        cfg = Settings((0, 0, 4, 1), color=(255, 255, 0), brightness_min=200)
        output = prepare_ocr_image(image, cfg)
        np.testing.assert_array_equal(output[0, :2], image[0, :2])
        np.testing.assert_array_equal(output[0, 2:], 0)

    def test_detector_and_recognition_only_reread_both_receive_filtered_pixels(self):
        image = np.zeros((130, 180, 3), dtype=np.uint8)
        image[30:65, 20:55] = 150
        image[30:65, 65:150] = 255
        cfg = Settings((0, 0, 180, 130), 'en', brightness_min=200)
        engine = OcrEngine.__new__(OcrEngine)
        seen = []
        def detect(pixels, **kwargs):
            seen.append(pixels.copy())
            return SimpleNamespace(boxes=[[[20, 30], [150, 30], [150, 65], [20, 65]]],
                                   txts=['Hello subtitle world.'], scores=[.99])
        def reread(pixels):
            self.assertFalse(np.any(np.all(pixels == 150, axis=2)))
            return 'Hello subtitle world.', .99
        engine.engine, engine.read_english = detect, reread
        result = engine.read(image, cfg)
        self.assertEqual(result.text, 'Hello subtitle world.')
        self.assertFalse(seen[0][30:65, 20:55].any())
        self.assertTrue(image[30:65, 20:55].any())

    def test_uncertain_retry_cannot_reintroduce_excluded_strokes(self):
        image = np.full((32, 64, 3), 150, dtype=np.uint8)
        image[8:24, 24:56] = 255
        for color in (None, (255, 255, 255)):
            with self.subTest(color=color):
                cfg = Settings((0, 0, 64, 32), 'en', brightness_min=200, color=color)
                calls = []
                def read(pixels, settings):
                    calls.append(pixels.copy())
                    return Observation('Hello', .99) if len(calls) == 2 else Observation(uncertain=True)
                engine = SimpleNamespace(read=read)
                reader = IntervalReader(cfg, engine, threading.Event(), ScanStats())
                # A worst-case enhancer would brighten every originally rejected pixel.
                with patch('subocr.video.cv2.detailEnhance', side_effect=lambda *a, **k: np.full_like(image, 255)):
                    result = reader.read(Sample(0, image))
                self.assertEqual(result.text, 'Hello')
                self.assertFalse(calls[1][:, :24].any())
                np.testing.assert_array_equal(image[:, :24], 150)


if __name__ == '__main__':
    unittest.main()
