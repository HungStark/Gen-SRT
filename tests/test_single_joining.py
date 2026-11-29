import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import av

import test_joining
from subocr import joining
from subocr.joining import join_single_video, JoinCancelled

ROOT = Path(__file__).resolve().parents[1]


class SingleJoiningTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / 'test_artifacts')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def video(self, *args, **kwargs):
        return test_joining.JoiningTests.video(self, *args, **kwargs)

    def frames(self, path):
        return test_joining.JoiningTests.frame_hashes(self, path)

    def test_one_file_natural_part_order_unicode_paths_and_no_reencoding(self):
        one = self.video("Thư mục '一'/phan1.mp4", 'red', duration=1., rate=24)
        two = self.video("Thư mục '一'/phan2.mp4", 'green', duration=1., rate=24)
        ten = self.video("Thư mục '一'/phan10.mp4", 'blue', duration=1., rate=24)
        expected = self.frames(one)+self.frames(two)+self.frames(ten)
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (one, two, ten)}
        with patch.object(joining, '_normalize', side_effect=AssertionError('Fast join cannot reencode')):
            folder, outputs = join_single_video([ten, two, one, one], self.root)
        self.assertEqual(len(outputs), 1)
        self.assertEqual([Path(p).name for p in outputs[0]['sources']], ['phan1.mp4', 'phan2.mp4', 'phan10.mp4'])
        self.assertEqual(outputs[0]['method'], 'stream_copy')
        self.assertEqual(self.frames(folder / outputs[0]['file']), expected)
        with av.open(str(folder / outputs[0]['file'])) as container:
            self.assertEqual(container.streams.video[0].average_rate, 24)
            self.assertTrue(container.streams.audio)
        for p, digest in before.items():
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), digest)
        report = json.loads((folder / 'ket_qua_ghep_nhanh.json').read_text(encoding='utf-8'))
        self.assertIsNone(report['max_seconds'])
        self.assertTrue(report['complete'])
        self.assertNotIn('libx264', (folder / 'join.log').read_text(encoding='utf-8'))
        self.assertEqual(len(list(folder.glob('*.mp4'))), 1)

    def test_actual_output_longer_than_twenty_minutes_stays_one_file(self):
        one = self.video('phan1.mp4', duration=1201, size='32x32', rate=1, audio=False)
        two = self.video('phan2.mp4', duration=2, size='32x32', rate=1, audio=False)
        folder, outputs = join_single_video([two, one], self.root)
        self.assertEqual(len(outputs), 1)
        self.assertGreater(outputs[0]['output']['duration'], 1200)
        with av.open(str(folder / outputs[0]['file'])) as container:
            self.assertEqual(container.streams.video[0].frames, 1203)
            self.assertFalse(container.streams.audio)

    def test_size_mismatch_does_not_create_output_or_silently_resize(self):
        paths = [self.video('phan1.mp4'), self.video('phan2.mp4', size='640x360')]
        with patch.object(joining, '_normalize', side_effect=AssertionError('Cannot silently resize')):
            with self.assertRaisesRegex(ValueError, 'kích thước'):
                join_single_video(paths, self.root)
        self.assertFalse(list(self.root.glob('Ghep_nhanh_*')))

    def test_equal_size_but_incompatible_rate_or_audio_is_rejected(self):
        one = self.video('phan1.mp4', rate=10)
        two = self.video('phan2.mp4', rate=15)
        with self.assertRaisesRegex(ValueError, 'Thông số hình'):
            join_single_video([one, two], self.root)
        two.unlink()
        two = self.video('phan2.mp4', rate=10, audio=False)
        with self.assertRaisesRegex(ValueError, 'âm thanh'):
            join_single_video([one, two], self.root)
        self.assertFalse(list(self.root.glob('Ghep_nhanh_*')))

    def test_failed_join_does_not_publish_or_fall_back_to_encoding(self):
        paths = [self.video('phan1.mp4'), self.video('phan2.mp4')]
        with patch.object(joining, '_concat', side_effect=ValueError('Simulated mux error')), \
                patch.object(joining, '_normalize', side_effect=AssertionError('Cannot silently reencode')):
            with self.assertRaisesRegex(ValueError, 'Simulated'):
                join_single_video(paths, self.root)
        folder = next(self.root.glob('Ghep_nhanh_*'))
        report = json.loads((folder / 'ket_qua_ghep_nhanh.json').read_text(encoding='utf-8'))
        self.assertFalse(report['complete'])
        self.assertFalse(report['videos'])
        self.assertFalse(list(folder.glob('*.mp4')))
        self.assertFalse(list(folder.glob('.working_*')))

    def test_cancellation_and_minimum_input_validation(self):
        with self.assertRaisesRegex(ValueError, 'ít nhất hai'):
            join_single_video([], self.root)
        paths = [self.video('phan1.mp4'), self.video('phan2.mp4')]
        cancel = threading.Event()

        def progress(done, total, message):
            if message.startswith('Đang ghép nhanh'):
                cancel.set()

        with self.assertRaises(JoinCancelled):
            join_single_video(paths, self.root, cancel, progress)
        folder = next(self.root.glob('Ghep_nhanh_*'))
        self.assertFalse(list(folder.glob('*.mp4')))
        self.assertFalse(list(folder.glob('.working_*')))


if __name__ == '__main__':
    unittest.main()
