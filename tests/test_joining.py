import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

import av
import numpy as np

from subocr.joining import join_videos, plan_parts, JoinCancelled
from subocr import joining
from subocr.resizing import ffmpeg_executable, probe_video

ROOT = Path(__file__).resolve().parents[1]


class JoiningTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / 'test_artifacts')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def video(self, name, color='red', size='320x180', duration=.4, rate=10, audio=True):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        args = [ffmpeg_executable(), '-hide_banner', '-loglevel', 'error', '-nostdin',
                '-f', 'lavfi', '-i', f'color=c={color}:s={size}:r={rate}:d={duration}']
        if audio:
            args += ['-f', 'lavfi', '-i', f'sine=frequency=440:sample_rate=48000:duration={duration}']
        args += ['-t', str(duration), '-c:v', 'libx264', '-preset', 'ultrafast', '-threads', '1',
                 '-pix_fmt', 'yuv420p', '-c:a', 'aac', str(path)]
        subprocess.run(args, check=True, capture_output=True,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return path

    def digest(self, path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def frame_hashes(self, path):
        with av.open(str(path)) as container:
            return [hashlib.sha256(frame.to_ndarray(format='rgb24').tobytes()).hexdigest()
                    for frame in container.decode(video=0)]

    def test_compatible_files_skip_all_encoding_preserve_rate_and_frames_with_unicode_paths(self):
        one = self.video("Thư mục '一'/1.mp4", 'red', duration=1., rate=24)
        two = self.video("Thư mục '一'/2.mp4", 'blue', duration=1., rate=24)
        expected = self.frame_hashes(one) + self.frame_hashes(two)
        updates = []
        with patch.object(joining, '_normalize', side_effect=AssertionError('Compatible files must not encode')):
            folder, parts = join_videos([two, one], self.root, 320, 180,
                                        progress=lambda *args: updates.append(args))
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0]['method'], 'stream_copy')
        output = folder / parts[0]['file']
        self.assertEqual(self.frame_hashes(output), expected)
        with av.open(str(output)) as container:
            self.assertEqual(container.streams.video[0].average_rate, 24)
            self.assertTrue(container.streams.audio)
        self.assertTrue(any('Ghép nhanh' in update[2] for update in updates))
        self.assertEqual(updates[-1][0], 1000)
        self.assertEqual([u[0] for u in updates], sorted(u[0] for u in updates))

    def test_all_silent_compatible_files_also_skip_encoding(self):
        paths = [self.video('1.mp4', audio=False), self.video('2.mp4', audio=False)]
        with patch.object(joining, '_normalize', side_effect=AssertionError('No audio needed')):
            folder, parts = join_videos(paths, self.root, 320, 180)
        self.assertEqual(parts[0]['method'], 'stream_copy')
        self.assertEqual(parts[0]['output']['audio_codecs'], [])

    def test_audio_mismatch_encodes_only_audio_and_preserves_video_frames(self):
        paths = [self.video('1.mp4', 'red', rate=24, duration=1.),
                 self.video('2.mp4', 'blue', rate=24, duration=1., audio=False)]
        expected = self.frame_hashes(paths[0]) + self.frame_hashes(paths[1])
        with patch.object(joining, '_normalize', wraps=joining._normalize) as normalize:
            folder, parts = join_videos(paths, self.root, 320, 180)
        self.assertTrue(all(call.kwargs['copy_video'] for call in normalize.call_args_list))
        self.assertTrue(all(not call.kwargs['copy_audio'] for call in normalize.call_args_list))
        self.assertEqual(parts[0]['method'], 'video_copy_audio_encode')
        self.assertEqual(self.frame_hashes(folder / parts[0]['file']), expected)

    def test_resize_encodes_only_video_when_audio_is_compatible(self):
        paths = [self.video('1.mp4', 'red'), self.video('2.mp4', 'blue')]
        with patch.object(joining, '_normalize', wraps=joining._normalize) as normalize:
            folder, parts = join_videos(paths, self.root, 400, 200)
        self.assertTrue(all(not call.kwargs['copy_video'] for call in normalize.call_args_list))
        self.assertTrue(all(call.kwargs['copy_audio'] for call in normalize.call_args_list))
        self.assertEqual(parts[0]['method'], 'video_encode_audio_copy')
        self.assertEqual((parts[0]['output']['width'], parts[0]['output']['height']), (400, 200))

    def test_failed_direct_join_falls_back_once_and_keeps_limit_and_order(self):
        paths = [self.video('1.mp4', 'red'), self.video('2.mp4', 'blue')]
        real_concat = joining._concat
        calls = []

        def fail_first(*args):
            calls.append(args)
            if len(calls) == 1:
                raise ValueError('Simulated incompatible container')
            return real_concat(*args)

        with patch.object(joining, '_concat', side_effect=fail_first):
            folder, parts = join_videos(paths, self.root, 320, 180, max_seconds=.85)
        self.assertEqual([p for part in parts for p in part['sources']], [str(p) for p in paths])
        self.assertTrue(all(part['output']['duration'] <= .85 for part in parts))
        self.assertEqual(parts[0]['method'], 'transcode')

    def test_equal_size_with_different_frame_rates_is_not_fast_joined(self):
        paths = [self.video('1.mp4', rate=10), self.video('2.mp4', rate=15)]
        folder, parts = join_videos(paths, self.root, 320, 180)
        self.assertEqual(parts[0]['method'], 'video_encode_audio_copy')
        with av.open(str(folder / parts[0]['file'])) as container:
            self.assertEqual(container.streams.video[0].average_rate, 30)

    def test_display_matrix_rotation_cannot_bypass_size_conversion(self):
        source = self.video('source.mp4')
        rotated = self.root / '1.mp4'
        subprocess.run([ffmpeg_executable(), '-hide_banner', '-loglevel', 'error', '-y',
                        '-display_rotation', '90', '-i', str(source), '-c', 'copy', str(rotated)],
                       check=True, capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        second = self.root / '2.mp4'
        second.write_bytes(rotated.read_bytes())
        profile = joining.stream_profile(rotated)
        self.assertFalse(joining.joining_strategy([profile, profile], 320, 180)['copy_video'])
        folder, parts = join_videos([rotated, second], self.root, 320, 180)
        self.assertEqual(parts[0]['method'], 'video_encode_audio_copy')
        with av.open(str(folder / parts[0]['file'])) as container:
            self.assertEqual(next(container.decode(video=0)).rotation, 0)

    def test_consecutive_greedy_groups_and_long_video_barrier(self):
        self.assertEqual(plan_parts([600, 600, 1201, 300, 1000, 200]), [[0, 1], [2], [3], [4, 5]])
        self.assertEqual(plan_parts([1200, .001, 1199.999]), [[0], [1, 2]])
        self.assertEqual(plan_parts([]), [])
        for values in ([0], [-1], [float('nan')], [float('inf')]):
            with self.assertRaises(ValueError):
                plan_parts(values)

    def test_actual_join_natural_order_custom_size_silent_clip_and_originals(self):
        one = self.video('1.mp4', 'red', '252x108')
        two = self.video('2.mp4', 'green', '162x72', rate=15, audio=False)
        long = self.video('3.mp4', 'blue', '160x120', duration=1.3)
        ten = self.video('10.mp4', 'yellow', '160x120')
        original = {path: self.digest(path) for path in (one, two, long, ten)}
        folder, parts = join_videos([ten, long, two, one, one], self.root, 400, 200, max_seconds=1.1)
        self.assertEqual([Path(source).name for p in parts for source in p['sources']],
                         ['1.mp4', '2.mp4', '3.mp4', '10.mp4'])
        self.assertEqual([len(part['sources']) for part in parts], [2, 1, 1])
        self.assertFalse(parts[0]['kept_original'])
        self.assertEqual((parts[0]['output']['width'], parts[0]['output']['height']), (400, 200))
        self.assertLessEqual(parts[0]['output']['duration'], 1.1)
        merged = folder / parts[0]['file']
        with av.open(str(merged)) as container:
            frames = list(container.decode(video=0))
        self.assertGreater(frames[0].to_ndarray(format='rgb24')[100, 200, 0], 200)
        end = frames[-1].to_ndarray(format='rgb24')[100, 200]
        self.assertGreater(int(end[1]), int(end[0])+60)
        with av.open(str(merged)) as container:
            self.assertEqual(container.streams.audio[0].sample_rate, 48000)
            samples = list(container.decode(audio=0))
        audible = [f.to_ndarray() for f in samples if .05 < float(f.pts*f.time_base) < .3]
        silent = [f.to_ndarray() for f in samples if .55 < float(f.pts*f.time_base) < .7]
        self.assertGreater(float(np.abs(np.concatenate(audible, axis=-1)).mean()), .01)
        self.assertLess(float(np.abs(np.concatenate(silent, axis=-1)).mean()), .001)
        for part, source in zip(parts[1:], (long, ten)):
            self.assertTrue(part['kept_original'])
            self.assertEqual(self.digest(folder / part['file']), original[source])
        for source, digest in original.items():
            self.assertEqual(self.digest(source), digest)
        report = json.loads((folder / 'ket_qua_ghep_video.json').read_text(encoding='utf-8'))
        self.assertTrue(report['complete'])
        self.assertFalse(list(folder.glob('.working_*')))

    def test_real_video_over_twenty_minutes_is_byte_identical(self):
        source = self.video('long.mp4', size='32x32', duration=1201, rate=1, audio=False)
        self.assertGreater(probe_video(source)['duration'], 1200)
        folder, parts = join_videos([source], self.root, 320, 180)
        self.assertEqual(len(parts), 1)
        self.assertTrue(parts[0]['kept_original'])
        self.assertEqual(self.digest(folder / parts[0]['file']), self.digest(source))
        self.assertEqual(parts[0]['output']['width'], 32)

    def test_packet_rounding_never_leaks_over_limit_and_no_inputs_are_lost(self):
        paths = [self.video('1.mp4'), self.video('2.mp4')]
        folder, parts = join_videos(paths, self.root, 320, 180, max_seconds=.8)
        self.assertEqual([source for p in parts for source in p['sources']], [str(p) for p in paths])
        for part in parts:
            self.assertLessEqual(probe_video(folder / part['file'])['duration'], .8)

    def test_cancellation_does_not_publish_a_partial_file(self):
        source = self.video('one.mp4')
        cancel = threading.Event()

        def progress(done, total, text):
            if text.startswith('Xuất'):
                cancel.set()

        with self.assertRaises(JoinCancelled):
            join_videos([source], self.root, 320, 180, cancel, progress)
        folders = list(self.root.glob('Ghep_video_*'))
        self.assertEqual(len(folders), 1)
        report = json.loads((folders[0] / 'ket_qua_ghep_video.json').read_text(encoding='utf-8'))
        self.assertFalse(report['complete'])
        self.assertFalse(report['videos'])
        self.assertFalse(list(folders[0].glob('*.mp4')))
        self.assertFalse(list(folders[0].glob('.working_*')))
        cancel.set()
        with self.assertRaises(JoinCancelled):
            join_videos([source], self.root, 320, 180, cancel)


if __name__ == '__main__':
    unittest.main()
