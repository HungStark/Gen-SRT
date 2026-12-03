import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest

import av
import numpy as np

from subocr.resizing import ffmpeg_executable
from subocr.transcoding import convert_h265, probe_conversion, TranscodeCancelled

ROOT = Path(__file__).resolve().parents[1]


def make_hevc(path, *, audio='aac', transfer=None, ten_bit=False, vfr=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    args = [ffmpeg_executable(), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
            '-f', 'lavfi', '-i', 'testsrc2=size=160x96:rate=24:duration=0.5']
    if audio:
        args += ['-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=0.5']
    if vfr:
        args += ['-vf', 'setpts=if(lt(N\\,6)\\,N/(24*TB)\\,(6/24+(N-6)/12)/TB)', '-fps_mode', 'passthrough']
    params = 'pools=1:frame-threads=1:log-level=error'
    if transfer:
        params += f':colorprim=9:transfer={transfer}:colormatrix=9'
    args += ['-c:v', 'libx265', '-preset', 'ultrafast',
             '-x265-params', params,
             '-pix_fmt', 'yuv420p10le' if ten_bit or transfer else 'yuv420p']
    if audio:
        args += ['-c:a', audio]
    if transfer:
        args += ['-color_primaries', 'bt2020', '-color_trc', str(transfer), '-colorspace', 'bt2020nc']
    args += [str(path)]
    subprocess.run(args, check=True, capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return path


class TranscodingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT/'test_artifacts')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def packets(self, path):
        with av.open(str(path)) as container:
            return [hashlib.sha256(bytes(packet)).hexdigest() for packet in container.demux(audio=0) if packet.size]

    def times(self, path):
        with av.open(str(path)) as container:
            times = [float(frame.pts*frame.time_base) for frame in container.decode(video=0)]
        return np.array(times)-times[0]

    def test_actual_hevc_to_h264_keeps_geometry_timing_audio_and_source(self):
        source = make_hevc(self.root/"Tập '一'/1.mp4")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        folder, outputs = convert_h265([source], self.root)
        self.assertEqual(len(outputs), 1)
        result = outputs[0]
        target = folder/result['file']
        self.assertEqual(result['output']['codec'], 'h264')
        self.assertEqual((result['output']['width'], result['output']['height']), (160, 96))
        self.assertEqual(result['output']['frames'], 12)
        np.testing.assert_allclose(self.times(source), self.times(target), atol=.001)
        self.assertEqual(self.packets(source), self.packets(target))
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)
        self.assertEqual(result['audio_methods'], ['copy'])
        report = json.loads((folder/'ket_qua_chuyen_H264.json').read_text(encoding='utf-8'))
        self.assertTrue(report['complete'])
        self.assertFalse(list(folder.glob('.working_*')))

    def test_silent_ten_bit_sdr_and_variable_frame_times(self):
        source = make_hevc(self.root/'vfr.mkv', audio=None, ten_bit=True, vfr=True)
        folder, outputs = convert_h265([source], self.root, 'mkv')
        target = folder/outputs[0]['file']
        self.assertFalse(outputs[0]['output']['audio'])
        self.assertFalse(outputs[0]['hdr_to_sdr'])
        np.testing.assert_allclose(self.times(source), self.times(target), atol=.001)

    def test_rotation_is_preserved_without_swapping_or_cropping_pixels(self):
        source = make_hevc(self.root/'base.mp4', audio=None)
        rotated = self.root/'rotated.mp4'
        subprocess.run([ffmpeg_executable(), '-hide_banner', '-loglevel', 'error', '-y',
                        '-display_rotation', '90', '-i', str(source), '-c', 'copy', str(rotated)],
                       check=True, capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        folder, outputs = convert_h265([rotated], self.root)
        self.assertEqual(outputs[0]['input']['rotation'], 90)
        self.assertEqual(outputs[0]['output']['rotation'], 90)
        self.assertEqual((outputs[0]['output']['width'], outputs[0]['output']['height']), (160, 96))

    def test_hdr_pq_and_hlg_are_tonemapped_and_tagged_as_sdr(self):
        for transfer in (16, 18):
            with self.subTest(transfer=transfer):
                source = make_hevc(self.root/f'hdr_{transfer}.mp4', audio=None, transfer=transfer)
                folder, outputs = convert_h265([source], self.root)
                self.assertTrue(outputs[0]['hdr_to_sdr'])
                self.assertEqual(outputs[0]['output']['transfer'], 1)
                self.assertEqual(outputs[0]['output']['primaries'], 1)
                with av.open(str(folder/outputs[0]['file'])) as container:
                    frame = next(container.decode(video=0))
                    self.assertGreater(frame.to_ndarray(format='rgb24').std(), 10)

    def test_mkv_preserves_pcm_audio_and_subtitles_mp4_converts_them(self):
        base = make_hevc(self.root/'base.mkv', audio='pcm_s16le')
        srt = self.root/'sub.srt'
        srt.write_text('1\n00:00:00,000 --> 00:00:00,500\nHello subtitle\n', encoding='utf-8')
        source = self.root/'with_subtitle.mkv'
        subprocess.run([ffmpeg_executable(), '-hide_banner', '-loglevel', 'error', '-y',
                        '-i', str(base), '-i', str(srt), '-map', '0', '-map', '1:0', '-c', 'copy', str(source)],
                       check=True, capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        for extension, audio, subtitle in [('mkv', 'pcm_s16le', 'subrip'), ('mp4', 'aac', 'mov_text')]:
            with self.subTest(format=extension):
                folder, outputs = convert_h265([source], self.root, extension)
                self.assertEqual(outputs[0]['output']['audio'][0]['codec'], audio)
                self.assertIn(outputs[0]['output']['subtitles'][0]['codec'],
                              ('srt', 'subrip') if subtitle == 'subrip' else ('mov_text',))
                if extension == 'mkv':
                    self.assertEqual(self.packets(source), self.packets(folder/outputs[0]['file']))

    def test_duplicate_names_skips_non_hevc_and_leaves_completed_files_on_cancel(self):
        one = make_hevc(self.root/'a'/'1.mp4')
        two = self.root/'b'/'1.mp4'
        two.parent.mkdir()
        shutil.copyfile(one, two)
        folder, outputs = convert_h265([two, one, one], self.root)
        self.assertEqual(len(outputs), 2)
        self.assertEqual(len({o['file'] for o in outputs}), 2)
        h264 = folder/outputs[0]['file']
        mixed_folder, mixed_outputs = convert_h265([one, h264], self.root)
        report = json.loads((mixed_folder/'ket_qua_chuyen_H264.json').read_text(encoding='utf-8'))
        self.assertEqual(len(mixed_outputs), 1)
        self.assertEqual(len(report['skipped']), 1)
        with self.assertRaisesRegex(ValueError, 'Không có video H.265'):
            convert_h265([h264], self.root)
        cancel = threading.Event()

        def progress(done, total, message):
            if message.startswith('Đã tạo'):
                cancel.set()

        before = set(self.root.glob('H265_sang_H264_*'))
        with self.assertRaises(TranscodeCancelled):
            convert_h265([one, two], self.root, cancel=cancel, progress=progress)
        partial_folder = next(iter(set(self.root.glob('H265_sang_H264_*'))-before))
        partial = json.loads((partial_folder/'ket_qua_chuyen_H264.json').read_text(encoding='utf-8'))
        self.assertFalse(partial['complete'])
        self.assertEqual(len(partial['videos']), 1)
        self.assertEqual(len(list(partial_folder.glob('*.mp4'))), 1)
        self.assertFalse(list(partial_folder.glob('.working_*')))

    def test_early_cancellation_does_not_publish_partial_video(self):
        source = make_hevc(self.root/'1.mp4')
        cancel = threading.Event()

        def progress(done, total, message):
            if message.startswith('Chuyển H.265'):
                cancel.set()

        with self.assertRaises(TranscodeCancelled):
            convert_h265([source], self.root, cancel=cancel, progress=progress)
        folder = next(self.root.glob('H265_sang_H264_*'))
        self.assertFalse(list(folder.glob('*.mp4')))
        self.assertFalse(list(folder.glob('.working_*')))


if __name__ == '__main__':
    unittest.main()
