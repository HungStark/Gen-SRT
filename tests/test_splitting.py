from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import threading
import unittest

import av

from subocr.core import Observation, Settings
from subocr.resizing import ffmpeg_executable
from subocr.splitting import PART_SECONDS, SubtitleCutFinder, export_video_parts, plan_video_cuts
from subocr.transcoding import probe_conversion


class MarkerReader:
    def read(self, image, cfg):
        return Observation('字幕' if image[0, 0, 0] > 100 else '', .99)


class SplitTests(unittest.TestCase):
    def test_30_minute_split_places_the_entire_caption_in_the_next_part(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'input.mp4'
            subprocess.run([ffmpeg_executable(), '-v', 'error', '-f', 'lavfi',
                            '-i', 'color=black:s=64x48:r=5:d=1803', '-f', 'lavfi',
                            '-i', 'anullsrc=channel_layout=mono:sample_rate=8000:d=1803',
                            '-vf', "drawbox=0:0:iw:ih:white:t=fill:enable='gte(t,1798.6)'",
                            '-c:v', 'libx264', '-g', '50', '-c:a', 'aac', str(source)], check=True)
            cfg = Settings((0, 0, 64, 48))
            engine = MarkerReader()
            finder = SubtitleCutFinder(source, cfg, engine, .2, probe_conversion(source), threading.Event())
            self.assertEqual(PART_SECONDS, 1800)
            self.assertEqual(finder.find(1797., 0.), 1797.)

            plan = plan_video_cuts(source, cfg, engine)
            self.assertEqual(len(plan.cuts), 1)
            self.assertAlmostEqual(plan.cuts[0], 1798.6)
            self.assertEqual(list(Path(directory).glob('Cat_video*')), [])
            self.assertTrue(plan.preview_frame(plan.cuts[0])[0, 0, 0] > 100)
            folder, parts = export_video_parts(plan, plan.cuts, directory)
            self.assertEqual([part['file'] for part in parts], ['Phan_001.mp4', 'Phan_002.mp4'])
            self.assertAlmostEqual(parts[0]['end'], 1798.6)
            self.assertEqual(parts[0]['end'], parts[1]['start'])
            self.assertAlmostEqual(parts[1]['end'], 1803.)
            self.assertTrue(source.is_file())
            for part, expected in zip(parts, (False, True)):
                with av.open(str(folder / part['file'])) as container:
                    self.assertEqual(len(container.streams.audio), 1)
                    frames = container.decode(video=0)
                    sample = next(frames)
                    if not expected:
                        for sample in frames:
                            pass
                    self.assertEqual(bool(sample.to_ndarray(format='bgr24')[0, 0, 0] > 100), expected)

            edited = plan.cuts[0] - .2
            folder, parts = export_video_parts(plan, (edited,), directory)
            self.assertEqual(parts[0]['end'], edited)
            with av.open(str(folder / parts[1]['file'])) as container:
                first = next(container.decode(video=0)).to_ndarray(format='bgr24')
                self.assertLess(first[0, 0, 0], 100)


if __name__ == '__main__':
    unittest.main()
