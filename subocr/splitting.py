"""Cut a video at the start of any burned-in caption visible at a planned cut."""
from contextlib import closing
from dataclasses import dataclass, replace
import math
from pathlib import Path
import tempfile
import threading

import av
import numpy as np

from .core import same_caption, same_text, timestamp
from .resizing import ffmpeg_executable, check_cancel, _run_ffmpeg, probe_video
from .transcoding import hdr_filter, probe_conversion
from .video import IntervalReader, Sample, ScanStats, frames_in_range


PART_SECONDS = 30 * 60


def frame_at(path, time, nominal, video_index, cancel):
    with closing(frames_in_range(path, time, time + .001, nominal, cancel, video_index=video_index)) as frames:
        frame = next(frames, None)
    if frame is None:
        raise ValueError(f'Không đọc được khung video tại {timestamp(time)}.')
    return frame[2]


@dataclass(frozen=True)
class SplitPlan:
    path: Path
    info: dict
    duration: float
    offset: float
    nominal: float
    source_version: tuple[int, int]
    cuts: tuple[float, ...]

    def preview_frame(self, time):
        validate_split_source(self.path, self.source_version)
        frame = frame_at(self.path, time, self.nominal, self.info['video_index'], threading.Event())
        turns = round(self.info['rotation'] / 90) % 4
        return np.ascontiguousarray(np.rot90(frame, turns)) if turns else frame


def source_version(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def validate_split_source(path, version):
    if source_version(path) != version:
        raise ValueError('Video nguồn đã thay đổi. Hãy mở lại video và tìm mốc cắt mới.')


class SubtitleCutFinder:
    def __init__(self, path, cfg, engine, nominal, info, cancel):
        self.path, self.roi, self.nominal, self.cancel = path, cfg.roi, nominal, cancel
        self.video_index = info['video_index']
        self.turns = round(info['rotation'] / 90) % 4
        width, height = info['width'], info['height']
        if self.turns % 2:
            width, height = height, width
        x, y, w, h = cfg.roi
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
            raise ValueError('Vùng đọc phụ đề nằm ngoài khung hình video.')
        self.reader = IntervalReader(replace(cfg, roi=(0, 0, w, h)), engine, cancel, ScanStats(),
                                     subtitle_center_x=cfg.subtitle_center_x(width))

    def read(self, time, frame):
        if self.turns:
            frame = np.rot90(frame, self.turns)
        x, y, w, h = self.roi
        return self.reader.read(Sample(time, frame[y:y + h, x:x + w].copy()))

    def at(self, time):
        return self.read(time, frame_at(self.path, time, self.nominal, self.video_index, self.cancel))

    def frames(self, start, end):
        return frames_in_range(self.path, start, end, self.nominal, self.cancel, video_index=self.video_index)

    def find(self, planned, start):
        target = self.at(planned)
        if not target.text:
            if target.uncertain:
                raise ValueError(f'Không đọc rõ phụ đề tại {timestamp(planned)}. Hãy kiểm tra vùng OCR và đọc thử lại.')
            return planned

        target_lines = target.text.splitlines()

        def matches(observation):
            return (same_caption(target, observation) or (observation.uncertain and not observation.text)
                    or any(same_text(text, sample) for text in target_lines for sample in observation.text.splitlines()))

        # Locate the transition in half-second steps, then resolve the exact frame.
        right = planned
        while right > start:
            left = max(start, right - .5)
            if matches(self.at(left)):
                right = left
                continue
            onset = None
            with closing(self.frames(left, math.nextafter(right, math.inf))) as frames:
                for time, _, frame in frames:
                    if matches(self.read(time, frame)):
                        if onset is None:
                            onset = time
                    else:
                        onset = None
            if onset is not None and start < onset <= planned:
                return onset
            break
        raise ValueError(f'Không tìm được đầu phụ đề đang hiện tại {timestamp(planned)} trong phần này.')


def plan_video_cuts(path, cfg, engine, cancel=None, progress=lambda *args: None):
    cancel = cancel if cancel is not None else threading.Event()
    check_cancel(cancel)
    path = Path(path).resolve()
    version = source_version(path)
    info = probe_conversion(path)
    with av.open(str(path)) as container:
        stream = container.streams[info['video_index']]
        first = next(container.decode(stream), None)
        if first is None or first.time is None:
            raise ValueError('Không xác định được mốc thời gian khung đầu video.')
        offset = float(first.time) - (container.start_time or 0) / av.time_base
        if stream.duration and stream.time_base:
            track_start = float(stream.start_time * stream.time_base) if stream.start_time is not None else first.time
            duration = track_start + float(stream.duration * stream.time_base) - first.time
        else:
            duration = info['duration'] - offset
        nominal = 1 / float(stream.average_rate or 25)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Không xác định được thời lượng video.')

    finder = SubtitleCutFinder(path, cfg, engine, nominal, info, cancel)
    cuts = []
    start = 0.
    while start + PART_SECONDS < duration:
        check_cancel(cancel)
        planned = start + PART_SECONDS
        progress(int(planned / duration * 1000), 1000, f'Kiểm tra phụ đề tại {timestamp(planned)}…')
        start = finder.find(planned, start)
        cuts.append(start)
    check_cancel(cancel)
    validate_split_source(path, version)
    return SplitPlan(path, info, duration, offset, nominal, version, tuple(cuts))


def export_video_parts(plan, cuts, parent, cancel=None, progress=lambda *args: None):
    cancel = cancel if cancel is not None else threading.Event()
    check_cancel(cancel)
    path, info, duration, offset = plan.path, plan.info, plan.duration, plan.offset
    validate_split_source(path, plan.source_version)
    boundaries = (0., *cuts, duration)
    if any(not start < end for start, end in zip(boundaries, boundaries[1:])):
        raise ValueError('Các mốc cắt phải tăng dần và nằm trong video.')
    parent = Path(parent).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix='Cat_video_30_phut_', dir=parent))
    output = []
    pixel_format = 'yuv444p' if info['width'] % 2 or info['height'] % 2 else 'yuv420p'
    with tempfile.TemporaryDirectory(prefix='.working_', dir=folder) as temporary:
        for index, (start, end) in enumerate(zip(boundaries, boundaries[1:]), 1):
            check_cancel(cancel)
            validate_split_source(path, plan.source_version)
            message = f'Đang cắt phần {index} · {timestamp(start)} – {timestamp(end)}'
            progress(int(start / duration * 1000), 1000, message)
            name = f'Phan_{index:03d}.mp4'
            staged = Path(temporary) / name
            seek = max(0., start + offset)
            args = [ffmpeg_executable(), '-hide_banner', '-loglevel', 'warning', '-nostdin', '-y', '-noautorotate',
                    '-ss', f'{seek:.6f}', '-i', str(path), '-t', f'{end - start:.6f}',
                    '-map', f'0:{info["video_index"]}', '-map', '0:a?', '-map_chapters', '-1',
                    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', pixel_format,
                    '-fps_mode:v', 'passthrough', '-enc_time_base:v', 'demux', '-c:a', 'aac', '-b:a', '192k']
            if info['transfer'] in (16, 18):
                args += ['-vf', hdr_filter(info, pixel_format), '-color_primaries', 'bt709',
                         '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv']
            args += ['-movflags', '+faststart', '-progress', 'pipe:1', '-nostats', str(staged)]
            _run_ffmpeg(args, folder / 'cut.log', cancel,
                        lambda seconds: progress(min(999, int((start + min(seconds, end - start)) / duration * 1000)),
                                                 1000, message), 'Không cắt được phần video.')
            if probe_video(staged)['duration'] <= 0:
                raise ValueError(f'Phần {index} không có hình video.')
            check_cancel(cancel)
            validate_split_source(path, plan.source_version)
            staged.replace(folder / name)
            output.append(dict(file=name, start=start, end=end))
    return folder, output


def split_video(path, parent, cfg, engine, cancel=None, progress=lambda *args: None):
    plan = plan_video_cuts(path, cfg, engine, cancel, lambda _, total, text: progress(0, total, text))
    return export_video_parts(plan, plan.cuts, parent, cancel, progress)
