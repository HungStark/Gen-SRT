from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, replace
import math
import threading
from time import perf_counter

import av
import cv2
import numpy as np

from .core import (CueBuilder, Observation, OcrEngine, Settings, same_caption, same_text,
                   coalesce_equal_cues, prepare_ocr_image, ocr_brightness_mask)
from .verification import SubtitleVerifier, risk_reason


class Cancelled(Exception):
    pass


@dataclass
class ScanStats:
    decoded_frames: int = 0
    coarse_samples: int = 0
    ocr_calls: int = 0
    refinement_calls: int = 0
    retry_calls: int = 0
    cache_hits: int = 0
    uncertain_samples: int = 0
    elapsed: float = 0
    stabilized_reads: int = 0
    merged_duplicates: int = 0


@dataclass
class Sample:
    time: float
    image: np.ndarray
    observation: Observation | None = None
    duration: float = 0.


def frames(path, *, seek_to=0., video_index=None):
    """Use presentation timestamps; never infer VFR timestamps from frame index."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0] if video_index is None else container.streams[video_index]
        stream.thread_type = 'AUTO'
        origin = None
        if seek_to > 0:
            first = next(container.decode(stream), None)
            if first is None:
                return
            if first.time is None:
                raise ValueError('Video thiếu timestamp. Hãy chuyển video sang MP4 trước.')
            origin = float(first.time)
            try:
                container.seek(math.floor((origin + seek_to) / stream.time_base), stream=stream)
            except av.FFmpegError:
                yield from frames(path, video_index=video_index)
                return
        last = -1.0
        for frame in container.decode(stream):
            if frame.time is None:
                raise ValueError('Video thiếu timestamp. Hãy chuyển video sang MP4 trước.')
            if origin is None:
                origin = float(frame.time)
            time = float(frame.time) - origin
            if time <= last:
                continue
            duration = float(frame.duration * frame.time_base) if frame.duration else 0
            last = time
            yield time, duration, frame.to_ndarray(format='bgr24')


def frames_in_range(path, start, end, nominal, cancel, *, video_index=None):
    previous = None
    options = {'video_index': video_index} if video_index is not None else {}
    for time, duration, frame in frames(path, seek_to=start, **options):
        if cancel.is_set():
            raise Cancelled()
        if time < start:
            previous = time, duration, frame
            continue
        if previous is not None and time > start:
            yield start, min(time, end) - start, previous[2]
        previous = None
        if time >= end:
            return
        yield time, duration, frame
    if previous is not None:
        time, duration, frame = previous
        duration = duration or nominal
        if time + duration > start:
            yield start, min(time + duration, end) - start, frame


def equivalent(a: Observation, b: Observation, strict=True) -> bool:
    if a.uncertain or b.uncertain:
        return False
    if bool(a.text) != bool(b.text):
        return False
    return same_caption(a, b) if strict else same_text(a.text, b.text)


class IntervalReader:
    """Cache readings within one sampling interval; retry uncertain frames only once."""
    def __init__(self, cfg, engine, cancel, stats, verifier=None, *, subtitle_center_x=None):
        self.cfg, self.engine, self.cancel, self.stats = cfg, engine, cancel, stats
        self.verifier = verifier
        self.ocr_options = {'subtitle_center_x': subtitle_center_x} if subtitle_center_x is not None else {}

    def check_cancel(self):
        if self.cancel.is_set():
            raise Cancelled()

    def read(self, sample: Sample, refine=False):
        self.check_cancel()
        if sample.observation is not None:
            self.stats.cache_hits += 1
            return sample.observation
        self.stats.ocr_calls += 1
        if refine:
            self.stats.refinement_calls += 1
        observation = self.engine.read(sample.image, self.cfg, **self.ocr_options)
        if observation.uncertain:
            self.check_cancel()
            source = prepare_ocr_image(sample.image, self.cfg)
            # A preprocessing variant can recover low-confidence text; blanks are not invented.
            if self.cfg.color is None:
                gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
                enhanced = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(gray)
                enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
            else:
                # Preserve hue for user-selected color filtering.
                enhanced = cv2.detailEnhance(source, sigma_s=10, sigma_r=.15)
            mask = ocr_brightness_mask(sample.image, self.cfg)
            if mask is not None:
                # Enhancement must not bring excluded logo strokes back above the threshold.
                enhanced[~mask] = 0
            self.stats.ocr_calls += 1
            self.stats.retry_calls += 1
            retry = self.engine.read(enhanced, self.cfg, **self.ocr_options)
            if retry.text and not retry.uncertain:
                observation = retry
        sample.observation = observation
        if self.verifier is not None:
            self.verifier.observe(sample.time, sample.image, observation)
        if observation.uncertain:
            self.stats.uncertain_samples += 1
        return observation

    def refine(self, samples: list[Sample]):
        """Split unequal/uncertain brackets, stopping at the requested time precision."""
        times = [sample.time for sample in samples]
        visited = {0, len(samples) - 1}

        def split(left, right):
            self.check_cancel()
            a, b = self.read(samples[left]), self.read(samples[right])
            if right - left <= 1 or times[right] - times[left] <= self.cfg.boundary_precision + 1e-9:
                return
            needs_check = self.cfg.verify_subtitles and (risk_reason(a.text, a.score) or risk_reason(b.text, b.score))
            if equivalent(a, b) and not needs_check:
                return
            center = (times[left] + times[right]) / 2
            middle = min(right - 1, max(left + 1, bisect_left(times, center, left + 1, right)))
            self.read(samples[middle], refine=True)
            visited.add(middle)
            split(left, middle)
            split(middle, right)

        split(0, len(samples) - 1)
        return [samples[index] for index in sorted(visited) if index > 0]


def extract(path, cfg: Settings, engine: OcrEngine, cancel: threading.Event,
            progress=lambda *args: None, stats: ScanStats | None = None, review_candidates=None, *, time_range=None):
    stats = stats if stats is not None else ScanStats()
    started = perf_counter()
    if not math.isfinite(cfg.interval) or cfg.interval < 0:
        raise ValueError('Bước quét phải là số không âm.')
    if not math.isfinite(cfg.boundary_precision) or cfg.boundary_precision <= 0:
        raise ValueError('Độ chính xác thời gian phải lớn hơn 0.')
    if cfg.algorithm not in ('adaptive', 'linear'):
        raise ValueError('Chế độ nhận diện không hợp lệ.')
    if cancel.is_set():
        raise Cancelled()
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError('Tệp không có luồng video.')
        stream = container.streams.video[0]
        total = float(stream.duration * stream.time_base) if stream.duration else (container.duration or 0) / 1e6
        nominal = 1 / float(stream.average_rate or 25)
        x, y, w, h = cfg.roi
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > stream.width or y + h > stream.height:
            raise ValueError('Vùng OCR nằm ngoài khung hình. Hãy chọn lại vùng phụ đề.')
        subtitle_center_x = cfg.subtitle_center_x(stream.width)
    if time_range is None:
        end = math.inf
        source = frames(path)
    else:
        start, end = time_range
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError('Chọn mốc bắt đầu và kết thúc hợp lệ trong video.')
        if total > 0:
            end = min(end, total)
        if start >= end:
            raise ValueError('Mốc bắt đầu đã nằm ngoài video.')
        total = end
        source = frames_in_range(path, start, end, nominal, cancel)
    adaptive = cfg.algorithm == 'adaptive' and cfg.interval > 0
    builder = CueBuilder(cfg.min_duration, strict=adaptive)
    # Only ROI images for the current interval stay in memory.
    verifier = SubtitleVerifier(cfg)
    reviews = review_candidates if review_candidates is not None else []
    reader = IntervalReader(replace(cfg, roi=(0, 0, w, h)), engine, cancel, stats, verifier,
                            subtitle_center_x=subtitle_center_x)
    previous = None
    pending = []
    last_time, last_duration = 0., nominal

    def process(sample):
        nonlocal previous, pending
        observation = reader.read(sample)
        stats.coarse_samples += 1
        if previous is not None:
            old = reader.read(previous)
            if adaptive:
                needs_check = cfg.verify_subtitles and (risk_reason(old.text, old.score) or risk_reason(observation.text, observation.score))
                if not equivalent(old, observation) or needs_check:
                    for point in reader.refine([previous, *pending, sample]):
                        if point is not sample:
                            builder.feed(point.time, reader.read(point))
            elif not equivalent(old, observation, strict=False):
                for point in pending:
                    builder.feed(point.time, reader.read(point, refine=True))
        builder.feed(sample.time, observation)
        previous, pending = sample, []
        progress(sample.time, total, len(builder.cues), observation.text)

    def flush_tail():
        if pending:
            sample = pending.pop()
            process(sample)

    try:
        for time, duration, frame in source:
            reader.check_cancel()
            stats.decoded_frames += 1
            last_time, last_duration = time, duration or nominal
            sample = Sample(time, frame[y:y + h, x:x + w].copy())
            if previous is not None and time + 1e-6 < previous.time + cfg.interval:
                pending.append(sample)
                continue
            process(sample)
        flush_tail()
        raw = builder.finish(min(last_time + last_duration, end))
        result = coalesce_equal_cues(raw)
        stats.stabilized_reads = builder.stabilized_reads
        stats.merged_duplicates = len(raw) - len(result)
        return verifier.partition(result, reviews)
    finally:
        stats.elapsed = perf_counter() - started
