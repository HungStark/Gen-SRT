"""Join consecutive whole videos into bounded parts; never split a source video."""
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import threading

import av

from .resizing import (ordered_paths, probe_video, cover_filter, validate_size,
                       ffmpeg_executable, check_cancel, _run_ffmpeg, ResizeCancelled)

JoinCancelled = ResizeCancelled
MAX_SECONDS = 20 * 60


def stream_profile(path):
    """Read codec headers and one frame to detect display-matrix rotation."""
    with av.open(str(path)) as container:
        streams = []
        for stream in container.streams:
            if stream.type not in ('video', 'audio'):
                streams.append(dict(type=stream.type))
                continue
            codec = stream.codec_context
            base = dict(type=stream.type, codec=codec.name, time_base=str(stream.time_base),
                        extra=hashlib.sha256(codec.extradata or b'').hexdigest(),
                        profile=codec.profile)
            if stream.type == 'video':
                base.update(width=codec.width, height=codec.height, format=codec.pix_fmt,
                            rate=str(stream.average_rate), sar=str(stream.sample_aspect_ratio or 1),
                            rotation=stream.metadata.get('rotate', '0'),
                            color=[codec.color_range, codec.colorspace, codec.color_primaries, codec.color_trc])
                # Rotation may be stored as display-matrix side data instead of a tag.
                frame = next(container.decode(stream), None)
                base['decodable'] = frame is not None
                if frame is not None:
                    base['rotation'] = str(frame.rotation)
                base['display_matrix'] = ([bytes(side).hex() for side in frame.side_data
                                           if side.type.name == 'DISPLAYMATRIX'] if frame is not None else [])
            elif stream.type == 'audio':
                base.update(rate=codec.sample_rate, layout=codec.layout.name,
                            format=getattr(codec.format, 'name', None),
                            language=stream.metadata.get('language', 'und'), disposition=stream.disposition.value)
            streams.append(base)
        return streams


def joining_strategy(profiles, width, height):
    videos = [[s for s in profile if s['type'] == 'video'] for profile in profiles]
    audios = [[s for s in profile if s['type'] == 'audio'] for profile in profiles]
    video_ok = (all(len(v) == 1 for v in videos)
                and all(v[0] == videos[0][0] for v in videos)
                and (videos[0][0]['width'], videos[0][0]['height']) == (width, height)
                and videos[0][0]['codec'] in ('h264', 'hevc', 'mpeg4')
                and videos[0][0]['decodable']
                and videos[0][0]['sar'] in ('1', '1/1')
                and videos[0][0]['rotation'] in ('0', '0.0')
                and not videos[0][0]['display_matrix'])
    audio_ok = (all(a == audios[0] for a in audios)
                and all(a['codec'] in ('aac', 'mp3', 'alac') for a in audios[0]))
    # Keep stream order/count strict for the concat demuxer. Other streams are
    # handled by the existing normalization path rather than guessed compatible.
    layout_ok = (all([s['type'] for s in p] == [s['type'] for s in profiles[0]] for p in profiles)
                 and all(s['type'] in ('video', 'audio') for s in profiles[0]))
    return dict(copy_video=bool(video_ok), copy_audio=bool(audio_ok),
                fast=bool(video_ok and audio_ok and layout_ok))


def _concat(paths, staged, work, log, cancel, on_time):
    def quoted(path):
        value = Path(path).resolve().as_posix()
        if '\n' in value or '\r' in value:
            raise ValueError('Tên tệp video không được chứa ký tự xuống dòng.')
        return "file '" + value.replace("'", "'\\''") + "'\n"

    listing = work / 'concat.txt'
    listing.write_text(''.join(quoted(path) for path in paths), encoding='utf-8')
    command = [ffmpeg_executable(), '-hide_banner', '-loglevel', 'warning', '-nostdin', '-y',
               '-f', 'concat', '-safe', '0', '-i', str(listing), '-map', '0:v:0', '-map', '0:a?',
               '-c', 'copy', '-movflags', '+faststart', '-progress', 'pipe:1', '-nostats', str(staged)]
    _run_ffmpeg(command, log, cancel, on_time, 'Không ghép được video.')
    return probe_video(staged)


def plan_parts(durations, max_seconds=MAX_SECONDS):
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('Giới hạn thời lượng phải lớn hơn 0.')
    parts, current = [], []
    for index, duration in enumerate(durations):
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError('Không xác định được thời lượng video.')
        if duration > max_seconds:
            if current:
                parts.append(current)
                current = []
            parts.append([index])
        else:
            if current and math.fsum(durations[i] for i in current) + duration > max_seconds:
                parts.append(current)
                current = []
            current.append(index)
    if current:
        parts.append(current)
    return parts


def _copy_original(source, staged, cancel, on_fraction):
    size, copied = source.stat().st_size, 0
    with source.open('rb') as reader, staged.open('wb') as writer:
        while True:
            check_cancel(cancel)
            chunk = reader.read(8 * 1024 * 1024)
            if not chunk:
                break
            writer.write(chunk)
            copied += len(chunk)
            on_fraction(copied / size if size else 1.)
    shutil.copystat(source, staged)


def _normalize(source, info, staged, width, height, cancel, log, on_time, *, copy_video=False, copy_audio=False):
    duration = format(info['duration'], '.9f')
    args = [ffmpeg_executable(), '-hide_banner', '-loglevel', 'warning', '-nostdin', '-y', '-i', str(source)]
    if not info['audio_codecs'] and not copy_audio:
        args += ['-f', 'lavfi', '-i', 'anullsrc=channel_layout=stereo:sample_rate=48000']
    args += ['-map', '0:v:0']
    if copy_video:
        args += ['-c:v', 'copy']
    else:
        args += ['-vf', cover_filter(width, height) + f',fps=30,tpad=stop_mode=clone:stop_duration={duration}', '-c:v', 'libx264',
                 '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', '-threads', '4']
    if copy_audio:
        args += ['-map', '0:a?', '-c:a', 'copy']
    else:
        audio = '0:a:0' if info['audio_codecs'] else '1:a:0'
        args += ['-map', audio, '-af', 'aresample=48000,apad',
                 '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-ac', '2']
    args += ['-t', duration, '-map_metadata', '-1', '-movflags', '+faststart',
             '-progress', 'pipe:1', '-nostats', str(staged)]
    _run_ffmpeg(args, log, cancel, on_time, 'Không chuẩn hóa được video để ghép.')
    return probe_video(staged)


def join_single_video(paths, parent, cancel=None, progress=lambda *args: None):
    """Stream-copy compatible inputs into one output, without a duration limit."""
    cancel = cancel if cancel is not None else threading.Event()
    check_cancel(cancel)
    ordered = ordered_paths(paths)
    if len(ordered) < 2:
        raise ValueError('Chọn ít nhất hai video để ghép thành một video dài.')
    metadata, profiles = [], []
    for index, path in enumerate(ordered):
        check_cancel(cancel)
        progress(int(100 * index / len(ordered)), 1000, f'Kiểm tra {index+1}/{len(ordered)}: {path.name}')
        info = probe_video(path)
        if not math.isfinite(info['duration']) or info['duration'] <= 0:
            raise ValueError(f'{path.name}: không xác định được thời lượng video.')
        metadata.append(info)
        profiles.append(stream_profile(path))
    width, height = metadata[0]['width'], metadata[0]['height']
    for path, info in zip(ordered[1:], metadata[1:]):
        if (info['width'], info['height']) != (width, height):
            raise ValueError(f'{path.name} có kích thước {info["width"]}×{info["height"]}, '
                             f'khác {ordered[0].name} ({width}×{height}). Ghép nhanh cần các video cùng kích thước.')
    strategy = joining_strategy(profiles, width, height)
    if not strategy['fast']:
        detail = ('Thông số hình (codec, tốc độ khung hình, hướng xoay hoặc cấu hình mã hóa) khác nhau.'
                  if not strategy['copy_video'] else 'Thông số hoặc số luồng âm thanh khác nhau.'
                  if not strategy['copy_audio'] else 'Loại hoặc thứ tự các luồng dữ liệu khác nhau.')
        raise ValueError(detail + ' Chỉ cùng kích thước chưa đủ để ghép nhanh. '
                         'Hãy chọn các phần được tạo cùng cấu hình. Tính năng này không tự mã hóa lại.')
    check_cancel(cancel)
    parent = Path(parent).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix='Ghep_nhanh_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_', dir=parent))
    expected = math.fsum(info['duration'] for info in metadata)
    report = dict(method='stream_copy', max_seconds=None, inputs=[str(path) for path in ordered],
                  expected_duration=expected, videos=[], complete=False)
    log = folder / 'join.log'
    log.write_text('SubLens: ghép nhanh thành một video dài, không mã hóa lại, không giới hạn 20 phút.\n', encoding='utf-8')
    try:
        with tempfile.TemporaryDirectory(prefix='.working_', dir=folder) as temporary:
            work = Path(temporary)
            staged = work / 'video_ghep.mp4'
            last_progress = 100

            def show_time(seconds):
                nonlocal last_progress
                check_cancel(cancel)
                last_progress = max(last_progress, 100 + int(899 * min(1., seconds / expected)))
                progress(last_progress, 1000, 'Đang ghép nhanh thành một video dài…')

            progress(100, 1000, 'Đang ghép nhanh thành một video dài…')
            info = _concat(ordered, staged, work, log, cancel, show_time)
            if ((info['width'], info['height']) != (width, height)
                    or not math.isfinite(info['duration'])
                    or abs(info['duration']-expected) > max(.25, len(ordered)*.1)):
                raise ValueError('Thông số hoặc thời lượng sau ghép không khớp video nguồn. '
                                 'Kết quả chưa được xuất; xem join.log trong thư mục kết quả.')
            check_cancel(cancel)
            target = folder / staged.name
            staged.replace(target)
            outputs = [dict(file=target.name, sources=report['inputs'], method='stream_copy',
                            kept_original=False, output=info)]
            report.update(videos=outputs, complete=True)
            progress(1000, 1000, f'Đã tạo {target.name}')
            return folder, outputs
    finally:
        (folder / 'ket_qua_ghep_nhanh.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


def join_videos(paths, parent, width=1920, height=1080, cancel=None,
                progress=lambda *args: None, *, max_seconds=MAX_SECONDS):
    validate_size(width, height)
    cancel = cancel if cancel is not None else threading.Event()
    check_cancel(cancel)
    ordered = ordered_paths(paths)
    if not ordered:
        raise ValueError('Chọn ít nhất một video.')
    metadata = []
    for index, path in enumerate(ordered):
        check_cancel(cancel)
        progress(0, 1000, f'Đọc thời lượng {index+1}/{len(ordered)}: {path.name}')
        metadata.append(probe_video(path))
    groups = plan_parts([info['duration'] for info in metadata], max_seconds)
    parent = Path(parent).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix='Ghep_video_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_', dir=parent))
    outputs = []
    report = dict(width=width, height=height, max_seconds=max_seconds, method='whole_videos_in_natural_order',
                  inputs=[str(path) for path in ordered], videos=outputs, complete=False)
    log = folder / 'join.log'
    log.write_text('SubLens: ghép video theo thứ tự, không cắt video nguồn.\n', encoding='utf-8')
    try:
        with tempfile.TemporaryDirectory(prefix='.working_', dir=folder) as temporary:
            work = Path(temporary)
            completed = 0
            last_progress = 0

            def emit(value, message):
                nonlocal last_progress
                last_progress = max(last_progress, min(1000, int(value)))
                progress(last_progress, 1000, message)

            for group in groups:
                prepared = {i: ordered[i] for i in group}
                actual = {i: metadata[i] for i in group}
                strategy = dict(fast=False, copy_video=True, copy_audio=True)
                if len(group) > 1:
                    profiles = []
                    for i in group:
                        check_cancel(cancel)
                        emit(1000 * completed / len(ordered), f'Kiểm tra tương thích: {ordered[i].name}')
                        profiles.append(stream_profile(ordered[i]))
                    strategy = joining_strategy(profiles, width, height)

                def prepare(indices, options):
                    for position, i in enumerate(indices):
                        check_cancel(cancel)
                        source, source_info = ordered[i], metadata[i]
                        detail = ('bố trí luồng; giữ nguyên hình và tiếng' if options['copy_video'] and options['copy_audio'] else
                                  'âm thanh; giữ nguyên hình' if options['copy_video'] else
                                  'hình; giữ nguyên tiếng' if options['copy_audio'] else 'hình và tiếng')
                        message = f'Chuẩn hóa {detail}: {source.name}'

                        def show_time(seconds):
                            fraction = min(1., seconds / source_info['duration'])
                            emit(1000 * (completed + .85 * (position+fraction)) / len(ordered), message)

                        emit(1000 * completed / len(ordered), message)
                        staged = work / f'clip_{i:06}.mp4'
                        actual[i] = _normalize(source, source_info, staged, width, height, cancel, log, show_time,
                                               copy_video=options['copy_video'], copy_audio=options['copy_audio'])
                        if (actual[i]['width'], actual[i]['height']) != (width, height):
                            raise ValueError(f'{source.name}: kích thước chuẩn hóa không đúng yêu cầu.')
                        prepared[i] = staged

                if len(group) > 1 and not strategy['fast']:
                    prepare(group, strategy)
                pending = list(group)
                while pending:
                    check_cancel(cancel)
                    count = len(pending)
                    # Audio packets or rounded video frames can add a few milliseconds.
                    # Move whole trailing inputs to the next part instead of trimming them.
                    while count > 1 and math.fsum(actual[i]['duration'] for i in pending[:count]) > max_seconds:
                        count -= 1
                    while True:
                        chosen = pending[:count]
                        number = len(outputs)+1
                        label = 'Ghép nhanh' if strategy['fast'] and count > 1 else 'Xuất'
                        message = f'{label} phần {number}: ' + ', '.join(ordered[i].name for i in chosen)
                        emit(1000 * completed / len(ordered), message)
                        if count == 1:
                            index = chosen[0]
                            name = f'Phan_{number:03}_{ordered[index].stem}{ordered[index].suffix}'
                            staged = work / ('original' + ordered[index].suffix)
                            _copy_original(ordered[index], staged, cancel,
                                           lambda fraction: emit(1000 * (completed+fraction) / len(ordered), message))
                            info = metadata[index]
                            break
                        name = f'Phan_{number:03}.mp4'
                        staged = work / 'joined.mp4'
                        duration = math.fsum(actual[i]['duration'] for i in chosen)
                        try:
                            info = _concat([prepared[i] for i in chosen], staged, work, log, cancel,
                                           lambda seconds: emit(1000 * (completed+count*min(.99, seconds/duration)) / len(ordered), message))
                            if abs(info['duration']-duration) > max(.25, count*.1):
                                raise ValueError('Thời lượng sau ghép lệch quá nhiều so với video nguồn.')
                        except ValueError:
                            if not strategy['fast']:
                                raise
                            emit(1000 * completed / len(ordered), 'Ghép trực tiếp không phù hợp; đang chuẩn hóa để ghép an toàn.')
                            strategy = dict(fast=False, copy_video=False, copy_audio=False)
                            prepare(pending, strategy)
                            continue
                        if info['duration'] <= max_seconds:
                            break
                        count -= 1
                    check_cancel(cancel)
                    target = folder / name
                    staged.replace(target)
                    mode = ('original_copy' if count == 1 else 'stream_copy' if strategy['fast'] else
                            'remux' if strategy['copy_video'] and strategy['copy_audio'] else
                            'video_copy_audio_encode' if strategy['copy_video'] else
                            'video_encode_audio_copy' if strategy['copy_audio'] else 'transcode')
                    outputs.append(dict(file=name, sources=[str(ordered[i]) for i in chosen],
                                        kept_original=count == 1, method=mode, output=info))
                    completed += count
                    pending = pending[count:]
                    emit(1000 * completed / len(ordered), f'Đã tạo {name}')
        report['complete'] = True
        return folder, outputs
    finally:
        (folder / 'ket_qua_ghep_video.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
