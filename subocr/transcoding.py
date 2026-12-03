"""Batch HEVC to AVC conversion, preserving source timing and geometry."""
from datetime import datetime
import json
import math
from pathlib import Path
import tempfile
import threading

import av

from .resizing import ordered_paths, ffmpeg_executable, check_cancel, _run_ffmpeg, ResizeCancelled

TranscodeCancelled = ResizeCancelled
MP4_AUDIO = {'aac', 'mp3', 'alac', 'ac3', 'eac3'}
MP4_TEXT = {'mov_text', 'subrip', 'srt', 'ass', 'ssa', 'text', 'webvtt'}


def probe_conversion(path):
    with av.open(str(path)) as container:
        video = next((s for s in container.streams.video if not (s.disposition.value & 1024)), None)
        if video is None:
            raise ValueError(f'{Path(path).name}: không có luồng hình video.')
        context = video.codec_context
        frame = next(container.decode(video), None)
        if frame is None:
            raise ValueError(f'{Path(path).name}: không đọc được hình video.')
        return dict(codec=context.name, video_index=video.index, width=context.width, height=context.height,
                    duration=max((container.duration or 0)/1e6,
                                 float(video.duration*video.time_base) if video.duration else 0),
                    frames=video.frames, rate=str(video.average_rate), rotation=frame.rotation,
                    transfer=context.color_trc, primaries=context.color_primaries, matrix=context.colorspace,
                    audio=[dict(index=s.index, codec=s.codec_context.name, channels=s.codec_context.channels)
                           for s in container.streams.audio],
                    subtitles=[dict(index=s.index, codec=s.codec_context.name) for s in container.streams.subtitles])


def hdr_filter(info, pixel_format):
    linear = 'zscale=t=linear:npl=100'
    if info['primaries'] == 2:
        linear += ':pin=2020'
    if info['matrix'] == 2:
        linear += ':min=2020_ncl'
    return (linear + ',format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,'
            f'zscale=t=bt709:m=bt709:r=limited,format={pixel_format},'
            'sidedata=mode=delete:type=MASTERING_DISPLAY_METADATA,'
            'sidedata=mode=delete:type=CONTENT_LIGHT_LEVEL')


def convert_h265(paths, parent, container_format='mp4', cancel=None, progress=lambda *args: None):
    if container_format not in ('mp4', 'mkv'):
        raise ValueError('Chọn định dạng MP4 hoặc MKV.')
    cancel = cancel if cancel is not None else threading.Event()
    check_cancel(cancel)
    ordered = ordered_paths(paths)
    if not ordered:
        raise ValueError('Chọn ít nhất một video H.265.')
    inputs, skipped = [], []
    for index, path in enumerate(ordered):
        check_cancel(cancel)
        progress(0, 1000, f'Kiểm tra {index+1}/{len(ordered)}: {path.name}')
        info = probe_conversion(path)
        if info['codec'] != 'hevc':
            skipped.append(dict(source=str(path), codec=info['codec'],
                                reason='Đã là H.264.' if info['codec'] == 'h264' else 'Không phải H.265/HEVC.'))
            continue
        if not math.isfinite(info['duration']) or info['duration'] <= 0:
            raise ValueError(f'{path.name}: không xác định được thời lượng video.')
        if container_format == 'mp4' and any(s['codec'] not in MP4_TEXT for s in info['subtitles']):
            raise ValueError(f'{path.name}: có phụ đề dạng ảnh không phù hợp MP4. Chọn MKV để giữ nguyên phụ đề.')
        inputs.append((path, info))
    if not inputs:
        raise ValueError('Không có video H.265/HEVC trong các tệp đã chọn. Các tệp gốc được giữ nguyên.')
    check_cancel(cancel)
    parent = Path(parent).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix='H265_sang_H264_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_', dir=parent))
    outputs = []
    report = dict(format=container_format, encoder='libx264', crf=18, preset='veryfast',
                  inputs=[str(path) for path in ordered], skipped=skipped, videos=outputs, complete=False)
    total = math.fsum(info['duration'] for _, info in inputs)
    elapsed = 0.
    last_progress = 0

    def emit(fraction, message):
        nonlocal last_progress
        last_progress = max(last_progress, min(1000, int(fraction*1000)))
        progress(last_progress, 1000, message)

    try:
        with tempfile.TemporaryDirectory(prefix='.working_', dir=folder) as temporary:
            used = set()
            for index, (path, info) in enumerate(inputs):
                check_cancel(cancel)
                name, sequence = f'{path.stem}_H264.{container_format}', 2
                while name.casefold() in used:
                    name = f'{path.stem}_H264 ({sequence}).{container_format}'
                    sequence += 1
                used.add(name.casefold())
                staged = Path(temporary)/name
                target = folder/name
                hdr = info['transfer'] in (16, 18)
                pixel_format = 'yuv444p' if info['width'] % 2 or info['height'] % 2 else 'yuv420p'
                message = f'Chuyển H.265 → H.264 {index+1}/{len(inputs)}: {path.name}'
                if hdr:
                    message += ' · chuyển màu HDR → SDR'
                emit(elapsed/total, message)
                args = [ffmpeg_executable(), '-hide_banner', '-loglevel', 'warning', '-nostdin', '-y',
                        '-noautorotate', '-i', str(path), '-map', f'0:{info["video_index"]}',
                        '-map', '0:a?', '-map', '0:s?']
                if container_format == 'mkv':
                    args += ['-map', '0:t?', '-c:t', 'copy']
                args += ['-map_metadata', '0', '-map_chapters', '0', '-c:v', 'libx264',
                         '-preset', 'veryfast', '-crf', '18', '-pix_fmt', pixel_format,
                         '-fps_mode:v', 'passthrough', '-enc_time_base:v', 'demux']
                if hdr:
                    args += ['-vf', hdr_filter(info, pixel_format), '-color_primaries', 'bt709',
                             '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv']
                audio_methods = []
                for aindex, audio in enumerate(info['audio']):
                    copy = container_format == 'mkv' or audio['codec'] in MP4_AUDIO
                    method = 'copy' if copy else 'aac'
                    audio_methods.append(method)
                    args += [f'-c:a:{aindex}', method]
                    if not copy:
                        args += [f'-b:a:{aindex}', '384k' if audio['channels'] > 2 else '192k']
                for sindex, subtitle in enumerate(info['subtitles']):
                    args += [f'-c:s:{sindex}', 'copy' if container_format == 'mkv' or subtitle['codec'] == 'mov_text' else 'mov_text']
                if container_format == 'mp4':
                    args += ['-movflags', '+faststart']
                args += ['-progress', 'pipe:1', '-nostats', str(staged)]
                _run_ffmpeg(args, folder/'convert.log', cancel,
                            lambda seconds: emit((elapsed+min(info['duration']*.999, seconds))/total, message),
                            'Không chuyển được H.265 sang H.264.')
                actual = probe_conversion(staged)
                if (actual['codec'] != 'h264'
                        or (actual['width'], actual['height']) != (info['width'], info['height'])
                        or actual['rotation'] % 360 != info['rotation'] % 360
                        or abs(actual['duration']-info['duration']) > max(.3, info['duration']*.001)
                        or (info['frames'] and actual['frames'] and info['frames'] != actual['frames'])
                        or len(actual['audio']) != len(info['audio'])
                        or len(actual['subtitles']) != len(info['subtitles'])):
                    raise ValueError(f'{path.name}: kết quả không khớp codec, kích thước, thời gian hoặc các luồng gốc.')
                check_cancel(cancel)
                staged.replace(target)
                outputs.append(dict(source=str(path), file=name, input=info, output=actual,
                                    audio_methods=audio_methods, hdr_to_sdr=hdr))
                elapsed += info['duration']
                emit(elapsed/total, f'Đã tạo {name}')
        report['complete'] = True
        return folder, outputs
    finally:
        (folder/'ket_qua_chuyen_H264.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
