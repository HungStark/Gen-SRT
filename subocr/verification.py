"""Conservative image/temporal checks; uncertain text is retained for human review.

This is an explicit verification policy, not a trained subtitle classifier.
Short letters use configured confidence rules; numeric text requires review
regardless of its OCR score or repeated appearance.
"""
from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, replace
import math
from statistics import median
from io import BytesIO

import cv2
import numpy as np

from .core import Cue, Observation, normalized
from difflib import SequenceMatcher
from bisect import bisect_left


def is_number_only(text):
    value = normalized(text)
    return bool(value) and value.isdecimal()


def is_han_one_only(text):
    value = normalized(text)
    return bool(value) and set(value) == {'一'}


def approved_short_letters(text, confidence):
    value = normalized(text)
    return bool(value) and value.isalpha() and not is_han_one_only(text) and (
        (len(value) == 2 and confidence > .80) or (len(value) == 1 and confidence > .90))


def risk_reason(text, confidence=None):
    value = normalized(text)
    if is_number_only(text):
        return 'Chỉ có chữ số; có thể là đường nét trong cảnh bị đọc nhầm.'
    if is_han_one_only(text):
        return 'Chỉ có ký tự 一; có thể là đường nét ngang trong cảnh bị đọc nhầm.'
    if confidence is not None and approved_short_letters(text, confidence):
        return ''
    if value and len(value) <= 2:
        return 'Chỉ có 1–2 ký tự; cần xác nhận đó là phụ đề thật.'
    return ''


def cue_risk(cue, neighbors=()):
    if cue.edited or approved_short_letters(cue.text, cue.confidence):
        return ''
    reason = risk_reason(cue.text, cue.confidence)
    if reason:
        return reason
    duration = cue.end-cue.start
    if duration < .18:
        return 'Đoạn xuất hiện dưới 0,18 giây; cần kiểm tra để tránh nhận nhầm nét nền.'
    if duration < .35 and any(other.start <= cue.end+.12 and other.end >= cue.start-.12
                             and SequenceMatcher(None, normalized(cue.text), normalized(other.text),
                                                 autojunk=False).ratio() >= .75 for other in neighbors):
        return 'Nội dung biến đổi nhanh, gần giống đoạn liền kề; có thể là OCR dao động.'
    return ''


@dataclass
class ReviewCandidate:
    cue: Cue
    reason: str
    sample_count: int = 0
    image_jpeg: str = ''


def image_checks(image, observation):
    lines = [line for line in observation.lines if line.accepted]
    if not lines:
        return {}, ''
    x0, y0 = min(line.box[0] for line in lines), min(line.box[1] for line in lines)
    x1, y1 = max(line.box[2] for line in lines), max(line.box[3] for line in lines)
    patch = image[max(0, y0):min(image.shape[0], y1), max(0, x0):min(image.shape[1], x1)]
    if not patch.size:
        return {}, ''
    metrics = []
    for line in lines:
        x0, y0, x1, y1 = line.box
        piece = image[max(0, y0):min(image.shape[0], y1), max(0, x0):min(image.shape[1], x1)]
        if piece.size:
            metrics.append(style_metrics(piece))
    values = {key: float(median(m[key] for m in metrics)) for key in metrics[0]} if metrics else {}
    if values:
        values['height'] = values['height_px']/image.shape[0]
    return values, ''


def style_metrics(patch):
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    threshold, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    # Pick the sparse ink side, supporting both light and dark subtitle fonts.
    if (mask > 0).mean() > .6:
        mask = 255-mask
    foreground = mask > 0
    if not foreground.any():
        foreground = gray >= np.percentile(gray, 90)
        mask = foreground.astype(np.uint8)*255
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    stroke = 2*float(np.median(distance[foreground]))/max(1, patch.shape[0])
    rgb = np.median(patch[foreground], axis=0)[::-1]
    return dict(height_px=float(patch.shape[0]), contrast=float(np.percentile(gray, 95)-np.percentile(gray, 5)),
                fill=float(foreground.mean()), stroke=stroke,
                red=float(rgb[0]), green=float(rgb[1]), blue=float(rgb[2]))


def validate_style(value):
    if value is None:
        return None
    limits = dict(height_px=(1, 16384), contrast=(0, 255), fill=(0, 1), stroke=(0, 3),
                  red=(0, 255), green=(0, 255), blue=(0, 255), samples=(1, 100000))
    if not isinstance(value, dict) or set(value) != set(limits):
        raise ValueError('Mẫu hình thức phụ đề không hợp lệ.')
    clean = {}
    for key, (low, high) in limits.items():
        number = value[key]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or not low <= number <= high:
            raise ValueError('Thông số mẫu hình thức phụ đề không hợp lệ.')
        clean[key] = float(number)
    if type(value['samples']) is not int:
        raise ValueError('Số dòng mẫu không hợp lệ.')
    clean['samples'] = value['samples']
    return clean


def capture_style(frame, lines, cfg, previous=None):
    x, y, w, h = cfg.roi
    crop = frame[y:y+h, x:x+w]
    selected = [line for line in lines if line.accepted]
    if not selected:
        raise ValueError('Chưa chọn dòng phụ đề thật. Đọc thử ở khung có sub và tích các dòng cần giữ trước khi lấy mẫu.')
    values, _ = image_checks(crop, Observation(lines=selected))
    if not values or values['contrast'] < 15:
        raise ValueError('Mẫu quá mờ để đo nét chữ. Chọn khung có phụ đề rõ hơn.')
    profile = {key: values[key] for key in ('height_px', 'contrast', 'fill', 'stroke', 'red', 'green', 'blue')}
    profile['samples'] = len(selected)
    if previous:
        total = previous['samples']+profile['samples']
        for key in profile:
            if key != 'samples':
                profile[key] = (previous[key]*previous['samples']+profile[key]*profile['samples'])/total
        profile['samples'] = total
    return validate_style(profile)


def style_differences(values, profile):
    if not values or not profile:
        return []
    issues = []
    if not .5*profile['height_px'] <= values['height_px'] <= 1.8*profile['height_px']:
        issues.append('chiều cao khác mẫu')
    if profile['stroke'] > .01 and not .35*profile['stroke'] <= values['stroke'] <= 2.8*profile['stroke']:
        issues.append('độ dày nét khác mẫu')
    color_distance = sum((values[key]-profile[key])**2 for key in ('red', 'green', 'blue'))**.5
    if color_distance > 110:
        issues.append('màu nét khác mẫu')
    if profile['contrast'] > 50 and values['contrast'] < .3*profile['contrast']:
        issues.append('tương phản yếu hơn mẫu')
    if values['fill'] > max(.70, 3*profile['fill']):
        issues.append('vùng đặc khác nét chữ mẫu')
    return issues


class SubtitleVerifier:
    def __init__(self, cfg):
        self.cfg = cfg
        self.records = []
        self.normal_heights = []
        self.image_bytes = 0
        self.last_image_time = -10.

    def observe(self, time, image, observation):
        if not self.cfg.verify_subtitles or not observation.text:
            return
        risk = risk_reason(observation.text, observation.score)
        if not risk:
            if len(normalized(observation.text)) >= 4 and observation.score >= .90 and len(self.normal_heights) < 256:
                values, _ = image_checks(image, observation)
                if values:
                    self.normal_heights.append(values['height'])
        values, _ = image_checks(image, observation)
        photo = ''
        # Bound diagnostic memory independently of video length. Text/times are never dropped.
        if risk and self.image_bytes < 8 * 1024**2 and abs(time-self.last_image_time) >= .15:
            scale = min(1., 720/image.shape[1], 180/image.shape[0])
            thumbnail = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode('.jpg', thumbnail, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok and len(encoded) < 128*1024:
                photo = base64.b64encode(encoded).decode('ascii')
                self.image_bytes += len(photo)
                self.last_image_time = time
        self.records.append((time, normalized(observation.text), values, photo))

    def partition(self, cues, reviews):
        accepted = []
        reference = median(self.normal_heights) if self.normal_heights else None
        for index, cue in enumerate(cues):
            if not self.cfg.verify_subtitles or approved_short_letters(cue.text, cue.confidence):
                accepted.append(cue)
                continue
            neighbors = cues[max(0, index-1):index] + cues[index+1:index+2]
            reason = cue_risk(cue, neighbors)
            records = [r for r in self.records if cue.start-.001 <= r[0] < cue.end+.001
                       and r[1] == normalized(cue.text)]
            metrics = [r[2] for r in records if r[2]]
            differences = []
            if metrics and self.cfg.subtitle_style and not cue.edited:
                values = {key: median(m[key] for m in metrics) for key in metrics[0]}
                differences = style_differences(values, self.cfg.subtitle_style)
                if not reason and len(differences) >= 2:
                    reason = 'Khác mẫu hình thức phụ đề ở nhiều đặc điểm: '+', '.join(differences)+'.'
            if not self.cfg.verify_subtitles or not reason:
                accepted.append(cue)
                continue
            count = len({round(record[0], 6) for record in records})
            reasons = [reason]
            if differences:
                reasons.append('Đối chiếu mẫu: '+', '.join(differences)+'.')
            reasons.append(f'Đã đối chiếu {count} khung; lặp lại không đủ chứng minh có chữ thật.')
            if metrics:
                if median(m['contrast'] for m in metrics) < 30:
                    reasons.append('Nét trong vùng đọc có tương phản thấp.')
                if median(m['fill'] for m in metrics) > .65:
                    reasons.append('Vùng sáng đặc, dễ là bề mặt vật thể thay vì nét chữ.')
                if reference is not None:
                    height = median(m['height'] for m in metrics)
                    if height < .6*reference or height > 1.5*reference:
                        reasons.append('Chiều cao khác mẫu phụ đề rõ trong video.')
            photos = [record for record in records if record[3]]
            photo = min(photos, key=lambda r: abs(r[0]-(cue.start+cue.end)/2))[3] if photos else ''
            reviews.append(ReviewCandidate(replace(cue, review=True), ' '.join(reasons), count, photo))
        return accepted


def partition_imported(cues, reviews):
    """Old results can be verified without rerunning OCR; keep every suspicious cue."""
    result = []
    for index, cue in enumerate(cues):
        reason = cue_risk(cue, cues[max(0, index-1):index] + cues[index+1:index+2])
        if reason:
            reviews.append(ReviewCandidate(replace(cue, review=True), reason + ' Được tách khi nhập kết quả; chưa kiểm chứng lại hình ảnh.'))
        else:
            result.append(cue)
    return result


def release_approved_short_letters(cues, reviews):
    """Apply the current short-letter rule to review queues saved by older builds."""
    accepted = sorted(cues, key=lambda cue: cue.start)
    starts = [cue.start for cue in accepted]
    remaining = []
    for review in reviews:
        cue = review.cue
        if not approved_short_letters(cue.text, cue.confidence):
            remaining.append(review)
            continue
        index = bisect_left(starts, cue.start)
        if index < len(accepted) and accepted[index].start == cue.start and accepted[index].end == cue.end and accepted[index].text == cue.text:
            continue
        if ((index and accepted[index-1].end > cue.start+1e-9)
                or (index < len(accepted) and cue.end > accepted[index].start+1e-9)):
            remaining.append(replace(review, reason='Chữ đã đủ điểm theo quy tắc mới, nhưng thời gian chồng lên đoạn khác; cần chỉnh thời gian.'))
            continue
        accepted.insert(index, replace(cue, review=False))
        starts.insert(index, cue.start)
    return accepted, remaining


def reviews_to_data(reviews):
    return [asdict(value) for value in reviews]


def validate_reviews(data, duration):
    if not isinstance(data, list) or len(data) > 100000:
        raise ValueError('Danh sách nghi vấn không hợp lệ.')
    reviews, image_size = [], 0
    cue_keys = set(asdict(Cue(0, 1, 'x')))
    for row in data:
        if not isinstance(row, dict) or set(row) != {'cue', 'reason', 'sample_count', 'image_jpeg'}:
            raise ValueError('Mục nghi vấn không hợp lệ.')
        raw = row['cue']
        if not isinstance(raw, dict) or set(raw) != cue_keys:
            raise ValueError('Nội dung nghi vấn không hợp lệ.')
        for key in ('start', 'end', 'confidence'):
            value = raw[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError('Thời gian/điểm nghi vấn không hợp lệ.')
        if not 0 <= raw['start'] < raw['end'] <= duration+2 or not 0 <= raw['confidence'] <= 1:
            raise ValueError('Thời gian/điểm nghi vấn ngoài giới hạn.')
        if not isinstance(raw['text'], str) or not raw['text'].strip() or any(type(raw[k]) is not bool for k in ('review', 'edited')):
            raise ValueError('Chữ nghi vấn không hợp lệ.')
        if not isinstance(row['reason'], str) or type(row['sample_count']) is not int or row['sample_count'] < 0:
            raise ValueError('Bằng chứng nghi vấn không hợp lệ.')
        photo = row['image_jpeg']
        if not isinstance(photo, str) or len(photo) > 192*1024:
            raise ValueError('Ảnh nghi vấn quá lớn.')
        image_size += len(photo)
        if image_size > 16*1024**2:
            raise ValueError('Tổng ảnh nghi vấn quá lớn.')
        if photo:
            try:
                decoded = base64.b64decode(photo, validate=True)
            except (ValueError, TypeError) as error:
                raise ValueError('Ảnh nghi vấn không hợp lệ.') from error
            # Reject arbitrary compressed images before the GUI decodes them.
            if not decoded.startswith(b'\xff\xd8'):
                raise ValueError('Ảnh nghi vấn phải là JPEG.')
            try:
                from PIL import Image
                with Image.open(BytesIO(decoded)) as image:
                    if image.format != 'JPEG' or image.width > 1024 or image.height > 256:
                        raise ValueError('Kích thước ảnh nghi vấn không hợp lệ.')
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                raise ValueError('Ảnh nghi vấn không hợp lệ.') from error
        reviews.append(ReviewCandidate(Cue(**raw), row['reason'], row['sample_count'], photo))
    return reviews
