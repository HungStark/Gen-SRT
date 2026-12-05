"""Windows executable entry point; the source app.py launcher remains available."""
from pathlib import Path
import json
import os
import shutil
import sys


def prepare_user_data(test_output=None):
    root = Path(__file__).resolve().parent
    if test_output is not None:
        data_dir = Path(test_output).resolve().parent / 'app_selftest_data'
    else:
        data_dir = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData/Local')) / 'SubLens'
    data_dir.mkdir(parents=True, exist_ok=True)
    accepted = data_dir / 'accepted_words.txt'
    if not accepted.exists():
        shutil.copyfile(root / 'accepted_words.txt', accepted)
    # Set the path before UI imports its reference to the user's dictionary.
    from subocr import review
    review.ACCEPTED_WORDS_PATH = accepted
    import app
    app.ROOT = data_dir
    return app


def self_test(report_path):
    """Exercise the actual bundled Qt, codecs, CPU OCR, models and Colab payload."""
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    report_path = Path(report_path).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {'ok': False, 'frozen': bool(getattr(sys, 'frozen', False)), 'executable': sys.executable}
    try:
        app_module = prepare_user_data(report_path)
        import cv2
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from PySide6.QtWidgets import QApplication
        from subocr.core import OcrEngine, Settings, write_srt
        from subocr.video import extract, ScanStats
        from subocr.colab import export_bundle, read_json, write_result, load_result
        from subocr.review import english_frequencies
        import threading
        import zipfile
        from time import monotonic, sleep

        application = QApplication([])
        app_module.configure_app(application)
        window = app_module.MainWindow()
        from subocr.core import Cue
        from subocr.review import ROW_COLORS
        window.cues = [Cue(0, 1, '但是总感觉不对劲', .95), Cue(1, 2, '但是总感觉不对动', .96)]
        window.fill_table()
        if any(window.table.item(row, 2).background().color().name() != ROW_COLORS['yellow'] for row in (0, 1)):
            raise AssertionError('Bundled Chinese duplicate warning failed')
        report['chinese_duplicate_warnings'] = True
        window.cues = []
        engine = OcrEngine()
        canvas = Image.new('RGB', (960, 200), (30, 35, 45))
        draw = ImageDraw.Draw(canvas)
        draw.text((90, 30), 'Hello subtitle world.',
                  font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 36), fill='white')
        draw.text((90, 110), '\u6211\u4eec\u9a6c\u4e0a\u79bb\u5f00\u8fd9\u91cc',
                  font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 36), fill='white')
        frame = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
        english = engine.read(frame, Settings((0, 0, 960, 95), 'en')).text
        chinese = engine.read(frame, Settings((0, 95, 960, 105), 'zh')).text
        if 'Hello subtitle world' not in english or not chinese:
            raise AssertionError(f'Bundled OCR failed: {english!r}, {chinese!r}')
        noisy = frame.copy()
        cv2.putText(noisy, 'Studio Logo', (630, 65), cv2.FONT_HERSHEY_SIMPLEX, .7, (160, 160, 160), 1, cv2.LINE_AA)
        brightness_cfg = Settings((0, 0, 960, 95), 'en', brightness_min=200)
        if engine.read(noisy, brightness_cfg).text != english:
            raise AssertionError('Bundled brightness filter failed')
        report['brightness_filter'] = 200
        from dataclasses import replace
        from subocr.verification import capture_style
        style = capture_style(noisy, engine.read(noisy, brightness_cfg).lines, brightness_cfg)
        brightness_cfg = replace(brightness_cfg, subtitle_style=style)
        report['subtitle_style_sample'] = style
        from subocr.ocr_models import MODEL_SIZES, model_paths
        for size in MODEL_SIZES:
            model_paths(size)
        report['ocr'] = 'PP-OCRv6'
        report['provider'] = engine.provider
        if os.environ.get('SUBLENS_TEST_GPU') == '1':
            report['gpu'] = []
            for size in MODEL_SIZES:
                gpu_engine = OcrEngine('gpu', size)
                gpu_en = gpu_engine.read(frame, Settings((0, 0, 960, 95), 'en', device='gpu', model_size=size)).text
                gpu_zh = gpu_engine.read(frame, Settings((0, 95, 960, 105), 'zh', device='gpu', model_size=size)).text
                if (gpu_en, gpu_zh) != (english, chinese):
                    raise AssertionError(f'Bundled GPU OCR failed: {size}, {gpu_en!r}, {gpu_zh!r}')
                report['gpu'].append(dict(size=size, provider=gpu_engine.provider, english=gpu_en, chinese=gpu_zh))
        video = report_path.parent / 'bundled_demo.mp4'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, (960, 200))
        if not writer.isOpened():
            raise AssertionError('Bundled OpenCV codec failed')
        for _ in range(12):
            writer.write(frame)
        writer.release()
        cfg = brightness_cfg
        stats = ScanStats()
        cues = extract(video, cfg, engine, threading.Event(), stats=stats)
        if len(cues) != 1 or 'Hello subtitle world' not in cues[0].text:
            raise AssertionError('Bundled video scan failed')
        window.open_video(video)
        window.play_button.click()
        deadline = monotonic() + 8
        while window.canvas.playback_image.isNull() and monotonic() < deadline:
            application.processEvents()
            sleep(.02)
        if window.canvas.playback_image.isNull():
            raise AssertionError(f'Bundled video playback failed: {window.player.errorString()}')
        window.play_button.click()
        report['video_playback'] = True
        window.canvas.set_frame(noisy)
        window.canvas.roi = cfg.roi
        window.brightness_check.setChecked(True)
        window.update_filter_preview()
        window.cues = cues
        window.result_language = 'en'
        window.fill_table()
        window.show()
        application.processEvents()
        window.grab().save(str(report_path.with_suffix('.png')))
        window.options_dialog.show()
        application.processEvents()
        window.options_dialog.grab().save(str(report_path.with_name('options.png')))
        window.options_dialog.reject()
        folder = export_bundle(report_path.parent, video, cfg, 960, 200, 1.2, reusable=True)
        with zipfile.ZipFile(folder / f'sublens_colab_{video.stem}.zip') as archive:
            job = json.loads(archive.read('job.json'))
            for name in archive.namelist():
                if name.endswith('.py'):
                    compile(archive.read(name), name, 'exec')
        from subocr.colab import bind_video_job
        job = bind_video_job(job, video)
        result_path = report_path.parent / 'result.sublens.json'
        write_result(result_path, job, cues, stats, 'cpu')
        write_srt(report_path.parent / 'result.en.srt', cues)
        downloaded = report_path.parent / 'bundled_results.zip'
        with zipfile.ZipFile(downloaded, 'w') as archive:
            archive.write(result_path, 'Video/result.sublens.json')
        if load_result(downloaded, video)[1] != cues:
            raise AssertionError('Bundled result ZIP import failed')
        from dataclasses import asdict
        window.brightness_check.setChecked(False)
        window.canvas.roi = (0, 150, 960, 50)
        window.apply_ocr_settings(load_result(downloaded, video)[0])
        if asdict(window.settings()) != asdict(cfg):
            raise AssertionError('Bundled import settings restore failed')
        report['imported_settings_restored'] = True
        from subocr.verification import SubtitleVerifier, cue_risk, is_number_only
        boundaries = [('你好', .80, True), ('你好', .80001, False),
                      ('好', .90, True), ('好', .90001, False), ('7', .99, True),
                      ('一', 1., True), ('一一', .99, True), ('一！', .99, True)]
        for text, score, needs_review in boundaries:
            if bool(cue_risk(Cue(0, .04, text, score))) != needs_review:
                raise AssertionError('Bundled review confidence thresholds failed')
        if not is_number_only('1 9') or is_number_only('A1'):
            raise AssertionError('Bundled numeric review filter failed')
        report['verification_confidence_rules'] = True
        report['verification_han_one_rule'] = True
        from subocr.core import Observation, Line
        from subocr.colab import load_review_candidates
        verifier = SubtitleVerifier(cfg)
        verifier.observe(0, frame[:95], Observation('7', .99, [Line('7', .99, (20, 20, 50, 60), accepted=True)]))
        suspects = []
        verified = verifier.partition([Cue(0, .125, '7', .99)], suspects)
        if verified or len(suspects) != 1:
            raise AssertionError('Bundled subtitle verifier failed')
        write_result(result_path, job, cues, stats, 'cpu', suspects)
        if len(load_review_candidates(result_path)) != 1:
            raise AssertionError('Bundled review JSON failed')
        window.review_candidates = suspects
        window.fill_table()
        from subocr.verification_ui import VerificationDialog
        review_dialog = VerificationDialog(window)
        review_dialog.show()
        application.processEvents()
        review_dialog.grab().save(str(report_path.with_name('verification.png')))
        review_dialog.reject()
        window.discard_review_candidates([0])
        window.undo()
        if len(window.review_candidates) != 1:
            raise AssertionError('Bundled review undo failed')
        window.review_candidates = []
        report['verification_review_queue'] = True
        from subocr.verification import ReviewCandidate
        window.review_candidates = [ReviewCandidate(Cue(0, .1, '酒', .79), 'Test')]
        review_dialog = VerificationDialog(window)
        if review_dialog.drop_numbers_button.isEnabled():
            raise AssertionError('Bundled selective numeric button should start disabled')
        review_dialog.table.item(0, 2).setText('7')
        if not review_dialog.drop_numbers_button.isEnabled():
            raise AssertionError('Bundled selective numeric button did not update after editing')
        review_dialog.reject()
        window.review_candidates = []
        report['verification_numeric_action'] = True
        from subocr.joining import join_videos, plan_parts
        from subocr.join_ui import JoinVideoDialog
        if plan_parts([600, 600, 1201, 200, 300]) != [[0, 1], [2], [3, 4]]:
            raise AssertionError('Bundled twenty-minute grouping failed')
        join_source = report_path.parent / 'join_2.mp4'
        shutil.copyfile(video, join_source)
        joined_folder, joined = join_videos([video, join_source], report_path.parent, 400, 200)
        if len(joined) != 1 or (joined[0]['output']['width'], joined[0]['output']['height']) != (400, 200):
            raise AssertionError('Bundled FFmpeg joining failed')
        join_dialog = JoinVideoDialog(window)
        join_dialog.width_input.setValue(400)
        join_dialog.height_input.setValue(200)
        if join_dialog.preset.currentData() is not None:
            raise AssertionError('Bundled custom joining resolution failed')
        join_dialog.show()
        application.processEvents()
        join_dialog.grab().save(str(report_path.with_name('joining.png')))
        join_dialog.reject()
        report['joined_video'] = str(joined_folder / joined[0]['file'])
        report['join_twenty_minutes'] = True
        if joined[0]['method'] != 'video_encode_audio_copy':
            raise AssertionError('Bundled selective stream conversion failed')
        fast_source = report_path.parent / 'join_fast_2.mp4'
        shutil.copyfile(joined_folder / joined[0]['file'], fast_source)
        fast_folder, fast_parts = join_videos([joined_folder / joined[0]['file'], fast_source], report_path.parent, 400, 200)
        if len(fast_parts) != 1 or fast_parts[0]['method'] != 'stream_copy':
            raise AssertionError('Bundled fast joining failed')
        if 'libx264' in (fast_folder / 'join.log').read_text(encoding='utf-8'):
            raise AssertionError('Bundled fast joining unexpectedly encoded video')
        report['join_fast_copy'] = True
        report['join_selective_streams'] = True
        from subocr.joining import join_single_video
        from subocr.single_join_ui import SingleJoinVideoDialog
        single_folder, single_parts = join_single_video([fast_source, joined_folder / joined[0]['file']], report_path.parent)
        if len(single_parts) != 1 or single_parts[0]['method'] != 'stream_copy':
            raise AssertionError('Bundled unlimited single-video joining failed')
        if hasattr(window, 'resize_video_action') or not window.single_join_video_action.isEnabled():
            raise AssertionError('Bundled replacement menu failed')
        single_dialog = SingleJoinVideoDialog(window)
        single_dialog.show()
        application.processEvents()
        if single_dialog.width_input.isVisible() or single_dialog.height_input.isVisible():
            raise AssertionError('Single-video fast join should retain original dimensions')
        single_dialog.grab().save(str(report_path.with_name('single_join.png')))
        single_dialog.reject()
        report['single_join_unlimited'] = True
        report['single_joined_video'] = str(single_folder / single_parts[0]['file'])
        import subprocess
        from subocr.resizing import ffmpeg_executable
        from subocr.transcoding import convert_h265
        from subocr.transcode_ui import TranscodeVideoDialog
        hevc_source = report_path.parent / 'sample_hevc.mp4'
        subprocess.run([ffmpeg_executable(), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                        '-i', str(video), '-map', '0:v:0', '-an', '-c:v', 'libx265', '-preset', 'ultrafast',
                        '-x265-params', 'pools=1:frame-threads=1:log-level=error', str(hevc_source)],
                       check=True, capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        converted_folder, converted = convert_h265([hevc_source], report_path.parent)
        if (len(converted) != 1 or converted[0]['output']['codec'] != 'h264'
                or (converted[0]['output']['width'], converted[0]['output']['height']) != (960, 200)):
            raise AssertionError('Bundled H.265 to H.264 conversion failed')
        if not window.transcode_video_action.isEnabled():
            raise AssertionError('Bundled H.265 conversion menu failed')
        transcode_dialog = TranscodeVideoDialog(window)
        transcode_dialog.show()
        application.processEvents()
        if transcode_dialog.width_input.isVisible() or transcode_dialog.preset.currentData() != 'mp4':
            raise AssertionError('Bundled conversion format controls failed')
        transcode_dialog.grab().save(str(report_path.with_name('h265_h264.png')))
        transcode_dialog.reject()
        report['h265_to_h264'] = True
        report['transcoded_video'] = str(converted_folder / converted[0]['file'])
        window.close()
        report.update(ok=True, english=english, chinese=chinese, cues=len(cues),
                      dictionary_words=len(english_frequencies()), colab_bundle=str(folder),
                      user_data=str(app_module.ROOT), stats=vars(stats))
    except Exception:
        import traceback
        report['error'] = traceback.format_exc()
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--self-test':
        raise SystemExit(self_test(sys.argv[2]))
    raise SystemExit(prepare_user_data().main())
