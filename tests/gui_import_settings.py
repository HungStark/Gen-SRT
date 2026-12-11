"""Restore every OCR parameter from imported JSON/ZIP, including hidden parameters."""
import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import tempfile
import uuid
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
from app import MainWindow, configure_app
from subocr.colab import ROOT, video_metadata, write_result, validate_job
from subocr.core import Cue, Settings, Observation
from subocr.video import ScanStats

artifacts = ROOT / 'test_artifacts/import_settings'
artifacts.mkdir(exist_ok=True)
application = QApplication([])
configure_app(application)
window = MainWindow()
video = ROOT / 'test_artifacts/demo_en.mp4'
window.open_video(video)
window.show()
cfg = Settings((25, 340, 900, 180), 'en', interval=.25, confidence=.7734,
               line_bands=[(.65, .18), (.88, .12)], color=(250, 240, 230),
               color_tolerance=45, min_duration=.12, algorithm='linear',
               boundary_precision=.06, device='gpu', model_size='medium', brightness_min=210,
               centered_subtitles=True)
cues = [Cue(.5, 1.5, 'Hello world.', .96)]

with tempfile.TemporaryDirectory(dir=artifacts) as temporary:
    folder = Path(temporary)
    path = folder / 'result.sublens.json'
    job = dict(schema=1, kind='sublens-colab-job', job_id=uuid.uuid4().hex, reusable=False,
               ocr='PP-OCRv6', video=video_metadata(video), settings=asdict(cfg))
    write_result(path, job, cues, ScanStats(ocr_calls=5), 'cuda')
    archive_path = folder / 'Video.zip'
    with zipfile.ZipFile(archive_path, 'w') as archive:
        archive.write(path, 'Video/result.sublens.json')

    def import_path(value, response=QMessageBox.Yes, *, platform='colab'):
        with patch.object(QFileDialog, 'getOpenFileName', return_value=(str(value), '')), \
                patch.object(QMessageBox, 'question', return_value=response):
            getattr(window, f'{platform}_import_action').trigger()

    import_path(archive_path)
    assert asdict(window.settings()) == asdict(cfg), (window.settings(), cfg)
    assert window.language.currentData() == 'en'
    assert window.color_check.isChecked() and window.selected_color == cfg.color
    assert window.brightness_check.isChecked() and window.brightness_value.value() == 210
    assert window.centered_subtitles_check.isChecked()
    assert window.ocr_device.currentData() == 'gpu' and window.ocr_model.currentData() == 'medium'
    assert window.lock_line.isChecked() and window.line_picker.count() == 2
    assert len(window.cues) == 1 and window.undo_stack == []
    QTest.qWait(100)  # Debounced image updates must not erase the restored bands.
    assert asdict(window.settings()) == asdict(cfg)
    with patch.object(window, 'start_job') as start:
        window.preview()
        assert asdict(start.call_args.args[2]) == asdict(cfg)
    window.worker = SimpleNamespace(cfg=cfg)
    window.job_done((None, Observation(), 'preview'))
    window.worker = None
    assert asdict(window.settings()) == asdict(cfg)
    assert window.line_picker.count() == 2
    window.options_dialog.show()
    application.processEvents()
    window.options_dialog.grab().save(str(artifacts / 'options.png'))
    window.options_dialog.reject()

    # Imported line positions remain selectable without manufacturing OCR detections.
    window.line_picker.item(0).setCheckState(Qt.Unchecked)
    assert window.settings().line_bands == [cfg.line_bands[1]]
    window.line_picker.item(0).setCheckState(Qt.Checked)
    assert window.settings().line_bands == cfg.line_bands

    # No additional preview is required to re-export the restored locked positions.
    with patch.object(QFileDialog, 'getExistingDirectory', return_value=str(folder)), \
            patch.object(QMessageBox, 'information'):
        window.colab_export_action.trigger()
        window.kaggle_export_action.trigger()
        window.kaggle_reusable_action.trigger()
    for platform, reusable in [('Colab', [False]), ('Kaggle', [False, True])]:
        exported_modes = []
        for bundle in folder.glob(f'SubLens_{platform}_*'):
            assert (bundle / f'SubLens_{platform}.ipynb').is_file()
            with zipfile.ZipFile(bundle / f'sublens_{platform.lower()}_demo_en.zip') as archive:
                job_data = json.loads(archive.read('job.json'))
            assert asdict(validate_job(job_data)) == asdict(cfg)
            exported_modes.append(job_data['reusable'])
        assert sorted(exported_modes) == reusable

    # A canceled replacement does not change settings or results.
    disabled = replace(cfg, roi=(30, 350, 880, 170), language='zh', color=None,
                       brightness_min=None, line_bands=[], confidence=0, model_size='tiny', device='cpu',
                       centered_subtitles=False)
    job['settings'] = asdict(disabled)
    write_result(path, job, cues, ScanStats(), 'cpu')
    import_path(path, QMessageBox.No)
    assert asdict(window.settings()) == asdict(cfg)
    assert window.cues == cues

    # Plain JSON and disabled filters reset previous enabled values, including a 0 threshold.
    import_path(path, platform='kaggle')
    assert asdict(window.settings()) == asdict(disabled)
    assert 'kết quả Kaggle' in window.log.toPlainText()
    assert not window.color_check.isChecked() and window.selected_color is None
    assert not window.brightness_check.isChecked()
    assert not window.centered_subtitles_check.isChecked()
    assert not window.brightness_slider.isEnabled()
    assert not window.lock_line.isChecked() and window.line_picker.count() == 0
    assert window.canvas.lines == []

    # Malformed imports leave the restored controls unchanged.
    path.write_text('{}', encoding='utf-8')
    with patch.object(QMessageBox, 'warning') as warning:
        import_path(path)
        assert warning.called
    assert asdict(window.settings()) == asdict(disabled)

    # Subsequent edits retain imported parameters that have no editor in Options.
    window.confidence.setValue(.85)
    assert window.settings().interval == cfg.interval
    assert window.settings().color_tolerance == cfg.color_tolerance
    window.open_video(video)
    assert window.settings().interval == .5
window.close()
print('Import settings passed: ZIP/JSON, exact settings, controls, locked bands, re-export, cancel and invalid file.')
