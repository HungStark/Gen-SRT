"""Actual Qt controls -> filtered OCR -> exported portable Colab runner."""
import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app import MainWindow, configure_app
from subocr.colab import export_bundle, load_result, read_json
from subocr.core import prepare_ocr_image
from test_ocr import watermark_frame

root = Path('test_artifacts/brightness').resolve()
root.mkdir(exist_ok=True)
application = QApplication([])
configure_app(application)
window = MainWindow()
assert not window.brightness_check.isChecked()
window.brightness_check.setChecked(True)
window.update_filter_preview()
assert not window.filter_test_button.isEnabled()

with tempfile.TemporaryDirectory(dir=root) as temporary:
    folder = Path(temporary)
    video = folder / 'Demo logo.mp4'
    frame, expected, logo = watermark_frame()
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, (960, 160))
    assert writer.isOpened()
    for _ in range(12):
        writer.write(frame)
    writer.release()
    window.open_video(video)
    window.canvas.roi = (0, 0, 960, 160)
    window.language.setCurrentIndex(1)
    window.brightness_slider.setValue(205)
    assert window.brightness_value.value() == 205
    window.brightness_value.setValue(200)
    assert window.brightness_slider.value() == 200
    original = window.canvas.frame.copy()
    window.update_filter_preview()
    window.options_dialog.show()
    application.processEvents()
    assert window.filter_test_button.isEnabled()
    cfg = window.settings(False)
    expected_image = prepare_ocr_image(original, cfg)
    assert window.filter_processed.preview_image.width() == expected_image.shape[1]
    preview_rgb = window.filter_processed.preview_image
    pixels = np.frombuffer(preview_rgb.constBits(), dtype=np.uint8).reshape(preview_rgb.height(), preview_rgb.bytesPerLine())
    np.testing.assert_array_equal(pixels[:, :preview_rgb.width() * 3].reshape(expected_image.shape), cv2.cvtColor(expected_image, cv2.COLOR_BGR2RGB))
    np.testing.assert_array_equal(original, window.canvas.frame)
    QTest.mouseClick(window.filter_test_button, Qt.LeftButton)
    assert not window.options_body.isEnabled()
    limit = time.monotonic() + 60
    while window.worker is not None:
        application.processEvents()
        time.sleep(.03)
        assert time.monotonic() < limit
    assert window.options_body.isEnabled()
    assert window.filter_preview_result.text() == expected, window.filter_preview_result.text()
    assert window.preview_bands
    window.options_dialog.grab().save(str(root / 'options.png'))
    assert window.options_dialog.width() >= 620
    window.options_dialog.reject()
    cfg = window.settings()
    bundle = export_bundle(folder, video, cfg, 960, 160, 1.2)
    extracted = folder / 'unpacked'
    with zipfile.ZipFile(bundle / 'sublens_colab_Demo logo.zip') as archive:
        archive.extractall(extracted)
    assert read_json(extracted / 'job.json')['settings']['brightness_min'] == 200
    output = folder / 'output'
    subprocess.run([sys.executable, '-X', 'utf8', str(extracted / 'colab/run_job.py'),
                    '--job', str(extracted / 'job.json'), '--video', str(video),
                    '--output', str(output), '--cpu'], check=True)
    loaded, cues, stats, device = load_result(output / 'result.sublens.json', video)
    assert loaded.brightness_min == 200 and device == 'cpu'
    assert len(cues) == 1 and cues[0].text == expected, cues
    window.brightness_check.setChecked(False)
    window.update_filter_preview()
    assert window.settings().brightness_min is None
    assert window.filter_preview_panel.isHidden()
    window.close()
print('Brightness GUI passed: live images, slider/spin, actual OCR, source preserved and exported Colab runner.')
