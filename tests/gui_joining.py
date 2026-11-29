import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from pathlib import Path
import shutil
import sys
import tempfile
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QFileDialog, QLineEdit
from app import MainWindow, configure_app
from subocr.join_ui import JoinVideoDialog

root = Path(__file__).resolve().parents[1]
application = QApplication([])
application.setPalette(QPalette(QColor('#252525')))
configure_app(application)
window = MainWindow()
assert window.single_join_video_action.isEnabled() and window.join_video_action.isEnabled()
with tempfile.TemporaryDirectory(dir=root / 'test_artifacts') as temporary:
    directory = Path(temporary)
    paths = [directory / '10.mp4', directory / '2.mp4', directory / '1.mp4']
    for path in paths:
        shutil.copyfile(root / 'test_artifacts/demo_en.mp4', path)
    dialog = JoinVideoDialog(window)
    dialog.show()
    application.processEvents()
    for editor in dialog.findChildren(QLineEdit):
        assert editor.palette().color(QPalette.Base).name() == '#ffffff'
        assert editor.palette().color(QPalette.Text).name() == '#000000'
    dialog.width_input.setValue(400)
    dialog.height_input.setValue(200)
    assert dialog.preset.currentData() is None
    with patch.object(QFileDialog, 'getOpenFileNames', return_value=([str(p) for p in paths], '')):
        dialog.add_button.click()
    assert [p.name for p in dialog.paths] == ['1.mp4', '2.mp4', '10.mp4']
    dialog.destination.setText(str(directory))
    dialog.start_button.click()
    assert dialog.worker is not None and not dialog.width_input.isEnabled()
    deadline = time.monotonic()+60
    while dialog.worker is not None:
        application.processEvents()
        time.sleep(.02)
        if time.monotonic() > deadline:
            dialog.stop()
            raise AssertionError('Joining timed out')
    assert dialog.result_folder, dialog.status.text()
    assert (dialog.result_folder / 'Phan_001.mp4').is_file()
    assert dialog.start_button.isEnabled() and dialog.open_button.isEnabled()
    application.processEvents()
    dialog.grab().save(str(root / 'test_artifacts/join_video_dialog.png'))
    dialog.width_input.setValue(960)
    dialog.height_input.setValue(540)
    dialog.start_button.click()
    deadline = time.monotonic()+60
    while dialog.worker is not None:
        application.processEvents()
        time.sleep(.02)
        if time.monotonic() > deadline:
            dialog.stop()
            raise AssertionError('Fast joining timed out')
    import json
    report = json.loads((dialog.result_folder / 'ket_qua_ghep_video.json').read_text(encoding='utf-8'))
    assert report['videos'][0]['method'] == 'stream_copy', report
    assert '1 phần ghép nhanh' in dialog.status.text()
    dialog.reject()
window.close()
print('Joining GUI passed: custom resolution, natural sorting, actual worker and output.')
