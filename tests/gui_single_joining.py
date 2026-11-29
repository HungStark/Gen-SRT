import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from pathlib import Path
import json
import shutil
import sys
import tempfile
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
from app import MainWindow, configure_app
from subocr.single_join_ui import SingleJoinVideoDialog

root = Path(__file__).resolve().parents[1]
output = root / 'test_artifacts/single_join'
output.mkdir(exist_ok=True)
application = QApplication([])
configure_app(application)
window = MainWindow()
assert not hasattr(window, 'resize_video_action')
assert window.single_join_video_action.isEnabled() and window.join_video_action.isEnabled()
with patch.object(SingleJoinVideoDialog, 'exec', return_value=0) as modal:
    window.single_join_video_action.trigger()
    assert modal.call_count == 1
with tempfile.TemporaryDirectory(dir=output) as temporary:
    directory = Path(temporary)
    paths = [directory / 'phan10.mp4', directory / 'phan2.mp4', directory / 'phan1.mp4']
    for path in paths:
        shutil.copyfile(root / 'test_artifacts/demo_en.mp4', path)
    dialog = SingleJoinVideoDialog(window)
    dialog.show()
    application.processEvents()
    assert not dialog.width_input.isVisible() and not dialog.height_input.isVisible()
    assert not dialog.preset.isVisible()
    with patch.object(QMessageBox, 'information') as information:
        dialog.start_button.click()
        assert information.call_count == 1 and dialog.worker is None
    with patch.object(QFileDialog, 'getOpenFileNames', return_value=([str(p) for p in paths], '')):
        dialog.add_button.click()
    assert [p.name for p in dialog.paths] == ['phan1.mp4', 'phan2.mp4', 'phan10.mp4']
    dialog.destination.setText(str(directory))
    dialog.start_button.click()
    assert dialog.worker is not None and not dialog.add_button.isEnabled()
    deadline = time.monotonic()+60
    while dialog.worker is not None:
        application.processEvents()
        time.sleep(.02)
        if time.monotonic() > deadline:
            dialog.stop()
            raise AssertionError('Single-video joining timed out')
    assert dialog.result_folder, dialog.status.text()
    report = json.loads((dialog.result_folder / 'ket_qua_ghep_nhanh.json').read_text(encoding='utf-8'))
    assert report['complete'] and len(report['videos']) == 1
    assert report['max_seconds'] is None
    assert report['videos'][0]['method'] == 'stream_copy'
    assert (dialog.result_folder / 'video_ghep.mp4').is_file()
    assert dialog.open_button.isEnabled() and dialog.start_button.isEnabled()
    application.processEvents()
    dialog.grab().save(str(output / 'dialog.png'))
    dialog.reject()
window.close()
print('Single-video joining GUI passed: replacement menu, part order, no resize controls, real worker and one output.')
