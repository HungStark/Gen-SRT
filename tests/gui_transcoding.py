import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication, QFileDialog
from app import MainWindow, configure_app
from subocr.transcode_ui import TranscodeVideoDialog
from test_transcoding import make_hevc
from subocr.transcoding import probe_conversion

root = Path(__file__).resolve().parents[1]
output = root/'test_artifacts/transcoding'
output.mkdir(exist_ok=True)
application = QApplication([])
configure_app(application)
window = MainWindow()
assert window.transcode_video_action.isEnabled()
assert window.join_video_action.isEnabled() and window.single_join_video_action.isEnabled()
with patch.object(TranscodeVideoDialog, 'exec', return_value=0) as modal:
    window.transcode_video_action.trigger()
    assert modal.call_count == 1
with tempfile.TemporaryDirectory(dir=output) as temporary:
    directory = Path(temporary)
    paths = [make_hevc(directory/'2.mp4'), make_hevc(directory/'1.mp4')]
    dialog = TranscodeVideoDialog(window)
    dialog.show()
    application.processEvents()
    assert not dialog.width_input.isVisible() and not dialog.height_input.isVisible()
    assert dialog.preset.isVisible() and dialog.preset.currentData() == 'mp4'
    dialog.preset.setCurrentIndex(1)
    assert dialog.preset.currentData() == 'mkv'
    dialog.preset.setCurrentIndex(0)
    with patch.object(QFileDialog, 'getOpenFileNames', return_value=([str(p) for p in paths], '')):
        dialog.add_button.click()
    assert [p.name for p in dialog.paths] == ['1.mp4', '2.mp4']
    dialog.destination.setText(str(directory))
    dialog.start_button.click()
    assert dialog.worker is not None and not dialog.preset.isEnabled()
    deadline = time.monotonic()+60
    while dialog.worker is not None:
        application.processEvents()
        time.sleep(.02)
        if time.monotonic() > deadline:
            dialog.stop()
            raise AssertionError('Conversion timed out')
    assert dialog.result_folder, dialog.status.text()
    targets = sorted(dialog.result_folder.glob('*.mp4'))
    assert len(targets) == 2
    assert all(probe_conversion(p)['codec'] == 'h264' for p in targets)
    assert dialog.open_button.isEnabled() and dialog.start_button.isEnabled()
    assert dialog.preset.isEnabled()
    application.processEvents()
    dialog.grab().save(str(output/'dialog.png'))
    dialog.reject()
window.close()
print('H.265 conversion GUI passed: new menu, batch selection, MP4/MKV, real worker and H.264 results.')
