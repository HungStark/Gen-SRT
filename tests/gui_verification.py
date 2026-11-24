import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import uuid
import time
import zipfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
from app import MainWindow, configure_app
from subocr.core import Settings, Cue
from subocr.colab import write_result, video_metadata, load_result, load_review_candidates
from subocr.verification import ReviewCandidate
from subocr.verification_ui import VerificationDialog
from subocr.video import ScanStats

root = Path('test_artifacts/verification').resolve()
root.mkdir(exist_ok=True)
application = QApplication([])
configure_app(application)
window = MainWindow()
video = Path('test_artifacts/demo_zh.mp4').resolve()
window.open_video(video)
window.show()
window.canvas.roi = (20, 410, 920, 110)
for milliseconds in (800, 2400):
    window.slider.setValue(milliseconds)
    window.capture_current_style()
    limit = time.monotonic()+60
    while window.worker is not None:
        application.processEvents()
        time.sleep(.03)
        assert time.monotonic() < limit
assert window.subtitle_style and window.subtitle_style['samples'] >= 2
cfg = window.settings()
job = dict(schema=1, kind='sublens-colab-job', job_id=uuid.uuid4().hex,
           reusable=False, video=video_metadata(video), settings=asdict(cfg), ocr='PP-OCRv6')
with tempfile.TemporaryDirectory(dir=root) as temporary:
    folder = Path(temporary)
    path = folder/'result.sublens.json'
    write_result(path, job, [Cue(.4, 1.6, '请所有同学立刻停止军训', .99), Cue(2, 2.125, '7', .99)],
                 ScanStats(), 'cuda', [ReviewCandidate(Cue(3, 3.125, '酒', .79), '1–2 ký tự nghi vấn')])
    archive = folder/'result.zip'
    with zipfile.ZipFile(archive, 'w') as stream:
        stream.write(path, 'Video/result.sublens.json')
    def import_result(value):
        with patch.object(QFileDialog, 'getOpenFileName', return_value=(str(value), '')), \
                patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes):
            window.import_colab()
    import_result(archive)
    assert len(window.cues) == 1 and len(window.review_candidates) == 2
    assert window.review_button.isEnabled() and window.verify_subtitles_check.isChecked()
    assert window.settings().subtitle_style == cfg.subtitle_style
    dialog = VerificationDialog(window)
    dialog.show()
    application.processEvents()
    dialog.grab().save(str(root/'review_dialog.png'))
    dialog.table.item(0, 2).setText('好')
    assert window.review_candidates[0].cue.text == '好'
    dialog.table.selectRow(0)
    dialog.keep_selected()
    assert [cue.text for cue in window.cues] == ['请所有同学立刻停止军训', '好']
    assert window.cues[-1].edited and len(window.review_candidates) == 1
    dialog.reject()
    window.undo()
    assert len(window.cues) == 1 and len(window.review_candidates) == 2
    assert window.accept_review_candidates([0])
    saved = folder/'saved.sublens.json'
    window.write_current_result(saved)
    assert len(load_review_candidates(saved)) == 1
    assert len(load_result(saved, video)[1]) == 2
    import_result(saved)
    assert len(window.cues) == 2 and len(window.review_candidates) == 1  # Confirmed short text stays accepted.
    assert window.settings().subtitle_style == cfg.subtitle_style
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.No), \
            patch.object(QFileDialog, 'exec') as file_dialog:
        window.export()
        assert not file_dialog.called
    window.discard_review_candidates([0])
    assert not window.review_candidates
    window.undo()
    assert len(window.review_candidates) == 1
    window.close()
print('Verification GUI passed: legacy ZIP cleanup, review/edit/keep/discard/undo, JSON roundtrip, SRT confirmation.')
