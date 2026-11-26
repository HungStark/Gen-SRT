"""Confidence policy on legacy imports, selective bulk delete and stable review navigation."""
import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import uuid
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QAbstractItemView, QLineEdit
from app import MainWindow, configure_app
from subocr.core import Cue, Settings
from subocr.colab import write_result, video_metadata
from subocr.verification import ReviewCandidate
from subocr.verification_ui import VerificationDialog
from subocr.video import ScanStats

root = Path('test_artifacts/verification_rules').resolve()
root.mkdir(exist_ok=True)
application = QApplication([])
application.setPalette(QPalette(QColor('#252525')))
configure_app(application)
window = MainWindow()
video = Path('test_artifacts/demo_zh.mp4').resolve()
window.open_video(video)
window.show()
job = dict(schema=1, kind='sublens-colab-job', job_id=uuid.uuid4().hex, reusable=False,
           ocr='PP-OCRv6', video=video_metadata(video), settings=asdict(Settings(window.canvas.roi)))
with tempfile.TemporaryDirectory(dir=root) as temporary:
    path = Path(temporary)/'legacy.sublens.json'
    reviews = [ReviewCandidate(Cue(.1, .14, '好', .90001, review=True), 'Old short rule'),
               ReviewCandidate(Cue(.2, .24, '你好', .80001, review=True), 'Old short rule'),
               ReviewCandidate(Cue(.3, .34, '酒', .90, review=True), 'Boundary'),
               ReviewCandidate(Cue(.4, .44, '7', .99, review=True), 'Number'),
               ReviewCandidate(Cue(.5, .54, '一', .99, review=True), 'Horizontal stroke')]
    write_result(path, job, [], ScanStats(), 'cuda', reviews)
    with patch.object(QFileDialog, 'getOpenFileName', return_value=(str(path), '')):
        window.import_colab()
    assert [cue.text for cue in window.cues] == ['好', '你好']
    assert [item.cue.text for item in window.review_candidates] == ['酒', '7', '一']

    window.cues = []
    window.review_candidates = [ReviewCandidate(Cue(i*.04, i*.04+.02, str(i), .99), 'Number') for i in range(90)]
    window.fill_table()
    dialog = VerificationDialog(window)
    dialog.show()
    application.processEvents()
    dialog.table.selectRow(40)
    dialog.table.scrollToItem(dialog.table.item(40, 0), QAbstractItemView.PositionAtCenter)
    application.processEvents()
    scroll = dialog.table.verticalScrollBar().value()
    assert scroll > 0
    dialog.drop_selected()
    application.processEvents()
    assert dialog.table.currentRow() == 40
    assert dialog.rows() == [40]
    assert dialog.table.item(40, 2).text() == '41'
    assert dialog.table.verticalScrollBar().value() == scroll

    dialog.table.selectRow(40)
    selection = dialog.table.selectionModel()
    selection.select(dialog.table.model().index(42, 0), QItemSelectionModel.Select | QItemSelectionModel.Rows)
    dialog.table.setCurrentCell(42, 2, QItemSelectionModel.NoUpdate)
    assert dialog.rows() == [40, 42]
    dialog.drop_selected()
    application.processEvents()
    assert dialog.table.currentRow() == 41
    dialog.table.selectRow(dialog.table.rowCount()-1)
    dialog.drop_selected()
    application.processEvents()
    assert dialog.table.currentRow() == dialog.table.rowCount()-1
    dialog.reject()

    window.review_candidates = [ReviewCandidate(Cue(i*.2, i*.2+.1, text, score), 'Test')
                                for i, (text, score) in enumerate([
                                    ('7', .899999), ('13', .90), ('9', .99), ('1 9', .4),
                                    ('酒', .7), ('你好', .6), ('A1', .1), ('一', .7)])]
    window.fill_table()
    dialog = VerificationDialog(window)
    dialog.show()
    application.processEvents()
    assert '90%' in dialog.drop_numbers_button.text()
    dialog.table.selectRow(4)
    original = [item.cue.text for item in window.review_candidates]
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.No):
        dialog.drop_low_confidence_numbers()
    assert [item.cue.text for item in window.review_candidates] == original
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes):
        dialog.drop_low_confidence_numbers()
    application.processEvents()
    assert [item.cue.text for item in window.review_candidates] == ['13', '9', '酒', '你好', 'A1', '一']
    assert dialog.table.currentRow() == 2 and dialog.table.item(2, 2).text() == '酒'
    assert not dialog.drop_numbers_button.isEnabled()
    dialog.grab().save(str(root/'review_rules.png'))
    dialog.table.item(2, 2).setText('2')
    assert dialog.drop_numbers_button.isEnabled()
    dialog.table.item(2, 2).setText('酒')
    assert not dialog.drop_numbers_button.isEnabled()
    dialog.undo_button.click()
    dialog.undo_button.click()
    dialog.undo_button.click()
    assert [item.cue.text for item in window.review_candidates] == original
    dialog.reject()

    window.undo_stack.clear()
    window.review_candidates = [ReviewCandidate(Cue(1, 2, '酒', .79), 'Test')]
    dialog = VerificationDialog(window)
    dialog.show()
    application.processEvents()
    assert not dialog.undo_button.isEnabled()
    dialog.table.editItem(dialog.table.item(0, 2))
    application.processEvents()
    editor = next(widget for widget in dialog.table.findChildren(QLineEdit) if widget.isVisible())
    assert editor.palette().color(QPalette.Base).name() == '#ffffff'
    assert editor.palette().color(QPalette.Text).name() == '#000000'
    dialog.grab().save(str(root/'review_light_edit.png'))
    editor.setText('7')
    QTest.keyClick(editor, Qt.Key_Return)
    application.processEvents()
    assert window.review_candidates[0].cue.text == '7' and dialog.drop_numbers_button.isEnabled()
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes):
        dialog.drop_numbers_button.click()
    assert not window.review_candidates and dialog.isVisible() and dialog.undo_button.isEnabled()
    dialog.undo_button.click()
    assert window.review_candidates[0].cue.text == '7'
    dialog.table.setFocus()
    QTest.keyClick(dialog.table, Qt.Key_Z, Qt.ControlModifier)
    assert window.review_candidates[0].cue.text == '酒' and dialog.rows() == [0]
    assert not dialog.undo_button.isEnabled()
    dialog.keep_button.click()
    assert not window.review_candidates and dialog.isVisible() and window.cues[0].text == '酒'
    dialog.undo_button.click()
    assert not window.cues and window.review_candidates[0].cue.text == '酒'
    dialog.drop_button.click()
    assert not window.review_candidates and dialog.isVisible()
    dialog.undo_button.click()
    assert window.review_candidates[0].cue.text == '酒'
    dialog.reject()
late_dialog = VerificationDialog(window)
late_dialog.reject()
window.review_candidates = []
late_dialog.show_evidence()
application.processEvents()
window.close()
print('Verification rules GUI passed: legacy import, strict thresholds, selective bulk delete, undo and cursor/scroll retention.')
