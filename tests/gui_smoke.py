import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from pathlib import Path
import sys
import time
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QPoint, Qt
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app import MainWindow, configure_app
from subocr.ui import ScanRangeDialog


def wait_job(app, window, timeout=90):
    limit = time.monotonic() + timeout
    while window.worker is not None:
        app.processEvents()
        time.sleep(.03)
        if time.monotonic() > limit:
            window.cancel_job()
            raise TimeoutError('GUI job did not finish')


def wait_until(condition, timeout=6):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError('Playback did not reach the expected state')
        QTest.qWait(20)


def check_playback_and_range(app, window):
    original = window.cues[:]
    window.table.selectRow(0)
    window.jump_to_cue(0, 2)
    assert abs(window.current_time - original[0].start) <= .001
    window.play_cue_button.click()
    wait_until(lambda: not window.canvas.playback_image.isNull())
    wait_until(lambda: window.player.playbackState() == QMediaPlayer.PausedState)
    assert abs(window.current_time - original[0].end) <= .002
    assert window.selected_rows() == [0]

    window.play_button.click()
    wait_until(lambda: window.selected_rows() == [1])
    assert original[1].start <= window.current_time < original[1].end
    window.play_button.click()
    assert not window.canvas.frame is None and window.canvas.playback_image.isNull()

    window.delete_selected()
    assert window.cues == [original[0], original[2]]
    assert window.lock_line.isChecked()
    old_bands = window.preview_bands
    window.preview_bands = [(.1, .05)]
    assert window.settings().line_bands == [(.1, .05)]

    def set_range(dialog):
        dialog.start_input.setText('00:00:01,750')
        dialog.end_input.setText('3.4')
        dialog.accept()
        return dialog.result()

    with patch.object(ScanRangeDialog, 'exec', set_range):
        window.run_range_button.click()
    worker = window.worker
    assert worker is not None and worker.time_range == (1.75, 3.4)
    assert worker.cfg.interval == .5 and worker.cfg.algorithm == 'adaptive'
    assert worker.cfg.line_bands == []
    wait_job(app, window)
    assert worker.stats.ocr_calls < worker.stats.decoded_frames
    assert window.settings().line_bands == [(.1, .05)]
    window.preview_bands = old_bands
    assert [cue.text for cue in window.cues] == [cue.text for cue in original], window.log.toPlainText()
    assert window.cues[0] is original[0] and window.cues[2] is original[2]
    assert abs(window.cues[1].start - 2.) <= .1 and abs(window.cues[1].end - 3.2) <= .1, window.cues[1]
    window.undo()
    assert window.cues == [original[0], original[2]]


def run():
    app = QApplication([])
    configure_app(app)
    def fail_dialog(*args):
        raise AssertionError(f'Unexpected dialog: {args[1:]}')
    QMessageBox.information = fail_dialog
    QMessageBox.warning = fail_dialog
    window = MainWindow()
    window.resize(1200, 760)
    window.show()
    app.processEvents()
    assert not window.split_video_action.isEnabled()
    window.open_video('test_artifacts/demo_dual.mp4')
    assert not window.split_video_action.isEnabled()
    assert window.video_path and window.language.currentData() == 'zh'
    assert not hasattr(window, 'reference_enabled')
    window.slider.setValue(800)
    app.processEvents()
    rect = window.canvas.display_rect()
    start = QPoint(round(rect.x() + rect.width() * .03), round(rect.y() + rect.height() * .76))
    end = QPoint(round(rect.x() + rect.width() * .97), round(rect.y() + rect.height() * .97))
    QTest.mousePress(window.canvas, Qt.LeftButton, pos=start)
    QTest.mouseMove(window.canvas, end)
    QTest.mouseRelease(window.canvas, Qt.LeftButton, pos=end)
    assert window.canvas.roi[1] > 400, window.canvas.roi
    window.preview()
    wait_job(app, window)
    assert window.preview_bands and window.line_picker.count() == 1, window.log.toPlainText()
    assert window.split_video_action.isEnabled()
    window.slider.setValue(1000)
    item = window.line_picker.item(0)
    item.setCheckState(Qt.Unchecked)
    assert not window.preview_bands
    assert not window.split_video_action.isEnabled()
    item.setCheckState(Qt.Checked)
    assert window.preview_bands
    assert window.settings().interval == .5 and window.settings().algorithm == 'adaptive'
    window.run_video()
    assert not window.edit_button.isEnabled() and not window.delete_button.isEnabled()
    wait_job(app, window)
    assert len(window.cues) == 3, window.log.toPlainText()
    assert window.last_scan_stats.ocr_calls < window.last_scan_stats.decoded_frames
    assert window.export_button.isEnabled()
    assert window.table.item(0, 2).text() == '请所有同学立刻停止军训'
    assert window.canvas.mapTo(window, QPoint(0, 0)).x() < window.table.mapTo(window, QPoint(0, 0)).x()
    window.table.selectRow(0)
    assert window.edit_button.isEnabled() and window.delete_button.isEnabled()
    assert not window.merge_button.isEnabled()
    window.grab().save('test_artifacts/app_preview.png')
    check_playback_and_range(app, window)
    window.language.setCurrentIndex(1)
    assert not window.preview_bands
    assert not window.split_video_action.isEnabled()
    window.slider.setValue(800)
    window.preview()
    wait_job(app, window)
    assert window.preview_bands and 'All students' in window.log.toPlainText()
    window.close()
    print('GUI passed: OCR, timestamp playback, row following, bounded OCR, undo and language switching.')


if __name__ == '__main__':
    run()
