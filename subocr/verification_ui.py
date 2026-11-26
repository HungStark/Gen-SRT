"""Review uncertain OCR separately from the subtitles that will be exported."""
import base64
from dataclasses import replace

from PySide6.QtCore import Qt, QTimer, QItemSelectionModel
from PySide6.QtGui import QPixmap, QShortcut, QKeySequence
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QTableWidget,
                              QTableWidgetItem, QHeaderView, QAbstractItemView, QPushButton,
                              QDialogButtonBox, QMessageBox)
from .core import timestamp
from .editing import parse_time, cue_errors
from .verification import is_number_only


class VerificationDialog(QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.setWindowTitle('Phụ đề cần kiểm tra · chưa đưa vào SRT')
        self.resize(850, 560)
        layout = QVBoxLayout(self)
        hint = QLabel('Chọn dòng để xem khung hình. Có thể sửa chữ/thời gian trước khi Giữ; dùng Ctrl/Shift để chọn nhiều dòng.')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['Bắt đầu', 'Kết thúc', 'Nội dung', 'Lý do kiểm tra'])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 110)
        self.table.setColumnWidth(1, 110)
        self.table.setColumnWidth(2, 110)
        self.table.itemSelectionChanged.connect(self.show_evidence)
        self.table.itemChanged.connect(self.edit_candidate)
        layout.addWidget(self.table, 1)
        self.image = QLabel('Chọn một dòng để xem ảnh vùng đọc.')
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setFixedHeight(145)
        self.image.setStyleSheet('background: white; color: black;')
        self.pixmap = QPixmap()
        layout.addWidget(self.image)
        actions = QHBoxLayout()
        self.keep_button = QPushButton('Giữ đã chọn')
        self.drop_button = QPushButton('Bỏ đã chọn')
        self.drop_numbers_button = QPushButton('Bỏ tất cả câu số <90%')
        self.drop_numbers_button.setToolTip('Chỉ bỏ câu toàn chữ số có điểm OCR gốc dưới 90%. Giữ câu chữ và câu số từ 90% trở lên.')
        save_button = QPushButton('Lưu JSON kết quả…')
        for button, callback in ((self.keep_button, self.keep_selected), (self.drop_button, self.drop_selected),
                                 (self.drop_numbers_button, self.drop_low_confidence_numbers),
                                 (save_button, owner.save_review_result)):
            button.clicked.connect(callback)
            actions.addWidget(button)
        layout.addLayout(actions)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.undo_button = buttons.addButton('Hoàn tác', QDialogButtonBox.ActionRole)
        self.undo_button.setAutoDefault(False)
        self.undo_button.setToolTip('Hoàn tác thay đổi gần nhất (Ctrl+Z).')
        self.undo_button.clicked.connect(self.undo)
        self.undo_shortcut = QShortcut(QKeySequence.Undo, self)
        self.undo_shortcut.activated.connect(self.undo)
        buttons.button(QDialogButtonBox.Close).setText('Đóng')
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.reload()

    def reload(self, anchor=None, scroll_position=None):
        if anchor is None:
            anchor = max(0, self.table.currentRow())
        if scroll_position is None:
            scroll_position = self.table.verticalScrollBar().value()
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.owner.review_candidates))
        for row, value in enumerate(self.owner.review_candidates):
            cue = value.cue
            for col, text in enumerate((timestamp(cue.start), timestamp(cue.end), cue.text, value.reason)):
                item = QTableWidgetItem(text)
                if col == 3:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                item.setToolTip(value.reason + f'\nĐiểm OCR: {cue.confidence:.1%}. Khung đối chiếu: {value.sample_count}.')
                self.table.setItem(row, col, item)
        self.table.resizeRowsToContents()
        self.table.clearSelection()
        if self.table.rowCount():
            anchor = min(anchor, self.table.rowCount()-1)
            self.table.setCurrentCell(anchor, 2, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
            self.table.verticalScrollBar().setValue(scroll_position)
            QTimer.singleShot(0, self.show_evidence)
        else:
            self.pixmap = QPixmap()
            self.scale_image()
        self.table.blockSignals(False)
        self.update_actions()

    def update_actions(self):
        has_rows = bool(self.owner.review_candidates)
        self.keep_button.setEnabled(has_rows)
        self.drop_button.setEnabled(has_rows)
        self.drop_numbers_button.setEnabled(any(is_number_only(item.cue.text) and item.cue.confidence < .90
                                               for item in self.owner.review_candidates))
        can_undo = self.owner.worker is None and bool(self.owner.undo_stack)
        self.undo_button.setEnabled(can_undo)
        self.undo_shortcut.setEnabled(can_undo)

    def undo(self):
        self.owner.undo()
        self.reload()

    def rows(self):
        return sorted(index.row() for index in self.table.selectionModel().selectedRows())

    def show_evidence(self):
        if not self.isVisible():
            return
        rows = self.rows()
        if not rows or rows[0] >= len(self.owner.review_candidates):
            return
        value = self.owner.review_candidates[rows[0]]
        self.owner.slider.setValue(round(value.cue.start*1000))
        self.pixmap = QPixmap()
        if value.image_jpeg:
            self.pixmap.loadFromData(base64.b64decode(value.image_jpeg), 'JPEG')
        if self.pixmap.isNull() and self.owner.canvas.frame is not None:
            from PySide6.QtGui import QImage
            import cv2
            cfg = self.owner.last_result_settings or self.owner.settings()
            x, y, w, h = cfg.roi
            pixels = cv2.cvtColor(self.owner.canvas.frame[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)
            if pixels.size:
                image = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0], QImage.Format_RGB888)
                self.pixmap = QPixmap.fromImage(image.copy())
        self.scale_image()

    def scale_image(self):
        if not self.table.rowCount():
            self.image.setText('Không còn phụ đề cần kiểm tra.')
        elif self.pixmap.isNull():
            self.image.setText('Không có ảnh lưu. Khung hình gốc được mở ở cửa sổ chính.')
        else:
            self.image.setPixmap(self.pixmap.scaled(self.image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'pixmap'):
            self.scale_image()

    def edit_candidate(self, item):
        row, col = item.row(), item.column()
        if col == 3 or row >= len(self.owner.review_candidates):
            return
        previous = self.owner.review_candidates[row].cue
        try:
            value = replace(previous, **({'start': parse_time(item.text())} if col == 0 else
                                        {'end': parse_time(item.text())} if col == 1 else {'text': item.text()}), edited=True)
            if cue_errors([value]):
                raise ValueError('Thời gian hoặc nội dung không hợp lệ.')
        except ValueError as error:
            QMessageBox.warning(self, 'Chưa sửa được', str(error))
            self.reload()
            return
        self.owner.store_undo()
        self.owner.review_candidates[row].cue = value
        self.owner.update_actions()
        self.update_actions()

    def keep_selected(self):
        rows = self.rows()
        anchor, scroll = self.position_after_removal(rows)
        if self.owner.accept_review_candidates(rows):
            self.reload(anchor, scroll)

    def drop_selected(self):
        rows = self.rows()
        if rows:
            anchor, scroll = self.position_after_removal(rows)
            self.owner.discard_review_candidates(rows)
            self.reload(anchor, scroll)

    def position_after_removal(self, rows):
        current = max(0, self.table.currentRow())
        return max(0, current-sum(row < current for row in rows)), self.table.verticalScrollBar().value()

    def drop_low_confidence_numbers(self):
        rows = [row for row, item in enumerate(self.owner.review_candidates)
                if is_number_only(item.cue.text) and item.cue.confidence < .90]
        if not rows:
            return
        if QMessageBox.question(self, 'Bỏ câu toàn số dưới 90%?',
                               f'Bỏ {len(rows)} câu chỉ toàn chữ số có điểm OCR dưới 90%. '
                               'Các câu chữ và câu số từ 90% trở lên được giữ nguyên. Có thể bấm Hoàn tác.',
                               QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            anchor, scroll = self.position_after_removal(rows)
            self.owner.discard_review_candidates(rows)
            self.reload(anchor, scroll)
