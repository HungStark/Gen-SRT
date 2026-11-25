"""Review uncertain OCR separately from the subtitles that will be exported."""
import base64
from dataclasses import replace

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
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
        self.image.setStyleSheet('background: #10151c; color: white;')
        self.pixmap = QPixmap()
        layout.addWidget(self.image)
        actions = QHBoxLayout()
        for text, callback in [('Giữ đã chọn', self.keep_selected), ('Bỏ đã chọn', self.drop_selected),
                               ('Bỏ tất cả câu số <90%', self.drop_low_confidence_numbers), ('Lưu JSON kết quả…', owner.save_review_result)]:
            button = QPushButton(text)
            button.clicked.connect(callback)
            if callback == self.drop_low_confidence_numbers:
                self.drop_numbers_button = button
                button.setToolTip('Chỉ bỏ câu toàn chữ số có điểm OCR gốc dưới 90%. Giữ câu chữ và câu số từ 90% trở lên.')
            actions.addWidget(button)
        layout.addLayout(actions)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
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
        self.drop_numbers_button.setEnabled(any(is_number_only(item.cue.text) and item.cue.confidence < .90
                                               for item in self.owner.review_candidates))
        if self.table.rowCount():
            anchor = min(anchor, self.table.rowCount()-1)
            self.table.setCurrentCell(anchor, 2)
            self.table.selectRow(anchor)
            self.table.verticalScrollBar().setValue(scroll_position)
            self.table.blockSignals(False)
            QTimer.singleShot(0, self.show_evidence)
        else:
            self.table.blockSignals(False)
            self.accept()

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
        if self.pixmap.isNull():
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
        self.drop_numbers_button.setEnabled(any(is_number_only(candidate.cue.text) and candidate.cue.confidence < .90
                                               for candidate in self.owner.review_candidates))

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
                               'Các câu chữ và câu số từ 90% trở lên được giữ nguyên. Có thể Hoàn tác ở cửa sổ chính.',
                               QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            anchor, scroll = self.position_after_removal(rows)
            self.owner.discard_review_candidates(rows)
            self.reload(anchor, scroll)
