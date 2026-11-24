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
                               ('Bỏ toàn bộ', self.drop_all), ('Lưu JSON kết quả…', owner.save_review_result)]:
            button = QPushButton(text)
            button.clicked.connect(callback)
            actions.addWidget(button)
        layout.addLayout(actions)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.button(QDialogButtonBox.Close).setText('Đóng')
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.reload()

    def reload(self):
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
        self.table.blockSignals(False)
        self.table.resizeRowsToContents()
        if self.table.rowCount():
            self.table.selectRow(0)
            QTimer.singleShot(0, self.show_evidence)
        else:
            self.accept()

    def rows(self):
        return sorted(index.row() for index in self.table.selectionModel().selectedRows())

    def show_evidence(self):
        rows = self.rows()
        if not rows:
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

    def keep_selected(self):
        if self.owner.accept_review_candidates(self.rows()):
            self.reload()

    def drop_selected(self):
        self.owner.discard_review_candidates(self.rows())
        self.reload()

    def drop_all(self):
        if QMessageBox.question(self, 'Bỏ toàn bộ nghi vấn?',
                               'Các đoạn này sẽ bị loại khỏi lượt kết quả hiện tại. Có thể Hoàn tác ở cửa sổ chính.',
                               QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            self.owner.discard_review_candidates(list(range(len(self.owner.review_candidates))))
            self.reload()
