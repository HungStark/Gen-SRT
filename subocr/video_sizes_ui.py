"""Show frame sizes for the video files in a folder."""
from pathlib import Path

import av
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QHeaderView,
                               QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout)


VIDEO_SUFFIXES = {'.mp4', '.mkv', '.avi', '.mov', '.webm', '.m4v', '.ts',
                  '.m2ts', '.mts', '.mpg', '.mpeg', '.wmv', '.flv', '.3gp', '.mxf'}


class VideoSizesWorker(QThread):
    row_ready = Signal(str, str, bool)
    failed = Signal(str)

    def __init__(self, folder, parent):
        super().__init__(parent)
        self.folder = Path(folder)

    def run(self):
        try:
            paths = sorted((path for path in self.folder.iterdir()
                            if path.suffix.lower() in VIDEO_SUFFIXES and path.is_file()),
                           key=lambda path: (path.name.casefold(), path.name))
        except OSError as error:
            self.failed.emit(f'Không đọc được thư mục. {error}')
            return

        for path in paths:
            if self.isInterruptionRequested():
                return
            try:
                with av.open(str(path)) as container:
                    stream = next((stream for stream in container.streams.video
                                   if not stream.disposition & stream.disposition.attached_pic), None)
                    if stream is None:
                        self.row_ready.emit(path.name, 'Tệp không có hình video', False)
                    elif not stream.width or not stream.height:
                        self.row_ready.emit(path.name, 'Chưa xác định được kích thước', False)
                    else:
                        self.row_ready.emit(path.name, f'{stream.width} × {stream.height}', True)
            except (OSError, ValueError, av.FFmpegError):
                self.row_ready.emit(path.name, 'Không đọc được tệp', False)


class VideoSizesDialog(QDialog):
    def __init__(self, folder, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Kích thước khung hình video')
        self.resize(690, 450)
        self.error_count = 0
        self.scan_failed = self.close_requested = False

        layout = QVBoxLayout(self)
        folder_label = QLabel(self)
        folder_label.setTextFormat(Qt.PlainText)
        folder_label.setText(str(folder))
        folder_label.setWordWrap(True)
        folder_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(folder_label)

        self.table = QTableWidget(0, 2, self)
        self.table.setHorizontalHeaderLabels(['Tên video', 'Kích thước (px)'])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        layout.addWidget(self.table, 1)

        self.status = QLabel('Đang kiểm tra…', self)
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, self)
        buttons.button(QDialogButtonBox.Close).setText('Đóng')
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.worker = VideoSizesWorker(folder, self)
        self.worker.row_ready.connect(self.add_row)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.scan_finished)
        self.worker.start()

    def add_row(self, name, size, readable):
        row = self.table.rowCount()
        self.table.insertRow(row)
        name_item = QTableWidgetItem(name)
        name_item.setToolTip(name)
        self.table.setItem(row, 0, name_item)
        self.table.setItem(row, 1, QTableWidgetItem(size))
        self.error_count += int(not readable)

    def show_error(self, message):
        self.scan_failed = True
        self.status.setText(message)

    def scan_finished(self):
        if self.close_requested:
            super().reject()
        elif not self.scan_failed:
            count = self.table.rowCount()
            if count == 0:
                self.status.setText('Thư mục này không có tệp video được hỗ trợ.')
            elif self.error_count:
                self.status.setText(f'{count} tệp video · {self.error_count} tệp chưa xác định được kích thước')
            else:
                self.status.setText(f'{count} video')

    def reject(self):
        if self.worker.isRunning():
            self.close_requested = True
            self.worker.requestInterruption()
            self.status.setText('Đang dừng kiểm tra…')
        else:
            super().reject()
