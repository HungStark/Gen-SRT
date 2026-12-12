from __future__ import annotations

from bisect import bisect_right
import copy
from dataclasses import asdict, replace
import logging
from pathlib import Path
import threading
import zipfile
import uuid

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QRectF, QSize, QEvent, QTimer, QUrl, QItemSelectionModel
from PySide6.QtGui import QColor, QImage, QPixmap, QPainter, QPen, QFontDatabase, QFont, QShortcut, QKeySequence, QPalette
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QComboBox, QCheckBox, QDoubleSpinBox, QSpinBox, QSlider, QProgressBar,
    QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox, QSizePolicy,
    QPlainTextEdit, QGroupBox, QAbstractItemView, QListWidget, QListWidgetItem,
    QSplitter, QDialog, QDialogButtonBox, QStyledItemDelegate, QMenu, QColorDialog, QFormLayout, QLineEdit,
)

from .core import OcrEngine, Settings, write_srt, timestamp, prepare_ocr_image
from .editing import parse_time, cue_errors, consecutive_rows, merge_cues, merge_duplicate_groups, missing_cues
from .review import (EnglishSpellChecker, ACCEPTED_WORDS_PATH, accepted_words, review_rows,
                     confidence_label, duplicate_groups)
from .video import extract, Cancelled, ScanStats
from .colab import (export_bundle, load_result, load_review_candidates, write_result, video_metadata, SCHEMA)
from .verification import risk_reason, partition_imported, capture_style, release_approved_short_letters


class VideoCanvas(QWidget):
    roi_changed = Signal()
    color_picked = Signal(tuple)
    open_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(260, 140)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.frame = self.roi = self.drag_start = None
        self.playback_image = QImage()
        self.lines = []

    def sizeHint(self):
        return QSize(520, 300)

    def display_rect(self):
        if self.frame is None:
            return QRectF()
        h, w = self.frame.shape[:2]
        scale = min(self.width() / w, self.height() / h)
        return QRectF((self.width() - w * scale) / 2, (self.height() - h * scale) / 2, w * scale, h * scale)

    def image_point(self, pos):
        rect = self.display_rect()
        h, w = self.frame.shape[:2]
        return (min(w - 1, max(0, round((pos.x() - rect.x()) * w / rect.width()))),
                min(h - 1, max(0, round((pos.y() - rect.y()) * h / rect.height()))))

    def set_frame(self, frame):
        self.frame, self.lines = frame, []
        self.playback_image = QImage()
        self.update()

    def set_playback_image(self, image):
        if not image.isNull():
            self.playback_image, self.lines = image, []
            self.update()

    def freeze_playback_frame(self):
        image = self.playback_image.convertToFormat(QImage.Format_BGR888)
        if image.isNull() or (image.height(), image.width()) != self.frame.shape[:2]:
            return False
        pixels = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
        self.set_frame(pixels[:, :image.width() * 3].reshape(image.height(), image.width(), 3).copy())
        return True

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setClipRect(self.rect())
        painter.fillRect(self.rect(), QColor('#f3f6f9' if self.frame is None else '#10151c'))
        if self.frame is None:
            painter.setPen(QColor('#273347'))
            painter.drawText(self.rect().adjusted(20, 12, -20, -12), Qt.AlignCenter | Qt.TextWordWrap,
                             'Kéo thả video vào đây\nhoặc bấm để chọn video từ thiết bị')
            return
        h, w = self.frame.shape[:2]
        image = self.playback_image
        if image.isNull():
            image = QImage(self.frame.data, w, h, self.frame.strides[0], QImage.Format_BGR888)
        rect = self.display_rect()
        painter.drawImage(rect, image)
        sx, sy = rect.width() / w, rect.height() / h

        def mapped(x, y, rw, rh):
            return QRectF(rect.x() + x * sx, rect.y() + y * sy, rw * sx, rh * sy)

        if self.roi:
            painter.setPen(QPen(QColor('#f4bd4b'), 2))
            painter.drawRect(mapped(*self.roi))
            x, y, _, _ = self.roi
            for line in self.lines:
                left, top, right, bottom = line.box
                painter.setPen(QPen(QColor('#27d6a1' if line.accepted else '#ff6c77'), 2))
                painter.drawRect(mapped(x + left, y + top, right - left, bottom - top))

    def mousePressEvent(self, event):
        if self.frame is None:
            if event.button() == Qt.LeftButton:
                self.open_requested.emit()
            return
        if not self.isEnabled() or not self.display_rect().contains(event.position()):
            return
        point = self.image_point(event.position())
        if event.button() == Qt.RightButton:
            x, y = point
            self.color_picked.emit(tuple(int(v) for v in self.frame[y, x, ::-1]))
        elif event.button() == Qt.LeftButton:
            self.drag_start = point

    def mouseMoveEvent(self, event):
        if self.drag_start is None:
            return
        x, y = self.drag_start
        ex, ey = self.image_point(event.position())
        self.roi = (min(x, ex), min(y, ey), abs(ex - x) + 1, abs(ey - y) + 1)
        self.lines = []
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.drag_start is not None:
            self.mouseMoveEvent(event)
            self.drag_start = None
            if self.roi[2] < 10 or self.roi[3] < 8:
                self.roi = None
            self.roi_changed.emit()


class ConfidenceSpinBox(QDoubleSpinBox):
    def __init__(self):
        super().__init__()
        self.setDecimals(9)
        self.setRange(0, 1)

    def textFromValue(self, value):
        # Preserve imported thresholds without filling the editor with trailing zeros.
        text = f'{value:.9f}'.rstrip('0').rstrip('.')
        if '.' not in text:
            return text + '.00'
        return text + '0' if len(text.rsplit('.', 1)[1]) == 1 else text


class FilterPreview(QLabel):
    def __init__(self):
        super().__init__()
        self.preview_image = QImage()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(160, 95)
        self.setMaximumHeight(130)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.setStyleSheet('background: #10151c; color: #ffffff; border-radius: 4px;')

    def set_frame(self, frame):
        if frame is None:
            self.preview_image = QImage()
            self.clear()
            self.setText('Chưa có vùng phụ đề')
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self.preview_image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
        self._rescale()

    def _rescale(self):
        if not self.preview_image.isNull():
            self.setPixmap(QPixmap.fromImage(self.preview_image).scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()


class VideoViewport(QWidget):
    """Prefer full-width 16:9, fitting a smaller canvas on short windows."""
    def __init__(self, canvas):
        super().__init__()
        self.canvas = canvas
        canvas.setParent(self)
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setMinimumSize(260, 147)

    def sizeHint(self):
        return QSize(520, self.heightForWidth(520))

    def heightForWidth(self, width):
        return round(width * 9 / 16)

    def resizeEvent(self, event):
        width = min(self.width(), round(self.height() * 16 / 9))
        height = min(self.height(), round(width * 9 / 16))
        self.canvas.setGeometry((self.width() - width) // 2, 0, width, height)
        super().resizeEvent(event)


class ScanRangeDialog(QDialog):
    def __init__(self, start, end, duration, parent):
        super().__init__(parent)
        self.setWindowTitle('Đọc một đoạn video')
        self.duration = duration
        self.time_range = None
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.start_input = QLineEdit(timestamp(start))
        self.end_input = QLineEdit(timestamp(end))
        form.addRow('Bắt đầu', self.start_input)
        form.addRow('Kết thúc', self.end_input)
        layout.addLayout(form)
        help_label = QLabel(f'Nhập số giây hoặc thời gian như trên. Video dài {timestamp(duration)}.')
        help_label.setWordWrap(True)
        layout.addWidget(help_label)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.hide()
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText('Đọc đoạn')
        buttons.button(QDialogButtonBox.Cancel).setText('Hủy')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self):
        try:
            start, end = parse_time(self.start_input.text()), parse_time(self.end_input.text())
            if not 0 <= start < end <= round(self.duration, 3):
                raise ValueError('Mốc kết thúc phải sau mốc bắt đầu và nằm trong video.')
        except ValueError as error:
            self.error.setText(str(error))
            self.error.show()
            return
        self.time_range = start, min(end, self.duration)
        super().accept()


class Worker(QThread):
    done = Signal(object)
    failed = Signal(str)
    progress = Signal(float, float, int, str)

    def __init__(self, mode, source, cfg, engine=None, *, time_range=None):
        super().__init__()
        self.mode, self.source, self.cfg, self.engine = mode, source, cfg, engine
        self.time_range = time_range
        self.cancel, self.stats = threading.Event(), ScanStats()
        self.review_candidates = []

    def run(self):
        try:
            if (self.engine is None or self.engine.device != self.cfg.device
                    or self.engine.model_size != self.cfg.model_size):
                self.engine = OcrEngine(self.cfg.device, self.cfg.model_size)
            if self.cancel.is_set():
                raise Cancelled()
            if self.mode == 'preview':
                result = self.engine.read(self.source, self.cfg)
            else:
                result = extract(self.source, self.cfg, self.engine, self.cancel, self.progress.emit,
                                 stats=self.stats, review_candidates=self.review_candidates, time_range=self.time_range)
            self.done.emit((self.engine, result, self.mode))
        except Cancelled:
            self.failed.emit('Đã dừng lượt quét. Kết quả trước đó vẫn được giữ.')
        except Exception as error:
            logging.exception('OCR failed')
            self.failed.emit(str(error))


class ContentDelegate(QStyledItemDelegate):
    def createEditor(self, parent, option, index):
        if index.column() == 2:
            editor = QPlainTextEdit(parent)
            editor.setPlaceholderText('Nhập phụ đề · Ctrl+Enter để lưu')
            return editor
        return super().createEditor(parent, option, index)

    def setEditorData(self, editor, index):
        if isinstance(editor, QPlainTextEdit):
            editor.setPlainText(index.data(Qt.EditRole) or '')
            editor.selectAll()
        else:
            super().setEditorData(editor, index)

    def setModelData(self, editor, model, index):
        if isinstance(editor, QPlainTextEdit):
            model.setData(index, editor.toPlainText(), Qt.EditRole)
        else:
            super().setModelData(editor, model, index)

    def updateEditorGeometry(self, editor, option, index):
        rect = option.rect
        if isinstance(editor, QPlainTextEdit):
            height = min(editor.parentWidget().height(), max(90, rect.height()))
            rect.setTop(max(0, min(rect.top(), editor.parentWidget().height() - height)))
            rect.setHeight(height)
        editor.setGeometry(rect)

    def eventFilter(self, editor, event):
        if isinstance(editor, QPlainTextEdit) and event.type() == QEvent.KeyPress:
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                if event.modifiers() & Qt.ControlModifier:
                    self.commitData.emit(editor)
                    self.closeEditor.emit(editor)
                    return True
                return False
        return super().eventFilter(editor, event)


class MergeDialog(QDialog):
    def __init__(self, cues, rows, parent=None):
        super().__init__(parent)
        self.rows = rows
        self.setWindowTitle('Gộp các đoạn liền nhau')
        available = (parent.screen() if parent else QApplication.primaryScreen()).availableGeometry()
        self.resize(min(600, available.width() - 40), min(460, available.height() - 60))
        layout = QVBoxLayout(self)
        heading = QLabel(f'Gộp {len(rows)} đoạn · {timestamp(min(cues[r].start for r in rows))} '
                         f'→ {timestamp(max(cues[r].end for r in rows))}')
        heading.setWordWrap(True)
        layout.addWidget(heading)
        layout.addWidget(QLabel('Chọn một đoạn làm nội dung cho đoạn gộp:'))
        self.choices = QListWidget()
        self.choices.setWordWrap(True)
        for row in rows:
            cue = cues[row]
            item = QListWidgetItem(f'Đoạn {row + 1} · {timestamp(cue.start)} → {timestamp(cue.end)}\n{cue.text}')
            self.choices.addItem(item)
        layout.addWidget(self.choices, 1)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumHeight(110)
        layout.addWidget(self.preview)
        self.choices.currentRowChanged.connect(lambda index: self.preview.setPlainText(cues[rows[index]].text) if index >= 0 else None)
        self.choices.setCurrentRow(0)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText('Gộp')
        buttons.button(QDialogButtonBox.Cancel).setText('Hủy')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def content_row(self):
        index = self.choices.currentRow()
        return self.rows[index] if index >= 0 else None


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('SubLens · Video → SRT')
        screen = QApplication.primaryScreen()
        available = screen.availableGeometry() if screen else None
        self.resize(min(1240, available.width() - 32) if available else 1240,
                    min(820, available.height() - 56) if available else 820)
        self.setAcceptDrops(True)
        tools_menu = self.menuBar().addMenu('Công cụ')
        tools_menu.setToolTipsVisible(True)
        self.menuBar().setStyleSheet('QMenuBar { background: #f7f9fc; color: #203047; } '
                                    'QMenuBar::item:selected { background: #e1ece8; }')
        tools_menu.setStyleSheet('QMenu { background: #ffffff; color: #203047; } '
                                'QMenu::item:selected { background: #167968; color: white; }')
        self.video_sizes_action = tools_menu.addAction('Kiểm tra kích thước video trong thư mục…')
        self.video_sizes_action.triggered.connect(self.open_video_sizes_dialog)
        tools_menu.addSeparator()
        self.single_join_video_action = tools_menu.addAction('Ghép nhanh thành một video dài…')
        self.single_join_video_action.triggered.connect(self.open_single_join_dialog)
        self.join_video_action = tools_menu.addAction('Ghép video theo thứ tự · tối đa 20 phút…')
        self.join_video_action.triggered.connect(self.open_join_dialog)
        self.split_video_action = tools_menu.addAction('Cắt video thành các phần 30 phút…')
        self.split_video_action.setToolTip('Mở video và đọc thử một khung hình có phụ đề trước khi cắt.')
        self.split_video_action.triggered.connect(self.open_split_dialog)
        self.transcode_video_action = tools_menu.addAction('Chuyển video từ H.265 sang H.264…')
        self.transcode_video_action.triggered.connect(self.open_transcode_dialog)
        self.capture = self.video_path = self.engine = self.worker = None
        self.duration = self.current_time = 0.
        self.clip_end = self.pending_play_position = self.followed_row = None
        self.cue_positions = []
        self.preview_bands, self.preview_lines, self.cues, self.undo_stack = [], [], [], []
        self.selected_color = self.last_scan_stats = None
        self._ocr_settings = None
        self.review_candidates = []
        self.last_result_settings = None
        self.last_result_device = 'cpu'
        self.subtitle_style = None
        self._last_preview_frame = None
        self._last_preview_lines = []
        self._last_preview_time = None
        self._last_preview_roi = None
        self._capture_style_pending = False
        self.result_language = 'zh'
        self.spell_checker = EnglishSpellChecker()
        self._rendering = self.close_pending = False

        base = QWidget()
        self.setCentralWidget(base)
        root = QVBoxLayout(base)
        root.setContentsMargins(10, 10, 10, 8)
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        root.addWidget(self.splitter, 1)

        self.left_panel = QWidget()
        left = QVBoxLayout(self.left_panel)
        left.setContentsMargins(0, 0, 4, 0)
        left.setSpacing(5)
        files = QHBoxLayout()
        self.open_button = QPushButton('Chọn video…')
        self.open_button.clicked.connect(self.choose_file)
        files.addWidget(self.open_button)
        self.file_label = QLabel('Chưa chọn video')
        self.file_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        files.addWidget(self.file_label, 1)
        self.options_button = QPushButton('Tùy chọn…')
        files.addWidget(self.options_button)
        (self.colab_button, self.colab_export_action,
         self.colab_reusable_action, self.colab_import_action) = self._notebook_menu('colab')
        (self.kaggle_button, self.kaggle_export_action,
         self.kaggle_reusable_action, self.kaggle_import_action) = self._notebook_menu('kaggle')
        files.addWidget(self.colab_button)
        files.addWidget(self.kaggle_button)
        left.addLayout(files)
        self.canvas = VideoCanvas()
        self.canvas.open_requested.connect(self.choose_file)
        self.canvas.roi_changed.connect(self.invalidate_preview)
        self.canvas.color_picked.connect(self.pick_color)
        self.video_viewport = VideoViewport(self.canvas)
        left.addWidget(self.video_viewport)
        hint = QLabel('Kéo chuột trái: khoanh vùng sub · Chuột phải trên chữ: chọn màu')
        hint.setWordWrap(True)
        hint.setObjectName('muted')
        left.addWidget(hint)
        timeline = QHBoxLayout()
        self.play_button = QPushButton('Phát')
        self.play_button.setMinimumWidth(78)
        self.play_button.setToolTip('Phát video và tự chọn phụ đề đang hiển thị')
        self.play_button.clicked.connect(self.toggle_playback)
        timeline.addWidget(self.play_button)
        self.play_cue_button = QPushButton('Phát đoạn')
        self.play_cue_button.setToolTip('Phát từ mốc bắt đầu tới mốc kết thúc của dòng SRT đang chọn')
        self.play_cue_button.clicked.connect(self.play_selected_cue)
        timeline.addWidget(self.play_cue_button)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self.seek)
        timeline.addWidget(self.slider, 1)
        self.time_label = QLabel(timestamp(0))
        timeline.addWidget(self.time_label)
        self.run_range_button = QPushButton('Đọc đoạn…')
        self.run_range_button.setToolTip('Quét đoạn với bước 0,5 giây trên toàn vùng khoanh, không khóa vị trí dòng')
        self.run_range_button.clicked.connect(self.run_range)
        timeline.addWidget(self.run_range_button)
        left.addLayout(timeline)
        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.video_sink = QVideoSink(self)
        self.player.setAudioOutput(self.audio_output)
        self.player.setVideoSink(self.video_sink)
        self.player.seekableChanged.connect(self.start_pending_playback)
        self.player.mediaStatusChanged.connect(self.start_pending_playback)
        self.player.positionChanged.connect(self.playback_position_changed)
        self.player.playbackStateChanged.connect(self.playback_state_changed)
        self.player.errorOccurred.connect(self.playback_error)
        self.video_sink.videoFrameChanged.connect(self.show_playback_frame)
        controls = QHBoxLayout()
        self.language = QComboBox()
        self.language.setObjectName('languageSelector')
        self.language.setItemDelegate(QStyledItemDelegate(self.language))
        self.language.addItem('Tiếng Trung', 'zh')
        self.language.addItem('Tiếng Anh', 'en')
        self.language.setToolTip('Ngôn ngữ xuất SRT · mặc định tiếng Trung')
        self.language.currentIndexChanged.connect(self.invalidate_preview)
        self.preview_button = QPushButton('Đọc thử khung hình')
        self.preview_button.clicked.connect(self.preview)
        self.run_button = QPushButton('Đọc cả video')
        self.run_button.setObjectName('primary')
        self.run_button.clicked.connect(self.run_video)
        for widget in (self.language, self.preview_button, self.run_button):
            widget.setMinimumHeight(34)
            controls.addWidget(widget, 1)
        left.addLayout(controls)
        self.preview_group = QGroupBox('Nội dung đọc thử')
        self.preview_group.setObjectName('previewGroup')
        self.preview_group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        preview_layout = QVBoxLayout(self.preview_group)
        preview_layout.setContentsMargins(6, 8, 6, 6)
        preview_layout.setSpacing(4)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(48)
        self.log.setMaximumHeight(68)
        self.log.setPlaceholderText('Nội dung đọc thử hiển thị ở đây.\n\nTua tới đoạn có sub, khoanh vùng chữ rồi bấm Đọc thử khung hình.')
        preview_layout.addWidget(self.log, 1)
        self.line_picker = QListWidget()
        self.line_picker.setMaximumHeight(44)
        self.line_picker.setWordWrap(True)
        self.line_picker.itemChanged.connect(self.select_bands)
        self.line_picker.setToolTip('Bỏ tích chữ trong cảnh; giữ các dòng phụ đề cần OCR.')
        self.line_picker.hide()
        preview_layout.addWidget(self.line_picker)
        left.addWidget(self.preview_group)
        left.addStretch(1)
        self.splitter.addWidget(self.left_panel)

        self.right_panel = QWidget()
        right = QVBoxLayout(self.right_panel)
        right.setContentsMargins(4, 0, 0, 0)
        heading = QHBoxLayout()
        self.result_label = QLabel('Phụ đề · 0 đoạn')
        self.result_label.setObjectName('heading')
        self.result_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        heading.addWidget(self.result_label, 1)
        self.review_button = QPushButton('Cần kiểm tra (0)')
        self.review_button.clicked.connect(self.open_verification)
        heading.addWidget(self.review_button)
        self.export_button = QPushButton('Xuất SRT…')
        self.export_button.clicked.connect(self.export)
        heading.addWidget(self.export_button)
        right.addLayout(heading)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['Bắt đầu', 'Kết thúc', 'Nội dung', 'Tin cậy'])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setSortingEnabled(False)
        self.table.setWordWrap(True)
        self.table.setItemDelegate(ContentDelegate(self.table))
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 105)
        self.table.setColumnWidth(1, 105)
        self.table.setColumnWidth(3, 70)
        self.table.horizontalHeader().setMinimumSectionSize(60)
        self.table.verticalHeader().setDefaultSectionSize(38)
        self.table.itemChanged.connect(self.edit_cell)
        self.table.cellClicked.connect(self.jump_to_cue)
        self.table.itemSelectionChanged.connect(self.update_actions)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.table_menu)
        right.addWidget(self.table, 1)
        edit_actions = QHBoxLayout()
        self.edit_button = QPushButton('Sửa chữ')
        self.edit_button.clicked.connect(self.edit_selected)
        self.delete_button = QPushButton('Xóa đoạn')
        self.delete_button.clicked.connect(self.delete_selected)
        self.merge_button = QPushButton('Gộp đoạn…')
        self.merge_button.clicked.connect(self.merge_selected)
        self.undo_button = QPushButton('Hoàn tác')
        self.undo_button.clicked.connect(self.undo)
        self.auto_merge_button = QPushButton('Gộp trùng')
        self.auto_merge_button.setToolTip('Gộp tất cả các nhóm trùng trong bảng. Mỗi nhóm giữ nội dung có điểm OCR cao nhất.')
        self.auto_merge_button.clicked.connect(self.merge_duplicates)
        edit_actions.setSpacing(4)
        for widget in (self.edit_button, self.delete_button, self.merge_button, self.undo_button, self.auto_merge_button):
            widget.setStyleSheet('QPushButton { padding: 7px 5px; }')
            edit_actions.addWidget(widget)
        edit_actions.addStretch()
        right.addLayout(edit_actions)
        edit_hint = QLabel('Nhấp đúp để sửa · Ctrl+Enter lưu chữ · Shift/Ctrl chọn nhiều đoạn\n'
                           'Gộp trùng tự chọn dòng có điểm OCR cao nhất trong mỗi nhóm trên toàn bảng.')
        edit_hint.setWordWrap(True)
        edit_hint.setObjectName('muted')
        right.addWidget(edit_hint)
        self.splitter.addWidget(self.right_panel)
        self.splitter.setSizes([600, 620])
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 1)

        progress = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat('Chia để trị · quét 0,5 giây · %p%')
        progress.addWidget(self.progress_bar, 1)
        self.cancel_button = QPushButton('Dừng')
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_job)
        progress.addWidget(self.cancel_button)
        root.addLayout(progress)
        self._build_options()
        self.options_button.clicked.connect(self.show_options)
        self.delete_shortcut = QShortcut(QKeySequence.Delete, self.table)
        self.delete_shortcut.setContext(Qt.WidgetShortcut)
        self.delete_shortcut.activated.connect(self.delete_selected)
        self.undo_shortcut = QShortcut(QKeySequence.Undo, self.table)
        self.undo_shortcut.setContext(Qt.WidgetShortcut)
        self.undo_shortcut.activated.connect(self.undo)
        self.job_controls = [self.open_button, self.options_button, self.canvas, self.slider,
                             self.language, self.preview_button, self.run_button, self.colab_button, self.kaggle_button,
                             self.play_button, self.play_cue_button, self.run_range_button,
                             self.video_sizes_action, self.single_join_video_action, self.join_video_action, self.split_video_action,
                             self.transcode_video_action, self.options_body]
        self.statusBar().showMessage('Quét 0,5 giây · chia đôi mốc đổi câu đến khoảng 0,1 giây')
        self.update_actions()

    def _notebook_menu(self, platform):
        name = platform.title()
        button = QPushButton(f'{name} GPU')
        menu = QMenu(button)
        menu.setObjectName(f'{platform}Menu')
        export_action = menu.addAction(f'1. Xuất gói chạy {name}…')
        export_action.triggered.connect(lambda: self.export_colab(platform=platform))
        reusable_action = menu.addAction('Xuất gói dùng cho nhiều video…')
        reusable_action.triggered.connect(lambda: self.export_colab(reusable=True, platform=platform))
        import_action = menu.addAction(f'2. Nhập kết quả {name}…')
        import_action.triggered.connect(lambda: self.import_colab(platform=platform))
        button.setMenu(menu)
        button.setToolTip(f'Quét trên {name}, sau đó mang kết quả về chỉnh sửa trong app.')
        return button, export_action, reusable_action, import_action

    def open_single_join_dialog(self):
        if self.worker is None:
            from .single_join_ui import SingleJoinVideoDialog
            dialog = SingleJoinVideoDialog(self)
            dialog.exec()
            dialog.deleteLater()

    def open_video_sizes_dialog(self):
        if self.worker is not None:
            return
        initial_folder = str(Path(self.video_path).parent) if self.video_path else ''
        folder = QFileDialog.getExistingDirectory(self, 'Chọn thư mục video', initial_folder)
        if folder:
            from .video_sizes_ui import VideoSizesDialog
            dialog = VideoSizesDialog(folder, self)
            dialog.exec()
            dialog.deleteLater()

    def open_join_dialog(self):
        if self.worker is None:
            from .join_ui import JoinVideoDialog
            dialog = JoinVideoDialog(self)
            dialog.exec()
            dialog.deleteLater()

    def open_transcode_dialog(self):
        if self.worker is None:
            from .transcode_ui import TranscodeVideoDialog
            dialog = TranscodeVideoDialog(self)
            dialog.exec()
            dialog.deleteLater()

    def open_split_dialog(self):
        if not self.split_video_action.isEnabled():
            return
        self.pause_playback()
        try:
            cfg = self.settings(use_bands=False)
        except ValueError as error:
            QMessageBox.information(self, 'Cần chuẩn bị vùng đọc', str(error))
            return
        from .split_ui import SplitVideoDialog
        dialog = SplitVideoDialog(self.video_path, cfg, self.engine, self)
        dialog.exec()
        dialog.deleteLater()

    def _build_options(self):
        self.options_dialog = QDialog(self)
        self.options_dialog.setWindowTitle('Tùy chọn OCR')
        self.options_dialog.setMinimumWidth(620)
        self.options_dialog.resize(620, 310)
        outer = QVBoxLayout(self.options_dialog)
        self.options_body = QWidget()
        outer.addWidget(self.options_body)
        layout = QVBoxLayout(self.options_body)
        layout.setContentsMargins(0, 0, 0, 0)
        self.lock_line = QCheckBox('Khóa vị trí dòng theo kết quả đọc thử')
        self.lock_line.setChecked(True)
        layout.addWidget(self.lock_line)
        self.centered_subtitles_check = QCheckBox('Ưu tiên phụ đề căn giữa')
        self.centered_subtitles_check.setToolTip('Giữ cụm có khung chữ chạm hoặc cắt qua trục dọc giữa video.')
        self.centered_subtitles_check.toggled.connect(self.invalidate_preview)
        layout.addWidget(self.centered_subtitles_check)
        row = QHBoxLayout()
        row.addWidget(QLabel('Ngưỡng tin cậy OCR:'))
        self.confidence = ConfidenceSpinBox()
        self.confidence.setSingleStep(.05)
        self.confidence.setValue(.60)
        self.confidence.valueChanged.connect(self.invalidate_preview)
        row.addWidget(self.confidence)
        layout.addLayout(row)
        colors = QHBoxLayout()
        self.color_check = QCheckBox('Lọc theo màu mẫu')
        self.color_check.toggled.connect(self.invalidate_preview)
        colors.addWidget(self.color_check)
        self.color_swatch = QLabel()
        self.color_swatch.setFixedSize(22, 22)
        colors.addWidget(self.color_swatch)
        self.color_label = QLabel('Chưa chọn màu')
        colors.addWidget(self.color_label)
        self.choose_color_button = QPushButton('Chọn màu…')
        self.choose_color_button.clicked.connect(self.choose_color)
        self.choose_color_button.setToolTip('Chọn màu chữ từ bảng màu hoặc nhập mã màu HEX/RGB.')
        colors.addWidget(self.choose_color_button)
        self.update_color_display()
        colors.addStretch()
        layout.addLayout(colors)
        self.verify_subtitles_check = QCheckBox('Kiểm chứng phụ đề nghi vấn')
        self.verify_subtitles_check.setChecked(True)
        self.verify_subtitles_check.setToolTip('Câu toàn số hoặc chỉ có ký tự 一 cần duyệt, kể cả điểm cao. Các câu chữ khác: 2 ký tự trên 80% và 1 ký tự trên 90% được giữ tự động; các trường hợp còn lại tiếp tục kiểm chứng.')
        layout.addWidget(self.verify_subtitles_check)
        sample_row = QHBoxLayout()
        self.capture_style_button = QPushButton('Lấy mẫu hình thức phụ đề')
        self.capture_style_button.setToolTip('Chọn khung có phụ đề thật. Có thể Đọc thử rồi chỉ tích các dòng phụ đề trước khi lấy mẫu. Lấy thêm khung để bổ sung mẫu.')
        self.capture_style_button.clicked.connect(self.capture_current_style)
        sample_row.addWidget(self.capture_style_button)
        self.clear_style_button = QPushButton('Xóa mẫu')
        self.clear_style_button.clicked.connect(self.clear_subtitle_style)
        sample_row.addWidget(self.clear_style_button)
        layout.addLayout(sample_row)
        self.style_label = QLabel('Chưa lấy mẫu hình thức phụ đề')
        self.style_label.setWordWrap(True)
        layout.addWidget(self.style_label)
        self.update_style_label()
        self.brightness_check = QCheckBox('Lọc độ sáng nét chữ trước OCR')
        self.brightness_check.setToolTip('Giảm nét xám mờ. Ngưỡng quá cao có thể làm mất chữ thật; xem ảnh sau lọc trước khi quét.')
        layout.addWidget(self.brightness_check)
        brightness_row = QHBoxLayout()
        brightness_row.addWidget(QLabel('Độ sáng tối thiểu:'))
        self.brightness_slider = QSlider(Qt.Horizontal)
        self.brightness_slider.setRange(0, 255)
        self.brightness_slider.setValue(200)
        self.brightness_value = QSpinBox()
        self.brightness_value.setRange(0, 255)
        self.brightness_value.setValue(200)
        self.brightness_slider.valueChanged.connect(self.brightness_value.setValue)
        self.brightness_value.valueChanged.connect(self.brightness_slider.setValue)
        self.brightness_value.valueChanged.connect(self.invalidate_preview)
        self.brightness_check.toggled.connect(self.invalidate_preview)
        brightness_row.addWidget(self.brightness_slider, 1)
        brightness_row.addWidget(self.brightness_value)
        layout.addLayout(brightness_row)
        self.brightness_slider.setEnabled(False)
        self.brightness_value.setEnabled(False)
        self.filter_preview_panel = QWidget()
        preview_layout = QVBoxLayout(self.filter_preview_panel)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        images = QHBoxLayout()
        self.filter_original, self.filter_processed = FilterPreview(), FilterPreview()
        for title, view in (('Vùng gốc', self.filter_original), ('Sau lọc · ảnh dùng cho OCR', self.filter_processed)):
            column = QVBoxLayout()
            column.addWidget(QLabel(title))
            column.addWidget(view)
            images.addLayout(column, 1)
        preview_layout.addLayout(images)
        self.filter_test_button = QPushButton('Đọc thử vùng này')
        self.filter_test_button.clicked.connect(self.preview)
        preview_layout.addWidget(self.filter_test_button)
        self.filter_preview_result = QLabel()
        self.filter_preview_result.setWordWrap(True)
        self.filter_preview_result.setMaximumHeight(64)
        preview_layout.addWidget(self.filter_preview_result)
        layout.addWidget(self.filter_preview_panel)
        self.filter_preview_panel.hide()
        self.filter_preview_timer = QTimer(self)
        self.filter_preview_timer.setSingleShot(True)
        self.filter_preview_timer.setInterval(60)
        self.filter_preview_timer.timeout.connect(self.update_filter_preview)
        device_row = QHBoxLayout()
        device_row.addWidget(QLabel('Chạy OCR bằng:'))
        self.ocr_device = QComboBox()
        self.ocr_device.addItem('CPU', 'cpu')
        self.ocr_device.addItem('GPU', 'gpu')
        self.ocr_device.currentIndexChanged.connect(self.invalidate_preview)
        device_row.addWidget(self.ocr_device)
        layout.addLayout(device_row)
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel('Model PP-OCRv6:'))
        self.ocr_model = QComboBox()
        for size in ('tiny', 'small', 'medium'):
            self.ocr_model.addItem(size.capitalize(), size)
        self.ocr_model.setCurrentIndex(1)
        self.ocr_model.currentIndexChanged.connect(self.invalidate_preview)
        model_row.addWidget(self.ocr_model)
        layout.addLayout(model_row)
        try:
            saved_words = ACCEPTED_WORDS_PATH.read_text(encoding='utf-8-sig')
        except OSError:
            saved_words = ''
        self.spell_checker.accepted = accepted_words(saved_words)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.button(QDialogButtonBox.Close).setText('Đóng')
        buttons.rejected.connect(self.options_dialog.reject)
        outer.addWidget(buttons)

    def show_options(self):
        self.pause_playback()
        self.update_filter_preview()
        self.options_dialog.exec()

    def update_filter_preview(self):
        enabled = self.brightness_check.isChecked()
        changed = self.filter_preview_panel.isHidden() == enabled
        self.brightness_slider.setEnabled(enabled)
        self.brightness_value.setEnabled(enabled)
        self.filter_preview_panel.setVisible(enabled)
        if enabled:
            try:
                cfg = self.settings(use_bands=False)
                x, y, w, h = cfg.roi
                crop = self.canvas.frame[y:y + h, x:x + w]
                self.filter_original.set_frame(crop)
                self.filter_processed.set_frame(prepare_ocr_image(crop, cfg))
                self.filter_test_button.setEnabled(self.worker is None)
                self.filter_preview_result.setText('Bấm Đọc thử vùng này để kiểm tra kết quả.')
            except ValueError as error:
                self.filter_original.set_frame(None)
                self.filter_processed.set_frame(None)
                self.filter_test_button.setEnabled(False)
                self.filter_preview_result.setText(str(error))
        if changed:
            self.options_dialog.adjustSize()

    def invalidate_preview(self, *args):
        self._last_preview_frame = None
        self._last_preview_lines = []
        self.preview_bands, self.preview_lines = [], []
        self.line_picker.blockSignals(True)
        self.line_picker.clear()
        self.line_picker.blockSignals(False)
        self.line_picker.hide()
        self.canvas.lines = []
        self.canvas.update()
        self.filter_preview_timer.start()
        self.update_split_action()

    def select_bands(self, *args):
        self.preview_bands = []
        if not self.canvas.roi:
            return
        h = self.canvas.roi[3]
        for row in range(self.line_picker.count()):
            item = self.line_picker.item(row)
            imported_band = item.data(Qt.UserRole + 1)
            if imported_band is not None:
                if item.checkState() == Qt.Checked:
                    self.preview_bands.append(tuple(imported_band))
                continue
            line = self.preview_lines[item.data(Qt.UserRole)]
            line.accepted = item.checkState() == Qt.Checked
            if line.accepted:
                self.preview_bands.append(((line.box[1] + line.box[3]) / (2 * h), (line.box[3] - line.box[1]) / h))
        self.canvas.update()
        self.update_split_action()

    def pick_color(self, color):
        self.selected_color = color
        self.update_color_display()
        self.color_check.setChecked(True)
        self.invalidate_preview()
        self.statusBar().showMessage('Đã lấy màu chữ mẫu. Có thể tắt lọc màu trong Tùy chọn.')

    def update_color_display(self):
        name = '#%02X%02X%02X' % self.selected_color if self.selected_color is not None else None
        self.color_label.setText(name or 'Chưa chọn màu')
        self.color_swatch.setStyleSheet(f'background-color: {name or "transparent"}; '
                                       'border: 1px solid #8fa0b4; border-radius: 3px;')
        self.color_swatch.setToolTip(name or 'Chưa chọn màu chữ')

    def choose_color(self):
        initial = QColor(*self.selected_color) if self.selected_color is not None else QColor(255, 255, 255)
        color = QColorDialog.getColor(initial, self.options_dialog, 'Chọn màu chữ phụ đề',
                                     QColorDialog.DontUseNativeDialog)
        if color.isValid():
            self.pick_color((color.red(), color.green(), color.blue()))

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Mở video', '', 'Video (*.mp4 *.mkv *.avi *.mov *.webm *.m4v *.ts);;Tất cả (*)')
        if path:
            self.open_video(path)

    def open_video(self, path):
        capture = cv2.VideoCapture(str(path))
        ok, frame = capture.read()
        if not ok:
            capture.release()
            QMessageBox.warning(self, 'Không mở được video', 'Không đọc được tệp. Hãy thử MP4/H.264.')
            return
        self.pause_playback()
        self.player.stop()
        if self.capture:
            self.capture.release()
        self.capture, self.video_path = capture, str(Path(path).resolve())
        self._ocr_settings = None
        self.subtitle_style = None
        self._capture_style_pending = False
        self.update_style_label()
        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        self.duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, round((self.duration - 1 / fps) * 1000)))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.current_time = 0.
        self.time_label.setText(timestamp(0))
        self.player.setSource(QUrl.fromLocalFile(self.video_path))
        h, w = frame.shape[:2]
        self.canvas.roi = (0, int(h * .75), w, h - int(h * .75))
        self.canvas.set_frame(frame)
        self.invalidate_preview()
        self.cues, self.undo_stack, self.last_scan_stats = [], [], None
        self.review_candidates, self.last_result_settings = [], None
        self.fill_table()
        self.selected_color = None
        self.color_check.setChecked(False)
        self.update_color_display()
        self.file_label.setText(Path(path).name)
        self.file_label.setToolTip(self.video_path)
        self.log.setPlainText('Tua đến đoạn có sub và kéo chuột khoanh sát vùng chữ. Sau đó bấm Đọc thử khung hình.')
        self.progress_bar.setValue(0)
        self.statusBar().showMessage(f'{w} × {h} · {self.duration:.1f} giây · chia để trị 0,5 giây')

    def seek(self, milliseconds, follow=True):
        if self.capture is None:
            return
        milliseconds = min(max(0, milliseconds), self.slider.maximum())
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.clip_end = None
            self.player.setPosition(milliseconds)
        else:
            self.capture.set(cv2.CAP_PROP_POS_MSEC, milliseconds)
            ok, frame = self.capture.read()
            if not ok:
                self.set_timeline_position(round(self.current_time * 1000))
                return
            self.canvas.set_frame(frame)
            self.update_filter_preview()
        self.set_timeline_position(milliseconds)
        if follow:
            self.follow_playhead(milliseconds)

    def set_timeline_position(self, milliseconds):
        blocked = self.slider.blockSignals(True)
        self.slider.setValue(milliseconds)
        self.slider.blockSignals(blocked)
        self.current_time = milliseconds / 1000
        self.time_label.setText(timestamp(self.current_time))

    def toggle_playback(self):
        if self.player.playbackState() == QMediaPlayer.PlayingState or self.pending_play_position is not None:
            self.pause_playback()
        else:
            start = self.slider.value()
            if self.player.mediaStatus() == QMediaPlayer.EndOfMedia or start >= self.slider.maximum():
                start = 0
            self.begin_playback(start)

    def play_selected_cue(self):
        rows = self.selected_rows()
        if len(rows) == 1:
            cue = self.cues[rows[0]]
            start, end = round(cue.start * 1000), min(round(cue.end * 1000), round(self.duration * 1000))
            if 0 <= start < end:
                self.begin_playback(start, end)

    def begin_playback(self, start, end=None):
        if self.worker is not None or not self.video_path:
            return
        self.commit_editor()
        self.pause_playback()
        self.clip_end = end
        self.pending_play_position = start
        self.followed_row = None
        self.start_pending_playback()

    def start_pending_playback(self, *args):
        if self.pending_play_position is None:
            return
        status = self.player.mediaStatus()
        if status in (QMediaPlayer.NoMedia, QMediaPlayer.LoadingMedia):
            return
        if status == QMediaPlayer.InvalidMedia:
            self.playback_error(self.player.error(), self.player.errorString())
            return
        position, self.pending_play_position = self.pending_play_position, None
        if self.player.isSeekable():
            self.player.setPosition(position)
        elif position:
            self.statusBar().showMessage('Video này không hỗ trợ tua khi phát.')
            return
        self.player.play()
        self.set_timeline_position(position)
        self.follow_playhead(position)

    def pause_playback(self):
        self.pending_play_position = self.clip_end = None
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()

    def playback_state_changed(self, state):
        playing = state == QMediaPlayer.PlayingState
        self.play_button.setText('Tạm dừng' if playing else 'Phát')
        self.canvas.setEnabled(self.worker is None and not playing)
        if not playing and not self.canvas.playback_image.isNull():
            if not self.canvas.freeze_playback_frame():
                self.seek(self.slider.value(), follow=False)
            self.update_filter_preview()

    def playback_error(self, error, message):
        self.pause_playback()
        self.statusBar().showMessage(f'Không phát được video. {message}')

    def show_playback_frame(self, frame):
        if self.player.playbackState() != QMediaPlayer.PlayingState or not frame.isValid():
            return
        if self.clip_end is None or frame.startTime() < self.clip_end * 1000:
            self.canvas.set_playback_image(frame.toImage())

    def playback_position_changed(self, milliseconds):
        if self.player.playbackState() != QMediaPlayer.PlayingState:
            return
        if self.table.state() == QAbstractItemView.EditingState:
            self.pause_playback()
        elif self.clip_end is not None and milliseconds >= self.clip_end:
            self.set_timeline_position(self.clip_end - 1)
            self.pause_playback()
        else:
            self.set_timeline_position(milliseconds)
            self.follow_playhead(milliseconds)

    def index_cue_positions(self):
        self.cue_positions = sorted((round(cue.start * 1000), row) for row, cue in enumerate(self.cues))
        self.followed_row = None

    def follow_playhead(self, milliseconds):
        index = bisect_right(self.cue_positions, (milliseconds, len(self.cues))) - 1
        row = self.cue_positions[index][1] if index >= 0 else None
        if row is None or milliseconds >= round(self.cues[row].end * 1000):
            self.followed_row = None
            if self.table.selectionModel().hasSelection():
                self.table.clearSelection()
        elif self.followed_row != row:
            self.followed_row = row
            self.table.setCurrentCell(row, 2, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)

    def settings(self, use_bands=True):
        if self.canvas.frame is None or not self.canvas.roi:
            raise ValueError('Mở video rồi kéo chọn vùng có phụ đề.')
        if self.color_check.isChecked() and self.selected_color is None:
            raise ValueError('Bấm Chọn màu… trong Tùy chọn hoặc chuột phải lên nét chữ để chọn màu; hoặc tắt lọc màu.')
        base = self._ocr_settings or Settings(self.canvas.roi)
        cfg = replace(base, roi=self.canvas.roi, language=self.language.currentData(),
                      confidence=self.confidence.value(),
                      line_bands=copy.deepcopy(self.preview_bands) if use_bands and self.lock_line.isChecked() else [],
                      color=self.selected_color if self.color_check.isChecked() else None,
                      device=self.ocr_device.currentData(), model_size=self.ocr_model.currentData(),
                      verify_subtitles=self.verify_subtitles_check.isChecked(),
                      subtitle_style=copy.deepcopy(self.subtitle_style),
                      brightness_min=self.brightness_value.value() if self.brightness_check.isChecked() else None,
                      centered_subtitles=self.centered_subtitles_check.isChecked())
        cfg.subtitle_center_x(self.canvas.frame.shape[1])
        return cfg

    def apply_ocr_settings(self, cfg):
        """Restore a validated result configuration without signals erasing locked bands."""
        controls = (self.language, self.confidence, self.lock_line, self.color_check, self.verify_subtitles_check,
                    self.brightness_check, self.brightness_slider, self.brightness_value, self.centered_subtitles_check,
                    self.ocr_device, self.ocr_model, self.line_picker)
        blocked = [(widget, widget.blockSignals(True)) for widget in controls]
        self.filter_preview_timer.stop()
        try:
            self._ocr_settings = copy.deepcopy(cfg)
            self.subtitle_style = copy.deepcopy(cfg.subtitle_style)
            self._last_preview_frame = None
            self._last_preview_lines = []
            self._capture_style_pending = False
            self.update_style_label()
            self.verify_subtitles_check.setChecked(cfg.verify_subtitles)
            self.centered_subtitles_check.setChecked(cfg.centered_subtitles)
            self.canvas.roi = tuple(cfg.roi)
            self.canvas.lines = []
            self.preview_lines = []
            self.preview_bands = copy.deepcopy(cfg.line_bands)
            self.language.setCurrentIndex(self.language.findData(cfg.language))
            self.confidence.setValue(cfg.confidence)
            self.lock_line.setChecked(bool(cfg.line_bands))
            self.selected_color = cfg.color
            self.color_check.setChecked(cfg.color is not None)
            self.update_color_display()
            self.brightness_check.setChecked(cfg.brightness_min is not None)
            brightness = 200 if cfg.brightness_min is None else cfg.brightness_min
            self.brightness_slider.setValue(brightness)
            self.brightness_value.setValue(brightness)
            self.ocr_device.setCurrentIndex(self.ocr_device.findData(cfg.device))
            self.ocr_model.setCurrentIndex(self.ocr_model.findData(cfg.model_size))
            self.restore_line_bands(cfg.line_bands)
        finally:
            for widget, state in blocked:
                widget.blockSignals(state)
        self.canvas.update()
        self.update_filter_preview()
        self.progress_bar.setFormat(f'Quét · bước {cfg.interval:g} giây · %p%')

    def update_style_label(self):
        if self.subtitle_style:
            value = self.subtitle_style
            color = '#%02X%02X%02X' % tuple(round(value[key]) for key in ('red', 'green', 'blue'))
            self.style_label.setText(f'Mẫu từ {value["samples"]} dòng · cao {value["height_px"]:.1f} px · màu nét {color}')
            self.style_label.setToolTip(f'Độ dày nét tương đối: {value["stroke"]:.3f}\n'
                                       f'Tương phản: {value["contrast"]:.1f}/255 · Tỉ lệ nét: {value["fill"]:.1%}')
        else:
            self.style_label.setText('Chưa lấy mẫu hình thức phụ đề')
            self.style_label.setToolTip('')
        self.clear_style_button.setEnabled(self.subtitle_style is not None)

    def clear_subtitle_style(self):
        self.subtitle_style = None
        self.update_style_label()

    def capture_current_style(self):
        if self.canvas.frame is None or not self.canvas.roi:
            QMessageBox.information(self, 'Cần chọn phụ đề', 'Mở video và chọn vùng có phụ đề thật trước khi lấy mẫu.')
            return
        fresh = (self._last_preview_frame is not None and self._last_preview_time == self.current_time
                 and self._last_preview_roi == tuple(self.canvas.roi))
        if not fresh:
            self._capture_style_pending = True
            self.preview()
            if self.worker is None:
                self._capture_style_pending = False
            return
        self.capture_style_from_preview()

    def capture_style_from_preview(self):
        try:
            cfg = self.settings()
            lines = self._last_preview_lines
            if cfg.line_bands:
                h = cfg.roi[3]
                lines = [line for line in lines if any(abs((line.box[1]+line.box[3])/(2*h)-cy)
                         < max(.045, bh*.65) for cy, bh in cfg.line_bands)]
            self.subtitle_style = capture_style(self._last_preview_frame, lines, cfg, self.subtitle_style)
            self.update_style_label()
            self.log.appendPlainText('Đã lấy mẫu hình thức từ các dòng phụ đề được chọn; mẫu sẽ được lưu vào gói Colab.')
        except ValueError as error:
            QMessageBox.warning(self, 'Chưa lấy được mẫu', str(error))

    def restore_line_bands(self, bands):
        self.preview_bands = copy.deepcopy(bands)
        blocked = self.line_picker.blockSignals(True)
        try:
            self.line_picker.clear()
            for index, band in enumerate(bands):
                item = QListWidgetItem(f'Giữ dòng Colab {index + 1} · vị trí {band[0]:.1%}')
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked)
                item.setData(Qt.UserRole + 1, band)
                self.line_picker.addItem(item)
            self.line_picker.setVisible(bool(bands))
        finally:
            self.line_picker.blockSignals(blocked)

    def preview(self):
        self.pause_playback()
        try:
            # A recheck after import must use the scan's locked positions as well.
            cfg = self.settings(use_bands=self._ocr_settings is not None)
        except ValueError as error:
            QMessageBox.information(self, 'Chọn vùng phụ đề', str(error))
            return
        self.start_job('preview', self.canvas.frame.copy(), cfg)

    def run_video(self):
        try:
            cfg = self.settings()
            if self.lock_line.isChecked() and not self.preview_bands:
                raise ValueError('Đọc thử ở khung hình có sub để khóa dòng, hoặc tắt khóa dòng trong Tùy chọn.')
        except ValueError as error:
            QMessageBox.information(self, 'Cần đọc thử', str(error))
            return
        self.commit_editor()
        self.start_job('video', self.video_path, cfg)

    def run_range(self):
        if self.worker is not None:
            return
        self.pause_playback()
        self.commit_editor()
        try:
            cfg = replace(self.settings(use_bands=False), interval=Settings.interval, algorithm=Settings.algorithm)
        except ValueError as error:
            QMessageBox.information(self, 'Cần chuẩn bị vùng đọc', str(error))
            return
        selected = [self.cues[row] for row in self.selected_rows()]
        if len(selected) >= 2:
            start = min(cue.start for cue in selected)
            end = max(cue.end for cue in selected)
        else:
            start, end = max(0., self.current_time - 2.), min(self.duration, self.current_time + 3.)
        dialog = ScanRangeDialog(start, min(end, self.duration), self.duration, self)
        if dialog.exec() == QDialog.Accepted:
            self.start_job('range', self.video_path, cfg, time_range=dialog.time_range)
        dialog.deleteLater()

    def export_colab(self, reusable=False, *, platform='colab'):
        if self.worker is not None:
            return
        name = platform.title()
        try:
            cfg = self.settings()
            if self.lock_line.isChecked() and not self.preview_bands:
                raise ValueError('Đọc thử để khóa dòng, hoặc tắt khóa dòng trong Tùy chọn trước khi xuất gói.')
        except ValueError as error:
            QMessageBox.information(self, 'Cần chọn vùng phụ đề', str(error))
            return
        parent = QFileDialog.getExistingDirectory(self, f'Chọn nơi lưu gói {name}')
        if not parent:
            return
        try:
            h, w = self.canvas.frame.shape[:2]
            folder = export_bundle(parent, self.video_path, cfg, w, h, self.duration,
                                   reusable=reusable, platform=platform)
        except (OSError, ValueError, zipfile.BadZipFile) as error:
            QMessageBox.warning(self, f'Không xuất được gói {name}', str(error))
            return
        mode_hint = (f'Gói dùng lại cho các video {w} × {h}, cùng vùng sub/ngôn ngữ/bộ lọc. '
                     'Chọn danh sách ở ô 3 rồi chạy ô 4 để quét và tải từng kết quả.\n' if reusable else '')
        source_hint = ('Dùng Add Input trên Kaggle để thêm gói và video, rồi chọn đường dẫn ở ô 2 và ô 3.\n'
                       if platform == 'kaggle' else 'Ở ô 2, điền đường dẫn ZIP trên Google Drive.\n')
        instructions = (f'Mở SubLens_{name}.ipynb trên {name} và làm theo HUONG_DAN.txt.\n'
                        + source_hint + mode_hint +
                        f'Mở video đã quét rồi chọn {name} GPU → Nhập kết quả {name} để mở ZIP hoặc JSON.')
        self.log.setPlainText(f'Gói {name}: {folder}\n' + instructions)
        self.statusBar().showMessage(f'Đã xuất gói {name}: {folder}')
        QMessageBox.information(self, f'Đã xuất gói {name}', f'Đã lưu tại:\n{folder}\n\n' + instructions)

    def import_colab(self, *, platform='colab'):
        if self.worker is not None:
            return
        name = platform.title()
        if not self.video_path:
            QMessageBox.information(self, 'Cần mở video', f'Mở video gốc trước khi nhập kết quả {name}.')
            return
        path, _ = QFileDialog.getOpenFileName(self, f'Nhập kết quả {name}', '',
                                             f'Kết quả {name} (*.zip *.sublens.json *.json);;ZIP kết quả (*.zip);;JSON (*.json)')
        if not path:
            return
        try:
            cfg, cues, stats, device = load_result(path, self.video_path)
            reviews = load_review_candidates(path)
            if cfg.verify_subtitles:
                cues = partition_imported(cues, reviews)
            cues, reviews = release_approved_short_letters(cues, reviews)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, f'Không nhập được kết quả {name}', str(error))
            return
        self.commit_editor()
        if (self.cues or self.review_candidates) and QMessageBox.question(self, 'Thay kết quả hiện tại?',
                                              f'Nhập kết quả {name} sẽ thay danh sách phụ đề và áp dụng cấu hình OCR của kết quả. Tiếp tục?',
                                              QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self.apply_ocr_settings(cfg)
        reviews.sort(key=lambda item: item.cue.start)
        self.review_candidates = reviews
        self.last_result_settings = copy.deepcopy(cfg)
        self.last_result_device = device
        self.cues, self.undo_stack = cues, []
        self.result_language = cfg.language
        self.last_scan_stats = stats
        self.fill_table()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(1000)
        self.log.setPlainText(f'Đã nhập {len(cues)} đoạn từ kết quả {name} ({device.upper()}).\n'
                              + (f'{len(reviews)} đoạn nghi vấn được giữ ở Cần kiểm tra, chưa đưa vào SRT.\n' if reviews else '') +
                              f'Đã áp dụng vùng đọc, ngôn ngữ, model, thiết bị, khóa dòng và các bộ lọc từ kết quả.\n'
                              f'OCR {stats.ocr_calls} lần · {stats.elapsed:.1f} giây. '
                              'Chỉnh sửa bảng bên phải rồi xuất SRT.'
                              + ('\nKhông tìm thấy sub phù hợp. Kiểm tra vùng chọn và ngôn ngữ.' if not cues else ''))
        self.statusBar().showMessage(f'Đã nhập kết quả và áp dụng cấu hình OCR từ {name}.')

    def start_job(self, mode, source, cfg, *, time_range=None):
        if self.worker is not None:
            return
        self.pause_playback()
        self.filter_preview_timer.stop()
        self.update_filter_preview()
        if self.engine is not None and (self.engine.device != cfg.device or self.engine.model_size != cfg.model_size):
            self.engine = None
        for widget in self.job_controls:
            widget.setEnabled(False)
        self.table.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress_bar.setRange(0, 0)
        scan_label = 'Quét đoạn' if time_range is not None else 'Quét'
        self.progress_bar.setFormat(f'{scan_label} · bước {cfg.interval:g} giây · %p%')
        self.log.setPlainText(f'PP-OCRv6 {cfg.model_size.capitalize()} · {cfg.device.upper()}\n'
                              + ('Đang khởi tạo OCR…' if self.engine is None else 'Đang đọc phụ đề…'))
        if mode == 'preview' and cfg.brightness_min is not None:
            self.filter_preview_result.setText('Đang đọc thử…')
        self.worker = Worker(mode, source, cfg, self.engine, time_range=time_range)
        self.worker.done.connect(self.job_done)
        self.worker.failed.connect(self.job_failed)
        self.worker.progress.connect(self.update_progress)
        self.worker.finished.connect(self.job_finished)
        self.update_actions()
        self.worker.start()

    def update_progress(self, time, total, count, text):
        time_range = self.worker.time_range if self.worker is not None else None
        start = time_range[0] if time_range is not None else 0.
        self.progress_bar.setRange(0, 1000 if total > start else 0)
        if total > start:
            self.progress_bar.setValue(min(1000, int((time - start) / (total - start) * 1000)))
        self.statusBar().showMessage(f'{timestamp(time)} / {timestamp(total)} · {count} đoạn · {text.replace(chr(10), " / ")}')

    def job_done(self, payload):
        self.engine, result, mode = payload
        if mode == 'preview':
            cfg = self.worker.cfg if self.worker is not None else self.settings(use_bands=False)
            self._last_preview_frame = (self.worker.source if self.worker is not None and hasattr(self.worker, 'source')
                                        else self.canvas.frame).copy()
            self._last_preview_lines = result.lines
            self._last_preview_time = self.current_time
            self._last_preview_roi = tuple(cfg.roi)
            if cfg.brightness_min is not None:
                self.filter_preview_result.setText(result.text or 'Không thấy chữ sau lọc. Thử giảm ngưỡng sáng hoặc chọn khung hình khác.')
            self.canvas.lines = result.lines
            if self._ocr_settings is not None and cfg.line_bands:
                self.preview_lines = []
                self.restore_line_bands(cfg.line_bands)
                self.canvas.update()
            else:
                self.preview_lines = result.lines
                self.line_picker.blockSignals(True)
                self.line_picker.clear()
                for index, line in enumerate(result.lines):
                    if line.accepted:
                        item = QListWidgetItem(f'Giữ dòng: {line.text}')
                        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                        suspect = cfg.verify_subtitles and bool(risk_reason(line.text, line.score))
                        item.setCheckState(Qt.Unchecked if suspect else Qt.Checked)
                        item.setData(Qt.UserRole, index)
                        self.line_picker.addItem(item)
                self.line_picker.blockSignals(False)
                self.line_picker.setVisible(self.line_picker.count() > 0)
                self.select_bands()
            self.log.setPlainText('\n'.join(f'{"GIỮ" if line.accepted else "LOẠI"} · {line.score:.0%} · {line.text}' for line in result.lines)
                                  or 'Không thấy chữ. Hãy thử khung hình khác hoặc khoanh lại vùng sub.')
            if not result.text and result.lines:
                center = cfg.subtitle_center_x(self._last_preview_frame.shape[1])
                if center is not None and not any(line.box[0] <= center <= line.box[2] for line in result.lines):
                    self.log.appendPlainText('Không có khung chữ chạm hoặc cắt qua trục giữa video.')
                else:
                    self.log.appendPlainText('Kiểm tra ngôn ngữ, ngưỡng OCR, màu mẫu hoặc khóa dòng trong Tùy chọn.')
            if cfg.verify_subtitles and any(risk_reason(line.text, line.score) for line in result.lines):
                self.log.appendPlainText('Dòng toàn số hoặc chữ ngắn chưa đủ điểm cần xác nhận. Không dùng khung không có phụ đề thật để lấy mẫu khóa dòng.')
            self.statusBar().showMessage('Đọc thử xong. Bỏ tích chữ trong cảnh nếu có, rồi bấm Đọc cả video.')
            if self._capture_style_pending:
                self._capture_style_pending = False
                self.capture_style_from_preview()
        elif mode == 'range':
            self.add_range_results(result)
        else:
            self.cues, self.undo_stack = result, []
            self.review_candidates = self.worker.review_candidates
            self.last_result_settings = copy.deepcopy(self.worker.cfg)
            self.last_result_device = {'DmlExecutionProvider': 'dml', 'CUDAExecutionProvider': 'cuda'}.get(self.engine.provider, 'cpu')
            self.result_language = self.worker.cfg.language
            self.last_scan_stats = self.worker.stats
            self.fill_table()
            stats = self.last_scan_stats
            self.log.setPlainText(f'Đã quét xong: {len(result)} đoạn. Chỉnh sửa ở bảng bên phải.\n'
                                  f'OCR {stats.ocr_calls} lần · {stats.elapsed:.1f} giây · bước quét {self.worker.cfg.interval:g} giây.')
            if stats.stabilized_reads or stats.merged_duplicates:
                self.log.appendPlainText(f'Ổn định {stats.stabilized_reads} kết quả OCR dao động; '
                                         f'gộp {stats.merged_duplicates} đoạn trùng liền nhau.')
            if self.review_candidates:
                self.log.appendPlainText(f'{len(self.review_candidates)} đoạn nghi vấn ở Cần kiểm tra, chưa đưa vào SRT.')
                try:
                    folder = ACCEPTED_WORDS_PATH.parent / 'scan_results'
                    folder.mkdir(exist_ok=True)
                    saved = folder / f'{Path(self.video_path).stem}_{uuid.uuid4().hex[:8]}.sublens.json'
                    self.write_current_result(saved)
                    self.log.appendPlainText(f'Đã lưu kết quả và nghi vấn để mở lại: {saved}')
                except (OSError, ValueError):
                    logging.exception('Cannot autosave scan review results')
                    self.log.appendPlainText('Chưa tự lưu được. Mở Cần kiểm tra → Lưu JSON kết quả để giữ lại nghi vấn.')
            if not result:
                self.log.appendPlainText('Không tìm thấy sub phù hợp. Kiểm tra vùng chọn và ngôn ngữ.')
            self.statusBar().showMessage('Quét hoàn tất. Có thể sửa chữ, xóa hoặc gộp các đoạn liền nhau.')
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(1000)

    def add_range_results(self, result):
        cfg = self.worker.cfg
        added = missing_cues(self.cues, result, cfg.min_duration)
        occupied = [*self.cues, *added, *(item.cue for item in self.review_candidates)]
        reviews = [replace(item, cue=cue) for item in self.worker.review_candidates
                   for cue in missing_cues(occupied, [item.cue], cfg.min_duration)]
        if added or reviews:
            self.store_undo()
            self.cues = sorted([*self.cues, *added], key=lambda cue: cue.start)
            self.review_candidates = sorted([*self.review_candidates, *reviews], key=lambda item: item.cue.start)
            if self.last_result_settings is None:
                self.last_result_settings = copy.deepcopy(cfg)
                self.last_result_device = {'DmlExecutionProvider': 'dml', 'CUDAExecutionProvider': 'cuda'}.get(self.engine.provider, 'cpu')
                self.result_language = cfg.language
                self.last_scan_stats = self.worker.stats
            self.fill_table(selected=self.cues.index(added[0]) if added else None)
        start, end = self.worker.time_range
        summary = f'Đọc đoạn {timestamp(start)} – {timestamp(end)} · bổ sung {len(added)} phụ đề'
        if reviews:
            summary += f' · {len(reviews)} đoạn cần kiểm tra'
        self.log.setPlainText(summary + f'\nOCR {self.worker.stats.ocr_calls} lần · bước quét {cfg.interval:g} giây.')
        self.statusBar().showMessage(summary)

    def job_failed(self, message):
        self._capture_style_pending = False
        if self.brightness_check.isChecked():
            self.filter_preview_result.setText('Đọc thử chưa thành công. Xem thông báo ở cửa sổ chính.')
        self.log.setPlainText(message)
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.statusBar().showMessage('Lượt đọc đã dừng.')

    def job_finished(self):
        old, self.worker = self.worker, None
        old.deleteLater()
        for widget in self.job_controls:
            widget.setEnabled(True)
        self.table.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.update_actions()
        if self.close_pending:
            QTimer.singleShot(0, self.close)

    def cancel_job(self):
        if self.worker:
            self.worker.cancel.set()
            self.cancel_button.setEnabled(False)
            self.statusBar().showMessage('Đang dừng sau lượt OCR hiện tại…')

    def selected_rows(self):
        return sorted(index.row() for index in self.table.selectionModel().selectedRows())

    def update_actions(self):
        ready = self.worker is None
        rows = self.selected_rows()
        self.update_split_action()
        self.play_button.setEnabled(ready and self.capture is not None)
        self.play_cue_button.setEnabled(ready and self.capture is not None and len(rows) == 1
                                        and self.cues[rows[0]].start < min(self.cues[rows[0]].end, self.duration))
        self.run_range_button.setEnabled(ready and self.capture is not None and self.duration > 0)
        self.export_button.setEnabled(ready and bool(self.cues))
        self.edit_button.setEnabled(ready and len(rows) == 1)
        self.delete_button.setEnabled(ready and bool(rows))
        self.merge_button.setEnabled(ready and consecutive_rows(rows))
        self.merge_button.setToolTip('Chọn ít nhất hai đoạn liền nhau bằng Shift/Ctrl để gộp.')
        self.auto_merge_button.setEnabled(ready and len(self.cues) >= 2)
        self.undo_button.setEnabled(ready and bool(self.undo_stack))
        self.review_button.setText(f'Cần kiểm tra ({len(self.review_candidates)})')
        self.review_button.setEnabled(ready and bool(self.review_candidates))

    def update_split_action(self):
        self.split_video_action.setEnabled(self.worker is None and bool(self.video_path)
                                          and self._last_preview_frame is not None
                                          and any(line.accepted for line in self._last_preview_lines))

    def fill_table(self, selected=None):
        self.index_cue_positions()
        self._rendering = True
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.cues))
        for row, cue in enumerate(self.cues):
            # Avoid showing "80%" rounded up on a row that is actually <80%.
            score = confidence_label(cue.confidence)
            values = [timestamp(cue.start), timestamp(cue.end), cue.text, 'Đã sửa' if cue.edited else score]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 3:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(row, col, item)
        self.table.blockSignals(False)
        self._rendering = False
        self.table.resizeRowsToContents()
        self.refresh_styles()
        if selected is not None and self.cues:
            self.table.selectRow(min(selected, len(self.cues) - 1))
        self.update_actions()

    def refresh_styles(self):
        blocked = self.table.blockSignals(True)
        errors = cue_errors(self.cues)
        reviews = review_rows(self.cues, self.spell_checker)
        for row, (cue, review) in enumerate(zip(self.cues, reviews)):
            reasons = [*review.reasons, f'Điểm OCR gốc: {confidence_label(cue.confidence, detailed=True)}.']
            if cue.edited:
                reasons.append('Đoạn đã được sửa hoặc gộp.')
            if row in errors:
                reasons.append('Lỗi cần sửa trước khi xuất: ' + errors[row])
            for col in range(4):
                item = self.table.item(row, col)
                if item:
                    item.setBackground(QColor(review.color))
                    item.setForeground(QColor('#b42318' if row in errors and col < 3 else '#203047'))
                    item.setToolTip('\n'.join(reasons))
        review_count = len(set(errors) | {row for row, review in enumerate(reviews) if review.level != 'none'})
        self.result_label.setText(f'Phụ đề · {len(self.cues)} đoạn' + (f' · {review_count} cần kiểm tra' if review_count else ''))
        self.table.blockSignals(blocked)

    def store_undo(self):
        self.undo_stack.append((copy.deepcopy(self.cues), copy.deepcopy(self.review_candidates)))
        self.undo_stack = self.undo_stack[-30:]

    def edit_cell(self, item):
        if self._rendering or item.column() == 3 or item.row() >= len(self.cues):
            return
        row, col = item.row(), item.column()
        cue = self.cues[row]
        try:
            new = replace(cue, **({'start': parse_time(item.text())} if col == 0 else
                                  {'end': parse_time(item.text())} if col == 1 else {'text': item.text()}), edited=True)
        except ValueError as error:
            self.table.blockSignals(True)
            item.setText(timestamp(cue.start if col == 0 else cue.end))
            self.table.blockSignals(False)
            self.statusBar().showMessage(str(error))
            return
        if (new.start, new.end, new.text) == (cue.start, cue.end, cue.text):
            return
        self.store_undo()
        self.cues[row] = new
        if col in (0, 1):
            self.index_cue_positions()
        self.table.blockSignals(True)
        if col in (0, 1):
            item.setText(timestamp(new.start if col == 0 else new.end))
        self.table.item(row, 3).setText('Đã sửa')
        self.table.blockSignals(False)
        self.table.resizeRowToContents(row)
        self.refresh_styles()
        self.update_actions()
        self.statusBar().showMessage(f'Đã sửa đoạn {row + 1}.')

    def commit_editor(self):
        focus = QApplication.focusWidget()
        if focus is not None and focus is not self.table and self.table.isAncestorOf(focus):
            self.table.setFocus()

    def edit_selected(self):
        self.pause_playback()
        rows = self.selected_rows()
        if len(rows) == 1 and self.worker is None:
            item = self.table.item(rows[0], 2)
            self.table.setCurrentItem(item)
            self.table.editItem(item)

    def delete_selected(self):
        if self.worker is not None:
            return
        self.commit_editor()
        rows = self.selected_rows()
        if not rows:
            return
        self.store_undo()
        for row in reversed(rows):
            del self.cues[row]
        self.fill_table(selected=rows[0])
        self.statusBar().showMessage(f'Đã xóa {len(rows)} đoạn. Có thể bấm Hoàn tác.')

    def merge_selected(self):
        if self.worker is not None:
            return
        self.commit_editor()
        rows = self.selected_rows()
        if not consecutive_rows(rows):
            self.statusBar().showMessage('Chọn ít nhất hai đoạn liền nhau để gộp.')
            return
        dialog = MergeDialog(self.cues, rows, self)
        if dialog.exec() != QDialog.Accepted:
            return
        try:
            updated = merge_cues(self.cues, rows, dialog.content_row)
        except ValueError as error:
            QMessageBox.warning(self, 'Không gộp được', str(error))
            return
        self.store_undo()
        self.cues = updated
        self.fill_table(selected=rows[0])
        self.statusBar().showMessage(f'Đã gộp {len(rows)} đoạn, giữ nội dung của đoạn {dialog.content_row + 1}.')

    def merge_duplicates(self):
        if self.worker is not None:
            return
        self.commit_editor()
        groups = list(duplicate_groups(self.cues))
        if not groups:
            self.statusBar().showMessage('Không tìm thấy đoạn trùng để gộp.')
            return
        try:
            updated = merge_duplicate_groups(self.cues, groups)
        except ValueError as error:
            QMessageBox.warning(self, 'Không gộp được', str(error))
            return
        self.pause_playback()
        self.store_undo()
        self.cues = updated
        self.fill_table(selected=groups[0].start)
        count = sum(len(group) for group in groups)
        self.statusBar().showMessage(f'Đã gộp {count} đoạn trùng thành {len(groups)} đoạn. Có thể bấm Hoàn tác.')

    def undo(self):
        if self.worker is None and self.undo_stack:
            self.commit_editor()
            rows = self.selected_rows()
            self.cues, self.review_candidates = self.undo_stack.pop()
            self.fill_table(selected=rows[0] if rows else 0)
            self.statusBar().showMessage('Đã hoàn tác thay đổi gần nhất.')

    def open_verification(self):
        if self.worker is None and self.review_candidates:
            self.pause_playback()
            from .verification_ui import VerificationDialog
            dialog = VerificationDialog(self)
            dialog.exec()
            dialog.deleteLater()

    def accept_review_candidates(self, rows):
        if not rows or self.worker is not None:
            return False
        selected = set(rows)
        combined = sorted([*self.cues, *(replace(self.review_candidates[row].cue, edited=True, review=False)
                                       for row in rows)], key=lambda cue: cue.start)
        if cue_errors(combined):
            QMessageBox.warning(self, 'Chưa giữ được', 'Thời gian trùng đoạn hiện có hoặc nội dung không hợp lệ. Sửa thời gian/chữ trước khi giữ.')
            return False
        self.store_undo()
        self.cues = combined
        self.review_candidates = [item for row, item in enumerate(self.review_candidates) if row not in selected]
        self.fill_table()
        return True

    def discard_review_candidates(self, rows):
        if rows and self.worker is None:
            self.store_undo()
            selected = set(rows)
            self.review_candidates = [item for row, item in enumerate(self.review_candidates) if row not in selected]
            self.fill_table()

    def write_current_result(self, path):
        cfg = self.last_result_settings or self.settings()
        job = dict(schema=SCHEMA, kind='sublens-colab-job', job_id=uuid.uuid4().hex, reusable=False,
                   ocr='PP-OCRv6', video=video_metadata(self.video_path), settings=asdict(cfg))
        write_result(path, job, self.cues, self.last_scan_stats or ScanStats(), self.last_result_device, self.review_candidates)

    def save_review_result(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Lưu kết quả và nghi vấn',
                                             str(Path(self.video_path).with_suffix('.sublens.json')), 'Kết quả SubLens (*.sublens.json)')
        if path:
            try:
                self.write_current_result(path)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, 'Chưa lưu được kết quả', str(error))

    def table_menu(self, pos):
        menu = QMenu(self)
        for button in (self.play_cue_button, self.edit_button, self.delete_button, self.merge_button,
                       self.auto_merge_button, self.undo_button):
            action = menu.addAction(button.text())
            action.setEnabled(button.isEnabled())
            action.triggered.connect(button.click)
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def jump_to_cue(self, row, col):
        modifiers = QApplication.keyboardModifiers()
        if 0 <= row < len(self.cues) and not modifiers & (Qt.ControlModifier | Qt.ShiftModifier):
            self.pause_playback()
            self.seek(round(self.cues[row].start * 1000), follow=False)

    def export(self):
        self.commit_editor()
        if not self.cues or self.worker is not None:
            return
        if self.review_candidates and QMessageBox.question(self, 'Còn phụ đề nghi vấn',
                f'{len(self.review_candidates)} đoạn chưa được xác nhận sẽ không có trong SRT. Tiếp tục xuất các đoạn đã giữ?',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        errors = cue_errors(self.cues)
        if errors:
            first = min(errors)
            self.table.selectRow(first)
            QMessageBox.warning(self, 'Cần kiểm tra thời gian hoặc nội dung', f'Đoạn {first + 1}: {errors[first]}')
            return
        suggested = str(Path(self.video_path).with_suffix(f'.{self.result_language}.srt'))
        dialog = QFileDialog(self, 'Xuất phụ đề SRT', suggested, 'SubRip (*.srt)')
        dialog.setAcceptMode(QFileDialog.AcceptSave)
        dialog.setDefaultSuffix('srt')
        if dialog.exec() != QDialog.Accepted:
            return
        path = dialog.selectedFiles()[0]
        try:
            write_srt(path, self.cues)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, 'Không xuất được SRT', str(error))
            return
        self.statusBar().showMessage(f'Đã xuất {len(self.cues)} đoạn: {path}')

    def dragEnterEvent(self, event):
        if self.worker is None and event.mimeData().hasUrls():
            url = event.mimeData().urls()[0]
            if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() != '.srt':
                event.acceptProposedAction()

    def dropEvent(self, event):
        if self.worker is None and event.mimeData().hasUrls():
            path = event.mimeData().urls()[0].toLocalFile()
            if Path(path).suffix.lower() != '.srt':
                self.open_video(path)

    def closeEvent(self, event):
        if self.worker is not None:
            self.close_pending = True
            self.cancel_job()
            event.ignore()
        else:
            self.pause_playback()
            self.player.setSource(QUrl())
            if self.capture:
                self.capture.release()
            event.accept()


STYLE = '''
QWidget { color: #203047; font-family: "Segoe UI", "Microsoft YaHei"; font-size: 12px; }
QMainWindow, QDialog { background: #f7f9fc; }
QPushButton { background: #ffffff; border: 1px solid #cad3df; border-radius: 5px; padding: 7px 10px; }
QPushButton:hover { background: #eef4fb; border-color: #8fa7c0; }
QPushButton:disabled { color: #9aa5b3; background: #f2f4f7; border-color: #dce1e8; }
QPushButton#primary { background: #167968; color: white; border-color: #167968; font-weight: 600; }
QPushButton#primary:hover { background: #106253; }
QPushButton#primary:disabled { background: #b7ccc7; border-color: #b7ccc7; }
QComboBox { background: white; color: black; padding: 5px; border: 1px solid #cad3df; border-radius: 4px; }
QAbstractSpinBox { color: black; }
QMenu#colabMenu, QMenu#kaggleMenu { background: #262b34; color: #ffffff; border: 1px solid #526174; padding: 4px; }
QMenu#colabMenu::item, QMenu#kaggleMenu::item { color: #ffffff; padding: 7px 12px; }
QMenu#colabMenu::item:selected, QMenu#kaggleMenu::item:selected { color: #ffffff; background: #167968; }
QMenu#colabMenu::item:disabled, QMenu#kaggleMenu::item:disabled { color: #ffffff; }
QComboBox#languageSelector QAbstractItemView { background: #262b34; color: #ffffff; border: 1px solid #526174; selection-background-color: #167968; selection-color: #ffffff; outline: none; }
QComboBox#languageSelector QAbstractItemView::item { color: #ffffff; background: #262b34; min-height: 26px; }
QComboBox#languageSelector QAbstractItemView::item:selected { color: #ffffff; background: #167968; }
QPlainTextEdit, QListWidget, QTableWidget { background: white; border: 1px solid #d5dce6; border-radius: 3px; selection-background-color: #c8e3f5; selection-color: #172b42; }
QLineEdit, QPlainTextEdit, QTextEdit { background: white; color: black; selection-background-color: #c8e3f5; selection-color: black; }
QGroupBox { border: 1px solid #d5dce6; border-radius: 5px; margin-top: 8px; padding: 10px 6px 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #53657b; }
QGroupBox#previewGroup { margin-top: 6px; padding: 6px 4px 4px; }
QHeaderView::section { background: #edf2f8; padding: 8px 5px; border: none; border-bottom: 1px solid #d5dce6; font-weight: 600; }
QTableWidget { gridline-color: #e8edf3; }
QLabel#muted { color: #6a7b8f; font-size: 11px; }
QLabel#heading { font-weight: 600; font-size: 14px; }
QProgressBar { border: 1px solid #cad3df; border-radius: 4px; text-align: center; min-height: 25px; background: white; }
QProgressBar::chunk { background: #a8d9cd; }
QSlider::groove:horizontal { height: 4px; background: #d3dce8; }
QSlider::handle:horizontal { background: #167968; width: 12px; margin: -5px 0; border-radius: 6px; }
QSplitter::handle { background: #d5dce6; width: 5px; }
'''


def configure_app(application):
    for name in ('segoeui.ttf', 'msyh.ttc'):
        path = Path('C:/Windows/Fonts') / name
        if path.is_file():
            QFontDatabase.addApplicationFont(str(path))
    font = QFont()
    font.setFamilies(['Segoe UI', 'Microsoft YaHei'])
    application.setFont(font)
    application.setStyle('Fusion')
    # Keep unstyled parts of Qt controls compatible with the light stylesheet.
    application.setPalette(QPalette(QColor('#f7f9fc')))
    application.setStyleSheet(STYLE)
