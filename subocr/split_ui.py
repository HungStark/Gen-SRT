"""Cut the open video using its checked subtitle region."""
from pathlib import Path
import threading

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QLabel, QListWidget, QVBoxLayout, QWidget

from .core import OcrEngine, timestamp
from .resize_ui import ResizeVideoDialog
from .resizing import ResizeCancelled, check_cancel
from .splitting import SplitPlan, export_video_parts, plan_video_cuts
from .video import Cancelled


class SplitWorker(QThread):
    progress = Signal(int, int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, source, output_parent, cfg, engine, plan, cuts):
        super().__init__()
        self.source, self.output_parent, self.cfg, self.engine = source, output_parent, cfg, engine
        self.plan, self.cuts = plan, cuts
        self.cancel = threading.Event()

    def run(self):
        try:
            check_cancel(self.cancel)
            if self.plan is not None:
                self.done.emit(export_video_parts(self.plan, self.cuts, self.output_parent,
                                                  self.cancel, self.progress.emit))
                return
            engine = self.engine
            if engine is None or (engine.device, engine.model_size) != (self.cfg.device, self.cfg.model_size):
                engine = OcrEngine(self.cfg.device, self.cfg.model_size)
            self.done.emit(plan_video_cuts(self.source, self.cfg, engine, self.cancel, self.progress.emit))
        except (ResizeCancelled, Cancelled):
            self.failed.emit('Đã dừng tìm mốc cắt.' if self.plan is None else
                             'Đã dừng cắt. Các phần đã xuất vẫn được lưu trong thư mục kết quả.')
        except Exception as error:
            self.failed.emit(str(error))


class SplitVideoDialog(ResizeVideoDialog):
    operation_name = 'cắt video'
    requires_size = False

    def __init__(self, source, cfg, engine, parent=None):
        super().__init__(parent)
        from .ui import VideoCanvas

        self.cfg, self.engine = cfg, engine
        self.plan, self.cuts = None, []
        self.paths = [Path(source)]
        self.refresh()
        self.destination.setText(str(self.paths[0].parent))
        self.setWindowTitle('Cắt video thành các phần 30 phút')
        self.resize(690, 280)
        for index in range(self.size_row.count()):
            self.size_row.itemAt(index).widget().hide()
        self.add_button.hide()
        self.remove_button.hide()
        self.files.setMaximumHeight(48)
        self.hint.setText('Tìm mốc mỗi 30 phút và lùi về đầu câu nếu đang có phụ đề. '
                          'Bạn có thể kiểm tra và chỉnh các mốc trước khi xuất.')
        self.start_button.setText('Tìm mốc cắt')
        self.status.setText('Các phần được xuất thành MP4 sau khi bạn duyệt mốc.')

        self.review_panel = QWidget()
        review = QHBoxLayout(self.review_panel)
        review.setContentsMargins(0, 0, 0, 0)
        points = QVBoxLayout()
        points.addWidget(QLabel('Mốc cắt'))
        self.cut_list = QListWidget()
        self.cut_list.setMinimumWidth(167)
        self.cut_list.currentRowChanged.connect(self.queue_preview)
        self.cut_list.itemClicked.connect(self.queue_preview)
        points.addWidget(self.cut_list, 1)
        keys = QLabel('← Lùi 0,1 giây · → Tiến 0,1 giây')
        keys.setWordWrap(True)
        points.addWidget(keys)
        review.addLayout(points, 1)

        frames = QVBoxLayout()
        self.frame_label = QLabel('Khung hình tại mốc cắt')
        frames.addWidget(self.frame_label)
        self.cut_canvas = VideoCanvas()
        self.cut_canvas.setEnabled(False)
        self.cut_canvas.roi = cfg.roi
        self.cut_canvas.setMinimumHeight(250)
        frames.addWidget(self.cut_canvas, 1)
        review.addLayout(frames, 3)
        self.layout().insertWidget(self.layout().indexOf(self.files) + 1, self.review_panel, 1)
        self.review_panel.hide()

        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(75)
        self.preview_timer.timeout.connect(self.show_cut_frame)
        for key, step in ((Qt.Key_Left, -.1), (Qt.Key_Right, .1)):
            shortcut = QShortcut(QKeySequence(key), self.cut_list)
            shortcut.setContext(Qt.WidgetShortcut)
            shortcut.activated.connect(lambda seconds=step: self.move_cut(seconds))

    def create_worker(self):
        return SplitWorker(self.paths[0], self.destination.text().strip(), self.cfg, self.engine,
                           self.plan, tuple(self.cuts))

    def set_busy(self, busy):
        super().set_busy(busy)
        self.cut_list.setEnabled(not busy)
        if busy:
            self.preview_timer.stop()

    def finished_resize(self, payload):
        if not isinstance(payload, SplitPlan):
            super().finished_resize(payload)
            return
        self.plan, self.cuts = payload, list(payload.cuts)
        for index, time in enumerate(self.cuts, 1):
            self.cut_list.addItem(f'{index:02d}   {timestamp(time)}')
        if self.cuts:
            self.review_panel.show()
            self.resize(max(self.width(), 820), max(self.height(), 525))
            self.cut_list.setCurrentRow(0)
            self.status.setText(f'Đã tìm {len(self.cuts)} mốc. Chọn mốc để kiểm tra rồi bấm Xuất các phần.')
        else:
            self.status.setText('Video được xuất thành một phần.')
        self.progress_bar.setValue(1000)
        self.start_button.setText('Xuất các phần')

    def worker_finished(self):
        super().worker_finished()
        if self.cuts and not self.close_pending:
            self.cut_list.setFocus()

    def queue_preview(self, *args):
        self.preview_timer.start()

    def show_cut_frame(self):
        row = self.cut_list.currentRow()
        if row < 0:
            return
        time = self.cuts[row]
        self.frame_label.setText(f'Khung hình tại {timestamp(time)}')
        try:
            self.cut_canvas.set_frame(self.plan.preview_frame(time))
        except Exception as error:
            self.cut_canvas.set_frame(None)
            self.status.setText(str(error))

    def move_cut(self, seconds):
        row = self.cut_list.currentRow()
        if row < 0 or self.worker is not None:
            return
        time = round(self.cuts[row] + seconds, 9)
        before = self.cuts[row - 1] if row else 0.
        after = self.cuts[row + 1] if row + 1 < len(self.cuts) else self.plan.duration
        minimum = self.plan.nominal
        if time - before + 1e-9 < minimum or after - time + 1e-9 < minimum:
            self.status.setText('Không thể dịch mốc xa hơn. Mỗi phần cần ít nhất một khung hình.')
            return
        self.cuts[row] = time
        self.cut_list.item(row).setText(f'{row + 1:02d}   {timestamp(time)}')
        self.status.setText(f'Đã chỉnh mốc {row + 1} tới {timestamp(time)}.')
        self.queue_preview()
