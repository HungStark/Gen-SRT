"""Desktop batch conversion from HEVC to H.264."""
from pathlib import Path
import threading

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QFileDialog

from .resizing import ordered_paths
from .resize_ui import ResizeVideoDialog
from .transcoding import convert_h265, TranscodeCancelled


class TranscodeWorker(QThread):
    progress = Signal(int, int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, paths, parent, container_format):
        super().__init__()
        self.paths, self.output_parent, self.container_format = paths, parent, container_format
        self.cancel = threading.Event()

    def run(self):
        try:
            self.done.emit(convert_h265(self.paths, self.output_parent, self.container_format,
                                        self.cancel, self.progress.emit))
        except TranscodeCancelled:
            self.failed.emit('Đã dừng. Các video đã chuyển xong vẫn được giữ; tệp đang làm dở không được xuất.')
        except Exception as error:
            self.failed.emit(str(error))


class TranscodeVideoDialog(ResizeVideoDialog):
    operation_name = 'chuyển H.265 sang H.264'
    requires_size = False

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Chuyển video từ H.265 sang H.264')
        self.resize(740, 540)
        self.preset.currentIndexChanged.disconnect(self.apply_preset)
        self.preset.clear()
        self.preset.addItem('MP4 · H.264 tương thích phổ biến', 'mp4')
        self.preset.addItem('MKV · giữ nguyên âm thanh và phụ đề', 'mkv')
        for index in range(1, self.size_row.count()):
            self.size_row.itemAt(index).widget().hide()
        self.hint.setText('Chọn một hoặc nhiều video H.265/HEVC. Giữ độ phân giải, hướng xoay và thời gian khung hình; '
                          'tệp nguồn giữ nguyên. Video HDR chuyển màu sang SDR để tương thích H.264. '
                          'File đã là H.264 hoặc codec khác được bỏ qua.')
        self.start_button.setText('Chuyển sang H.264')
        self.status.setText('Chuyển codec cần mã hóa lại bằng CPU, chất lượng cao. '
                            'MP4 giữ tiếng gốc khi phù hợp; chọn MKV để giữ mọi luồng âm thanh/phụ đề.')

    def add_videos(self):
        paths, _ = QFileDialog.getOpenFileNames(self, 'Chọn video H.265/HEVC cần chuyển', '',
                                               'Video (*.mp4 *.mkv *.mov *.m4v *.avi *.ts *.webm)')
        self.paths.extend(Path(path) for path in paths)
        self.refresh()

    def create_worker(self):
        return TranscodeWorker(list(self.paths), self.destination.text().strip(), self.preset.currentData())

    def finished_resize(self, payload):
        folder, videos = payload
        self.result_folder = folder
        skipped = len(ordered_paths(self.paths))-len(videos)
        self.status.setText(f'Đã chuyển {len(videos)} video' + (f' · bỏ qua {skipped} tệp không phải H.265' if skipped else '')
                            + f'. Lưu tại: {folder}')
        self.progress_bar.setValue(1000)
        self.open_button.setEnabled(True)
