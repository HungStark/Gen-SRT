"""Desktop dialog for joining ordered videos into parts of at most twenty minutes."""
from pathlib import Path
import threading

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QFileDialog

from .joining import join_videos, JoinCancelled
from .resize_ui import ResizeVideoDialog


class JoinWorker(QThread):
    progress = Signal(int, int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, paths, parent, width, height):
        super().__init__()
        self.paths, self.output_parent, self.width, self.height = paths, parent, width, height
        self.cancel = threading.Event()

    def run(self):
        try:
            self.done.emit(join_videos(self.paths, self.output_parent, self.width, self.height,
                                      self.cancel, self.progress.emit))
        except JoinCancelled:
            self.failed.emit('Đã dừng. Các phần hoàn thành vẫn được giữ trong thư mục kết quả.')
        except Exception as error:
            self.failed.emit(str(error))


class JoinVideoDialog(ResizeVideoDialog):
    worker_type = JoinWorker
    operation_name = 'ghép video'

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Ghép video theo thứ tự · tối đa 20 phút/phần')
        self.resize(740, 560)
        self.hint.setText('Xếp theo số trong tên: 1, 2, 3… 10. Ghép các video liên tiếp thành từng phần tối đa 20 phút; '
                          'không cắt nhỏ video nguồn. Phần chỉ có một video (kể cả video dài hơn 20 phút) '
                          'được sao chép nguyên bản. Phần ghép nhiều video dùng kích thước bạn chọn: '
                          'giữ tỉ lệ, phóng/thu rồi cắt giữa; nội dung ở rìa có thể bị cắt.')
        self.start_button.setText('Ghép video')
        self.status.setText('Tự ghép nhanh khi các video tương thích và đúng kích thước đã chọn. Chỉ chuẩn hóa hình hoặc tiếng khi cần.')

    def add_videos(self):
        paths, _ = QFileDialog.getOpenFileNames(self, 'Chọn các video cần ghép theo thứ tự', '',
                                               'Video (*.mp4 *.mkv *.avi *.mov *.webm *.m4v *.ts)')
        self.paths.extend(Path(path) for path in paths)
        self.refresh()

    def finished_resize(self, payload):
        folder, videos = payload
        self.result_folder = folder
        fast = sum(video.get('method') == 'stream_copy' for video in videos)
        self.status.setText(f'Hoàn thành {len(videos)} phần · {fast} phần ghép nhanh. Lưu tại: {folder}')
        self.progress_bar.setValue(1000)
        self.open_button.setEnabled(True)
