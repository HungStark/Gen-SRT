"""Join already compatible video parts into one long file without encoding."""
from pathlib import Path
import threading

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QFileDialog, QMessageBox

from .joining import join_single_video, JoinCancelled
from .resize_ui import ResizeVideoDialog


class SingleJoinWorker(QThread):
    progress = Signal(int, int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, paths, parent):
        super().__init__()
        self.paths, self.output_parent = paths, parent
        self.cancel = threading.Event()

    def run(self):
        try:
            self.done.emit(join_single_video(self.paths, self.output_parent, self.cancel, self.progress.emit))
        except JoinCancelled:
            self.failed.emit('Đã dừng ghép nhanh. Tệp đang làm dở không được đưa vào kết quả.')
        except Exception as error:
            self.failed.emit(str(error))


class SingleJoinVideoDialog(ResizeVideoDialog):
    operation_name = 'ghép nhanh thành một video'
    requires_size = False

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Ghép nhanh thành một video dài')
        self.resize(740, 500)
        for index in range(self.size_row.count()):
            self.size_row.itemAt(index).widget().hide()
        self.hint.setText('Chọn các phần cùng kích thước và thông số hình/tiếng. '
                          'Tự xếp phan1, phan2… phan10 rồi ghép thành một video dài, '
                          'không giới hạn 20 phút và không mã hóa lại.')
        self.start_button.setText('Ghép thành một video')
        self.status.setText('Giữ kích thước, chất lượng và tốc độ khung hình gốc. '
                            'Nếu thông số không tương thích, app báo rõ để bạn chọn lại.')

    def add_videos(self):
        paths, _ = QFileDialog.getOpenFileNames(self, 'Chọn các phần video cần ghép nhanh', '',
                                               'Video (*.mp4 *.mkv *.avi *.mov *.webm *.m4v *.ts)')
        self.paths.extend(Path(path) for path in paths)
        self.refresh()

    def start(self):
        if self.worker:
            return
        if len(self.paths) < 2:
            QMessageBox.information(self, 'Chọn các phần video', 'Chọn ít nhất hai video để ghép thành một video dài.')
            return
        super().start()

    def create_worker(self):
        return SingleJoinWorker(list(self.paths), self.destination.text().strip())

    def finished_resize(self, payload):
        folder, videos = payload
        self.result_folder = folder
        self.status.setText(f'Đã ghép thành một video: {folder / videos[0]["file"]}')
        self.progress_bar.setValue(1000)
        self.open_button.setEnabled(True)
