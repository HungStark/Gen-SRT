"""Regenerate the distributable notebook using only the standard library."""
import json
from pathlib import Path
from textwrap import dedent


def markdown(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': dedent(text).strip().splitlines(True)}


def code(text, form=False):
    return {'cell_type': 'code', 'metadata': {'cellView': 'form'} if form else {},
            'execution_count': None, 'outputs': [], 'source': dedent(text).strip().splitlines(True)}


cells = [
    markdown('''
    # SubLens · OCR phụ đề trên Colab

    Đây là luồng riêng với app Windows: chọn vùng trong app → xuất gói → quét ở đây → nhập kết quả về app.
    Trong app chọn **Colab GPU → 1. Xuất gói chạy Colab** để lấy `sublens_colab_<tênvideo>.zip`.
    Để dùng chung gói cho nhiều video, chọn **Colab GPU → Xuất gói dùng cho nhiều video…**.
    Các video phải cùng kích thước khung hình, vị trí sub, ngôn ngữ và bộ lọc.
    Chọn danh sách ở **ô 3**, rồi chạy **ô 4** để quét và gửi ZIP về máy cho từng video.
    Nếu có lỗi, ô 4 gửi thêm tệp `sublens_video_loi.txt` khi chạy hết danh sách.
    Với một video, chạy **ô 3 → 4 → 5** để quét rồi tải kết quả như thường.

    Trong **Runtime → Change runtime type**, chọn **T4 GPU** hoặc **CPU**, rồi chọn thiết bị tương ứng ở **ô 0**.
    Chạy các ô từ trên xuống. Nếu đổi thiết bị ở ô 0, chạy lại ô 1 để cài môi trường tương ứng.
    OCR dùng Python 3.12 trong môi trường riêng, kể cả khi kernel Colab dùng Python 3.13.
    Cài đặt lần đầu có thể mất vài phút. Chế độ GPU cần thêm thư viện CUDA/cuDNN.
    Video được xử lý trên máy chủ Google. Giữ notebook mở khi quét;
    Colab có thể ngắt phiên hoặc không cấp GPU. Notebook không tự khôi phục một lượt quét bị ngắt.
    [Giới hạn Colab](https://research.google.com/colaboratory/faq.html).
    '''),
    code('''
    # @title 0. Chọn thiết bị OCR
    ocr_device = "GPU" # @param ["CPU", "GPU", "TPU (chưa hỗ trợ)"]

    if globals().get('OCR_DEVICE') != ocr_device:
        OCR_PYTHON = output = None
    OCR_DEVICE = ocr_device
    if OCR_DEVICE == 'TPU (chưa hỗ trợ)':
        raise ValueError('PP-OCRv6 hiện chưa hỗ trợ TPU trong SubLens. Chọn CPU hoặc GPU rồi chạy lại ô 0.')
    print(f'Đã chọn {OCR_DEVICE}. Chạy ô 1 để cài thư viện OCR.')
    ''', form=True) | {'id': 'sublens-device'},
    code('''
    # @title 1. Kiểm tra thiết bị và cài thư viện
    from collections import deque
    import os
    from pathlib import Path
    import subprocess
    import sys
    import textwrap

    # Explicitly pipe the child output: inherited stderr may be invisible in Colab.
    def run_logged(command, log_path='/content/sublens_setup.log', env=None, cwd=None):
        tail = deque(maxlen=60)
        log_path = Path(log_path)
        with log_path.open('a', encoding='utf-8') as log:
            log.write('COMMAND: ' + repr(command) + '\\n')
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding='utf-8', errors='replace', bufsize=1,
                                  env=env, cwd=cwd) as process:
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                        tail.append(line)
                    returncode = process.wait()
                except BaseException:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    raise
        if returncode:
            details = ''.join(tail)
            raise RuntimeError(f'Tiến trình lỗi (mã {returncode}). Log: {log_path}\\n{details}') from None

    OCR_PYTHON = None
    if globals().get('OCR_DEVICE') not in ('CPU', 'GPU'):
        raise RuntimeError('Chọn CPU hoặc GPU ở ô 0 và chạy ô đó trước.')
    if OCR_DEVICE == 'GPU':
        try:
            gpu = subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            raise RuntimeError('Chưa có GPU NVIDIA. Chọn T4 GPU trong Runtime → Change runtime type hoặc chọn CPU ở ô 0.') from None
        print(gpu.stdout)
    print('Kernel notebook:', sys.version)
    bootstrap = Path('/content/sublens_bootstrap')
    if not (bootstrap / 'uv/__main__.py').is_file():
        run_logged([sys.executable, '-m', 'pip', 'install', '--target', str(bootstrap), 'uv==0.11.23'])
    uv_env = {**os.environ, 'PYTHONPATH': str(bootstrap),
              'UV_PYTHON_INSTALL_DIR': '/content/sublens_python', 'UV_CACHE_DIR': '/content/sublens_cache'}
    uv = [sys.executable, '-m', 'uv', '--no-config']
    runtime = Path('/content/sublens_runtime_py312')
    python = runtime / 'bin/python'
    if not python.is_file():
        run_logged([*uv, 'venv', '--python', '3.12', '--managed-python', str(runtime)], env=uv_env)
    # Keep PP-OCRv6 packages out of the Colab kernel.
    run_logged([*uv, 'pip', 'uninstall', '--python', str(python), 'rapidocr-onnxruntime',
                'onnxruntime', 'onnxruntime-gpu', 'opencv-python', 'opencv-python-headless'], env=uv_env)
    run_logged([*uv, 'pip', 'install', '--python', str(python), '--only-binary', ':all:',
                'rapidocr==3.10.0', 'numpy==2.2.6', 'opencv-python-headless==4.11.0.86',
                'av==16.0.1', 'Pillow==11.2.1'], env=uv_env)
    ort_package = 'onnxruntime-gpu[cuda,cudnn]==1.23.2' if OCR_DEVICE == 'GPU' else 'onnxruntime==1.23.2'
    run_logged([*uv, 'pip', 'install', '--python', str(python), '--only-binary', ':all:', ort_package], env=uv_env)
    OCR_ENV = dict(os.environ)
    for key in ('PYTHONPATH', 'PYTHONHOME'):
        OCR_ENV.pop(key, None)
    OCR_ENV['PYTHONUNBUFFERED'] = '1'
    ocr_check = textwrap.dedent("""
    import sys
    import av, cv2
    import onnxruntime as ort
    print('Python OCR:', sys.version, flush=True)
    print('ONNX Runtime:', ort.__version__, ort.get_available_providers(), flush=True)
    device = sys.argv[1]
    provider = 'CPUExecutionProvider'
    if device == 'GPU':
        ort.preload_dlls(directory='')
        provider = 'CUDAExecutionProvider'
    from rapidocr import RapidOCR
    if provider not in ort.get_available_providers():
        raise RuntimeError(f'Thiếu {provider} cho chế độ {device}. Kiểm tra thiết bị rồi chạy lại ô 1.')
    print(f'ONNX Runtime sẵn sàng cho {device}.', flush=True)
    """)
    run_logged([str(python), '-u', '-c', ocr_check, OCR_DEVICE], env=OCR_ENV)
    OCR_PYTHON = str(python)
    print('Đã cài xong. Chạy ô 2 để tải gói nếu chưa tải.')
    '''),
    code('''
    # @title 2. Tải gói .zip xuất từ app
    from google.colab import files
    from pathlib import Path
    import json
    import tempfile
    import zipfile
    from types import SimpleNamespace

    job = cfg = video = output = None
    video_queue = []
    if not globals().get('OCR_PYTHON'):
        raise RuntimeError('Chạy thành công ô 1 trước.')
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise ValueError('Chỉ chọn một tệp .zip xuất từ app (sublens_colab_<tênvideo>.zip).')
    bundle = Path(next(iter(uploaded)))
    del uploaded
    required = {'job.json', 'subocr/__init__.py', 'subocr/core.py', 'subocr/video.py',
                'subocr/editing.py', 'subocr/colab.py', 'subocr/ocr_models.py', 'subocr/verification.py', 'colab/run_job.py'}
    model_names = {f'models/PP-OCRv6_{task}_{size}.onnx'
                   for size in ('tiny', 'small', 'medium') for task in ('det', 'rec')}
    allowed = required | model_names
    workspace = Path(tempfile.mkdtemp(prefix='sublens_', dir='/content'))
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names) or not required <= set(names) or not set(names) <= allowed:
            raise ValueError('Gói không đúng định dạng. Hãy xuất lại từ app SubLens.')
        if sum(info.file_size for info in archive.infolist()) > 256 * 1024 * 1024:
            raise ValueError('Gói quá lớn. Video phải tải riêng, không nằm trong gói .zip.')
        for name in names:
            archive.extract(name, workspace)

    # Only the Python 3.12 subprocess imports OCR/video modules.
    run_logged([OCR_PYTHON, '-u', '-c',
                "from subocr.colab import read_json, validate_job; validate_job(read_json('job.json'))"],
               cwd=str(workspace), env=OCR_ENV)
    loaded_job = json.loads((workspace / 'job.json').read_text(encoding='utf-8-sig'))
    cfg = SimpleNamespace(**loaded_job['settings'])
    if loaded_job.get('ocr') != 'PP-OCRv6':
        raise ValueError('Xuất lại gói PP-OCRv6 từ app mới.')
    expected_models = {f'models/PP-OCRv6_{task}_{cfg.model_size}.onnx' for task in ('det', 'rec')}
    if set(names) != required | expected_models:
        raise ValueError('Gói thiếu model PP-OCRv6 đã chọn. Xuất lại từ app mới.')
    job = loaded_job
    print('Model: PP-OCRv6', cfg.model_size)
    print('Ngưỡng sáng trước OCR:', getattr(cfg, 'brightness_min', None))
    print('Ưu tiên phụ đề căn giữa:', 'bật' if getattr(cfg, 'centered_subtitles', False) else 'tắt')
    print('Kiểm chứng phụ đề nghi vấn:', getattr(cfg, 'verify_subtitles', True))
    style = getattr(cfg, 'subtitle_style', None)
    print('Mẫu hình thức phụ đề:', str(style['samples']) + ' dòng' if style else 'chưa lấy mẫu')
    if job.get('reusable', False):
        print('Gói dùng cho nhiều video · video mẫu:', job['video']['name'])
        print('Kích thước yêu cầu:', job['video']['width'], '×', job['video']['height'])
        print('Giữ cùng vị trí sub, ngôn ngữ và bộ lọc. Chọn video cần quét ở ô 3.')
    else:
        print('Video gốc:', job['video']['name'])
    print('Ngôn ngữ:', cfg.language, '· vùng:', cfg.roi)
    print('Gói đã sẵn sàng. Chọn nguồn video trong ô 3.')
    ''', form=True),
    markdown('''
    ## Chọn video
    - **Google Drive**: nhập thư mục vào `drive_folder_path`, ví dụ `/content/drive/MyDrive/video/`.
      Nhập các tên tập vào `episode_list`, cách nhau bằng dấu `|`, ví dụ `1 | 2 | 3` nếu các tệp là
      `1.mp4`, `2.mkv`, `3.mp4`. Có thể gõ cả phần mở rộng để chọn đúng tệp khi có nhiều tệp cùng tên tập.
      Notebook quét theo thứ tự đã nhập.
    - **Tải lên** cho phép chọn nhiều video nhỏ trong cùng một lần mở hộp thoại.

    Với **gói cho một video**, dùng đúng tệp gốc, chưa cắt/chuyển mã; tên có thể khác.
    Với **gói dùng cho nhiều video**, chọn các video cùng kích thước và cùng bố cục sub.
    Tên tệp video được dùng cho ZIP, SRT, JSON và thư mục kết quả.
    Trình duyệt có thể yêu cầu cho phép tải nhiều tệp. Có thể bật `redownload_batch` ở ô 5
    để tải lại toàn bộ kết quả và báo cáo lỗi trong một ZIP.
    '''),
    code('''
    # @title 3. Chọn một video hoặc danh sách video
    video_source = "Google Drive" # @param ["Google Drive", "Tải lên"]
    drive_folder_path = "/content/drive/MyDrive/video/" # @param {type:"string"}
    episode_list = "1 | 2 | 3" # @param {type:"string"}
    copy_to_local = True # @param {type:"boolean"}

    import shutil

    def clean_result_name(name):
        name = name.strip()
        invalid_characters = any(c in '<>:"/\\\\|?*' or ord(c) < 32 for c in name)
        if (not name or name in ('.', '..') or len(name) > 150 or name.endswith(('.', ' '))
                or invalid_characters):
            raise ValueError('Tên video dùng để lưu kết quả cần dài tối đa 150 ký tự và không chứa < > : " / \\\\ | ? *.')
        reserved = {'CON', 'PRN', 'AUX', 'NUL'} | {f'{prefix}{n}' for prefix in ('COM', 'LPT') for n in range(1, 10)}
        if name.split('.')[0].upper() in reserved:
            raise ValueError('Tên video này được hệ thống dành riêng. Hãy đổi tên tệp video.')
        return name

    def select_drive_episodes(folder, episodes):
        if not folder.is_dir():
            raise ValueError(f'Không tìm thấy thư mục video: {folder}')
        video_extensions = {'.mp4', '.mkv', '.avi', '.mov', '.webm', '.m4v', '.ts'}
        by_name, by_stem = {}, {}
        for source in folder.iterdir():
            if source.suffix.lower() in video_extensions and source.is_file():
                by_name[source.name] = source
                by_stem.setdefault(source.stem, []).append(source)

        selection = []
        for episode in episodes:
            exact_file = by_name.get(episode)
            matches = [exact_file] if exact_file else by_stem.get(episode, [])
            if len(matches) == 1:
                source = matches[0]
                selection.append((source, clean_result_name(source.stem), None))
            else:
                error = 'Không tìm thấy tệp video.'
                if matches:
                    names = ', '.join(sorted(source.name for source in matches))
                    error = f'Có nhiều tệp khớp: {names}. Hãy nhập cả phần mở rộng.'
                selection.append((folder / episode, clean_result_name(episode), error))
        return selection

    def prepare_video(source, copy_folder=None):
        if not source.is_file():
            raise ValueError('Không tìm thấy tệp video.')
        run_logged([OCR_PYTHON, '-u', '-c',
                    "import sys; from subocr.colab import read_json, verify_video; verify_video(read_json('job.json'), sys.argv[1])",
                    str(source)], cwd=str(workspace), env=OCR_ENV)
        if copy_folder is None:
            return source
        # Sequential decoding from the local disk avoids repeated Drive reads.
        if shutil.disk_usage(workspace).free < source.stat().st_size + 256 * 1024 * 1024:
            raise ValueError('Không đủ dung lượng tạm. Tắt copy_to_local hoặc chọn video nhỏ hơn.')
        local_video = copy_folder / source.name
        shutil.copyfile(source, local_video)
        return local_video

    video = output = None
    video_queue = []
    batch_finished = False
    if not globals().get('OCR_PYTHON') or not globals().get('job'):
        raise RuntimeError('Chạy thành công ô 1 và ô 2 trước.')
    copy_from_drive = video_source == 'Google Drive' and copy_to_local
    if video_source == 'Google Drive':
        folder_text = drive_folder_path.strip()
        episodes = [item.strip() for item in episode_list.split('|') if item.strip()]
        if not folder_text or not episodes:
            raise ValueError('Nhập thư mục video và ít nhất một tên tập ở ô 3.')
        from google.colab import drive
        drive.mount('/content/drive')
        if folder_text.startswith('content/'):
            folder_text = '/' + folder_text
        selection = select_drive_episodes(Path(folder_text), episodes)
    else:
        upload_folder = Path(tempfile.mkdtemp(prefix='uploads_', dir=workspace))
        uploaded = files.upload(target_dir=str(upload_folder))
        selection = [(Path(filename), None, None) for filename in uploaded]
        del uploaded
    if not selection:
        raise ValueError('Chọn ít nhất một video.')
    if len(selection) > 1:
        if not job.get('reusable', False):
            raise ValueError('Để chọn danh sách, xuất gói dùng cho nhiều video rồi tải gói đó ở ô 2.')
        video_queue = selection
        print(f'Đã chọn {len(video_queue)} video. Chạy ô 4 để quét và tải lần lượt.')
        for index, (source, _, error) in enumerate(video_queue, start=1):
            print(f'{index}. {source.name}' + (f' · {error}' if error else ''))
    else:
        source, episode_name, error = selection[0]
        if error:
            raise ValueError(f'{source.name}: {error}')
        result_folder_name = episode_name or clean_result_name(source.stem)
        copy_folder = Path(tempfile.mkdtemp(prefix='video_', dir=workspace)) if copy_from_drive else None
        video = prepare_video(source, copy_folder)
        print('Video sẵn sàng:', video)
    ''' , form=True),
    code('''
    # @title 4. Quét OCR và tự tải kết quả khi chạy danh sách
    save_results_to_drive = True # @param {type:"boolean"}

    def scan_video(video, result_name):
        run_root = Path(tempfile.mkdtemp(prefix='result_', dir=workspace))
        run_output = run_root / result_name
        run_output.mkdir()
        command = [OCR_PYTHON, '-u', str(workspace / 'colab/run_job.py'),
                   '--job', str(workspace / 'job.json'), '--video', str(video), '--output', str(run_output)]
        if OCR_DEVICE == 'CPU':
            command.append('--cpu')
        print(f'Đang quét OCR bằng {OCR_DEVICE}.')
        run_logged(command, log_path=run_output / 'ocr.log', env=OCR_ENV)
        for original, renamed in [('result.sublens.json', f'{result_name}.sublens.json'),
                                  (f'result.{cfg.language}.srt', f'{result_name}.srt')]:
            source = run_output / original
            if original != renamed and source.is_file():
                source.rename(run_output / renamed)
        return run_output

    def save_to_drive(output):
        from google.colab import drive
        if not Path('/content/drive/MyDrive').is_dir():
            drive.mount('/content/drive')
        drive_root = Path('/content/drive/MyDrive/SubLens')
        drive_root.mkdir(parents=True, exist_ok=True)
        destination = drive_root / output.name
        sequence = 2
        while True:
            try:
                destination.mkdir()
                break
            except FileExistsError:
                destination = drive_root / f'{output.name} ({sequence})'
                sequence += 1
        for source in output.iterdir():
            shutil.copyfile(source, destination / source.name)
        print('Đã lưu kết quả lên Drive:', destination)

    def write_download_zip(output):
        if output is None:
            raise RuntimeError('Chưa có kết quả. Chạy thành công ô 4 trước.')
        result_json = output / f'{output.name}.sublens.json'
        if not result_json.is_file():
            raise RuntimeError('Chưa có kết quả. Chạy thành công ô 4 trước.')
        result_srt = output / f'{output.name}.srt'
        if not result_srt.is_file():
            raise RuntimeError('Thiếu tệp SRT của lượt quét này. Kiểm tra log ô 4 trước khi tải.')
        download_zip = output.parent / (output.name + '.zip')
        with zipfile.ZipFile(download_zip, 'w', zipfile.ZIP_DEFLATED) as archive:
            sources = [result_json, result_srt]
            if (output / 'can_kiem_tra.csv').is_file():
                sources.append(output / 'can_kiem_tra.csv')
            for source in sources:
                archive.write(source, arcname=output.name + '/' + source.name)
        return download_zip

    def run_video_queue(queue):
        downloads, failures, used_names = [], [], set()
        for index, (source, episode_name, error) in enumerate(queue, start=1):
            label = f'[{index}/{len(queue)}] {source.name}'
            print(f'\\n{label}', flush=True)
            try:
                base_name = episode_name or clean_result_name(source.stem)
            except ValueError:
                base_name = f'Video {index}'
            result_name = base_name
            sequence = 2
            while result_name.casefold() in used_names:
                suffix = f' ({sequence})'
                result_name = base_name[:150 - len(suffix)] + suffix
                sequence += 1
            used_names.add(result_name.casefold())

            issues = []
            stage = 'Chuẩn bị video'
            try:
                if error:
                    raise ValueError(error)
                with tempfile.TemporaryDirectory(prefix='video_', dir=workspace) as scratch:
                    prepared = prepare_video(source, Path(scratch) if copy_from_drive else None)
                    stage = 'Quét OCR'
                    run_output = scan_video(prepared, result_name)
                stage = 'Đóng gói kết quả'
                download_zip = write_download_zip(run_output)
                downloads.append(download_zip)
                try:
                    files.download(str(download_zip))
                    print('Đã gửi yêu cầu tải:', download_zip.name)
                except Exception as error:
                    issues.append(f'Tải ZIP về máy: {error}')
                if save_results_to_drive:
                    stage = 'Lưu lên Drive'
                    save_to_drive(run_output)
            except Exception as error:
                issues.append(f'{stage}: {error}')
            if issues:
                details = '\\n'.join(issues)
                failures.append(f'{label}\\n{source}\\n{details}')
                print(f'Lỗi: {details}', flush=True)
        return downloads, failures

    # A new output directory for every run prevents an older result being downloaded after an error.
    output = None
    batch_finished = False
    if not globals().get('OCR_PYTHON'):
        raise RuntimeError('Chạy thành công ô 1 trước.')
    if globals().get('video_queue'):
        batch_downloads, failures = run_video_queue(video_queue)
        batch_error_report = None
        summary = f'Đã chạy {len(video_queue)} video · có ZIP: {len(batch_downloads)} · gặp lỗi: {len(failures)}'
        print(f'\\n{summary}')
        if failures:
            report_folder = Path(tempfile.mkdtemp(prefix='batch_', dir=workspace))
            batch_error_report = report_folder / 'sublens_video_loi.txt'
            batch_error_report.write_text(summary + '\\n\\n' + '\\n\\n'.join(failures) + '\\n', encoding='utf-8-sig')
        batch_finished = True
        if batch_error_report is not None:
            try:
                files.download(str(batch_error_report))
            except Exception as error:
                print(f'Không gửi được yêu cầu tải báo cáo: {error}. Bật redownload_batch ở ô 5 để tải lại.')
    else:
        if globals().get('video') is None or not video.is_file():
            raise RuntimeError('Chọn video ở ô 3 trước.')
        output = scan_video(video, result_folder_name)
        if save_results_to_drive:
            save_to_drive(output)
        print('Quét xong. Chạy ô 5 để tải kết quả về máy.')
    ''' , form=True),
    code('''
    # @title 5. Tải JSON và SRT hoặc tải lại cả danh sách
    redownload_batch = False # @param {type:"boolean"}

    if globals().get('video_queue'):
        if not globals().get('batch_finished'):
            raise RuntimeError('Chạy hết danh sách ở ô 4 trước.')
        if redownload_batch:
            archive_folder = Path(tempfile.mkdtemp(prefix='batch_download_', dir=workspace))
            archive_path = archive_folder / 'sublens_ket_qua_danh_sach.zip'
            with zipfile.ZipFile(archive_path, 'w') as archive:
                for result_zip in batch_downloads:
                    archive.write(result_zip, arcname=result_zip.name)
                if batch_error_report is not None:
                    archive.write(batch_error_report, arcname=batch_error_report.name)
            files.download(str(archive_path))
        else:
            print('Ô 4 đã gửi yêu cầu tải từng tệp. Bật redownload_batch để tải lại trong một ZIP.')
    else:
        if globals().get('output') is None:
            raise RuntimeError('Chưa có kết quả. Chạy thành công ô 4 trước.')
        download_zip = write_download_zip(output)
        files.download(str(download_zip))
        print('Đã gửi yêu cầu tải JSON và SRT trong:', download_zip.name)
    print('Trong app, mở video gốc → Colab GPU → 2. Nhập kết quả Colab → chọn ZIP của video đó hoặc tệp .sublens.json.')
    ''', form=True),
]

notebook = {'cells': cells,
            'metadata': {'colab': {'name': 'SubLens_Colab.ipynb'}, 'accelerator': 'GPU',
                         'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                         'language_info': {'name': 'python'}},
            'nbformat': 4, 'nbformat_minor': 5}
if __name__ == '__main__':
    for index, cell in enumerate(cell for cell in cells if 'id' not in cell):
        cell['id'] = f'sublens-{index:02d}'
    target = Path(__file__).with_name('SubLens_Colab.ipynb')
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(target)
