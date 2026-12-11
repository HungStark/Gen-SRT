"""Regenerate the Colab and Kaggle notebooks from shared OCR cells."""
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
    @colab
    # SubLens · OCR phụ đề trên Colab

    Trong app, chọn **Colab GPU → Xuất gói chạy Colab…**. Chọn **Xuất gói dùng cho nhiều video…** để quét theo danh sách.
    Trong **Runtime → Change runtime type**, chọn GPU NVIDIA hoặc CPU rồi chọn cùng thiết bị ở ô 0.
    Lưu ZIP vào Drive và điền `drive_bundle_path` ở ô 2, ví dụ `SubLens/sublens_colab_Tap01.zip` trong My Drive.
    Ô 3 đọc video từ Drive hoặc tệp tải lên. Có thể tải kết quả về máy và lưu lên Drive. [Giới hạn Colab](https://research.google.com/colaboratory/faq.html)
    @kaggle
    # SubLens · OCR phụ đề trên Kaggle

    Trong app, chọn **Kaggle GPU → Xuất gói chạy Kaggle…**. Chọn **Xuất gói dùng cho nhiều video…** để quét theo danh sách.
    Bật **Internet** trong **Session options**. Nếu chọn `GPU` ở ô 0, chọn GPU NVIDIA trong **Accelerator**.
    Dùng **Add Input** để thêm gói ZIP và video. Giữ nguồn **Kaggle Input** ở ô 2 và ô 3 để chạy không cần Secret.
    Ô 2 tự tìm nếu Input chỉ có một gói SubLens. Ở ô 3, điền đường dẫn video hoặc thư mục vào `kaggle_video_path`.
    Kết quả ở **Output → SubLens**. [Tài liệu Kaggle](https://www.kaggle.com/docs/notebooks)

    Nếu chọn nguồn **Google Drive**, bật Google Drive API và chia sẻ thư mục cho tài khoản dịch vụ với quyền **Người xem**.
    Lưu khóa JSON vào **Kaggle Secrets**, cấp quyền cho notebook sử dụng và điền tên Secret ở `kaggle_drive_secret`.
    Điền `drive_bundle_folder` và `drive_bundle_name` ở ô 2 hoặc `drive_video_folder` ở ô 3. [Kaggle Secrets](https://www.kaggle.com/product-feedback/114053)
    @shared

    Chạy các ô từ trên xuống. Nếu đổi thiết bị ở ô 0, chạy lại ô 1.
    OCR dùng Python 3.12 trong môi trường riêng. Cài đặt lần đầu có thể mất vài phút, nhất là chế độ GPU dùng CUDA/cuDNN.
    Chạy đến ô 5 để lấy ZIP của một video hoặc chạy ô 4 cho danh sách. Nếu có lỗi trong danh sách, xem `sublens_video_loi.txt`.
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

    # Explicitly pipe the child output so notebook frontends can display it.
    def run_logged(command, log_path=None, env=None, cwd=None):
        tail = deque(maxlen=60)
        log_path = Path(log_path) if log_path is not None else WORK_ROOT / 'sublens_setup.log'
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
    @colab
    WORK_ROOT = Path('/content')
    gpu_menu = 'Runtime → Change runtime type'
    @kaggle
    WORK_ROOT = Path('/tmp/sublens_kaggle')
    KAGGLE_INPUT = Path('/kaggle/input')
    KAGGLE_OUTPUT = Path('/kaggle/working/SubLens')
    gpu_menu = 'Session options → Accelerator'
    @shared
    if OCR_DEVICE == 'GPU':
        try:
            gpu = subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            raise RuntimeError(f'Chưa có GPU NVIDIA. Bật GPU trong {gpu_menu} hoặc chọn CPU ở ô 0.') from None
        print(gpu.stdout)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    print('Kernel notebook:', sys.version)
    bootstrap = WORK_ROOT / 'sublens_bootstrap'
    if not (bootstrap / 'uv/__main__.py').is_file():
        run_logged([sys.executable, '-m', 'pip', 'install', '--target', str(bootstrap), 'uv==0.11.23'])
    uv_env = {**os.environ, 'PYTHONPATH': str(bootstrap),
              'UV_PYTHON_INSTALL_DIR': str(WORK_ROOT / 'sublens_python'),
              'UV_CACHE_DIR': str(WORK_ROOT / 'sublens_cache')}
    uv = [sys.executable, '-m', 'uv', '--no-config']
    runtime = WORK_ROOT / 'sublens_runtime_py312'
    python = runtime / 'bin/python'
    if not python.is_file():
        run_logged([*uv, 'venv', '--python', '3.12', '--managed-python', str(runtime)], env=uv_env)
    # Keep PP-OCRv6 packages out of the notebook kernel.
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
    print('Đã cài xong. Chạy ô 2 để mở gói.')
    '''),
    code('''
    # @title 2. Mở gói .zip xuất từ app
    @colab
    drive_bundle_path = "" # @param {type:"string"}
    @kaggle
    bundle_source = "Kaggle Input"  # Dùng Add Input hoặc chọn "Google Drive" nếu đã cấu hình quyền đọc Drive.
    kaggle_bundle_path = ""  # Đường dẫn ZIP hoặc thư mục gói trong Kaggle Input. Để trống để tự tìm.

    drive_bundle_folder = ""  # Thư mục nếu bundle_source là "Google Drive", ví dụ SubLens/Phim A.
    drive_bundle_name = ""  # Tên ZIP trong thư mục Drive. Để trống nếu chỉ có một gói SubLens.
    kaggle_drive_secret = "SUBLENS_DRIVE_SERVICE_ACCOUNT"  # Tên Secret chứa khóa JSON tài khoản dịch vụ.
    @shared

    from pathlib import Path
    import json
    import tempfile
    import zipfile
    from types import SimpleNamespace

    @kaggle
    import shutil
    import subprocess
    import textwrap

    drive_python = None
    drive_worker = textwrap.dedent("""
        import json
        import sys
        from urllib.parse import quote
        from google.auth.transport.requests import AuthorizedSession
        from google.oauth2 import service_account

        endpoint = 'https://www.googleapis.com/drive/v3/files'
        folder_type = 'application/vnd.google-apps.folder'

        def literal(value):
            slash = chr(92)
            return "'" + value.replace(slash, slash * 2).replace("'", slash + "'") + "'"

        def list_files(session, query):
            params = {'q': 'trashed = false and ' + query, 'spaces': 'drive', 'pageSize': 1000,
                      'fields': 'nextPageToken,files(id,name,mimeType,size,resourceKey)',
                      'includeItemsFromAllDrives': 'true', 'supportsAllDrives': 'true'}
            items = []
            while True:
                with session.get(endpoint, params=params, timeout=60) as response:
                    response.raise_for_status()
                    page = response.json()
                items.extend(page.get('files', []))
                if not page.get('nextPageToken'):
                    return items
                params['pageToken'] = page['nextPageToken']

        def list_folder(session, folder):
            parent = ''
            for part in folder.strip('/').split('/'):
                query = f'name = {literal(part)} and mimeType = {literal(folder_type)}'
                if parent:
                    query += f' and {literal(parent)} in parents'
                matches = [item for item in list_files(session, query) if item['name'] == part]
                if not matches:
                    return {'error': f'Không tìm thấy thư mục Drive {part}. Kiểm tra tên và quyền Người xem.'}
                if len(matches) > 1:
                    return {'error': f'Có nhiều thư mục Drive tên {part}. Dùng tên duy nhất hoặc thêm thư mục cha.'}
                parent = matches[0]['id']
            return {'files': list_files(session, f'{literal(parent)} in parents and mimeType != {literal(folder_type)}')}

        options = json.load(sys.stdin)
        info = options['credentials']
        info['token_uri'] = 'https://oauth2.googleapis.com/token'
        credentials = service_account.Credentials.from_service_account_info(
            info, scopes=['https://www.googleapis.com/auth/drive.readonly'])
        with AuthorizedSession(credentials) as session:
            if options['operation'] == 'list':
                print(json.dumps(list_folder(session, options['folder'])))
            else:
                item = options['item']
                url = endpoint + '/' + quote(item['id'], safe='')
                headers = {}
                if item.get('resourceKey'):
                    headers['X-Goog-Drive-Resource-Keys'] = item['id'] + '/' + item['resourceKey']
                with session.get(url, params={'alt': 'media', 'supportsAllDrives': 'true'},
                                 headers=headers, stream=True, timeout=60) as response:
                    response.raise_for_status()
                    with open(options['target'], 'wb') as stream:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            stream.write(chunk)
                print('{}')
    """)

    def drive_request(operation, **options):
        from kaggle_secrets import UserSecretsClient

        try:
            credentials = json.loads(UserSecretsClient().get_secret(kaggle_drive_secret.strip()))
        except Exception:
            raise ValueError('Nguồn Google Drive cần Kaggle Secret hợp lệ. Để chạy không cần Secret, '
                             'thêm tệp bằng Add Input và chọn nguồn Kaggle Input ở ô đang chạy.') from None
        if not isinstance(credentials, dict) or credentials.get('type') != 'service_account':
            raise ValueError('Kaggle Secret cần chứa khóa JSON của tài khoản dịch vụ Google Cloud.')
        global drive_python
        if drive_python != OCR_PYTHON:
            run_logged([*uv, 'pip', 'install', '--python', OCR_PYTHON, '--only-binary', ':all:',
                        'google-auth[requests]==2.47.0'], env=uv_env)
            drive_python = OCR_PYTHON
        # Keep credentials out of command arguments, logs and extracted bundles.
        request = json.dumps(dict(options, operation=operation, credentials=credentials))
        result = subprocess.run([OCR_PYTHON, '-c', drive_worker], input=request, encoding='utf-8',
                                capture_output=True, env=OCR_ENV)
        if result.returncode:
            raise RuntimeError('Không đọc được Google Drive. Kiểm tra Internet, Google Drive API và quyền Người xem.')
        response = json.loads(result.stdout)
        if 'error' in response:
            raise ValueError(response['error'])
        return response

    def select_drive_bundle(folder, name):
        files = drive_request('list', folder=folder)['files']
        archives = [item for item in files if item['name'].lower().endswith('.zip')]
        matches = [item for item in archives if item['name'] == name] if name else [
            item for item in archives if item['name'].startswith(('sublens_kaggle_', 'sublens_colab_'))]
        if not matches:
            raise ValueError(f'Không tìm thấy gói ZIP {name or "SubLens"} trong thư mục {folder}.')
        if len(matches) > 1:
            raise ValueError('Có nhiều gói ZIP khớp trong thư mục Drive. Điền tên ZIP duy nhất vào drive_bundle_name.')
        return matches[0]
    @shared

    job = cfg = video = output = None
    video_queue = []
    if not globals().get('OCR_PYTHON'):
        raise RuntimeError('Chạy thành công ô 1 trước.')
    @kaggle
    if bundle_source not in ('Kaggle Input', 'Google Drive'):
        raise ValueError('Chọn Kaggle Input hoặc Google Drive ở bundle_source.')
    if bundle_source == 'Kaggle Input':
        bundle_path = kaggle_bundle_path.strip()
        if bundle_path:
            bundle = KAGGLE_INPUT / bundle_path
            if not ((bundle / 'job.json').is_file() or (bundle.is_file() and bundle.suffix.lower() == '.zip')):
                raise ValueError(f'Không tìm thấy ZIP hoặc thư mục gói chứa job.json: {bundle}')
        else:
            bundles = [path for pattern in ('sublens_kaggle_*.zip', 'sublens_colab_*.zip')
                       for path in KAGGLE_INPUT.rglob(pattern) if path.is_file()]
            bundles.extend(path.parent for path in KAGGLE_INPUT.rglob('job.json')
                           if path.is_file() and (path.parent / 'colab/run_job.py').is_file())
            if len(bundles) != 1:
                raise ValueError(f'Tìm thấy {len(bundles)} gói SubLens trong Kaggle Input. '
                                 'Thêm gói bằng Add Input hoặc điền đường dẫn ở kaggle_bundle_path.')
            bundle = bundles[0]
    @colab
    bundle_path = drive_bundle_path.strip()
    if not bundle_path:
        raise ValueError('Điền drive_bundle_path bằng đường dẫn ZIP trong Google Drive, '
                         'ví dụ SubLens/sublens_colab_Tap01.zip.')
    from google.colab import drive, files
    mount_point = Path('/content/drive')
    my_drive = mount_point / 'MyDrive'
    if not my_drive.is_dir():
        drive.mount(str(mount_point))
    bundle = my_drive / bundle_path
    if bundle.suffix.lower() != '.zip' or not bundle.is_file():
        raise ValueError(f'Không tìm thấy tệp ZIP trên Google Drive: {bundle}')
    @shared
    required = {'job.json', 'subocr/__init__.py', 'subocr/core.py', 'subocr/video.py',
                'subocr/editing.py', 'subocr/colab.py', 'subocr/ocr_models.py', 'subocr/verification.py', 'colab/run_job.py'}
    model_names = {f'models/PP-OCRv6_{task}_{size}.onnx'
                   for size in ('tiny', 'small', 'medium') for task in ('det', 'rec')}
    allowed = required | model_names
    def check_bundle_members(names, size):
        if len(set(names)) != len(names) or not required <= set(names) or not set(names) <= allowed:
            raise ValueError('Gói không đúng định dạng. Hãy xuất lại từ app SubLens.')
        if size > 256 * 1024 * 1024:
            raise ValueError('Gói quá lớn. Video phải tải riêng, không nằm trong gói .zip.')

    def extract_bundle_zip(bundle, workspace):
        with zipfile.ZipFile(bundle) as archive:
            names = archive.namelist()
            check_bundle_members(names, sum(info.file_size for info in archive.infolist()))
            archive.extractall(workspace, names)
            return names

    workspace = Path(tempfile.mkdtemp(prefix='sublens_', dir=WORK_ROOT))
    @kaggle
    if bundle_source == 'Google Drive':
        drive_folder = drive_bundle_folder.strip()
        if not drive_folder:
            raise ValueError('Điền tên thư mục Google Drive ở drive_bundle_folder.')
        item = select_drive_bundle(drive_folder, drive_bundle_name.strip())
        with tempfile.TemporaryDirectory(prefix='sublens_drive_', dir=WORK_ROOT) as scratch:
            downloaded_bundle = Path(scratch) / 'sublens_bundle.zip'
            print('Đang tải gói từ Drive:', item['name'], flush=True)
            drive_request('download', item=item, target=str(downloaded_bundle))
            names = extract_bundle_zip(downloaded_bundle, workspace)
    elif bundle.is_dir():
        names = sorted(name for name in allowed if (bundle / name).is_file())
        check_bundle_members(names, sum((bundle / name).stat().st_size for name in names))
        for name in names:
            target = workspace / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bundle / name, target)
    else:
        names = extract_bundle_zip(bundle, workspace)
    @colab
    names = extract_bundle_zip(bundle, workspace)
    @shared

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
    @colab
    - **Google Drive** — Nhập thư mục vào `drive_folder_path`, ví dụ `/content/drive/MyDrive/video/`.
      Nhập các tên tập vào `episode_list`, cách nhau bằng dấu `|`, ví dụ `1 | 2 | 3` nếu các tệp là
      `1.mp4`, `2.mkv`, `3.mp4`. Có thể gõ cả phần mở rộng để chọn đúng tệp khi có nhiều tệp cùng tên tập.
      Notebook quét theo thứ tự đã nhập.
    - **Tải lên** cho phép chọn nhiều video nhỏ trong cùng một lần mở hộp thoại.
    @kaggle
    - **Kaggle Input** — Giữ `video_source = "Kaggle Input"` và điền `kaggle_video_path` bằng đường dẫn tệp hoặc thư mục trong Input.
    - **Google Drive** — Chọn `video_source = "Google Drive"`, chia sẻ thư mục với tài khoản dịch vụ đã cấu hình ở ô 2 và điền tên ở `drive_video_folder`.
    Khi chọn thư mục, nhập tên tập vào `episode_list` hoặc để trống để quét tất cả video trong thư mục theo thứ tự tên.
    @shared

    Với **gói cho một video**, dùng đúng tệp gốc, chưa cắt/chuyển mã; tên có thể khác.
    Với **gói dùng cho nhiều video**, chọn các video cùng kích thước và cùng bố cục sub.
    Tên tệp video được dùng cho ZIP, SRT, JSON và thư mục kết quả.
    Bật `redownload_batch` ở ô 5 để gom các ZIP và báo cáo lỗi vào một tệp tải về.
    '''),
    code('''
    # @title 3. Chọn một video hoặc danh sách video
    @colab
    video_source = "Google Drive" # @param ["Google Drive", "Tải lên"]
    drive_folder_path = "/content/drive/MyDrive/video/" # @param {type:"string"}
    copy_to_local = True # @param {type:"boolean"}
    @kaggle
    video_source = "Kaggle Input"  # Dùng Add Input hoặc chọn "Google Drive" nếu đã cấu hình quyền đọc Drive.
    kaggle_video_path = ""  # Đường dẫn tệp hoặc thư mục nếu dùng Kaggle Input.
    drive_video_folder = ""  # Thư mục nếu video_source là "Google Drive", ví dụ SubLens/Video.
    @shared
    episode_list = "" # @param {type:"string"}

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

    def local_videos(folder):
        if not folder.is_dir():
            raise ValueError(f'Không tìm thấy thư mục video: {folder}')
        return [source for source in folder.iterdir() if source.is_file()]

    def select_episodes(sources, episodes, folder):
        video_extensions = {'.mp4', '.mkv', '.avi', '.mov', '.webm', '.m4v', '.ts'}
        by_name, by_stem = {}, {}
        for source in sources:
            if source.suffix.lower() in video_extensions:
                by_name.setdefault(source.name, []).append(source)
                by_stem.setdefault(source.stem, []).append(source)

        selection = []
        for episode in episodes or sorted(by_name):
            matches = by_name.get(episode, by_stem.get(episode, []))
            if len(matches) == 1:
                source = matches[0]
                selection.append((source, clean_result_name(source.stem), None))
            else:
                error = 'Không tìm thấy tệp video.'
                if matches:
                    names = ', '.join(sorted(source.name for source in matches))
                    error = f'Có nhiều tệp khớp: {names}. Hãy nhập cả phần mở rộng hoặc đổi tên tệp trùng.'
                selection.append((folder / episode, clean_result_name(episode), error))
        return selection

    def prepare_video(source, copy_folder=None):
        @kaggle
        if hasattr(source, 'drive_item'):
            name = source.name
            if Path(name).name != name or chr(92) in name:
                raise ValueError('Đổi tên tệp video để bỏ dấu phân cách thư mục.')
            free = shutil.disk_usage(workspace).free
            size = int(source.drive_item.get('size') or 0)
            if free < size + 256 * 1024 * 1024:
                raise ValueError('Không đủ dung lượng tạm để tải video từ Drive.')
            local_video = copy_folder / name
            print('Đang tải video từ Drive:', name, flush=True)
            try:
                drive_request('download', item=source.drive_item, target=str(local_video))
            except BaseException:
                local_video.unlink(missing_ok=True)
                raise
            source = local_video
        @shared
        if not source.is_file():
            raise ValueError('Không tìm thấy tệp video.')
        run_logged([OCR_PYTHON, '-u', '-c',
                    "import sys; from subocr.colab import read_json, verify_video; verify_video(read_json('job.json'), sys.argv[1])",
                    str(source)], cwd=str(workspace), env=OCR_ENV)
        @kaggle
        return source
        @colab
        if copy_folder is None:
            return source
        # Sequential decoding from the local disk avoids repeated Drive reads.
        if shutil.disk_usage(workspace).free < source.stat().st_size + 256 * 1024 * 1024:
            raise ValueError('Không đủ dung lượng tạm. Tắt copy_to_local hoặc chọn video nhỏ hơn.')
        local_video = copy_folder / source.name
        shutil.copyfile(source, local_video)
        return local_video
        @shared

    @kaggle
    if globals().get('single_video_cache') is not None:
        single_video_cache.cleanup()
    single_video_cache = None
    @shared
    video = output = None
    video_queue = []
    batch_finished = False
    if not globals().get('OCR_PYTHON') or not globals().get('job'):
        raise RuntimeError('Chạy thành công ô 1 và ô 2 trước.')
    episodes = [item.strip() for item in episode_list.split('|') if item.strip()]
    @kaggle
    if video_source not in ('Kaggle Input', 'Google Drive'):
        raise ValueError('Chọn Kaggle Input hoặc Google Drive ở video_source.')
    copy_from_drive = video_source == 'Google Drive'
    if copy_from_drive:
        drive_folder = drive_video_folder.strip()
        if not drive_folder:
            raise ValueError('Điền tên thư mục Google Drive ở drive_video_folder.')
        sources = [SimpleNamespace(name=item['name'], stem=Path(item['name']).stem,
                                   suffix=Path(item['name']).suffix, drive_item=item)
                   for item in drive_request('list', folder=drive_folder)['files']]
        selection = select_episodes(sources, episodes, Path(drive_folder))
    else:
        folder_text = kaggle_video_path.strip()
        if not folder_text:
            raise ValueError('Thêm video bằng Add Input rồi điền đường dẫn video hoặc thư mục ở kaggle_video_path.')
        source = KAGGLE_INPUT / folder_text
        if source.is_file():
            selection = [(source, None, None)]
        else:
            selection = select_episodes(local_videos(source), episodes, source)
    @colab
    copy_from_drive = video_source == 'Google Drive' and copy_to_local
    if video_source == 'Google Drive':
        folder_text = drive_folder_path.strip()
        if not folder_text or not episodes:
            raise ValueError('Nhập thư mục video và ít nhất một tên tập ở ô 3.')
        from google.colab import drive
        drive.mount('/content/drive')
        if folder_text.startswith('content/'):
            folder_text = '/' + folder_text
        folder = Path(folder_text)
        selection = select_episodes(local_videos(folder), episodes, folder)
    else:
        upload_folder = Path(tempfile.mkdtemp(prefix='uploads_', dir=workspace))
        uploaded = files.upload(target_dir=str(upload_folder))
        selection = [(Path(filename), None, None) for filename in uploaded]
        del uploaded
    @shared
    if not selection:
        raise ValueError('Chọn ít nhất một video.')
    if len(selection) > 1:
        if not job.get('reusable', False):
            raise ValueError('Để chọn danh sách, xuất gói dùng cho nhiều video rồi mở gói đó ở ô 2.')
        video_queue = selection
        print(f'Đã chọn {len(video_queue)} video. Chạy ô 4 để quét lần lượt.')
        for index, (source, _, error) in enumerate(video_queue, start=1):
            print(f'{index}. {source.name}' + (f' · {error}' if error else ''))
    else:
        source, episode_name, error = selection[0]
        if error:
            raise ValueError(f'{source.name}: {error}')
        result_folder_name = episode_name or clean_result_name(source.stem)
        @colab
        copy_folder = Path(tempfile.mkdtemp(prefix='video_', dir=workspace)) if copy_from_drive else None
        @kaggle
        copy_folder = None
        if copy_from_drive:
            single_video_cache = tempfile.TemporaryDirectory(prefix='video_', dir=workspace)
            copy_folder = Path(single_video_cache.name)
        @shared
        video = prepare_video(source, copy_folder)
        print('Video sẵn sàng:', video)
    ''' , form=True),
    code('''
    # @title 4. Quét OCR và xuất kết quả khi chạy danh sách
    @colab
    save_results_to_drive = True # @param {type:"boolean"}
    @shared

    def scan_video(video, result_name):
        run_root = Path(tempfile.mkdtemp(prefix='result_', dir=result_root))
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

    @colab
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
    @shared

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

    def publish_result(path):
        @kaggle
        print('Đã lưu vào Output:', path)
        @colab
        files.download(str(path))
        print('Đã gửi yêu cầu tải:', path.name)
        @shared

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
                    publish_result(download_zip)
                except Exception as error:
                    issues.append(f'Tải ZIP về máy: {error}')
                @colab
                if save_results_to_drive:
                    stage = 'Lưu lên Drive'
                    save_to_drive(run_output)
                @shared
            except Exception as error:
                issues.append(f'{stage}: {error}')
            if issues:
                details = '\\n'.join(issues)
                failures.append(f'{label}\\n{details}')
                print(f'Lỗi: {details}', flush=True)
        return downloads, failures

    # A new output directory for every run prevents an older result being downloaded after an error.
    output = None
    batch_finished = False
    if not globals().get('OCR_PYTHON'):
        raise RuntimeError('Chạy thành công ô 1 trước.')
    if not globals().get('video_queue') and (globals().get('video') is None or not video.is_file()):
        raise RuntimeError('Chọn video ở ô 3 trước.')
    @colab
    result_root = workspace
    @kaggle
    KAGGLE_OUTPUT.mkdir(parents=True, exist_ok=True)
    result_root = Path(tempfile.mkdtemp(prefix='run_', dir=KAGGLE_OUTPUT))
    @shared
    if globals().get('video_queue'):
        batch_downloads, failures = run_video_queue(video_queue)
        batch_error_report = None
        summary = f'Đã chạy {len(video_queue)} video · có ZIP: {len(batch_downloads)} · gặp lỗi: {len(failures)}'
        print(f'\\n{summary}')
        if failures:
            report_folder = Path(tempfile.mkdtemp(prefix='batch_', dir=result_root))
            batch_error_report = report_folder / 'sublens_video_loi.txt'
            batch_error_report.write_text(summary + '\\n\\n' + '\\n\\n'.join(failures) + '\\n', encoding='utf-8-sig')
        batch_finished = True
        if batch_error_report is not None:
            try:
                publish_result(batch_error_report)
            except Exception as error:
                print(f'Không gửi được yêu cầu tải báo cáo: {error}. Bật redownload_batch ở ô 5 để tải lại.')
    else:
        output = scan_video(video, result_folder_name)
        @colab
        if save_results_to_drive:
            save_to_drive(output)
        @shared
        print('Quét xong. Chạy ô 5 để lấy ZIP kết quả.')
    ''' , form=True),
    code('''
    # @title 5. Tải JSON và SRT hoặc tải lại cả danh sách
    redownload_batch = False # @param {type:"boolean"}

    if globals().get('video_queue'):
        if not globals().get('batch_finished'):
            raise RuntimeError('Chạy hết danh sách ở ô 4 trước.')
        if redownload_batch:
            archive_folder = Path(tempfile.mkdtemp(prefix='batch_download_', dir=result_root))
            archive_path = archive_folder / 'sublens_ket_qua_danh_sach.zip'
            with zipfile.ZipFile(archive_path, 'w') as archive:
                for result_zip in batch_downloads:
                    archive.write(result_zip, arcname=result_zip.name)
                if batch_error_report is not None:
                    archive.write(batch_error_report, arcname=batch_error_report.name)
            publish_result(archive_path)
        else:
            @kaggle
            print('Kết quả ở phần Output:', result_root)
            @colab
            print('Ô 4 đã gửi yêu cầu tải từng tệp. Bật redownload_batch để tải lại trong một ZIP.')
            @shared
    else:
        if globals().get('output') is None:
            raise RuntimeError('Chưa có kết quả. Chạy thành công ô 4 trước.')
        download_zip = write_download_zip(output)
        publish_result(download_zip)
    @colab
    print('Trong app, mở video gốc → Colab GPU → 2. Nhập kết quả Colab → chọn ZIP của video đó hoặc tệp .sublens.json.')
    @kaggle
    print('Trong app, mở video gốc → Kaggle GPU → 2. Nhập kết quả Kaggle → chọn ZIP của video đó hoặc tệp .sublens.json.')
    ''', form=True),
]

def notebook_for(platform):
    # A marker switches the audience for subsequent lines in a cell template.
    rendered = []
    auto_id = 0
    for index, cell in enumerate(cells):
        audience = '@shared'
        source = []
        for line in cell['source']:
            marker = line.strip()
            if marker in ('@shared', '@colab', '@kaggle'):
                audience = marker
            elif audience in ('@shared', '@' + platform):
                source.append(line)
        if cell['cell_type'] == 'code':
            compile(''.join(source), f'{platform} cell {index}', 'exec')
        cell_id = cell.get('id')
        if cell_id is None:
            cell_id = f'sublens-{auto_id:02d}'
            auto_id += 1
        rendered.append(dict(cell, source=source, id=cell_id,
                             metadata=cell['metadata'] if platform == 'colab' else {}))
    metadata = {'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}, 'language_info': {'name': 'python'}}
    if platform == 'colab':
        metadata.update(colab={'name': 'SubLens_Colab.ipynb'}, accelerator='GPU')
    return {'cells': rendered, 'metadata': metadata, 'nbformat': 4, 'nbformat_minor': 5}


if __name__ == '__main__':
    for platform in ('colab', 'kaggle'):
        target = Path(__file__).with_name(f'SubLens_{platform.title()}.ipynb')
        target.write_text(json.dumps(notebook_for(platform), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(target)
