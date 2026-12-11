"""Test the notebook's real subprocess wrapper without Colab, downloads or a GPU."""
import ast
from collections import deque
import contextlib
import io
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch
import textwrap
import zipfile


ROOT = Path(__file__).resolve().parents[1]


class ColabNotebookTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / 'test_artifacts')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        for platform in ('Colab', 'Kaggle'):
            nb = json.loads((ROOT / 'colab' / f'SubLens_{platform}.ipynb').read_text(encoding='utf-8'))
            cells = [''.join(cell['source']) for cell in nb['cells'] if cell['cell_type'] == 'code']
            setattr(self, f'{platform.lower()}_cells', cells)
        self.cells = self.colab_cells
        tree = ast.parse(self.cells[1])
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run_logged')
        namespace = {'deque': deque, 'Path': Path, 'subprocess': subprocess, 'WORK_ROOT': self.root}
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<notebook logger>', 'exec'), namespace)
        self.run_logged = namespace['run_logged']

    def exec_cell(self, index, namespace, *, platform='colab', **params):
        cells = self.colab_cells if platform == 'colab' else self.kaggle_cells
        tree = ast.parse(cells[index])
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in params:
                        node.value = ast.copy_location(ast.Constant(params[target.id]), node.value)
        exec(compile(tree, f'<notebook step {index}>', 'exec'), namespace)

    def test_stdout_stderr_and_original_error_are_visible_and_saved(self):
        stream = io.StringIO()
        log = self.root / 'failure.log'
        with contextlib.redirect_stdout(stream), self.assertRaisesRegex(RuntimeError, 'missing_ocr') as error:
            self.run_logged([sys.executable, '-u', '-c',
                             "import sys; print('started', flush=True); print('ModuleNotFoundError: missing_ocr', file=sys.stderr); sys.exit(7)"],
                            log_path=log)
        for text in ('started', 'ModuleNotFoundError: missing_ocr'):
            self.assertIn(text, stream.getvalue())
            self.assertIn(text, log.read_text(encoding='utf-8'))
        self.assertIn('7', str(error.exception))

    def test_installation_targets_python312_and_keeps_kernel_packages(self):
        # Execute the real setup cell, replacing only actual external commands.
        kaggle_working = self.root / 'kaggle/working'
        kaggle_runtime = self.root / 'kaggle_runtime'
        commands = []
        def logged(command, **kwargs):
            commands.append((command, kwargs))
        for platform, device, package in [('Colab', 'GPU', 'onnxruntime-gpu[cuda,cudnn]==1.23.2'),
                                           ('Kaggle', 'CPU', 'onnxruntime==1.23.2')]:
            with self.subTest(platform=platform, device=device):
                cells = self.colab_cells if platform == 'Colab' else self.kaggle_cells
                source = (cells[1].replace('/content', self.root.as_posix())
                          .replace('/kaggle/working', kaggle_working.as_posix())
                          .replace('/tmp/sublens_kaggle', kaggle_runtime.as_posix()))
                tree = ast.parse(source)
                tree.body = [node for node in tree.body if not isinstance(node, ast.FunctionDef)]
                commands.clear()
                namespace = {'run_logged': logged, 'OCR_DEVICE': device}
                with patch('subprocess.run', return_value=SimpleNamespace(stdout='T4')) as run, \
                        contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(tree, '<notebook setup>', 'exec'), namespace)
                self.assertEqual(run.call_count, int(device == 'GPU'))
                managed = [cmd for cmd, _ in commands if 'venv' in cmd]
                self.assertEqual(len(managed), 1)
                self.assertIn('3.12', managed[0])
                installs = [cmd for cmd, _ in commands if 'install' in cmd and 'pip' in cmd and '--python' in cmd]
                self.assertTrue(any('rapidocr==3.10.0' in cmd for cmd in installs))
                self.assertTrue(all(cmd[cmd.index('--python') + 1] != sys.executable for cmd in installs))
                self.assertEqual([cmd[-1] for cmd in installs if cmd[-1].startswith('onnxruntime')], [package])
                self.assertIn('from rapidocr import RapidOCR', commands[-1][0][-2])
                self.assertEqual(commands[-1][0][-1], device)
                self.assertEqual(namespace['WORK_ROOT'], kaggle_runtime if platform == 'Kaggle' else self.root)
                self.assertTrue(Path(namespace['OCR_PYTHON']).as_posix().endswith('sublens_runtime_py312/bin/python'))

    def test_preflight_checks_selected_device_without_downloading_a_default_model(self):
        import onnxruntime as ort
        tree = ast.parse(self.cells[1])
        assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == 'ocr_check' for t in node.targets))
        probe = textwrap.dedent(ast.literal_eval(assignment.value.args[0]))
        with patch.object(ort, 'preload_dlls', create=True) as preload, contextlib.redirect_stdout(io.StringIO()):
            with patch.object(ort, 'get_available_providers', return_value=['CPUExecutionProvider']):
                with patch.object(sys, 'argv', ['-c', 'CPU']):
                    exec(compile(probe, '<CPU probe>', 'exec'), {})
                    preload.assert_not_called()
                with patch.object(sys, 'argv', ['-c', 'GPU']), self.assertRaisesRegex(RuntimeError, 'CUDA'):
                    exec(compile(probe, '<GPU probe, CPU only>', 'exec'), {})
            with patch.object(ort, 'get_available_providers', return_value=['CUDAExecutionProvider', 'CPUExecutionProvider']):
                with patch.object(sys, 'argv', ['-c', 'GPU']):
                    exec(compile(probe, '<GPU probe, CUDA runtime>', 'exec'), {})

    def test_switching_device_clears_old_state_and_tpu_stops_before_setup(self):
        namespace = {'OCR_DEVICE': 'GPU', 'OCR_PYTHON': 'old-python', 'output': self.root / 'old-result'}
        tpu = self.cells[0].replace('ocr_device = "GPU"', 'ocr_device = "TPU (chưa hỗ trợ)"')
        with self.assertRaisesRegex(ValueError, 'chưa hỗ trợ TPU'):
            exec(compile(tpu, '<TPU config>', 'exec'), namespace)
        self.assertIsNone(namespace['OCR_PYTHON'])
        self.assertIsNone(namespace['output'])
        with patch('subprocess.run') as run, self.assertRaisesRegex(RuntimeError, 'ô 0'):
            exec(compile(self.cells[1], '<TPU setup>', 'exec'), namespace)
        run.assert_not_called()
        cpu = self.cells[0].replace('ocr_device = "GPU"', 'ocr_device = "CPU"')
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(cpu, '<CPU config>', 'exec'), namespace)
        self.assertEqual(namespace['OCR_DEVICE'], 'CPU')

    def test_missing_nvidia_smi_explains_how_to_switch_to_cpu(self):
        namespace = {'OCR_DEVICE': 'GPU', 'OCR_PYTHON': 'old-python'}
        with patch('subprocess.run', side_effect=FileNotFoundError), self.assertRaisesRegex(RuntimeError, 'chọn CPU'):
            exec(compile(self.cells[1], '<GPU setup without NVIDIA>', 'exec'), namespace)
        self.assertIsNone(namespace['OCR_PYTHON'])

    def test_step4_uses_ocr_interpreter_and_clears_old_result_on_failure(self):
        workspace = self.root / 'workspace'
        (workspace / 'colab').mkdir(parents=True)
        runner = workspace / 'colab/run_job.py'
        runner.write_text("import sys\nprint('ModuleNotFoundError: rapidocr', file=sys.stderr)\nsys.exit(1)\n", encoding='utf-8')
        video = workspace / 'input.mp4'
        video.write_bytes(b'video')
        commands = []

        def logged(command, **kwargs):
            commands.append(command)
            self.run_logged(command, **kwargs)

        env = {'Path': Path, 'tempfile': tempfile, 'workspace': workspace, 'video': video,
               'OCR_PYTHON': sys.executable, 'OCR_ENV': dict(os.environ), 'OCR_DEVICE': 'CPU',
               'sys': SimpleNamespace(executable='wrong-kernel-python'), 'run_logged': logged,
               'result_folder_name': 'Phim tập 01', 'cfg': SimpleNamespace(language='en'),
               'output': self.root / 'old-result'}
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'rapidocr'):
            self.exec_cell(4, env, save_results_to_drive=False)
        self.assertIsNone(env['output'])
        command = commands[0]
        self.assertEqual(command[0], sys.executable)
        self.assertIn('--cpu', command)
        failed_output = Path(command[command.index('--output') + 1])
        self.assertIn('rapidocr', (failed_output / 'ocr.log').read_text())
        # A later successful retry gets a separate output directory and streams its log too.
        runner.write_text("import sys,json\nfrom pathlib import Path\np=Path(sys.argv[sys.argv.index('--output')+1])\n(p/'result.sublens.json').write_text(json.dumps({'job':{'settings':{'language':'en'}}}))\n(p/'result.en.srt').write_text('subtitle content')\nprint('OCR finished')\n", encoding='utf-8')
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            self.exec_cell(4, env, save_results_to_drive=False)
        self.assertNotEqual(env['output'], failed_output)
        self.assertTrue((env['output'] / 'Phim tập 01.sublens.json').is_file())
        self.assertEqual(env['output'].name, 'Phim tập 01')
        self.assertIn('OCR finished', stream.getvalue())
        # Download one archive containing both original files under the chosen folder.
        downloaded = []
        env.update(json=json, zipfile=zipfile, files=SimpleNamespace(download=downloaded.append), job={'reusable': False},
                   cfg=SimpleNamespace(language='zh'))
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(self.cells[5], '<notebook step5>', 'exec'), env)
        self.assertEqual(len(downloaded), 1)
        self.assertEqual(Path(downloaded[0]).name, 'Phim tập 01.zip')
        with zipfile.ZipFile(downloaded[0]) as archive:
            self.assertEqual(set(archive.namelist()), {'Phim tập 01/Phim tập 01.sublens.json', 'Phim tập 01/Phim tập 01.srt'})
            self.assertEqual(archive.read('Phim tập 01/Phim tập 01.srt'), b'subtitle content')
        (env['output'] / 'Phim tập 01.srt').unlink()
        with self.assertRaisesRegex(RuntimeError, 'SRT'):
            exec(compile(self.cells[5], '<notebook step5>', 'exec'), env)
        self.assertEqual(len(downloaded), 1)

    def result_name_cleaner(self):
        tree = ast.parse(self.cells[3])
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'clean_result_name')
        env = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<result name>', 'exec'), env)
        return env['clean_result_name']

    def test_result_names_accept_unicode_and_block_path_components(self):
        clean = self.result_name_cleaner()
        self.assertEqual(clean('  Phim tập 01  '), 'Phim tập 01')
        self.assertEqual(clean('Episode 1.2'), 'Episode 1.2')
        for bad in ('', '  ', '..', '../escape.mp4', 'folder/video', 'folder\\video', 'C:video',
                    'CON', 'NUL.txt', 'trailing.', 'a' * 151):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                clean(bad)

    def test_step4_saves_directly_under_named_drive_folder_without_overwriting(self):
        workspace = self.root / 'workspace'
        workspace.mkdir()
        video = workspace / 'input.mp4'
        video.write_bytes(b'video')
        drive_root = self.root / 'Drive/SubLens'
        mounts = []
        google = ModuleType('google')
        colab = ModuleType('google.colab')
        colab.drive = SimpleNamespace(mount=mounts.append)
        google.colab = colab

        def fake_ocr(command, log_path, **kwargs):
            self.assertNotIn('--cpu', command)
            output = Path(command[command.index('--output') + 1])
            (output / 'result.sublens.json').write_text('json')
            (output / 'result.en.srt').write_text('srt')

        env = {'Path': Path, 'tempfile': tempfile, 'shutil': shutil, 'workspace': workspace, 'video': video,
               'OCR_PYTHON': sys.executable, 'OCR_ENV': {}, 'OCR_DEVICE': 'GPU', 'run_logged': fake_ocr,
               'result_folder_name': 'Phim tập 01', 'cfg': SimpleNamespace(language='en')}
        source = self.cells[4].replace('/content/drive/MyDrive/SubLens', drive_root.as_posix())
        with patch.dict(sys.modules, {'google': google, 'google.colab': colab}), \
                contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, '<step4 Drive>', 'exec'), env)
            first = drive_root / 'Phim tập 01'
            (first / 'Phim tập 01.srt').write_text('keep existing')
            exec(compile(source, '<step4 Drive retry>', 'exec'), env)
        self.assertEqual((first / 'Phim tập 01.srt').read_text(), 'keep existing')
        self.assertEqual((drive_root / 'Phim tập 01 (2)/Phim tập 01.srt').read_text(), 'srt')

    def test_drive_queue_downloads_each_video_in_order_and_reports_failures(self):
        workspace = self.root / 'workspace'
        workspace.mkdir()
        paths = [self.root / name for name in
                 ('Phim.mp4', 'thiếu.mp4', 'lỗi OCR.mp4', 'lỗi xuất.mp4', 'PHIM.mkv')]
        for path in (paths[0], *paths[2:]):
            path.write_text(path.name, encoding='utf-8')
        (self.root / 'trùng.mp4').touch()
        (self.root / 'trùng.mkv').touch()

        events, requested_downloads, temporary_videos = [], [], []

        def logged(command, **kwargs):
            if '-c' in command:
                events.append(('verify', Path(command[-1]).name))
                return
            video = Path(command[command.index('--video') + 1])
            output = Path(command[command.index('--output') + 1])
            temporary_videos.append(video)
            self.assertEqual(video.read_text(encoding='utf-8'), video.name)
            self.assertIn('--cpu', command)
            events.append(('scan', video.name))
            if video.name == 'lỗi OCR.mp4':
                raise RuntimeError('Video không giải mã được')
            (output / 'result.sublens.json').write_text(
                json.dumps({'job': {'settings': {'language': 'en'}}}), encoding='utf-8')
            if video.name != 'lỗi xuất.mp4':
                (output / 'result.en.srt').write_text(video.name, encoding='utf-8')
                (output / 'can_kiem_tra.csv').write_text('review', encoding='utf-8')

        def download(filename):
            path = Path(filename)
            requested_downloads.append(path)
            events.append(('download', path.name))

        google = ModuleType('google')
        colab = ModuleType('google.colab')
        colab.drive = SimpleNamespace(mount=lambda _: None)
        google.colab = colab
        env = {'Path': Path, 'tempfile': tempfile, 'workspace': workspace,
               'OCR_PYTHON': sys.executable, 'OCR_ENV': {}, 'OCR_DEVICE': 'CPU', 'run_logged': logged,
               'cfg': SimpleNamespace(language='en'), 'job': {'reusable': True}, 'zipfile': zipfile,
               'files': SimpleNamespace(download=download)}
        with patch.dict(sys.modules, {'google': google, 'google.colab': colab}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.exec_cell(3, env, drive_folder_path=str(self.root),
                           episode_list=' Phim | thiếu.mp4 | lỗi OCR | lỗi xuất | trùng | PHIM.mkv ')
            self.assertEqual([entry[0] for entry in env['video_queue']], [*paths[:4], self.root / 'trùng', paths[4]])
            self.assertEqual(events, [])
            self.exec_cell(4, env, save_results_to_drive=False)
            self.exec_cell(5, env)
        self.assertEqual(events, [
            ('verify', 'Phim.mp4'), ('scan', 'Phim.mp4'), ('download', 'Phim.zip'),
            ('verify', 'lỗi OCR.mp4'), ('scan', 'lỗi OCR.mp4'),
            ('verify', 'lỗi xuất.mp4'), ('scan', 'lỗi xuất.mp4'),
            ('verify', 'PHIM.mkv'), ('scan', 'PHIM.mkv'), ('download', 'PHIM (2).zip'),
            ('download', 'sublens_video_loi.txt'),
        ])
        self.assertTrue(all(path not in paths and not path.exists() for path in temporary_videos))
        self.assertTrue(all(path.exists() for path in (paths[0], *paths[2:])))
        result, second_result, report = requested_downloads
        with zipfile.ZipFile(result) as archive:
            self.assertEqual(set(archive.namelist()),
                             {'Phim/Phim.sublens.json', 'Phim/Phim.srt', 'Phim/can_kiem_tra.csv'})
            self.assertEqual(archive.read('Phim/Phim.srt').decode(), 'Phim.mp4')
        with zipfile.ZipFile(second_result) as archive:
            self.assertEqual(archive.read('PHIM (2)/PHIM (2).srt').decode(), 'PHIM.mkv')
        details = report.read_text(encoding='utf-8-sig')
        for expected in ('thiếu.mp4', 'Không tìm thấy', 'lỗi OCR.mp4', 'Video không giải mã',
                         'lỗi xuất.mp4', 'Thiếu tệp SRT', 'trùng.mkv, trùng.mp4', 'nhập cả phần mở rộng'):
            self.assertIn(expected, details)
        self.assertNotIn('Phim.mp4', details)
        with contextlib.redirect_stdout(io.StringIO()):
            self.exec_cell(5, env, redownload_batch=True)
        with zipfile.ZipFile(requested_downloads[-1]) as archive:
            self.assertEqual(archive.namelist(), ['Phim.zip', 'PHIM (2).zip', 'sublens_video_loi.txt'])
            self.assertEqual(archive.read(report.name), report.read_bytes())

    def test_single_drive_episode_uses_the_entered_name(self):
        episode = self.root / '1.MP4'
        episode.touch()
        (self.root / '10.mp4').touch()
        mounts = []
        google = ModuleType('google')
        colab = ModuleType('google.colab')
        colab.drive = SimpleNamespace(mount=mounts.append)
        google.colab = colab

        def colab_path(value):
            self.assertEqual(value, '/content/drive/MyDrive/video/')
            return self.root

        env = {'Path': colab_path, 'workspace': self.root, 'OCR_PYTHON': sys.executable, 'OCR_ENV': {},
               'run_logged': lambda *args, **kwargs: None, 'job': {'reusable': False}}
        with patch.dict(sys.modules, {'google': google, 'google.colab': colab}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.exec_cell(3, env, drive_folder_path='content/drive/MyDrive/video/', episode_list='1', copy_to_local=False)
        self.assertEqual(mounts, ['/content/drive'])
        self.assertEqual(env['video'], episode)
        self.assertEqual(env['result_folder_name'], '1')
        self.assertEqual(env['video_queue'], [])

    def test_single_upload_uses_the_filename(self):
        video = self.root / 'Tập 01.mp4'
        video.touch()
        env = {'Path': Path, 'tempfile': tempfile, 'workspace': self.root, 'OCR_PYTHON': sys.executable,
               'OCR_ENV': {}, 'run_logged': lambda *args, **kwargs: None, 'job': {'reusable': False},
               'files': SimpleNamespace(upload=lambda **kwargs: {str(video): b''})}
        with contextlib.redirect_stdout(io.StringIO()):
            self.exec_cell(3, env, video_source='Tải lên')
        self.assertEqual(env['video'], video)
        self.assertEqual(env['result_folder_name'], 'Tập 01')

    def test_upload_accepts_multiple_files_with_a_reusable_bundle(self):
        def upload(target_dir):
            names = [Path(target_dir) / name for name in ('tap1.mp4', 'tap2.mp4')]
            for name in names:
                name.write_bytes(b'video')
            return {str(name): b'video' for name in names}

        env = {'Path': Path, 'tempfile': tempfile, 'workspace': self.root,
               'OCR_PYTHON': sys.executable, 'job': {'reusable': True},
               'files': SimpleNamespace(upload=upload)}
        with contextlib.redirect_stdout(io.StringIO()):
            self.exec_cell(3, env, video_source='Tải lên')
        self.assertEqual([path.name for path, _, _ in env['video_queue']], ['tap1.mp4', 'tap2.mp4'])
        self.assertFalse(env['copy_from_drive'])
        env['job']['reusable'] = False
        with self.assertRaisesRegex(ValueError, 'gói dùng cho nhiều video'):
            self.exec_cell(3, env, video_source='Tải lên')
        self.assertEqual(env['video_queue'], [])

    def test_colab_opens_bundle_from_drive_with_relative_or_absolute_path(self):
        from subocr.colab import export_bundle
        from subocr.core import Settings

        video = self.root / 'Tập 01.mp4'
        video.write_bytes(b'video')
        exported = export_bundle(self.root, video, Settings((0, 60, 320, 40), 'en', model_size='tiny'),
                                 320, 100, .5)
        zip_path, = exported.glob('*.zip')
        mount_point = self.root / 'drive'
        relative_path = Path('Gói OCR') / zip_path.name
        drive_bundle = mount_point / 'MyDrive' / relative_path
        mounts = []

        def mount(path):
            mounts.append(Path(path))
            drive_bundle.parent.mkdir(parents=True)
            shutil.copyfile(zip_path, drive_bundle)

        google = ModuleType('google')
        colab = ModuleType('google.colab')
        colab.drive = SimpleNamespace(mount=mount)
        colab.files = SimpleNamespace()  # A local upload request would fail.
        google.colab = colab
        self.cells[2] = self.cells[2].replace('/content/drive', mount_point.as_posix())
        env = {'WORK_ROOT': self.root, 'OCR_PYTHON': sys.executable, 'OCR_ENV': dict(os.environ),
               'run_logged': self.run_logged}
        with patch.dict(sys.modules, {'google': google, 'google.colab': colab}), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'Điền drive_bundle_path'):
                self.exec_cell(2, env)
            self.assertEqual(mounts, [])
            for path in (relative_path, drive_bundle):
                self.exec_cell(2, env, drive_bundle_path=str(path))
                self.assertEqual(env['bundle'], drive_bundle)
                self.assertEqual(env['job']['video']['name'], video.name)
                self.assertTrue((env['workspace'] / 'models/PP-OCRv6_rec_tiny.onnx').is_file())
            with self.assertRaisesRegex(ValueError, 'Không tìm thấy tệp ZIP'):
                self.exec_cell(2, env, drive_bundle_path='missing.zip')
        self.assertIsNone(env['job'])
        self.assertEqual(mounts, [mount_point])

    def test_kaggle_finds_bundle_and_video_in_drive_folder_by_name(self):
        from subocr.colab import export_bundle
        from subocr.core import Settings

        video = self.root / 'Tập 01.mp4'
        video.write_bytes(b'video')
        exported = export_bundle(self.root, video, Settings((0, 60, 320, 40), 'en', model_size='tiny'),
                                 320, 100, .5, platform='kaggle')
        zip_path, = exported.glob('*.zip')
        key = {'type': 'service_account', 'private_key': 'test-key'}
        secret_names, installed, requested = [], [], []
        remote_folder = "SubLens/Phim d'Azur"
        folder_type = 'application/vnd.google-apps.folder'
        folder_items = [{'id': 'zip-id', 'name': zip_path.name, 'resourceKey': 'resource'},
                        {'id': 'video-id', 'name': video.name, 'size': '5'}]

        def logged(command, **kwargs):
            if 'pip' in command:
                installed.append(command[-1])
            else:
                self.run_logged(command, **kwargs)

        def drive_worker(command, *, input, **kwargs):
            self.assertEqual(command[:2], [sys.executable, '-c'])
            self.assertNotIn(key['private_key'], str(command))
            self.assertIn(key['private_key'], input)
            capture = io.StringIO()
            with patch.object(sys, 'stdin', io.StringIO(input)), contextlib.redirect_stdout(capture):
                exec(compile(command[2], '<Kaggle Drive worker>', 'exec'), {})
            return SimpleNamespace(returncode=0, stdout=capture.getvalue())

        def get_secret(label):
            if label == 'missing-secret':
                raise KeyError(label)
            secret_names.append(label)
            return json.dumps(key)

        def credentials_from_info(info, *, scopes):
            self.assertEqual(info['private_key'], key['private_key'])
            self.assertEqual(info['token_uri'], 'https://oauth2.googleapis.com/token')
            self.assertEqual(scopes, ['https://www.googleapis.com/auth/drive.readonly'])
            return 'credentials'

        def get(url, *, params, stream=False, headers=None, **kwargs):
            if stream:
                requested.append(url.rsplit('/', 1)[-1])
                self.assertEqual(params, {'alt': 'media', 'supportsAllDrives': 'true'})
                if url.endswith('/zip-id'):
                    self.assertEqual(headers, {'X-Goog-Drive-Resource-Keys': 'zip-id/resource'})
                    content = zip_path.read_bytes()
                else:
                    self.assertTrue(url.endswith('/video-id'))
                    content = video.read_bytes()
                return contextlib.nullcontext(SimpleNamespace(raise_for_status=lambda: None,
                                                              iter_content=lambda **_: [content]))
            query = params['q']
            self.assertTrue(query.startswith('trashed = false and '))
            if "name = 'SubLens'" in query:
                if not params.get('pageToken'):
                    page = {'nextPageToken': 'second-page', 'files': []}
                else:
                    self.assertEqual(params['pageToken'], 'second-page')
                    page = {'files': [{'id': 'parent-id', 'name': 'SubLens'}]}
            elif "name = 'Phim d\\'Azur'" in query:
                self.assertIn("'parent-id' in parents", query)
                page = {'files': [{'id': 'folder-id', 'name': "Phim d'Azur", 'mimeType': folder_type}]}
            elif "'folder-id' in parents" in query:
                page = {'files': folder_items}
            else:
                page = {'files': []}
            return contextlib.nullcontext(SimpleNamespace(raise_for_status=lambda: None, json=lambda: page))

        secrets = ModuleType('kaggle_secrets')
        secrets.UserSecretsClient = lambda: SimpleNamespace(get_secret=get_secret)
        transport = ModuleType('google.auth.transport.requests')
        transport.AuthorizedSession = lambda _: contextlib.nullcontext(SimpleNamespace(get=get))
        oauth2 = ModuleType('google.oauth2')
        oauth2.service_account = SimpleNamespace(Credentials=SimpleNamespace(from_service_account_info=credentials_from_info))
        env = {'WORK_ROOT': self.root, 'OCR_PYTHON': sys.executable, 'OCR_ENV': dict(os.environ),
               'run_logged': logged, 'uv': ['uv'], 'uv_env': {}}
        with patch.dict(sys.modules, {'google.colab': None, 'kaggle_secrets': secrets,
                                     'google.auth.transport.requests': transport, 'google.oauth2': oauth2}), \
                patch('subprocess.run', side_effect=drive_worker), contextlib.redirect_stdout(io.StringIO()) as output:
            with self.assertRaisesRegex(ValueError, 'thêm tệp bằng Add Input'):
                self.exec_cell(2, env, platform='kaggle', bundle_source='Google Drive',
                               drive_bundle_folder=remote_folder, kaggle_drive_secret='missing-secret')
            with self.assertRaisesRegex(ValueError, 'Không tìm thấy thư mục Drive'):
                self.exec_cell(2, env, platform='kaggle', bundle_source='Google Drive', drive_bundle_folder='missing')
            self.exec_cell(2, env, platform='kaggle', bundle_source='Google Drive', drive_bundle_folder=remote_folder)
            self.assertEqual(env['job']['video']['name'], video.name)
            self.assertTrue((env['workspace'] / 'models/PP-OCRv6_rec_tiny.onnx').is_file())
            self.exec_cell(3, env, platform='kaggle', video_source='Google Drive',
                           drive_video_folder=remote_folder, episode_list='Tập 01')
            self.assertEqual(env['video'].read_bytes(), video.read_bytes())
            self.assertEqual(env['video'].name, video.name)
            self.addCleanup(env['single_video_cache'].cleanup)

            folder_items.append({'id': 'other-zip', 'name': 'sublens_kaggle_other.zip'})
            with self.assertRaisesRegex(ValueError, 'nhiều gói ZIP'):
                env['select_drive_bundle'](remote_folder, '')
            self.assertEqual(env['select_drive_bundle'](remote_folder, zip_path.name)['id'], 'zip-id')

        self.assertEqual(requested, ['zip-id', 'video-id'])
        self.assertEqual(set(secret_names), {'SUBLENS_DRIVE_SERVICE_ACCOUNT'})
        self.assertEqual(installed, ['google-auth[requests]==2.47.0'] * 2)
        self.assertNotIn(key['private_key'], output.getvalue())
        self.assertFalse(list(self.root.glob('sublens_drive_*')))

    def test_kaggle_scans_inputs_and_exports_importable_results_without_colab(self):
        import cv2
        import numpy as np
        from subocr.colab import export_bundle, load_result
        from subocr.core import Settings

        inputs = self.root / 'kaggle/input'
        dataset = inputs / 'dataset'
        dataset.mkdir(parents=True)
        videos = [dataset / 'Tập 1.mp4', dataset / 'Tập 2.mp4']
        for color, video in enumerate(videos):
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, (320, 100))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(5):
                    writer.write(np.full((100, 320, 3), color, dtype=np.uint8))
            finally:
                writer.release()

        exported = export_bundle(self.root, videos[0], Settings((0, 60, 320, 40), 'en', model_size='tiny'),
                                 320, 100, .5, reusable=True, platform='kaggle')
        bundle, = exported.glob('*.zip')
        self.assertEqual(bundle.name, 'sublens_kaggle_Tập 1.zip')
        self.assertEqual((exported / 'SubLens_Kaggle.ipynb').read_bytes(),
                         (ROOT / 'colab/SubLens_Kaggle.ipynb').read_bytes())
        kaggle_bundle = dataset / bundle.name
        shutil.copyfile(bundle, kaggle_bundle)
        output_dir = self.root / 'kaggle/working/SubLens'
        env = {'WORK_ROOT': self.root, 'KAGGLE_INPUT': inputs,
               'KAGGLE_OUTPUT': output_dir, 'OCR_PYTHON': sys.executable, 'OCR_DEVICE': 'CPU',
               'OCR_ENV': dict(os.environ), 'run_logged': self.run_logged}
        with patch.dict(sys.modules, {'google.colab': None, 'kaggle_secrets': None}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.exec_cell(2, env, platform='kaggle', drive_bundle_folder='old folder')
            self.exec_cell(3, env, platform='kaggle', kaggle_video_path='dataset/Tập 1.mp4',
                           drive_video_folder='old folder')
            self.assertEqual(env['video'], videos[0])
            self.exec_cell(4, env, platform='kaggle')
            self.exec_cell(5, env, platform='kaggle')
            single_zip, = output_dir.rglob('*.zip')
            self.assertEqual(load_result(single_zip, videos[0])[3], 'cpu')

            with zipfile.ZipFile(kaggle_bundle) as archive:
                archive.extractall(dataset)
            with self.assertRaisesRegex(ValueError, '2 gói'):
                self.exec_cell(2, env, platform='kaggle')
            self.exec_cell(2, env, platform='kaggle', kaggle_bundle_path=str(dataset))
            self.exec_cell(3, env, platform='kaggle', kaggle_video_path='dataset', episode_list='Tập 2 | thiếu | Tập 1')
            self.exec_cell(4, env, platform='kaggle')
            self.exec_cell(5, env, platform='kaggle', redownload_batch=True)

        self.assertFalse(env['copy_from_drive'])
        self.assertEqual([path.stem for path in env['batch_downloads']], ['Tập 2', 'Tập 1'])
        for path, video in zip(env['batch_downloads'], reversed(videos)):
            self.assertTrue(path.is_relative_to(output_dir))
            self.assertEqual(load_result(path, video)[3], 'cpu')
        self.assertIn('thiếu', env['batch_error_report'].read_text(encoding='utf-8-sig'))
        combined_zip, = output_dir.rglob('sublens_ket_qua_danh_sach.zip')
        with zipfile.ZipFile(combined_zip) as archive:
            self.assertEqual(archive.namelist(), ['Tập 2.zip', 'Tập 1.zip', 'sublens_video_loi.txt'])
        self.assertTrue(single_zip.is_file())


if __name__ == '__main__':
    unittest.main()
