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
        nb = json.loads((ROOT / 'colab/SubLens_Colab.ipynb').read_text(encoding='utf-8'))
        self.cells = [''.join(cell['source']) for cell in nb['cells'] if cell['cell_type'] == 'code']
        tree = ast.parse(self.cells[1])
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run_logged')
        namespace = {'deque': deque, 'Path': Path, 'subprocess': subprocess}
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<notebook logger>', 'exec'), namespace)
        self.run_logged = namespace['run_logged']

    def exec_cell(self, index, namespace, **params):
        tree = ast.parse(self.cells[index])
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
        tree = ast.parse(self.cells[1].replace('/content', self.root.as_posix()))
        tree.body = [node for node in tree.body if not isinstance(node, ast.FunctionDef)]
        commands = []
        def logged(command, **kwargs):
            commands.append((command, kwargs))
        for device, package in [('GPU', 'onnxruntime-gpu[cuda,cudnn]==1.23.2'), ('CPU', 'onnxruntime==1.23.2')]:
            with self.subTest(device=device):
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


if __name__ == '__main__':
    unittest.main()
