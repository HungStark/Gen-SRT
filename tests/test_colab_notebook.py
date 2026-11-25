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
        env = {'Path': Path, 'tempfile': tempfile, 'workspace': workspace, 'video': video,
               'OCR_PYTHON': sys.executable, 'OCR_ENV': dict(os.environ), 'OCR_DEVICE': 'CPU',
               'sys': SimpleNamespace(executable='wrong-kernel-python'), 'run_logged': self.run_logged,
               'result_folder_name': 'Phim tập 01',
               'output': self.root / 'old-result'}
        tree = ast.parse(self.cells[4])
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'save_results_to_drive' for t in node.targets):
                node.value = ast.Constant(False)
        ast.fix_missing_locations(tree)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'rapidocr'):
            exec(compile(tree, '<notebook step4>', 'exec'), env)
        self.assertIsNone(env['output'])
        self.assertEqual(env['command'][0], sys.executable)
        self.assertIn('--cpu', env['command'])
        self.assertIn('rapidocr', (env['run_output'] / 'ocr.log').read_text())
        # A later successful retry gets a separate output directory and streams its log too.
        failed_output = env['run_output']
        runner.write_text("import sys,json\nfrom pathlib import Path\np=Path(sys.argv[sys.argv.index('--output')+1])\n(p/'result.sublens.json').write_text(json.dumps({'job':{'settings':{'language':'en'}}}))\n(p/'result.en.srt').write_text('subtitle content')\nprint('OCR finished')\n", encoding='utf-8')
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            exec(compile(tree, '<notebook step4>', 'exec'), env)
        self.assertNotEqual(env['output'], failed_output)
        self.assertTrue((env['output'] / 'result.sublens.json').is_file())
        self.assertEqual(env['output'].name, 'Phim tập 01')
        self.assertIn('OCR finished', stream.getvalue())
        # Download one archive containing both original files under the chosen folder.
        downloaded = []
        env.update(json=json, files=SimpleNamespace(download=downloaded.append), job={'reusable': False},
                   cfg=SimpleNamespace(language='zh'))
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(self.cells[5], '<notebook step5>', 'exec'), env)
        self.assertEqual(len(downloaded), 1)
        self.assertEqual(Path(downloaded[0]).name, 'Phim tập 01.zip')
        import zipfile
        with zipfile.ZipFile(downloaded[0]) as archive:
            self.assertEqual(set(archive.namelist()), {'Phim tập 01/result.sublens.json', 'Phim tập 01/result.en.srt'})
            self.assertEqual(archive.read('Phim tập 01/result.en.srt'), b'subtitle content')
        (env['output'] / 'result.en.srt').unlink()
        with self.assertRaisesRegex(RuntimeError, 'SRT'):
            exec(compile(self.cells[5], '<notebook step5>', 'exec'), env)
        self.assertEqual(len(downloaded), 1)

    def test_result_names_accept_unicode_and_block_path_components(self):
        tree = ast.parse(self.cells[2])
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'clean_result_name')
        env = {'Path': Path}
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<result name>', 'exec'), env)
        clean = env['clean_result_name']
        self.assertEqual(clean('  Phim tập 01.mp4  '), 'Phim tập 01')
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
               'result_folder_name': 'Phim tập 01'}
        source = self.cells[4].replace('/content/drive/MyDrive/SubLens', drive_root.as_posix())
        with patch.dict(sys.modules, {'google': google, 'google.colab': colab}), \
                contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, '<step4 Drive>', 'exec'), env)
            first = env['destination']
            self.assertEqual(first, drive_root / 'Phim tập 01')
            (first / 'result.en.srt').write_text('keep existing')
            exec(compile(source, '<step4 Drive retry>', 'exec'), env)
        self.assertEqual(env['destination'], drive_root / 'Phim tập 01 (2)')
        self.assertEqual((first / 'result.en.srt').read_text(), 'keep existing')
        self.assertEqual((env['destination'] / 'result.en.srt').read_text(), 'srt')


if __name__ == '__main__':
    unittest.main()
