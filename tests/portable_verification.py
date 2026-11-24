"""Real OCR through the exported runner: legitimate numbers stay available for review."""
from pathlib import Path
from dataclasses import replace
import subprocess
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from subocr.core import Settings, OcrEngine
from subocr.verification import capture_style
from subocr.colab import export_bundle, load_result, load_review_candidates

root = Path('test_artifacts/verification').resolve()
font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 60)
with tempfile.TemporaryDirectory(dir=root) as temporary:
    folder = Path(temporary)
    video = folder/'number.mp4'
    image = Image.new('RGB', (640, 160), (20, 25, 30))
    ImageDraw.Draw(image).text((285, 40), '7', font=font, fill='white')
    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 160))
    assert writer.isOpened()
    for _ in range(12):
        writer.write(frame)
    writer.release()
    cfg = Settings((0, 0, 640, 160), 'zh', model_size='tiny')
    observation = OcrEngine(model_size='tiny').read(frame, cfg)
    style = capture_style(frame, observation.lines, cfg)
    cfg = replace(cfg, subtitle_style=style)
    bundle = export_bundle(folder, video, cfg, 640, 160, 1.2)
    workspace = folder/'workspace'
    with zipfile.ZipFile(bundle/'sublens_colab_number.zip') as archive:
        assert 'subocr/verification.py' in archive.namelist()
        archive.extractall(workspace)
    output = folder/'output'
    subprocess.run([sys.executable, '-X', 'utf8', str(workspace/'colab/run_job.py'), '--job', str(workspace/'job.json'),
                    '--video', str(video), '--output', str(output), '--cpu'], check=True)
    result = output/'result.sublens.json'
    assert load_result(result, video)[1] == []
    assert load_result(result, video)[0].subtitle_style == style
    reviews = load_review_candidates(result)
    assert len(reviews) == 1 and reviews[0].cue.text == '7', reviews
    assert reviews[0].sample_count >= 3 and reviews[0].image_jpeg
    assert '7' in (output/'can_kiem_tra.csv').read_text(encoding='utf-8-sig')
    assert not (output/'result.zh.srt').read_text(encoding='utf-8-sig').strip()
print('Portable verifier passed: actual PP-OCRv6 Tiny, short digit retained with image/time, JSON + CSV, no unapproved SRT.')
