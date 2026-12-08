"""Shared local paths and output handling for all transcription engines."""
import os
import subprocess
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / 'models'


def configure():
    os.environ['HF_HUB_CACHE'] = str(MODELS_DIR)
    os.environ['HUGGINGFACE_HUB_CACHE'] = str(MODELS_DIR)
    os.environ['TORCH_HOME'] = str(MODELS_DIR / 'torch')
    os.environ['NEMO_MODEL_CACHE'] = str(MODELS_DIR / 'nemo')
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    bins = list((ROOT / 'bin').rglob('ffmpeg.exe'))
    if bins:
        os.environ['PATH'] = str(bins[0].parent) + os.pathsep + os.environ.get('PATH', '')


def result_file(output_dir):
    """Only accept an actual nonempty output, including WhisperX's _speakers suffix."""
    files = sorted(Path(output_dir).glob('*.txt'), key=lambda p: p.stat().st_mtime)
    files = [p for p in files if p.stat().st_size and p.read_text(encoding='utf-8').strip()]
    if not files:
        raise RuntimeError('Обработка завершилась без текста. Проверьте журнал ошибок.')
    return files[-1]


def check_model_ready(key):
    if key == 'whisper-podlodka':
        required = ['model.bin', 'config.json', 'tokenizer.json', 'preprocessor_config.json']
        folder = MODELS_DIR / 'podlodka-ct2'
    else:
        return
    missing = [name for name in required if not (folder / name).is_file() or (folder / name).stat().st_size == 0]
    if missing:
        raise RuntimeError('Модель ещё не готова: ' + ', '.join(missing) + '. Дождитесь завершения установки.')


def stop_process_tree(proc):
    if proc is None or proc.poll() is not None:
        return
    import psutil
    try:
        parent = psutil.Process(proc.pid)
        children = parent.children(recursive=True)
        parent.suspend()  # Prevent creation of more ffmpeg workers while closing.
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        parent.kill()
        psutil.wait_procs(children + [parent], timeout=5)
    except psutil.NoSuchProcess:
        pass


def paragraphs(segments):
    result, current = [], []
    start = end = 0.0
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        if current and (seg.start - end >= 1.2 or (end - start >= 35 and current[-1][-1:] in '.!?…')):
            result.append(' '.join(current))
            current = []
        if not current:
            start = seg.start
        current.append(text)
        end = seg.end
    if current:
        result.append(' '.join(current))
    return '\n\n'.join(result)
