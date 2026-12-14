"""Shared local paths and output handling for all transcription engines."""
import os
import sys
import shutil
from datetime import datetime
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
    bundled = Path(sys.prefix) / 'Lib/site-packages/ffmpeg/binaries/bin'
    if not bins and (bundled / 'ffmpeg.exe').is_file():
        bins = [bundled / 'ffmpeg.exe']
    if bins:
        os.environ['PATH'] = str(bins[0].parent) + os.pathsep + os.environ.get('PATH', '')


def create_run_folder(root, inputs):
    """Reserve one directory per run, including simultaneous launches."""
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    label = inputs[0].stem[:75] if len(inputs) == 1 else 'Очередь'
    base = f"{label}_{datetime.now():%Y%m%d-%H%M%S}"
    for number in range(1, 10000):
        folder = root / (base if number == 1 else f"{base} ({number})")
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder
    raise FileExistsError("Не удалось создать папку результатов")


def publish_transcript(work, folder):
    """Each worker sees only its own output. Never overwrite another recording."""
    source = result_file(work)
    for n in range(1, 10000):
        name = source.name if n == 1 else f"{source.stem} ({n}){source.suffix}"
        destination = folder / name
        try:
            output = destination.open('xb')
        except FileExistsError:
            continue
        try:
            with output, source.open('rb') as original:
                shutil.copyfileobj(original, output)
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        return destination
    raise FileExistsError("Не удалось подобрать имя расшифровки")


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
