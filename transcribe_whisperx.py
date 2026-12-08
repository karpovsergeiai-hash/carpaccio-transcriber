#!/usr/bin/env python3
"""
transcribe_whisperx.py — Локальная транскрибация + диаризация через WhisperX
Pipeline: faster-whisper (текст) -> wav2vec2 alignment (слова) -> pyannote (спикеры)

Использование:
    python transcribe_whisperx.py "C:\\path\\to\\file.mp4" [--model large-v3] [--lang ru] [--hf-token TOKEN]

Требует HuggingFace токен (бесплатный) для pyannote моделей:
    1. Зарегистрируйтесь на huggingface.co
    2. Создайте токен (Settings -> Access Tokens)
    3. Примите условия моделей:
       https://huggingface.co/pyannote/speaker-diarization-3.1
       https://huggingface.co/pyannote/segmentation-3.0
"""

import argparse
import json
import numpy as np
import os
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from transcriber_runtime import configure, result_file, stop_process_tree, paragraphs
configure()

warnings.filterwarnings("ignore")


def _hf_login(hf_token: str):
    """Логин в HuggingFace для доступа к gated моделям pyannote."""
    try:
        import huggingface_hub
        huggingface_hub.login(token=hf_token, add_to_git_credential=False)
    except Exception:
        pass

# --- FFmpeg PATH setup ---
SCRIPT_DIR = Path(__file__).parent.resolve()
FFMPEG_DIRS = list((SCRIPT_DIR / "bin").rglob("ffmpeg.exe"))
if FFMPEG_DIRS:
    os.environ["PATH"] = str(FFMPEG_DIRS[0].parent) + os.pathsep + os.environ.get("PATH", "")

MODELS = {
    "whisperx-large-v3": {
        "size": "large-v3",
        "desc": "WhisperX Large V3 — максимальная точность + диаризация",
        "compute_type": "float16",
        "batch_size": 8,
    },
    "whisperx-large-v3-turbo": {
        "size": "large-v3-turbo",
        "desc": "WhisperX Large V3 Turbo — скорость + диаризация",
        "compute_type": "float16",
        "batch_size": 12,
    },
    "whisperx-medium": {
        "size": "medium",
        "desc": "WhisperX Medium — баланс",
        "compute_type": "float16",
        "batch_size": 12,
    },
}


def get_model_config(key: str):
    if key in MODELS:
        return MODELS[key]
    raise ValueError(f"Неизвестная модель: {key}. Доступные: {', '.join(MODELS.keys())}")


def extract_audio(input_path: Path, output_wav: Path, sample_rate: int = 16000) -> Path:
    """Извлекает аудио в WAV mono 16kHz."""
    print(f"[1/5] Извлечение аудио: {input_path.name}")

    ext = input_path.suffix.lower()
    if ext in {".wav"}:
        try:
            result = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-select_streams", "a:0",
                    "-show_entries", "stream=sample_rate,channels",
                    "-of", "json", str(input_path),
                ],
                capture_output=True, text=True, check=True, encoding="utf-8",
            )
            info = json.loads(result.stdout)
            stream = info["streams"][0]
            if stream.get("sample_rate") == "16000" and stream.get("channels") == 1:
                import shutil
                shutil.copy(str(input_path), str(output_wav))
                return output_wav
        except Exception:
            pass

    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-vn", "-acodec", "pcm_s16le",
        "-ac", "1", "-ar", str(sample_rate), str(output_wav),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except FileNotFoundError:
        print("ОШИБКА: ffmpeg не найден.")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"ОШИБКА ffmpeg: {e.stderr.decode('utf-8', errors='ignore')}")
        sys.exit(1)

    print(f"[OK] Аудио сохранено: {output_wav}")
    return output_wav


def get_audio_duration(audio_path: Path) -> float:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(audio_path)],
            capture_output=True, text=True, check=True, encoding="utf-8",
        )
        return float(json.loads(result.stdout)["format"]["duration"])
    except Exception:
        return 0.0


def transcribe_with_whisperx(
    audio_path: Path,
    model_key: str,
    language: str,
    hf_token: str,
    cache_dir: Path,
    output_dir: Path,
    num_speakers: int = None,
):
    import torch
    import whisperx
    import gc

    cfg = get_model_config(model_key)
    duration_sec = get_audio_duration(audio_path)
    print(f"[INFO] Длительность аудио: {duration_sec:.1f} сек")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = cfg["compute_type"] if device == "cuda" else "int8"
    batch_size = cfg["batch_size"] if device == "cuda" else 4

    print(f"[INFO] Устройство: {device}, compute_type: {compute_type}, batch: {batch_size}")
    if device == "cuda":
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

    # --- Этап 1: Транскрипция ---
    print(f"[2/5] Загрузка Whisper модели: {cfg['size']}")
    model = whisperx.load_model(
        cfg["size"],
        device,
        compute_type=compute_type,
        language=language,
        download_root=str(cache_dir),
    )

    print("[2/5] Транскрибация...")
    start_total = time.time()
    audio = whisperx.load_audio(str(audio_path))
    result = model.transcribe(audio, batch_size=batch_size, language=language)
    detected_lang = result.get("language", language)
    print(f"[OK] Транскрибация: {len(result['segments'])} сегментов, язык: {detected_lang}")

    # Очистка VRAM перед alignment
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # --- Этап 2: Alignment (word-level timestamps) ---
    print("[3/5] Alignment (точные слова)...")
    model_a, metadata = whisperx.load_align_model(language_code=detected_lang, device=device, model_dir=str(cache_dir))
    result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
    print(f"[OK] Alignment: {sum(len(s.get('words', [])) for s in result['segments'])} слов")

    # Очистка VRAM перед диаризацией
    del model_a
    gc.collect()
    torch.cuda.empty_cache()

    # --- Этап 3: Диаризация ---
    if not hf_token:
        print("[WARN] HF_TOKEN не указан — диаризация пропущена")
        return _format_simple(result), time.time() - start_total

    print("[4/5] Диаризация (определение спикеров)...")
    try:
        _hf_login(hf_token)
        from pyannote.audio import Pipeline

        diarize_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=hf_token, cache_dir=str(cache_dir),
        )
        if device == "cuda":
            diarize_pipeline = diarize_pipeline.to(torch.device("cuda"))

        # pyannote принимает dict с waveform
        if isinstance(audio, np.ndarray):
            audio_input = {"waveform": torch.from_numpy(audio).unsqueeze(0), "sample_rate": 16000}
        else:
            audio_input = {"waveform": torch.from_numpy(audio).unsqueeze(0), "sample_rate": 16000}

        diarize_kwargs = {}
        if num_speakers is not None:
            diarize_kwargs["num_speakers"] = num_speakers

        annotation = diarize_pipeline(audio_input, **diarize_kwargs)

        # pyannote.audio 4.x возвращает DiarizeOutput, извлекаем Annotation
        if hasattr(annotation, "speaker_diarization"):
            annotation = annotation.speaker_diarization

        # Конвертируем Annotation в DataFrame для whisperx.assign_word_speakers
        import pandas as pd
        diarize_segments = pd.DataFrame(
            [
                {"start": turn.start, "end": turn.end, "speaker": speaker}
                for turn, _, speaker in annotation.itertracks(yield_label=True)
            ]
        )
        print(f"[OK] Найдено спикеров: {len(diarize_segments['speaker'].unique()) if not diarize_segments.empty else 0}")

        # --- Этап 4: Привязка слов к спикерам ---
        print("[5/5] Привязка текста к спикерам...")
        result = whisperx.assign_word_speakers(diarize_segments, result)
    except Exception as e:
        print(f"[WARN] Диаризация не удалась: {e}")
        import traceback
        traceback.print_exc()
        return _format_simple(result), time.time() - start_total

    elapsed = time.time() - start_total
    print(f"[OK] Готово за {elapsed:.1f} сек")

    return _format_diarized(result), elapsed


def _format_simple(result: dict) -> str:
    """Формат без диаризации — просто текст с таймкодами."""
    lines = []
    for seg in result.get("segments", []):
        start = seg["start"]
        end = seg["end"]
        text = seg["text"].strip()
        if text:
            start_fmt = f"{int(start // 3600):02d}:{int((start % 3600) // 60):02d}:{int(start % 60):02d}"
            end_fmt = f"{int(end // 3600):02d}:{int((end % 3600) // 60):02d}:{int(end % 60):02d}"
            lines.append(f"[{start_fmt} - {end_fmt}] {text}")
    return "\n".join(lines)


def _format_diarized(result: dict) -> str:
    """Формат с диаризацией — группировка по спикерам."""
    segments = result.get("segments", [])
    if not segments:
        return ""

    # Проверяем, есть ли speaker в сегментах
    has_speakers = any("speaker" in seg for seg in segments)
    if not has_speakers:
        return _format_simple(result)

    # Группируем подряд идущие сегменты одного спикера
    grouped = []
    for seg in segments:
        speaker = seg.get("speaker", "UNKNOWN")
        text = seg["text"].strip()
        if not text:
            continue
        if grouped and grouped[-1][0] == speaker:
            grouped[-1] = (speaker, grouped[-1][1], seg["end"], grouped[-1][3] + " " + text)
        else:
            grouped.append((speaker, seg["start"], seg["end"], text))

    lines = []
    for speaker, start, end, text in grouped:
        start_fmt = f"{int(start // 3600):02d}:{int((start % 3600) // 60):02d}:{int(start % 60):02d}"
        end_fmt = f"{int(end // 3600):02d}:{int((end % 3600) // 60):02d}:{int(end % 60):02d}"
        lines.append(f"[{speaker}] {start_fmt} - {end_fmt}")
        lines.append(text)
        lines.append("")

    return "\n".join(lines)


def save_results(output_dir: Path, base_name: str, text: str, duration: float):
    print("[Сохранение] Сохранение результатов...")
    output_dir.mkdir(parents=True, exist_ok=True)

    txt_path = output_dir / f"{base_name}_speakers.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"[OK] TXT: {txt_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Локальная транскрибация + диаризация через WhisperX"
    )
    parser.add_argument("input", help="Путь к аудио/видео файлу")
    parser.add_argument(
        "--model", "-m", default="whisperx-large-v3",
        choices=list(MODELS.keys()),
        help="Модель (по умолчанию: whisperx-large-v3)",
    )
    parser.add_argument("--lang", "-l", default="ru", help="Язык")
    parser.add_argument("--output", "-o", default=None, help="Папка результатов")
    parser.add_argument("--cache", "-c", default=None, help="Папка кэша моделей")
    parser.add_argument("--hf-token", default=None, help="HuggingFace токен для диаризации")
    parser.add_argument("--num-speakers", type=int, default=None, choices=[2, 3, 4, 5, 6])
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        print(f"ОШИБКА: Файл не найден: {input_path}")
        sys.exit(1)

    script_dir = Path(__file__).parent.resolve()
    output_dir = Path(args.output).resolve() if args.output else script_dir / "output"
    cache_dir = Path(args.cache).resolve() if args.cache else script_dir / "models"
    temp_dir = script_dir / "temp"
    temp_dir.mkdir(exist_ok=True)

    base_name = input_path.stem

    # Извлечь аудио
    temp_wav = temp_dir / f"{base_name}_16k.wav"
    audio_path = extract_audio(input_path, temp_wav)

    # HF Token
    hf_token = args.hf_token
    if not hf_token:
        hf_token = os.environ.get("HF_TOKEN", "").strip()

    # Транскрибация + диаризация
    text, duration = transcribe_with_whisperx(
        audio_path=audio_path,
        model_key=args.model,
        language=args.lang,
        hf_token=hf_token,
        cache_dir=cache_dir,
        output_dir=output_dir,
        num_speakers=args.num_speakers,
    )

    # Сохранить
    save_results(output_dir, base_name, text, duration)

    # Очистка
    try:
        temp_wav.unlink()
    except OSError:
        pass

    print("")
    print("=" * 50)
    print("РЕЗУЛЬТАТ:")
    print("-" * 50)
    print(text[:800] + ("..." if len(text) > 800 else ""))
    print("=" * 50)


if __name__ == "__main__":
    main()
