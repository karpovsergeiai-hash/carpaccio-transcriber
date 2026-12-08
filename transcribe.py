#!/usr/bin/env python3
# transcribe.py — Локальная транскрибация аудио/видео через NVIDIA NeMo Parakeet
# Использование: python transcribe.py "C:\path\to\file.mp4" [--lang en|ru] [--model MODEL]

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# Suppress noisy NeMo / Lhotse warnings at import time
import logging
import warnings

logging.getLogger("nemo").setLevel(logging.ERROR)
logging.getLogger("lhotse").setLevel(logging.ERROR)
logging.getLogger("tqdm").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", message=".*use_start_end_token.*")
warnings.filterwarnings("ignore", message=".*pretokenize.*")
warnings.filterwarnings("ignore", message=".*configuration keys are ignored.*")
warnings.filterwarnings("ignore", message=".*num_microbatches_calculator.*")
warnings.filterwarnings("ignore", message=".*Redirects are currently not supported.*")
warnings.filterwarnings("ignore", message=".*triton not found.*")
warnings.filterwarnings("ignore", message=".*OneLogger.*")
warnings.filterwarnings("ignore", message=".*No exporters were provided.*")
warnings.filterwarnings("ignore", message=".*flop_counter.*")

# --- Конфигурация моделей ---
MODELS = {
    "ru-conformer-large": {
        "class": "nemo.collections.asr.models.EncDecRNNTBPEModel",
        "name": "nvidia/stt_ru_conformer_transducer_large",
        "lang": "ru",
        "desc": "Conformer Transducer Large — русская модель",
    },
    "parakeet-tdt-0.6b-v3": {
        "class": "nemo.collections.asr.models.EncDecRNNTBPEModel",
        "name": "nvidia/parakeet-tdt-0.6b-v3",
        "lang": "multi",
        "desc": "Parakeet TDT 0.6B v3 — мультиязычная (25 языков, включая русский)",
    },
}


def get_model_config(key: str):
    if key in MODELS:
        return MODELS[key]
    # Попробовать найти по языку
    for k, v in MODELS.items():
        if v["lang"] == key:
            return v
    raise ValueError(
        f"Неизвестная модель: {key}. Доступные: {', '.join(MODELS.keys())}"
    )


def extract_audio(input_path: Path, output_wav: Path, sample_rate: int = 16000) -> Path:
    """Извлекает аудио из видео/аудио в WAV mono 16kHz через ffmpeg."""
    print(f"[1/4] Извлечение аудио: {input_path.name}")

    # Проверяем, нужно ли конвертировать
    ext = input_path.suffix.lower()
    if ext in {".wav"}:
        # Проверим параметры через ffprobe
        try:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=sample_rate,channels",
                    "-of",
                    "json",
                    str(input_path),
                ],
                capture_output=True,
                text=True,
                check=True,
                encoding="utf-8",
            )
            info = json.loads(result.stdout)
            stream = info["streams"][0]
            if stream.get("sample_rate") == "16000" and stream.get("channels") == 1:
                print("[INFO] Файл уже в нужном формате, копируем...")
                import shutil

                shutil.copy(str(input_path), str(output_wav))
                return output_wav
        except Exception:
            pass

    cmd = [
        "ffmpeg",
        "-y",  # перезаписать если есть
        "-i",
        str(input_path),
        "-vn",  # без видео
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",  # mono
        "-ar",
        str(sample_rate),
        str(output_wav),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except FileNotFoundError:
        print("ОШИБКА: ffmpeg не найден. Установите ffmpeg и добавьте в PATH.")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"ОШИБКА ffmpeg: {e.stderr.decode('utf-8', errors='ignore')}")
        sys.exit(1)

    print(f"[OK] Аудио сохранено: {output_wav}")
    return output_wav


def load_model(model_key: str, cache_dir: Path):
    """Загружает модель NeMo."""
    import torch
    import nemo.collections.asr as nemo_asr

    cfg = get_model_config(model_key)
    print(f"[2/4] Загрузка модели: {cfg['desc']}")
    print(f"[INFO] Кэш моделей: {cache_dir}")

    # Создаём кэш-директорию
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["NEMO_MODEL_CACHE"] = str(cache_dir)

    class_path = cfg["class"]
    model_name = cfg["name"]

    # Динамически получаем класс
    if "CTC" in class_path:
        model_cls = nemo_asr.models.EncDecCTCModelBPE
    elif "RNNT" in class_path or "TDT" in class_path:
        model_cls = nemo_asr.models.EncDecRNNTBPEModel
    else:
        model_cls = nemo_asr.models.EncDecCTCModelBPE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Устройство: {device}")
    if device == "cuda":
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

    model = model_cls.from_pretrained(model_name, map_location=device)
    model.eval()
    if device == "cuda":
        model = model.to(device)

    print("[OK] Модель загружена")
    return model, cfg


def get_audio_duration(audio_path: Path) -> float:
    """Получает длительность аудио в секундах через ffprobe."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=True,
            encoding="utf-8",
        )
        info = json.loads(result.stdout)
        return float(info["format"]["duration"])
    except Exception:
        return 0.0


def _extract_text_from_hyp(hyp):
    if hasattr(hyp, "text"):
        return hyp.text
    return str(hyp)


def transcribe_file(model, audio_path: Path, cfg: dict, temp_dir: Path = None):
    """Транскрибирует аудиофайл. Длинные файлы разбиваются на сегменты по 30 сек."""
    import torch

    duration_sec = get_audio_duration(audio_path)
    print(f"[INFO] Длительность аудио: {duration_sec:.1f} сек")

    # Если файл длинный (>60с), разбиваем на сегменты по 30с
    if duration_sec > 60:
        print(f"[3/4] Транскрибация по сегментам (файл длинный)...")
        return _transcribe_chunked(
            model, audio_path, temp_dir or Path(tempfile.gettempdir())
        )

    print("[3/4] Транскрибация...")
    start = time.time()

    with torch.no_grad():
        result = model.transcribe([str(audio_path)], batch_size=1, verbose=False)

    elapsed = time.time() - start
    print(f"[OK] Готово за {elapsed:.1f} сек")

    hyp = _extract_text_from_hyp(
        result[0] if isinstance(result, (tuple, list)) else result
    )
    return hyp.strip(), elapsed


def _transcribe_chunked(model, audio_path: Path, temp_dir: Path):
    """Разбивает аудио на чанки по 30 сек и транскрибирует по очереди (soundfile, без ffmpeg)."""
    import torch
    import soundfile as sf

    chunk_len = 30  # секунд
    texts = []
    total_start = time.time()

    with sf.SoundFile(str(audio_path)) as f:
        sr = f.samplerate
        total_frames = f.frames
        chunk_frames = chunk_len * sr
        num_chunks = (total_frames + chunk_frames - 1) // chunk_frames

        for i in range(num_chunks):
            start_frame = i * chunk_frames
            end_frame = min((i + 1) * chunk_frames, total_frames)
            f.seek(start_frame)
            data = f.read(frames=end_frame - start_frame, dtype="float32")

            chunk_path = temp_dir / f"chunk_{i:04d}.wav"
            sf.write(str(chunk_path), data, sr)

            with torch.no_grad():
                result = model.transcribe(
                    [str(chunk_path)], batch_size=1, verbose=False
                )

            hyp = _extract_text_from_hyp(
                result[0] if isinstance(result, (tuple, list)) else result
            )
            chunk_text = hyp.strip()
            texts.append(chunk_text)
            print(f"  [{i + 1}/{num_chunks}] {chunk_text[:60]}...")

            try:
                chunk_path.unlink()
            except OSError:
                pass

    full_text = " ".join(texts)
    elapsed = time.time() - total_start
    print(f"[OK] Готово за {elapsed:.1f} сек ({num_chunks} сегментов)")
    return full_text, elapsed


def save_results(
    output_dir: Path,
    base_name: str,
    text: str,
    duration: float,
    cfg: dict,
    input_path: Path,
):
    """Сохраняет TXT и JSON."""
    print("[4/4] Сохранение результатов...")
    output_dir.mkdir(parents=True, exist_ok=True)

    txt_path = output_dir / f"{base_name}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"[OK] TXT:  {txt_path}")


def extract_segment(audio_path: Path, output_path: Path, start: float, end: float):
    """Вырезает сегмент аудио через soundfile (быстрее ffmpeg)."""
    import soundfile as sf

    with sf.SoundFile(str(audio_path)) as f:
        sr = f.samplerate
        total_frames = len(f)
        start_sample = max(0, min(int(start * sr), total_frames))
        end_sample = max(start_sample, min(int(end * sr), total_frames))
        if start_sample >= total_frames:
            # Empty segment — write silence
            sf.write(str(output_path), np.zeros((0, f.channels), dtype="float32"), sr)
            return
        f.seek(start_sample)
        frames = end_sample - start_sample
        data = f.read(frames=frames, dtype="float32")
        sf.write(str(output_path), data, sr)


def transcribe_with_diarization(
    model, audio_path: Path, segments, temp_dir: Path, cfg: dict
):
    """Транскрибирует аудио по спикер-сегментам."""
    import torch

    print(f"[3/4] Транскрибация по спикерам ({len(segments)} сегментов)...")
    results = []
    total_dur = 0.0

    empty_segments = 0
    for idx, (speaker, start, end) in enumerate(segments, 1):
        seg_len = end - start
        seg_path = temp_dir / f"seg_{idx:04d}.wav"
        extract_segment(audio_path, seg_path, start, end)

        seg_start = time.time()
        with torch.no_grad():
            result = model.transcribe([str(seg_path)], batch_size=1, verbose=False)

        # Извлечь текст
        if isinstance(result, tuple):
            hyp = result[0][0] if result[0] else ""
        elif isinstance(result, list):
            hyp = result[0] if result else ""
        else:
            hyp = result
        if hasattr(hyp, "text"):
            text = hyp.text
        else:
            text = str(hyp)

        text = text.strip()
        seg_dur = time.time() - seg_start
        total_dur += seg_dur
        results.append((speaker, start, end, text))

        if not text:
            empty_segments += 1
            print(
                f"  [{idx}/{len(segments)}] {speaker} ({start:.1f}s-{end:.1f}s, {seg_len:.1f}s): [ПУСТОЙ СЕГМЕНТ]"
            )
        else:
            print(
                f"  [{idx}/{len(segments)}] {speaker} ({start:.1f}s-{end:.1f}s, {seg_len:.1f}s): {text[:60]}..."
            )

        # Удалить временный сегмент
        try:
            seg_path.unlink()
        except OSError:
            pass

    total_seg_dur = sum(end - start for _, start, end, _ in results)
    print(f"[INFO] Суммарная длительность сегментов: {total_seg_dur:.1f} сек")
    if empty_segments:
        print(f"[WARN] Пустых сегментов (ASR вернул пустоту): {empty_segments} из {len(segments)}")

    # --- Фильтруем пустые сегменты и объединяем подряд идущие одного спикера ---
    filtered = []
    for speaker, start, end, txt in results:
        txt = txt.strip()
        if not txt:
            continue  # пропускаем пустые (вздохи, шум)
        if filtered and filtered[-1][0] == speaker:
            # тот же спикер — объединяем
            prev_speaker, prev_start, prev_end, prev_txt = filtered[-1]
            filtered[-1] = (prev_speaker, prev_start, end, prev_txt + " " + txt)
        else:
            filtered.append((speaker, start, end, txt))

    print(
        f"[INFO] После фильтрации: {len(filtered)} сегментов (убрано {len(results) - len(filtered)} пустых/шумов)"
    )

    # Форматируем выход
    lines = []
    for speaker, start, end, text in filtered:
        start_fmt = f"{int(start // 3600):02d}:{int((start % 3600) // 60):02d}:{int(start % 60):02d}"
        end_fmt = (
            f"{int(end // 3600):02d}:{int((end % 3600) // 60):02d}:{int(end % 60):02d}"
        )
        lines.append(f"[{speaker}] {start_fmt} - {end_fmt}")
        lines.append(text)
        lines.append("")

    full_text = "\n".join(lines)
    return full_text, total_dur, filtered


def save_diarized_results(
    output_dir: Path,
    base_name: str,
    text: str,
    segments_data: list,
    duration: float,
    cfg: dict,
    input_path: Path,
):
    """Сохраняет TXT и JSON для diarized транскрипции."""
    print("[4/4] Сохранение результатов...")
    output_dir.mkdir(parents=True, exist_ok=True)

    txt_path = output_dir / f"{base_name}_speakers.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"[OK] TXT:  {txt_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Локальная транскрибация аудио/видео через NVIDIA NeMo / Parakeet"
    )
    parser.add_argument("input", help="Путь к аудио/видео файлу")
    parser.add_argument(
        "--model",
        "-m",
        default="parakeet-ctc-1.1b",
        choices=list(MODELS.keys()),
        help="Модель для транскрибации (по умолчанию: parakeet-ctc-1.1b)",
    )
    parser.add_argument(
        "--lang",
        "-l",
        default=None,
        choices=["en", "ru"],
        help="Язык (автовыбор модели по языку)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Директория для результатов (по умолчанию: output/)",
    )
    parser.add_argument(
        "--cache",
        "-c",
        default=None,
        help="Директория для кэша моделей (по умолчанию: models/)",
    )
    parser.add_argument(
        "--diarize",
        "-d",
        action="store_true",
        help="Разделить транскрипцию по спикерам (диаризация)",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        choices=[2, 3, 4, 5, 6],
        help="Точное количество спикеров (отключает автоопределение)",
    )
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        print(f"ОШИБКА: Файл не найден: {input_path}")
        sys.exit(1)

    # Определить модель
    model_key = args.model
    if args.lang:
        lang_models = [k for k, v in MODELS.items() if v["lang"] == args.lang]
        if lang_models:
            model_key = lang_models[0]
            print(f"[INFO] Автовыбор модели для языка '{args.lang}': {model_key}")

    # Директории
    script_dir = Path(__file__).parent.resolve()
    output_dir = Path(args.output).resolve() if args.output else script_dir / "output"
    cache_dir = Path(args.cache).resolve() if args.cache else script_dir / "models"
    temp_dir = script_dir / "temp"
    temp_dir.mkdir(exist_ok=True)

    base_name = input_path.stem

    # Шаг 1: Извлечь аудио
    temp_wav = temp_dir / f"{base_name}_16k.wav"
    audio_path = extract_audio(input_path, temp_wav)

    if args.diarize:
        # --- Диаризация + ASR по спикерам ---
        from diarizer import run_diarization

        print("[INFO] Режим диаризации включён")
        segments = run_diarization(audio_path, output_dir, cache_dir, num_speakers=args.num_speakers)

        audio_duration = get_audio_duration(audio_path)
        segments_duration = sum(end - start for _, start, end in segments)
        print(f"[INFO] Длительность аудио: {audio_duration:.1f} сек")
        print(f"[INFO] Длительность сегментов диаризации: {segments_duration:.1f} сек")
        if audio_duration > 0:
            coverage = segments_duration / audio_duration * 100
            print(f"[INFO] Покрытие диаризацией: {coverage:.1f}%")
            if coverage < 80:
                print(f"[WARN] Диаризация покрывает только {coverage:.1f}% аудио! Часть речи может быть потеряна.")

        if not segments:
            print("[WARN] Диаризация не вернула сегментов, транскрибируем целиком")
            args.diarize = False
        else:
            # Шаг 2: Загрузить модель
            model, cfg = load_model(model_key, cache_dir)

            # Шаг 3: Транскрибировать по сегментам
            text, duration, seg_data = transcribe_with_diarization(
                model, audio_path, segments, temp_dir, cfg
            )
            save_diarized_results(
                output_dir, base_name, text, seg_data, duration, cfg, input_path
            )

            # Очистка
            try:
                temp_wav.unlink()
            except OSError:
                pass

            print("")
            print("=" * 50)
            print("РЕЗУЛЬТАТ (по спикерам):")
            print("-" * 50)
            print(text[:800] + ("..." if len(text) > 800 else ""))
            print("=" * 50)
            return

    # --- Обычная транскрипция ---
    # Шаг 2: Загрузить модель
    model, cfg = load_model(model_key, cache_dir)

    # Шаг 3: Транскрибировать
    text, duration = transcribe_file(model, audio_path, cfg, temp_dir)

    # Шаг 4: Сохранить
    save_results(output_dir, base_name, text, duration, cfg, input_path)

    # Очистка temp (опционально)
    try:
        temp_wav.unlink()
    except OSError:
        pass

    print("")
    print("=" * 50)
    print("РЕЗУЛЬТАТ:")
    print("-" * 50)
    print(text[:500] + ("..." if len(text) > 500 else ""))
    print("=" * 50)


if __name__ == "__main__":
    main()
