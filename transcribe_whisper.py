#!/usr/bin/env python3
"""
transcribe_whisper.py — Локальная транскрибация через faster-whisper (OpenAI Whisper + CTranslate2)
Рекомендуемый движок для русского языка (4.2% WER на FLEURS vs 5.5% у Parakeet V3)

Использование:
    python transcribe_whisper.py "C:\\path\\to\\file.mp4" [--model large-v3] [--lang ru] [--diarize]

Модели:
    large-v3        — максимальная точность, ~3GB VRAM (INT8) / ~6GB (FP16)
    large-v3-turbo  — оптимум скорость/точность, ~2GB VRAM (INT8) / ~4GB (FP16)
    medium          — хорошая точность, меньше VRAM, ~2GB (INT8)
    small           — быстрые черновики, ~1GB (INT8)
    tiny            — минимальные ресурсы, ~0.5GB (INT8)

Зависимости:
    pip install faster-whisper
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from transcriber_runtime import configure, result_file, stop_process_tree, paragraphs
configure()
from types import SimpleNamespace

import numpy as np

# Suppress noisy warnings
warnings.filterwarnings("ignore")

# --- Конфигурация моделей ---
MODELS = {
    "whisper-podlodka": {
        "size": "podlodka-ct2", "lang": "ru",
        "desc": "Whisper Large V3 Russian Podlodka",
        "vram_int8_gb": 3, "vram_fp16_gb": 6,
    },
    "whisper-large-v3": {
        "size": "large-v3",
        "lang": "multi",
        "desc": "Whisper Large V3 — максимальная точность (99+ языков)",
        "vram_int8_gb": 3,
        "vram_fp16_gb": 6,
    },
    "whisper-large-v3-turbo": {
        "size": "large-v3-turbo",
        "lang": "multi",
        "desc": "Whisper Large V3 Turbo — оптимум скорость/точность",
        "vram_int8_gb": 2,
        "vram_fp16_gb": 4,
    },
    "whisper-medium": {
        "size": "medium",
        "lang": "multi",
        "desc": "Whisper Medium — баланс точности и скорости",
        "vram_int8_gb": 2,
        "vram_fp16_gb": 3,
    },
    "whisper-small": {
        "size": "small",
        "lang": "multi",
        "desc": "Whisper Small — быстрая, хорошая точность",
        "vram_int8_gb": 1,
        "vram_fp16_gb": 1.5,
    },
    "whisper-tiny": {
        "size": "tiny",
        "lang": "multi",
        "desc": "Whisper Tiny — минимальные ресурсы",
        "vram_int8_gb": 0.5,
        "vram_fp16_gb": 0.8,
    },
}

MLX_MODELS = {
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "medium": "mlx-community/whisper-medium-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "tiny": "mlx-community/whisper-tiny-mlx",
}


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}


class MLXWhisperModel:
    """Небольшой адаптер API mlx-whisper к интерфейсу faster-whisper."""

    def __init__(self, model_size: str):
        import mlx_whisper

        self.mlx_whisper = mlx_whisper
        self.model_repo = MLX_MODELS[model_size]

    def transcribe(self, audio_path: str, language=None, **options):
        result = self.mlx_whisper.transcribe(
            audio_path,
            path_or_hf_repo=self.model_repo,
            language=language,
            initial_prompt=options.get("initial_prompt"),
            verbose=None,
            condition_on_previous_text=options.get("condition_on_previous_text", True),
            word_timestamps=options.get("word_timestamps", False),
        )
        segments = [
            SimpleNamespace(
                text=segment.get("text", ""),
                start=segment.get("start", 0.0),
                end=segment.get("end", 0.0),
            )
            for segment in result.get("segments", [])
        ]
        info = SimpleNamespace(language=result.get("language", language or "не определён"))
        return iter(segments), info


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

    ext = input_path.suffix.lower()
    if ext in {".wav"}:
        try:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v", "error",
                    "-select_streams", "a:0",
                    "-show_entries", "stream=sample_rate,channels",
                    "-of", "json",
                    str(input_path),
                ],
                capture_output=True,
                text=True,
                check=True,
                encoding="utf-8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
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
        "-y",
        "-i", str(input_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ac", "1",
        "-ar", str(sample_rate),
        str(output_wav),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except FileNotFoundError:
        print("ОШИБКА: ffmpeg не найден. Установите ffmpeg и добавьте в PATH.")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"ОШИБКА ffmpeg: {e.stderr.decode('utf-8', errors='ignore')}")
        sys.exit(1)

    print(f"[OK] Аудио сохранено: {output_wav}")
    return output_wav


def detect_device() -> tuple[str, str]:
    """Определяет устройство и оптимальный compute_type."""
    try:
        import torch
        if torch.cuda.is_available():
            # Проверяем поддержку FP16
            capability = torch.cuda.get_device_capability(0)
            if capability[0] >= 7:  # Turing и новее (RTX 20xx+)
                return "cuda", "float16"
            else:
                return "cuda", "int8_float16"
    except Exception:
        pass
    return "cpu", "int8"


def load_model(model_key: str, cache_dir: Path):
    """Загружает MLX Whisper на Apple Silicon, faster-whisper на остальных системах."""
    cfg = get_model_config(model_key)
    print(f"[2/4] Загрузка модели: {cfg['desc']}")
    print(f"[INFO] Кэш моделей: {cache_dir}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)

    if is_apple_silicon():
        try:
            model = MLXWhisperModel(cfg["size"])
        except ImportError as exc:
            raise RuntimeError(
                "Для ускорения на Apple Silicon установите mlx-whisper: "
                "pip install mlx-whisper"
            ) from exc
        print("[INFO] Устройство: Apple Silicon · MLX (GPU / unified memory)")
        print("[OK] MLX-модель готова")
        return model, cfg

    from faster_whisper import WhisperModel

    device, compute_type = detect_device()
    print(f"[INFO] Устройство: {device}, compute_type: {compute_type}")

    if device == "cuda":
        try:
            import torch
            print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
            vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"[INFO] Доступно VRAM: {vram:.1f} GB")
            # Автовыбор compute_type по VRAM
            if vram < cfg.get("vram_fp16_gb", 6) and compute_type == "float16":
                compute_type = "int8_float16"
                print(f"[INFO] Автопереключение на {compute_type} (мало VRAM)")
        except Exception:
            pass

    model = WhisperModel(
        str(cache_dir / "podlodka-ct2") if model_key == "whisper-podlodka" else cfg["size"],
        device=device,
        compute_type=compute_type,
        download_root=str(cache_dir),
        cpu_threads=4 if device == "cpu" else 0,
    )

    print("[OK] Модель загружена")
    return model, cfg


def get_audio_duration(audio_path: Path) -> float:
    """Получает длительность аудио в секундах через ffprobe."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "json",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=True,
            encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        info = json.loads(result.stdout)
        return float(info["format"]["duration"])
    except Exception:
        return 0.0


def transcribe_file(model, audio_path: Path, cfg: dict, language: str = None, prompt: str = ""):
    """Транскрибирует аудиофайл через faster-whisper."""
    duration_sec = get_audio_duration(audio_path)
    print(f"[INFO] Длительность аудио: {duration_sec:.1f} сек")

    print("[3/4] Транскрибация...")
    start = time.time()

    segments, info = model.transcribe(
        str(audio_path),
        language=language,
        vad_filter=True,  # Убираем тишину, снижаем галлюцинации
        vad_parameters=dict(min_silence_duration_ms=500),
        beam_size=5,
        word_timestamps=False,
        condition_on_previous_text=False,
        initial_prompt=prompt or None,
    )

    # Собираем сегменты (generator -> list)
    segments_list = list(segments)
    full_text = paragraphs(segments_list)
    if not full_text.strip():
        raise RuntimeError("Речь не распознана. Пустой результат не сохранён.")

    elapsed = time.time() - start
    print(f"[OK] Готово за {elapsed:.1f} сек")
    probability = getattr(info, "language_probability", None)
    if probability is None:
        print(f"[INFO] Язык: {info.language}")
    else:
        print(f"[INFO] Детектирован язык: {info.language} (вероятность: {probability:.2f})")

    return full_text.strip(), elapsed, segments_list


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


def transcribe_with_diarization(
    model, audio_path: Path, segments, temp_dir: Path, cfg: dict, language: str = None, prompt: str = ""
):
    """Транскрибирует аудио по спикер-сегментам (совместимость с текущей диаризацией)."""
    import soundfile as sf

    print(f"[3/4] Транскрибация по спикерам ({len(segments)} сегментов)...")
    results = []
    total_dur = 0.0
    empty_segments = 0

    for idx, (speaker, start, end) in enumerate(segments, 1):
        seg_len = end - start
        seg_path = temp_dir / f"seg_{idx:04d}.wav"

        # Вырезаем сегмент
        with sf.SoundFile(str(audio_path)) as f:
            sr = f.samplerate
            total_frames = len(f)
            start_sample = max(0, min(int(start * sr), total_frames))
            end_sample = max(start_sample, min(int(end * sr), total_frames))
            if start_sample >= total_frames:
                continue
            f.seek(start_sample)
            frames = end_sample - start_sample
            data = f.read(frames=frames, dtype="float32")
            sf.write(str(seg_path), data, sr)

        seg_start = time.time()
        segs, _ = model.transcribe(
            str(seg_path),
            language=language,
            vad_filter=True,
            beam_size=5,
            initial_prompt=prompt or None,
        )
        text = " ".join(s.text.strip() for s in segs)

        seg_dur = time.time() - seg_start
        total_dur += seg_dur
        results.append((speaker, start, end, text))

        if not text:
            empty_segments += 1
            print(f"  [{idx}/{len(segments)}] {speaker} ({start:.1f}s-{end:.1f}s): [ПУСТОЙ СЕГМЕНТ]")
        else:
            print(f"  [{idx}/{len(segments)}] {speaker} ({start:.1f}s-{end:.1f}s): {text[:60]}...")

        try:
            seg_path.unlink()
        except OSError:
            pass

    # Фильтруем и объединяем
    filtered = []
    for speaker, start, end, txt in results:
        txt = txt.strip()
        if not txt:
            continue
        if filtered and filtered[-1][0] == speaker:
            prev_speaker, prev_start, prev_end, prev_txt = filtered[-1]
            filtered[-1] = (prev_speaker, prev_start, end, prev_txt + " " + txt)
        else:
            filtered.append((speaker, start, end, txt))

    print(f"[INFO] После фильтрации: {len(filtered)} сегментов")

    lines = []
    for speaker, start, end, text in filtered:
        start_fmt = f"{int(start // 3600):02d}:{int((start % 3600) // 60):02d}:{int(start % 60):02d}"
        end_fmt = f"{int(end // 3600):02d}:{int((end % 3600) // 60):02d}:{int(end % 60):02d}"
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
        description="Локальная транскрибация через faster-whisper (рекомендуется для русского)"
    )
    parser.add_argument("input", help="Путь к аудио/видео файлу")
    parser.add_argument(
        "--model",
        "-m",
        default="whisper-large-v3",
        choices=list(MODELS.keys()),
        help="Модель для транскрибации (по умолчанию: whisper-large-v3)",
    )
    parser.add_argument(
        "--lang",
        "-l",
        default="ru",
        help="Язык (ru, en, auto)",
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
        help="Разделить транскрипцию по спикерам (диаризация через NeMo)",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        choices=[2, 3, 4, 5, 6],
        help="Точное количество спикеров",
    )
    parser.add_argument("--prompt", default="", help="Имена и термины для распознавания")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        print(f"ОШИБКА: Файл не найден: {input_path}")
        sys.exit(1)

    # Директории
    script_dir = Path(__file__).parent.resolve()
    output_dir = Path(args.output).resolve() if args.output else script_dir / "output"
    cache_dir = Path(args.cache).resolve() if args.cache else script_dir / "models"
    temp_context = tempfile.TemporaryDirectory(prefix="carpaccio_whisper_")
    temp_dir = Path(temp_context.name)

    base_name = input_path.stem

    # Шаг 1: Извлечь аудио
    temp_wav = temp_dir / f"{base_name}_16k.wav"
    audio_path = extract_audio(input_path, temp_wav)

    # Шаг 2: Загрузить модель
    model, cfg = load_model(args.model, cache_dir)

    language = None if args.lang == "auto" else args.lang

    if args.diarize:
        from diarizer import run_diarization

        print("[INFO] Режим диаризации включён")
        segments = run_diarization(audio_path, output_dir, cache_dir, num_speakers=args.num_speakers)

        audio_duration = get_audio_duration(audio_path)
        segments_duration = sum(end - start for _, start, end in segments)
        print(f"[INFO] Длительность аудио: {audio_duration:.1f} сек")
        print(f"[INFO] Покрытие диаризацией: {segments_duration/audio_duration*100:.1f}%")

        if not segments:
            print("[WARN] Диаризация не вернула сегментов, транскрибируем целиком")
            text, duration, _ = transcribe_file(model, audio_path, cfg, language, args.prompt)
            save_results(output_dir, base_name, text, duration, cfg, input_path)
        else:
            text, duration, seg_data = transcribe_with_diarization(
                model, audio_path, segments, temp_dir, cfg, language, args.prompt
            )
            save_diarized_results(output_dir, base_name, text, seg_data, duration, cfg, input_path)
    else:
        # Обычная транскрипция
        text, duration, _ = transcribe_file(model, audio_path, cfg, language, args.prompt)
        save_results(output_dir, base_name, text, duration, cfg, input_path)

    # Очистка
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
