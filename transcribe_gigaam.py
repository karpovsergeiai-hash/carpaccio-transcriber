#!/usr/bin/env python3
"""Локальная транскрибация русской речи через GigaAM v3."""

import argparse
import os
import json
import subprocess
import sys
import tempfile
import time
import functools
from pathlib import Path
from transcriber_runtime import configure, result_file, stop_process_tree, paragraphs
configure()

import numpy as np


MODELS = {
    "gigaam-v3-e2e-rnnt": {
        "name": "v3_e2e_rnnt",
        "desc": "GigaAM v3 E2E RNNT — русский, пунктуация и нормализация",
    },
}


def extract_audio(input_path: Path, output_wav: Path) -> Path:
    """Приводит любое поддерживаемое аудио/видео к WAV mono 16 kHz."""
    print(f"[1/4] Извлечение аудио: {input_path.name}")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(output_wav),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except FileNotFoundError:
        raise RuntimeError("ffmpeg не найден. Запустите setup.ps1 или добавьте ffmpeg в PATH.")
    except subprocess.CalledProcessError as exc:
        details = exc.stderr.decode("utf-8", errors="ignore")[-1000:]
        raise RuntimeError(f"ffmpeg не смог прочитать файл: {details}")
    print("[OK] Аудио подготовлено")
    return output_wav


def get_duration(audio_path: Path) -> float:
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
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return float(json.loads(result.stdout)["format"]["duration"])
    except Exception:
        return 0.0


def _result_text(result) -> str:
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict):
        return str(result.get("text") or result.get("transcription") or "").strip()
    return str(getattr(result, "text", "")).strip()


def _segments_text(result) -> str:
    segments = getattr(result, "segments", result)
    texts = []
    for segment in segments:
        texts.append(_result_text(segment))
    return " ".join(text for text in texts if text).strip()


def speech_chunks(audio, sample_rate):
    """Local Silero VAD; no gated HF model or torchcodec decoder needed."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    spans = get_speech_timestamps(
        audio, VadOptions(min_silence_duration_ms=400, speech_pad_ms=250,
                          max_speech_duration_s=22), sampling_rate=sample_rate,
    )
    # Merge short utterances while retaining pauses and context, never exceeding 24 s.
    merged = []
    for span in spans:
        if merged and span["end"] - merged[-1]["start"] <= 24 * sample_rate:
            merged[-1]["end"] = span["end"]
        else:
            merged.append(dict(span))
    return merged


def transcribe(model, audio_path: Path, duration: float, temp_dir: Path) -> str:
    import soundfile as sf
    print("[3/4] Транскрибация: локальное определение речи Silero VAD...")
    started = time.time()
    audio, sr = sf.read(str(audio_path), dtype="float32")
    if sr != 16000 or audio.ndim != 1:
        raise ValueError("Ожидалось моноаудио 16 кГц")
    spans = speech_chunks(audio, sr)
    if not spans:
        raise RuntimeError("Речь не обнаружена. Проверьте аудиофайл.")
    texts = []
    chunk_path = temp_dir / "speech.wav"
    for index, span in enumerate(spans, 1):
        sf.write(str(chunk_path), audio[span["start"]:span["end"]], sr, subtype="PCM_16")
        text = _result_text(model.transcribe(str(chunk_path)))
        if text:
            texts.append(text)
        print(f"[INFO] Сегмент {index}/{len(spans)} "
              f"[{span['start']/sr:.1f}–{span['end']/sr:.1f} сек]")
    if not texts:
        raise RuntimeError("Модель не распознала текст. Результат не сохранён.")
    print(f"[OK] Готово за {time.time() - started:.1f} сек")
    return "\n\n".join(texts)


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def load_model(model_key: str, cache_dir: Path, device=None):
    try:
        import gigaam
    except ImportError as exc:
        raise RuntimeError(
            "GigaAM не установлена. Выполните: pip install -r requirements.txt"
        ) from exc

    # GigaAM invokes ffmpeg for every chunk; suppress console windows on Windows.
    import gigaam.preprocess
    gigaam.preprocess.run = functools.partial(
        subprocess.run, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
    )
    config = MODELS[model_key]
    device = device or ("cuda" if _cuda_available() else "cpu")
    if device == "cpu":
        import torch
        torch.set_num_threads(min(6, max(1, (os.cpu_count() or 2) // 2)))
    model_cache = cache_dir / "gigaam"
    model_cache.mkdir(parents=True, exist_ok=True)
    print(f"[2/4] Загрузка модели: {config['desc']}")
    print(f"[INFO] Устройство: {device}; кэш: {model_cache}")
    def initialize():
        return gigaam.load_model(
            config["name"], device=device, fp16_encoder=device == "cuda",
            use_flash=False, download_root=str(model_cache),
        )

    if sys.platform == "win32" and not str(model_cache.resolve()).isascii():
        # SentencePiece's native Windows file loader fails on Cyrillic paths.
        # Read through pathlib and give the tokenizer the identical model bytes.
        import gigaam.decoding
        from sentencepiece import SentencePieceProcessor

        class UnicodeProcessor(SentencePieceProcessor):
            def load(self, path):
                return self.LoadFromSerializedProto(Path(path).read_bytes())

        original = gigaam.decoding.SentencePieceProcessor
        gigaam.decoding.SentencePieceProcessor = UnicodeProcessor
        try:
            return initialize()
        finally:
            gigaam.decoding.SentencePieceProcessor = original
    return initialize()


def recognize(model_key, cache_dir, audio_path, duration, temp_dir):
    def run(device):
        model = load_model(model_key, cache_dir, device)
        return transcribe(model, audio_path, duration, temp_dir)

    if _cuda_available():
        try:
            return run("cuda")
        except (RuntimeError, OSError) as exc:
            if not any(term in str(exc).lower() for term in
                       ("cuda", "cudnn", "cublas", "nvidia", "device-side", "out of memory")):
                raise
            print(f"[WARN] Ошибка видеокарты: {exc}. Повтор на CPU.", flush=True)
    return run("cpu")


def save_result(output_dir: Path, base_name: str, text: str) -> Path:
    print("[4/4] Сохранение результата...")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{base_name}.txt"
    output_path.write_text(text.strip() + "\n", encoding="utf-8")
    print(f"[OK] TXT: {output_path}")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Русская транскрибация через GigaAM v3")
    parser.add_argument("input", help="Путь к аудио/видео файлу")
    parser.add_argument(
        "--model",
        default="gigaam-v3-e2e-rnnt",
        choices=list(MODELS),
    )
    parser.add_argument("--output", default=None, help="Папка результатов")
    parser.add_argument("--cache", default=None, help="Папка кэша моделей")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        print(f"ОШИБКА: файл не найден: {input_path}")
        return 2

    script_dir = Path(__file__).parent.resolve()
    output_dir = Path(args.output).resolve() if args.output else script_dir / "output"
    cache_dir = Path(args.cache).resolve() if args.cache else script_dir / "models"

    try:
        with tempfile.TemporaryDirectory(prefix="carpaccio_gigaam_") as temp_name:
            temp_dir = Path(temp_name)
            audio_path = extract_audio(input_path, temp_dir / "audio_16k.wav")
            duration = get_duration(audio_path)
            print(f"[INFO] Длительность: {duration:.1f} сек")
            text = recognize(args.model, cache_dir, audio_path, duration, temp_dir)
            save_result(output_dir, input_path.stem, text)
        return 0
    except Exception as exc:
        print(f"ОШИБКА: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
