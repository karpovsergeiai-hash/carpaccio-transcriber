#!/usr/bin/env python3
# api_transcribe.py — Облачная транскрибация через API (Groq, OpenAI, etc.)

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

# --- Конфигурация провайдеров ---
PROVIDERS = {
    "groq": {
        "name": "Groq (Whisper-large-v3)",
        "url": "https://api.groq.com/openai/v1/audio/transcriptions",
        "model": "whisper-large-v3",
        "env_key": "GROQ_API_KEY",
        "free_tier": True,
        "limits": "~20 requests/min, $20/month free",
        "max_chunk_min": 8,  # 25MB limit -> ~8 min of 16kHz mono WAV
    },
    "openai": {
        "name": "OpenAI (Whisper-1)",
        "url": "https://api.openai.com/v1/audio/transcriptions",
        "model": "whisper-1",
        "env_key": "OPENAI_API_KEY",
        "free_tier": False,
        "limits": "Платный, ~$0.006/min",
        "max_chunk_min": 8,
    },
    "deepgram": {
        "name": "Deepgram (Nova-2)",
        "url": "https://api.deepgram.com/v1/listen",
        "model": "nova-2",
        "env_key": "DEEPGRAM_API_KEY",
        "free_tier": True,
        "limits": "$200 credits для новых пользователей",
        "max_chunk_min": None,  # No practical limit
    },
    "assemblyai": {
        "name": "AssemblyAI",
        "url": "https://api.assemblyai.com/v2/transcript",
        "model": "best",
        "env_key": "ASSEMBLYAI_API_KEY",
        "free_tier": True,
        "limits": "50 часов бесплатно ( trial )",
        "max_chunk_min": None,  # Uploads entire file
    },
}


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
        )
        info = json.loads(result.stdout)
        return float(info["format"]["duration"])
    except Exception:
        return 0.0


def extract_audio(input_path: Path, output_wav: Path, sample_rate: int = 16000) -> Path:
    """Извлекает аудио из видео/аудио в WAV mono 16kHz через ffmpeg."""
    print(f"[API] Извлечение аудио: {input_path.name}")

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
            )
            info = json.loads(result.stdout)
            stream = info["streams"][0]
            if stream.get("sample_rate") == "16000" and stream.get("channels") == 1:
                print("[API] Файл уже в нужном формате, копируем...")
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
        subprocess.run(cmd, check=True, capture_output=True)
    except FileNotFoundError:
        print("ОШИБКА: ffmpeg не найден. Установите ffmpeg и добавьте в PATH.")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"ОШИБКА ffmpeg: {e.stderr.decode('utf-8', errors='ignore')}")
        sys.exit(1)

    print(f"[OK] Аудио сохранено: {output_wav}")
    return output_wav


def split_audio_chunks(audio_path: Path, temp_dir: Path, chunk_min: int = 8) -> list[Path]:
    """Разбивает аудио на чанки указанной длины (в минутах) через soundfile.

    Returns:
        Список путей к чанкам.
    """
    import soundfile as sf

    chunk_sec = chunk_min * 60
    chunks = []

    with sf.SoundFile(str(audio_path)) as f:
        sr = f.samplerate
        total_frames = f.frames
        chunk_frames = chunk_sec * sr
        num_chunks = (total_frames + chunk_frames - 1) // chunk_frames

        for i in range(num_chunks):
            start_frame = i * chunk_frames
            end_frame = min((i + 1) * chunk_frames, total_frames)
            f.seek(start_frame)
            data = f.read(frames=end_frame - start_frame, dtype="float32")

            chunk_path = temp_dir / f"chunk_{i:04d}.wav"
            sf.write(str(chunk_path), data, sr)
            chunks.append(chunk_path)
            dur = len(data) / sr
            print(f"  [Чанк {i+1}/{num_chunks}] {dur:.0f} сек -> {chunk_path.name}")

    return chunks


def get_api_key(provider: str) -> str:
    """Получает API ключ из переменных окружения."""
    cfg = PROVIDERS[provider]
    key = os.environ.get(cfg["env_key"], "").strip()
    if not key:
        raise ValueError(
            f"API ключ не найден. Установите переменную окружения {cfg['env_key']}\n"
            f"Или зарегистрируйтесь на сайте провайдера для получения ключа."
        )
    return key


def transcribe_groq(audio_path: Path, api_key: str, language: str = None) -> str:
    """Транскрибация через Groq API (Whisper-large-v3)."""
    url = PROVIDERS["groq"]["url"]

    with open(audio_path, "rb") as f:
        files = {"file": (audio_path.name, f, "audio/wav")}
        data = {"model": PROVIDERS["groq"]["model"]}
        if language:
            data["language"] = language

        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            files=files,
            data=data,
            timeout=120,
        )

    response.raise_for_status()
    result = response.json()
    return result.get("text", "").strip()


def transcribe_openai(audio_path: Path, api_key: str, language: str = None) -> str:
    """Транскрибация через OpenAI API."""
    url = PROVIDERS["openai"]["url"]

    with open(audio_path, "rb") as f:
        files = {"file": (audio_path.name, f, "audio/wav")}
        data = {"model": PROVIDERS["openai"]["model"]}
        if language:
            data["language"] = language

        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            files=files,
            data=data,
            timeout=120,
        )

    response.raise_for_status()
    result = response.json()
    return result.get("text", "").strip()


def transcribe_deepgram(audio_path: Path, api_key: str, language: str = "ru") -> str:
    """Транскрибация через Deepgram API."""
    url = PROVIDERS["deepgram"]["url"]
    params = {
        "model": PROVIDERS["deepgram"]["model"],
        "language": language or "ru",
        "punctuate": "true",
    }

    with open(audio_path, "rb") as f:
        response = requests.post(
            url,
            headers={
                "Authorization": f"Token {api_key}",
                "Content-Type": "audio/wav",
            },
            params=params,
            data=f,
            timeout=120,
        )

    response.raise_for_status()
    result = response.json()

    try:
        transcript = result["results"]["channels"][0]["alternatives"][0]["transcript"]
        return transcript.strip()
    except (KeyError, IndexError):
        return str(result)


def transcribe_assemblyai(audio_path: Path, api_key: str, language: str = "ru") -> str:
    """Транскрибация через AssemblyAI API."""
    upload_url = "https://api.assemblyai.com/v2/upload"
    transcript_url = PROVIDERS["assemblyai"]["url"]

    with open(audio_path, "rb") as f:
        upload_response = requests.post(
            upload_url,
            headers={"authorization": api_key},
            data=f,
            timeout=120,
        )
    upload_response.raise_for_status()
    audio_url = upload_response.json()["upload_url"]

    data = {
        "audio_url": audio_url,
        "language_code": language or "ru",
        "punctuate": True,
        "format_text": True,
    }

    response = requests.post(
        transcript_url,
        headers={
            "authorization": api_key,
            "content-type": "application/json",
        },
        json=data,
        timeout=60,
    )
    response.raise_for_status()
    transcript_id = response.json()["id"]

    poll_url = f"{transcript_url}/{transcript_id}"
    for _ in range(300):
        time.sleep(2)
        poll_response = requests.get(
            poll_url,
            headers={"authorization": api_key},
            timeout=30,
        )
        poll_response.raise_for_status()
        status = poll_response.json()["status"]

        if status == "completed":
            return poll_response.json().get("text", "").strip()
        elif status == "error":
            raise RuntimeError(f"AssemblyAI transcription error: {poll_response.json().get('error', 'Unknown')}")

    raise TimeoutError("AssemblyAI transcription timed out")


def transcribe_single(provider: str, audio_path: Path, api_key: str, language: str = None) -> str:
    """Транскрибирует один файл через выбранный провайдер."""
    if provider == "groq":
        return transcribe_groq(audio_path, api_key, language)
    elif provider == "openai":
        return transcribe_openai(audio_path, api_key, language)
    elif provider == "deepgram":
        return transcribe_deepgram(audio_path, api_key, language)
    elif provider == "assemblyai":
        return transcribe_assemblyai(audio_path, api_key, language)
    else:
        raise ValueError(f"Провайдер {provider} не реализован")


def transcribe_via_api(provider: str, audio_path: Path, language: str = None) -> tuple[str, float]:
    """Транскрибирует аудио через выбранный API провайдер.

    Автоматически разбивает на чанки для провайдеров с лимитом на размер файла.

    Returns:
        (text, elapsed_seconds)
    """
    if provider not in PROVIDERS:
        raise ValueError(f"Неизвестный провайдер: {provider}. Доступные: {', '.join(PROVIDERS.keys())}")

    api_key = get_api_key(provider)
    cfg = PROVIDERS[provider]
    chunk_min = cfg.get("max_chunk_min")

    duration_sec = get_audio_duration(audio_path)

    start = time.time()

    # Decide if chunking is needed
    if chunk_min is not None and duration_sec > chunk_min * 60:
        print(f"[API] Файл длинный ({duration_sec/60:.1f} мин), разбиваем на чанки по {chunk_min} мин...")
        temp_dir = Path(tempfile.gettempdir()) / "api_transcribe_chunks"
        temp_dir.mkdir(parents=True, exist_ok=True)

        chunks = split_audio_chunks(audio_path, temp_dir, chunk_min)
        texts = []

        for idx, chunk_path in enumerate(chunks, 1):
            print(f"[API] Транскрибация чанка {idx}/{len(chunks)}...")
            chunk_text = transcribe_single(provider, chunk_path, api_key, language)
            texts.append(chunk_text)
            print(f"  [{idx}/{len(chunks)}] {chunk_text[:80]}...")

            # Rate limiting for Groq (~20 req/min = 1 req/3 sec)
            if provider == "groq" and idx < len(chunks):
                time.sleep(3)

        # Cleanup chunks
        for chunk_path in chunks:
            try:
                chunk_path.unlink()
            except OSError:
                pass

        full_text = " ".join(texts)
    else:
        if chunk_min:
            print(f"[API] Файл короткий ({duration_sec/60:.1f} мин ≤ {chunk_min} мин), отправляем целиком")
        else:
            print(f"[API] Отправляем файл целиком ({duration_sec/60:.1f} мин)")
        full_text = transcribe_single(provider, audio_path, api_key, language)

    elapsed = time.time() - start
    return full_text, elapsed


def main():
    parser = argparse.ArgumentParser(description="Облачная транскрибация через API")
    parser.add_argument("input", help="Путь к аудио/видео файлу")
    parser.add_argument(
        "--provider",
        "-p",
        default="groq",
        choices=list(PROVIDERS.keys()),
        help="API провайдер (по умолчанию: groq)",
    )
    parser.add_argument(
        "--lang",
        "-l",
        default=None,
        help="Язык (ru, en, и т.д.)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Директория для результатов",
    )
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        print(f"ОШИБКА: Файл не найден: {input_path}")
        sys.exit(1)

    print(f"[API] Провайдер: {PROVIDERS[args.provider]['name']}")
    print(f"[API] Файл: {input_path.name}")

    # Extract audio to temp WAV
    script_dir = Path(__file__).parent.resolve()
    temp_dir = script_dir / "temp"
    temp_dir.mkdir(exist_ok=True)
    temp_wav = temp_dir / f"{input_path.stem}_16k.wav"
    audio_path = extract_audio(input_path, temp_wav)

    try:
        text, elapsed = transcribe_via_api(args.provider, audio_path, args.lang)

        # Сохранить результат
        output_dir = Path(args.output).resolve() if args.output else script_dir / "output"
        output_dir.mkdir(parents=True, exist_ok=True)

        base_name = input_path.stem
        txt_path = output_dir / f"{base_name}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(text)

        print(f"[OK] Готово за {elapsed:.1f} сек")
        print(f"[OK] TXT: {txt_path}")
        print("")
        print("=" * 50)
        print("РЕЗУЛЬТАТ:")
        print("-" * 50)
        print(text[:500] + ("..." if len(text) > 500 else ""))
        print("=" * 50)

    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
    finally:
        # Cleanup temp audio
        try:
            if temp_wav.exists():
                temp_wav.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    main()
