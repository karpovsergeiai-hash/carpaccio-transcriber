# diarizer.py — Speaker diarization через NVIDIA NeMo ClusteringDiarizer
import json
import os
import tempfile
import torch
from pathlib import Path
from omegaconf import OmegaConf


def _suppress_nemo_warnings():
    import logging
    import warnings

    logging.getLogger("nemo").setLevel(logging.WARNING)
    logging.getLogger("lhotse").setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", message=".*use_start_end_token.*")
    warnings.filterwarnings("ignore", message=".*pretokenize.*")
    warnings.filterwarnings("ignore", message=".*configuration keys are ignored.*")


def run_diarization(audio_path: Path, output_dir: Path, cache_dir: Path, num_speakers: int = None):
    """
    Запускает speaker diarization на аудиофайле.
    Возвращает список сегментов: [(speaker_id, start_sec, end_sec), ...]

    Args:
        num_speakers: Если задано, используется oracle_num_speakers с этим значением.
    """
    _suppress_nemo_warnings()
    from nemo.collections.asr.models import ClusteringDiarizer

    out_dir = output_dir / "diar_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "diar_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "audio_filepath": str(audio_path),
                "offset": 0,
                "duration": None,
                "label": "infer",
                "text": "-",
                "num_speakers": num_speakers,
                "rttm_filepath": None,
                "uem_filepath": None,
            },
            f,
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Полная конфигурация NeMo diarizer (все обязательные параметры)
    cfg = OmegaConf.create(
        {
            "device": device,
            "batch_size": 64,
            "num_workers": 0,
            "sample_rate": 16000,
            "verbose": True,
            "diarizer": {
                "manifest_filepath": str(manifest_path),
                "out_dir": str(out_dir),
                "oracle_vad": False,
                "collar": 0.25,
                "ignore_overlap": True,
                "vad": {
                    "model_path": "vad_marblenet",
                    "external_vad_manifest": False,
                    "parameters": {
                        "window_length_in_sec": 0.15,
                        "shift_length_in_sec": 0.01,
                        "smoothing": "median",
                        "overlap": 0.875,
                        "onset": 0.5,
                        "offset": 0.5,
                        "min_duration_on": 0.1,
                        "min_duration_off": 0.1,
                    },
                },
                "speaker_embeddings": {
                    "model_path": "titanet_large",
                    "parameters": {
                        "window_length_in_sec": 1.5,
                        "shift_length_in_sec": 0.75,
                        "multiscale_weights": None,
                        "save_embeddings": False,
                    },
                },
                "clustering": {
                    "parameters": {
                        "oracle_num_speakers": num_speakers is not None,
                        "max_num_speakers": num_speakers if num_speakers is not None else 8,
                        "threshold": 50,
                        "max_rp_threshold": 0.15,
                        "sparse_search_volume": 30,
                        "chunk_cluster_count": None,
                        "embeddings_per_chunk": None,
                        "enhance_count_threshold": 10,
                    }
                },
            },
        }
    )

    # Кэш для предобученных моделей diarization
    os.environ["NEMO_MODEL_CACHE"] = str(cache_dir)

    if num_speakers is not None:
        print(f"[Diar] Устройство: {device}, спикеров (задано): {num_speakers}")
    else:
        print(f"[Diar] Устройство: {device}, спикеров: автоопределение")

    diarizer = ClusteringDiarizer(cfg=cfg)
    try:
        diarizer.diarize()
    except ValueError as e:
        if "silence" in str(e).lower() or "aborting" in str(e).lower():
            print("[Diar] Речь не обнаружена (возможно, файл без голоса)")
            return []
        raise

    # Читаем RTTM результат
    rttm_files = list(out_dir.glob("*.rttm"))
    if not rttm_files:
        # Попробуем pred_rttms
        pred_dir = out_dir / "pred_rttms"
        if pred_dir.exists():
            rttm_files = list(pred_dir.glob("*.rttm"))

    segments = []
    if rttm_files:
        with open(rttm_files[0], "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split()
                # RTTM: SPEAKER file_id channel start duration <NA> <NA> speaker_id <NA> ...
                # file_id может содержать пробелы, поэтому парсим с конца
                if len(parts) >= 8 and parts[0] == "SPEAKER":
                    # Ищем speaker_id: он идёт после двух <NA> с конца (или после последних полей)
                    # Формат: ... <NA> <NA> speaker_id <NA> [<NA>]
                    # Ищем индексы <NA>
                    na_indices = [i for i, p in enumerate(parts) if p == "<NA>"]
                    if len(na_indices) >= 3:
                        speaker_idx = na_indices[-3] + 1
                        if speaker_idx < len(parts) and parts[speaker_idx] != "<NA>":
                            speaker = parts[speaker_idx]
                        else:
                            continue
                    else:
                        continue
                    # start и duration — это 2 и 3 поля с конца до <NA> блока
                    # channel — одно поле перед start
                    # Надёжнее: start = parts[-7], duration = parts[-6] (относительно конца)
                    try:
                        start = float(parts[-7])
                        duration = float(parts[-6])
                    except (ValueError, IndexError):
                        # Fallback: если формат другой
                        if len(parts) >= 5:
                            start = float(parts[-5])
                            duration = float(parts[-4])
                        else:
                            continue
                    segments.append((speaker, start, start + duration))

    # Объединяем последовательные сегменты одного спикера
    # (с допуском на паузу до 2.5 секунд между сегментами)
    max_gap = 2.5
    merged = []
    for spk, start, end in segments:
        if merged and merged[-1][0] == spk and (start - merged[-1][2]) <= max_gap:
            merged[-1] = (spk, merged[-1][1], end)
        else:
            merged.append((spk, start, end))

    # Фильтруем слишком короткие сегменты (< 0.5 сек)
    min_seg_len = 0.5
    before_filter = len(merged)
    merged = [(spk, start, end) for spk, start, end in merged if (end - start) >= min_seg_len]
    dropped_short = before_filter - len(merged)

    total_diarized = sum(end - start for _, start, end in merged)

    # Cleanup temp files
    try:
        manifest_path.unlink(missing_ok=True)
    except OSError:
        pass
    try:
        import shutil
        shutil.rmtree(out_dir, ignore_errors=True)
    except Exception:
        pass

    print(
        f"[Diar] Найдено спикеров: {len({s[0] for s in merged})}, сегментов: {len(merged)}"
    )
    if dropped_short > 0:
        print(f"[Diar] Отфильтровано коротких сегментов (<{min_seg_len}s): {dropped_short}")
    print(f"[Diar] Суммарная длительность сегментов: {total_diarized:.1f} сек")
    return merged
