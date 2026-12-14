#!/usr/bin/env python3
# gui.py — Modern GUI for Local Transcriber
# Design: Dark Obsidian (frontend-design skill inspired)
# Run: .venv\Scripts\python.exe gui.py

import os
import sys
import subprocess
import threading
import queue
import tempfile
import importlib.util
import traceback
import json
import webbrowser
import multiprocessing
import platform
from pathlib import Path
from transcriber_runtime import configure, create_run_folder, publish_transcript, stop_process_tree, check_model_ready
configure()
from datetime import datetime

# --- FFmpeg PATH setup ---
SCRIPT_DIR = Path(__file__).parent.resolve()
FFMPEG_DIRS = list((SCRIPT_DIR / "bin").rglob("ffmpeg.exe"))
if FFMPEG_DIRS:
    os.environ["PATH"] = (
        str(FFMPEG_DIRS[0].parent) + os.pathsep + os.environ.get("PATH", "")
    )

# --- Imports ---
import customtkinter as ctk
from customtkinter import (
    CTk,
    CTkFrame,
    CTkLabel,
    CTkButton,
    CTkOptionMenu,
    CTkCheckBox,
    CTkProgressBar,
    CTkTextbox,
    CTkEntry,
    CTkSegmentedButton,
    CTkScrollableFrame,
)
import tkinter as tk
from tkinter import filedialog, messagebox

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD

    HAS_DND = True
except Exception:
    HAS_DND = False


# --- Configuration ---
def _get_default_output_dir() -> Path:
    """Returns a writable output directory. Falls back to Desktop/Transcriptions if C:/ fails."""
    candidates = [
        *([Path("C:/Transcriptions")] if sys.platform == "win32" else []),
        Path.home() / "Desktop" / "Transcriptions",
        Path(os.environ.get("LOCALAPPDATA", Path.home()))
        / "CarpaccioTranscriber"
        / "Transcriptions",
    ]
    for p in candidates:
        try:
            p.mkdir(parents=True, exist_ok=True)
            # Test write
            with tempfile.TemporaryFile(dir=p):
                pass
            return p
        except Exception:
            continue
    return candidates[-1]


OUTPUT_DIR = _get_default_output_dir()

MODELS = {
    "Whisper Large V3 · Русская Podlodka": "whisper-podlodka",
    # GigaAM — специализированная русская модель с пунктуацией и нормализацией
    "GigaAM v3 E2E RNNT (RU, рекомендуется)": "gigaam-v3-e2e-rnnt",
    # WhisperX — транскрипция + диаризация (рекомендуется для интервью/совещаний)
    "WhisperX Large V3 (RU/EN + спикеры)": "whisperx-large-v3",
    "WhisperX Large V3 Turbo (RU/EN + спикеры)": "whisperx-large-v3-turbo",
    # Whisper — только транскрипция
    "Whisper Large V3 (RU/EN, best accuracy)": "whisper-large-v3",
    "Whisper Large V3 Turbo (RU/EN, fast)": "whisper-large-v3-turbo",
    # NeMo — сохранены для совместимости
}

HAS_NEMO = importlib.util.find_spec("nemo") is not None
if importlib.util.find_spec("whisperx") is None:
    MODELS = {label: key for label, key in MODELS.items() if not key.startswith("whisperx-")}
if not (SCRIPT_DIR / "models/podlodka-ct2/model.bin").is_file():
    MODELS = {label: key for label, key in MODELS.items() if key != "whisper-podlodka"}

MODEL_DETAILS = {
    "whisper-podlodka": "Русский Whisper для длинных разговоров · локально · FP16",
    "gigaam-v3-e2e-rnnt": "Русская речь · пунктуация и числа · компактнее Whisper · без спикеров",
    "whisperx-large-v3": "Максимальная точность + разделение по спикерам · нужен HF-токен",
    "whisperx-large-v3-turbo": "Быстрее Large V3 + разделение по спикерам · нужен HF-токен",
    "whisper-large-v3": "Максимальная точность для разных языков · около 6 ГБ VRAM",
    "whisper-large-v3-turbo": "Лучший баланс скорости и качества · около 4 ГБ VRAM",
}

API_PROVIDERS = {
    "Groq (Whisper Large V3)": "groq",
    "OpenAI (Whisper-1)": "openai",
    "Deepgram (Nova-2)": "deepgram",
    "AssemblyAI": "assemblyai",
}

# --- Theme: Dark Obsidian ---
THEME = {
    "bg": "#0c0c0e",
    "surface": "#16161a",
    "surface_hover": "#1e1e24",
    "border": "#2a2a32",
    "accent": "#c9a96e",
    "accent_hover": "#ddb97a",
    "text": "#e6e4e1",
    "muted": "#8a8884",
    "success": "#6dbfa6",
    "error": "#d96c6c",
    "info": "#7aa2d6",
    "drop_border": "#3a3a44",
    "drop_border_active": "#c9a96e",
    "drop_bg": "#121216",
    "drop_bg_active": "#1a1814",
}

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")


class TranscriberApp(CTk):
    def __init__(self):
        super().__init__()
        self._closing = False
        self._process = None
        self._process_lock = threading.Lock()
        self._events = queue.Queue()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(50, self._drain_events)
        try:
            self.title("Carpaccio Transcriber — Local AI Speech-to-Text")
            # Fit the usable desktop, accounting for Windows DPI and taskbar.
            scale = self._get_window_scaling()
            available_w, available_h = self.winfo_screenwidth(), self.winfo_screenheight()
            if sys.platform == "win32":
                import ctypes
                from ctypes import wintypes
                rect = wintypes.RECT()
                if ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(rect), 0):
                    available_w, available_h = rect.right - rect.left, rect.bottom - rect.top
            window_width = min(880, int((available_w - 48) / scale))
            window_height = min(1080, int((available_h - 64) / scale))
            self.geometry(f"{window_width}x{window_height}")
            self.minsize(min(620, window_width), min(520, window_height))
            self.configure(fg_color=THEME["bg"])

            self.current_file: Path | None = None
            self.processing = False
            self.file_queue = []
            self.queue_results = []
            self._batch_active = False
            self._batch_stop = False
            self._batch_index = 0
            self._batch_settings = None
            self._timer_id = None
            self.duration_sec = 0.0
            self.has_dnd = False
            self.start_time = None
            self.audio_info = None
            self.last_output_path: Path | None = None

            if HAS_DND:
                try:
                    TkinterDnD._require(self)
                    self.has_dnd = True
                except Exception:
                    pass

            self._build_ui()
            threading.Thread(target=self._detect_device_async, daemon=True).start()
            self.bind("<Control-o>", lambda _event: self._browse_file())
            self.bind("<Command-o>", lambda _event: self._browse_file())

            # Window + taskbar icon
            icon_path = SCRIPT_DIR / "assets" / "icon-v2.ico"
            icon_png_path = SCRIPT_DIR / "assets" / "icon.png"
            if icon_png_path.exists():
                try:
                    self._icon_image = tk.PhotoImage(file=str(icon_png_path))
                    self.iconphoto(True, self._icon_image)
                except Exception:
                    pass
            if icon_path.exists():
                try:
                    import ctypes

                    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                        "carpaccio.transcriber.app"
                    )
                    self.wm_iconbitmap(str(icon_path))
                except Exception:
                    pass
        except Exception:
            self.destroy()
            raise

    def _post(self, delay, callback):
        if not self._closing:
            self._events.put(callback)

    def _drain_events(self):
        if self._closing:
            return
        for _ in range(200):
            try:
                callback = self._events.get_nowait()
            except queue.Empty:
                break
            try:
                callback()
            except Exception:
                self.report_callback_exception(*sys.exc_info())
        self.after(50, self._drain_events)

    def _detect_device_async(self):
        device = self._detect_device()
        self._post(0, lambda: self.device_label.configure(text=f"Устройство: {device}"))
        self._post(0, lambda: self.status_device.configure(text=f"🖥  {device}"))

    def _on_close(self):
        self._closing = True
        self.processing = False
        try:
            with self._process_lock:
                stop_process_tree(self._process)
        finally:
            self.destroy()

    def _build_ui(self):
        # Нижняя строка всегда остаётся видимой, а длинная форма выше прокручивается.
        device = "Определение устройства…"
        footer_frame = CTkFrame(self, fg_color=THEME["surface"], corner_radius=0)
        footer_frame.pack(side="bottom", fill="x")

        self.device_label = CTkLabel(
            footer_frame,
            text=f"Устройство: {device}",
            font=("Consolas", 9),
            text_color=THEME["muted"],
        )
        self.device_label.pack(side="left", padx=18, pady=8)

        version_label = CTkLabel(
            footer_frame,
            text="v1.6 · Очередь файлов",
            font=("Consolas", 9),
            text_color=THEME["muted"],
        )
        version_label.pack(side="right", padx=18, pady=8)

        self.bottom_bar = CTkFrame(self, fg_color=THEME["surface"], corner_radius=0)
        self.bottom_bar.pack(side="bottom", fill="x")

        self.content = CTkScrollableFrame(
            self,
            fg_color=THEME["bg"],
            corner_radius=0,
            scrollbar_button_color=THEME["border"],
            scrollbar_button_hover_color=THEME["accent"],
        )
        self.content.pack(side="top", fill="both", expand=True)

        # ========== HEADER ==========
        header_frame = CTkFrame(self.content, fg_color="transparent")
        header_frame.pack(fill="x", padx=24, pady=(16, 4))

        title = CTkLabel(
            header_frame,
            text="Carpaccio  /  Transcriber",
            font=("Segoe UI", 24, "bold"),
            text_color=THEME["accent"],
        )
        title.pack(anchor="w")

        subtitle = CTkLabel(
            header_frame,
            text="Аудио в текст · все результаты очереди сохраняются в одной папке",
            font=("Segoe UI", 12),
            text_color=THEME["muted"],
        )
        subtitle.pack(anchor="w", pady=(2, 0))

        # Separator
        sep = CTkFrame(self.content, height=1, fg_color=THEME["border"])
        sep.pack(fill="x", padx=24, pady=10)

        # ========== DROP ZONE ==========
        self.drop_frame = CTkFrame(
            self.content,
            fg_color=THEME["drop_bg"],
            border_width=2,
            border_color=THEME["drop_border"],
            corner_radius=16,
        )
        self.drop_frame.pack(fill="x", padx=24, pady=8, ipady=6)
        self.drop_frame.bind("<Enter>", lambda e: self._drop_hover(True))
        self.drop_frame.bind("<Leave>", lambda e: self._drop_hover(False))
        self.drop_frame.bind("<Button-1>", lambda e: self._browse_file())

        self.drop_icon = CTkLabel(
            self.drop_frame,
            text="↓",
            font=("Segoe UI", 36),
            text_color=THEME["muted"],
        )
        self.drop_icon.pack(pady=(10, 5))
        self.drop_icon.bind("<Button-1>", lambda e: self._browse_file())

        self.drop_title = CTkLabel(
            self.drop_frame,
            text="Перетащите аудио или видео — или нажмите, чтобы выбрать",
            font=("Segoe UI", 14, "bold"),
            text_color=THEME["muted"],
        )
        self.drop_title.pack()
        self.drop_title.bind("<Button-1>", lambda e: self._browse_file())

        self.drop_sub = CTkLabel(
            self.drop_frame,
            text="MP4 · MKV · AVI · MOV · MP3 · WAV · FLAC · M4A · OGG",
            font=("Consolas", 10),
            text_color=THEME["muted"],
        )
        self.drop_sub.pack(pady=(4, 0))
        self.drop_sub.bind("<Button-1>", lambda e: self._browse_file())

        if self.has_dnd:
            self.drop_frame.drop_target_register(DND_FILES)
            self.drop_frame.dnd_bind("<<Drop>>", self._on_drop)
            self.drop_frame.dnd_bind("<<DropEnter>>", lambda e: self._drop_hover(True))
            self.drop_frame.dnd_bind("<<DropLeave>>", lambda e: self._drop_hover(False))

        queue_header = CTkFrame(self.content, fg_color="transparent")
        queue_header.pack(fill="x", padx=24, pady=(0, 4))
        self.queue_label = CTkLabel(queue_header, text="Очередь пуста", text_color=THEME["muted"])
        self.queue_label.pack(side="left")
        CTkButton(queue_header, text="Добавить файлы", width=120, height=28,
                  command=self._browse_file).pack(side="right", padx=(8, 0))
        CTkButton(queue_header, text="Очистить", width=90, height=28,
                  fg_color=THEME["surface"], command=self._clear_queue).pack(side="right")
        self.queue_box = CTkTextbox(self.content, height=76, font=("Segoe UI", 11),
                                    fg_color=THEME["surface"], wrap="none")
        self.queue_box.pack(fill="x", padx=24, pady=(0, 4))
        self.queue_box.configure(state="disabled")
        self.queue_box._textbox.bind("<Double-Button-1>", self._open_queue_result)

        # ========== FILE INFO ==========
        self.file_info_frame = CTkFrame(self.content, fg_color="transparent")
        # packed dynamically

        self.file_name_label = CTkLabel(
            self.file_info_frame,
            text="",
            font=("Segoe UI", 11, "bold"),
            text_color=THEME["text"],
        )
        self.file_name_label.pack(side="left")

        self.file_meta_label = CTkLabel(
            self.file_info_frame,
            text="",
            font=("Consolas", 10),
            text_color=THEME["muted"],
        )
        self.file_meta_label.pack(side="left", padx=(10, 0))

        # ========== SETTINGS ==========
        settings_frame = CTkFrame(self.content, fg_color="transparent")
        settings_frame.pack(fill="x", padx=24, pady=(10, 8))

        # --- Mode selector (Local / API) — FIRST ---
        mode_label = CTkLabel(
            settings_frame,
            text="Режим транскрибации",
            font=("Segoe UI", 11, "bold"),
            text_color=THEME["text"],
        )
        mode_label.pack(anchor="w")

        self.mode_var = ctk.StringVar(value="Локально (GPU/CPU)")
        self.mode_menu = CTkOptionMenu(
            settings_frame,
            values=["Локально (GPU/CPU)", "API (облако)"],
            variable=self.mode_var,
            font=("Segoe UI", 11),
            dropdown_font=("Segoe UI", 11),
            fg_color=THEME["surface"],
            button_color=THEME["accent"],
            button_hover_color=THEME["accent_hover"],
            text_color=THEME["text"],
            dropdown_text_color=THEME["text"],
            dropdown_fg_color=THEME["surface"],
            dropdown_hover_color=THEME["surface_hover"],
            corner_radius=8,
            width=400,
            command=self._on_mode_changed,
        )
        self.mode_menu.pack(anchor="w", pady=(5, 15))

        # --- Local settings frame (model + diarize) ---
        self.local_frame = CTkFrame(settings_frame, fg_color="transparent")
        self.local_frame.pack(fill="x", pady=(0, 0))

        model_label = CTkLabel(
            self.local_frame,
            text="Модель",
            font=("Segoe UI", 11, "bold"),
            text_color=THEME["text"],
        )
        model_label.pack(anchor="w")

        # Основная локальная модель; сохранённый выбор пользователя можно изменить вручную.
        default_model = "GigaAM v3 E2E RNNT (RU, рекомендуется)"
        if default_model not in MODELS:
            default_model = list(MODELS.keys())[0]
        self.model_var = ctk.StringVar(value=default_model)
        self.model_menu = CTkOptionMenu(
            self.local_frame,
            values=list(MODELS.keys()),
            variable=self.model_var,
            font=("Segoe UI", 11),
            dropdown_font=("Segoe UI", 11),
            fg_color=THEME["surface"],
            button_color=THEME["accent"],
            button_hover_color=THEME["accent_hover"],
            text_color=THEME["text"],
            dropdown_text_color=THEME["text"],
            dropdown_fg_color=THEME["surface"],
            dropdown_hover_color=THEME["surface_hover"],
            corner_radius=8,
            width=400,
            command=self._on_model_changed,
        )
        self.model_menu.pack(anchor="w", pady=(5, 5))

        self.model_hint = CTkLabel(
            self.local_frame,
            text="",
            font=("Segoe UI", 10),
            text_color=THEME["muted"],
            wraplength=760,
            justify="left",
        )
        self.model_hint.pack(anchor="w", pady=(0, 15))
        self.prompt_frame = CTkFrame(self.local_frame, fg_color="transparent")
        self.prompt_frame.pack(fill="x", pady=(0, 12))
        CTkLabel(self.prompt_frame, text="Имена и термины (необязательно)",
                 text_color=THEME["muted"]).pack(anchor="w")
        self.prompt_entry = CTkEntry(self.prompt_frame, width=600,
                                    placeholder_text="Например: названия компаний и технические термины")
        self.prompt_entry.pack(fill="x")
        self.prompt_entry.bind("<FocusOut>", lambda _event: self._save_config())

        self.diarize_var = ctk.BooleanVar(value=False)
        self.diarize_check = CTkCheckBox(
            self.local_frame,
            text=" Разделить по спикерам (диаризация)  —  медленнее, ~+2–5 мин",
            variable=self.diarize_var,
            font=("Segoe UI", 11),
            text_color=THEME["text"],
            fg_color=THEME["accent"],
            hover_color=THEME["accent_hover"],
            border_color=THEME["border"],
            corner_radius=4,
            command=self._on_diarization_changed,
        )
        self.diarize_check.pack(anchor="w")

        # Speaker count selector (only relevant when diarization is on)
        self.speakers_frame = CTkFrame(self.local_frame, fg_color="transparent")
        self.speakers_frame.pack(anchor="w", pady=(10, 0))

        speakers_label = CTkLabel(
            self.speakers_frame,
            text="Количество спикеров",
            font=("Segoe UI", 11, "bold"),
            text_color=THEME["text"],
        )
        speakers_label.pack(anchor="w")

        self.speakers_var = ctk.StringVar(value="Автоопределение")
        self.speakers_menu = CTkOptionMenu(
            self.speakers_frame,
            values=["Автоопределение", "2", "3", "4", "5", "6"],
            variable=self.speakers_var,
            font=("Segoe UI", 11),
            dropdown_font=("Segoe UI", 11),
            fg_color=THEME["surface"],
            button_color=THEME["accent"],
            button_hover_color=THEME["accent_hover"],
            text_color=THEME["text"],
            dropdown_text_color=THEME["text"],
            dropdown_fg_color=THEME["surface"],
            dropdown_hover_color=THEME["surface_hover"],
            corner_radius=8,
            width=200,
        )
        self.speakers_menu.pack(anchor="w", pady=(5, 0))

        # HF Token for WhisperX diarization
        self.hf_token_frame = CTkFrame(self.local_frame, fg_color="transparent")
        self.hf_token_frame.pack(anchor="w", pady=(12, 0))

        hf_token_label = CTkLabel(
            self.hf_token_frame,
            text="HuggingFace токен (для WhisperX диаризации)",
            font=("Segoe UI", 11, "bold"),
            text_color=THEME["text"],
        )
        hf_token_label.pack(anchor="w")

        hf_token_row = CTkFrame(self.hf_token_frame, fg_color="transparent")
        hf_token_row.pack(anchor="w", pady=(5, 0))

        self.hf_token_entry = CTkEntry(
            hf_token_row,
            font=("Consolas", 10),
            fg_color=THEME["surface"],
            text_color=THEME["text"],
            border_color=THEME["border"],
            corner_radius=8,
            width=320,
            show="*",
            placeholder_text="hf_xxxxxxxxxxxxxxxxxxxxxxxx",
        )
        self.hf_token_entry.pack(side="left")

        self.hf_token_save_btn = CTkButton(
            hf_token_row,
            text="💾 Сохранить",
            font=("Segoe UI", 10),
            fg_color=THEME["surface"],
            hover_color=THEME["surface_hover"],
            text_color=THEME["accent"],
            border_color=THEME["border"],
            border_width=1,
            corner_radius=6,
            width=90,
            height=28,
            command=self._save_hf_token,
        )
        self.hf_token_save_btn.pack(side="left", padx=(8, 0))

        self.hf_token_hint = CTkLabel(
            self.hf_token_frame,
            text="💡 Получить токен →",
            font=("Segoe UI", 10, "underline"),
            text_color=THEME["info"],
            cursor="hand2",
        )
        self.hf_token_hint.pack(anchor="w", pady=(4, 0))
        self.hf_token_hint.bind("<Button-1>", lambda e: webbrowser.open("https://huggingface.co/settings/tokens", new=2))

        # --- API Settings (hidden by default) ---
        self.api_frame = CTkFrame(settings_frame, fg_color="transparent")
        # Not packed initially — shown only in API mode

        api_provider_label = CTkLabel(
            self.api_frame,
            text="Облачный сервис получит аудио. Возможна оплата по его тарифам.",
            font=("Segoe UI", 11, "bold"),
            text_color=THEME["text"],
        )
        api_provider_label.pack(anchor="w")

        self.api_provider_var = ctk.StringVar(value=list(API_PROVIDERS.keys())[0])
        self.api_provider_menu = CTkOptionMenu(
            self.api_frame,
            values=list(API_PROVIDERS.keys()),
            variable=self.api_provider_var,
            font=("Segoe UI", 11),
            dropdown_font=("Segoe UI", 11),
            fg_color=THEME["surface"],
            button_color=THEME["accent"],
            button_hover_color=THEME["accent_hover"],
            text_color=THEME["text"],
            dropdown_text_color=THEME["text"],
            dropdown_fg_color=THEME["surface"],
            dropdown_hover_color=THEME["surface_hover"],
            corner_radius=8,
            width=400,
            command=self._on_api_provider_changed,
        )
        self.api_provider_menu.pack(anchor="w", pady=(5, 10))

        api_key_label = CTkLabel(
            self.api_frame,
            text="API Ключ",
            font=("Segoe UI", 11, "bold"),
            text_color=THEME["text"],
        )
        api_key_label.pack(anchor="w")

        api_key_row = CTkFrame(self.api_frame, fg_color="transparent")
        api_key_row.pack(anchor="w", pady=(5, 5))

        self.api_key_entry = CTkEntry(
            api_key_row,
            font=("Consolas", 11),
            fg_color=THEME["surface"],
            text_color=THEME["text"],
            border_color=THEME["border"],
            corner_radius=8,
            width=320,
            show="*",
            placeholder_text="Вставьте API ключ сюда...",
        )
        self.api_key_entry.pack(side="left")
        self.api_key_entry.bind("<KeyRelease>", lambda e: self._on_api_key_changed())

        self.api_key_save_btn = CTkButton(
            api_key_row,
            text="💾 Сохранить",
            font=("Segoe UI", 10),
            fg_color=THEME["surface"],
            hover_color=THEME["surface_hover"],
            text_color=THEME["accent"],
            border_color=THEME["border"],
            border_width=1,
            corner_radius=6,
            width=90,
            height=28,
            command=self._save_api_key,
        )
        self.api_key_save_btn.pack(side="left", padx=(8, 0))

        self.api_key_status = CTkLabel(
            api_key_row,
            text="",
            font=("Segoe UI", 10),
            text_color=THEME["success"],
        )
        self.api_key_status.pack(side="left", padx=(8, 0))

        self.api_hint_label = CTkLabel(
            self.api_frame,
            text="💡 Получить ключ →",
            font=("Segoe UI", 10, "underline"),
            text_color=THEME["info"],
            cursor="hand2",
        )
        self.api_hint_label.pack(anchor="w", pady=(0, 10))
        self.api_hint_label.bind("<Button-1>", lambda e: self._open_api_url())

        # Provider URLs
        self.API_URLS = {
            "Groq (Whisper Large V3)": "https://console.groq.com/keys",
            "OpenAI (Whisper-1)": "https://platform.openai.com/api-keys",
            "Deepgram (Nova-2)": "https://console.deepgram.com/signup",
            "AssemblyAI": "https://www.assemblyai.com/app/",
        }

        # Output dir selector
        self._load_config()
        self._update_model_controls()
        out_frame = CTkFrame(settings_frame, fg_color="transparent")
        out_frame.pack(fill="x", pady=(15, 0))

        out_label = CTkLabel(
            out_frame,
            text="Папка результатов",
            font=("Segoe UI", 11, "bold"),
            text_color=THEME["text"],
        )
        out_label.pack(anchor="w")

        out_row = CTkFrame(out_frame, fg_color="transparent")
        out_row.pack(fill="x", pady=(5, 0))

        self.out_dir_label = CTkLabel(
            out_row,
            text=str(OUTPUT_DIR),
            font=("Consolas", 10),
            text_color=THEME["muted"],
        )
        self.out_dir_label.pack(side="left")

        self.out_dir_btn = CTkButton(
            out_row,
            text="Изменить…",
            font=("Segoe UI", 10),
            fg_color=THEME["surface"],
            hover_color=THEME["surface_hover"],
            text_color=THEME["accent"],
            border_color=THEME["border"],
            border_width=1,
            corner_radius=6,
            width=90,
            height=28,
            command=self._choose_output_dir,
        )
        self.out_dir_btn.pack(side="left", padx=(10, 0))

        # ========== ACTION BAR ==========
        action_frame = CTkFrame(self.bottom_bar, fg_color="transparent")
        action_frame.pack(fill="x", padx=24, pady=(10, 8))

        self.transcribe_btn = CTkButton(
            action_frame,
            text="▶  НАЧАТЬ ТРАНСКРИБАЦИЮ",
            font=("Segoe UI", 13, "bold"),
            fg_color=THEME["accent"],
            hover_color=THEME["accent_hover"],
            text_color=THEME["bg"],
            corner_radius=10,
            height=42,
            state="disabled",
            command=self._start_transcription,
        )
        self.transcribe_btn.pack(side="left", padx=(0, 15))

        self.open_dir_btn = CTkButton(
            action_frame,
            text="📂  Открыть папку результатов",
            font=("Segoe UI", 11),
            fg_color=THEME["surface"],
            hover_color=THEME["surface_hover"],
            text_color=THEME["text"],
            border_color=THEME["border"],
            border_width=1,
            corner_radius=10,
            height=36,
            command=self._open_result_or_dir,
        )
        self.open_dir_btn.pack(side="left")
        self.stop_btn = CTkButton(action_frame, text="Остановить", width=100,
                                  height=36, fg_color=THEME["border"],
                                  state="disabled", command=self._stop_queue)
        self.stop_btn.pack(side="right")

        # ========== PROGRESS ==========
        self.progress = CTkProgressBar(
            self.bottom_bar,
            mode="indeterminate",
            fg_color=THEME["surface"],
            progress_color=THEME["accent"],
            corner_radius=4,
            height=6,
        )
        self.progress.set(0)
        self.progress.stop()

        self.status_label = CTkLabel(
            self.bottom_bar,
            text="Готов к работе",
            font=("Consolas", 10),
            text_color=THEME["muted"],
        )
        self.status_label.pack(anchor="w", padx=24, pady=(0, 5))

        # ========== STATUS PANEL ==========
        device_name = device
        self.status_panel = CTkFrame(
            self.content,
            fg_color=THEME["surface"],
            border_color=THEME["border"],
            border_width=1,
            corner_radius=10,
        )

        # Device info (left)
        self.status_device = CTkLabel(
            self.status_panel,
            text=f"🖥  {device_name}",
            font=("Consolas", 10),
            text_color=THEME["info"],
        )
        self.status_device.pack(side="left", padx=(15, 10), pady=8)

        # Separator
        sep_dev = CTkFrame(
            self.status_panel, width=1, height=16, fg_color=THEME["border"]
        )
        sep_dev.pack(side="left", pady=8)

        # Audio info (center)
        self.status_audio = CTkLabel(
            self.status_panel,
            text="Аудио: не выбран",
            font=("Consolas", 10),
            text_color=THEME["muted"],
        )
        self.status_audio.pack(side="left", padx=(10, 10), pady=8)

        # Separator
        sep_audio = CTkFrame(
            self.status_panel, width=1, height=16, fg_color=THEME["border"]
        )
        sep_audio.pack(side="left", pady=8)

        # Timer (right)
        self.status_timer = CTkLabel(
            self.status_panel,
            text="⏱  00:00",
            font=("Consolas", 10, "bold"),
            text_color=THEME["accent"],
        )
        self.status_timer.pack(side="right", padx=(10, 15), pady=8)
        self.status_panel.pack(
            fill="x", padx=24, pady=(6, 3)
        )

        # ========== STEP PANEL ==========
        self.step_panel = CTkFrame(self.content, fg_color="transparent")
        self.step_panel.pack(fill="x", padx=24, pady=(10, 5))

        self.steps = {}
        step_defs = [
            ("file", "📁", "Файл"),
            ("audio", "🔊", "Аудио"),
            ("diarize", "👥", "Диаризация"),
            ("transcribe", "📝", "Транскрибация"),
            ("save", "💾", "Сохранение"),
        ]
        for key, icon, name in step_defs:
            card = CTkFrame(
                self.step_panel,
                fg_color=THEME["surface"],
                border_color=THEME["border"],
                border_width=1,
                corner_radius=8,
                width=110,
                height=50,
            )
            card.pack(side="left", expand=True, fill="both", padx=(0, 6))
            card.pack_propagate(False)
            lbl = CTkLabel(
                card,
                text=f"{icon}\n{name}",
                font=("Segoe UI", 9),
                text_color=THEME["muted"],
            )
            lbl.pack(expand=True)
            self.steps[key] = {"frame": card, "label": lbl}

        # ========== COMPACT LOG ==========
        log_header = CTkFrame(self.content, fg_color="transparent")
        log_header.pack(fill="x", padx=24, pady=(10, 5))

        log_label = CTkLabel(
            log_header,
            text="Журнал",
            font=("Segoe UI", 11, "bold"),
            text_color=THEME["text"],
        )
        log_label.pack(side="left")

        copy_btn = CTkButton(
            log_header,
            text="📋 Копировать",
            font=("Segoe UI", 9),
            fg_color=THEME["surface"],
            hover_color=THEME["surface_hover"],
            text_color=THEME["accent"],
            border_color=THEME["border"],
            border_width=1,
            corner_radius=6,
            width=110,
            height=24,
            command=self._copy_log,
        )
        copy_btn.pack(side="right")

        self.log_box = CTkTextbox(
            self.content,
            height=100,
            font=("Consolas", 9),
            fg_color=THEME["surface"],
            text_color=THEME["text"],
            border_color=THEME["border"],
            border_width=1,
            corner_radius=10,
            wrap="word",
            activate_scrollbars=True,
        )
        self.log_box.pack(fill="x", padx=24, pady=(0, 10))
        self.log_box.configure(state="disabled")

        self._log("Carpaccio Transcriber запущен.", tag="info")
        self._log(f"Устройство обработки: {device}", tag="info")
        self._log("Выберите файл для начала работы.", tag="muted")
        if not self.has_dnd:
            self._log(
                "Drag-and-drop недоступен (tkinterdnd2 не установлен).", tag="warn"
            )

    # --- Theme helpers ---
    def _drop_hover(self, active: bool):
        if self.processing:
            return
        color = THEME["drop_border_active"] if active else THEME["drop_border"]
        bg = THEME["drop_bg_active"] if active else THEME["drop_bg"]
        self.drop_frame.configure(border_color=color, fg_color=bg)

    # --- File handling ---
    def _on_drop(self, event):
        if self.processing:
            return
        files = self.tk.splitlist(event.data)
        if files:
            self._add_files([Path(path) for path in files])

    def _browse_file(self):
        if self.processing:
            return
        paths = filedialog.askopenfilenames(
            title="Выберите один или несколько аудио/видео файлов",
            filetypes=[
                (
                    "Все поддерживаемые",
                    "*.mp4 *.mkv *.avi *.mov *.mp3 *.wav *.flac *.m4a *.ogg *.wma",
                ),
                ("Видео", "*.mp4 *.mkv *.avi *.mov"),
                ("Аудио", "*.mp3 *.wav *.flac *.m4a *.ogg *.wma"),
                ("Все файлы", "*.*"),
            ],
        )
        if paths:
            self._add_files([Path(path) for path in paths])

    def _set_file(self, path: Path):
        if not path.is_file():
            messagebox.showwarning("Файл не найден", f"Не удалось открыть:\n{path}")
            return
        self.current_file = path
        self.last_output_path = None
        self.open_dir_btn.configure(text="📂  Открыть папку результатов")
        self.transcribe_btn.configure(state="normal")
        # Filename and duration are already visible in the drop zone.
        self.file_name_label.configure(text=path.name)
        self.duration_sec = self._get_duration(path)
        dur_str = self._format_duration(self.duration_sec) if self.duration_sec else ""
        self.file_meta_label.configure(text=dur_str)

        # Get audio info
        self.audio_info = self._get_audio_info(path)
        audio_str = (
            self._format_audio_info(self.audio_info)
            if self.audio_info
            else "не определено"
        )
        self.status_audio.configure(text=f"🎵  {audio_str}", text_color=THEME["text"])

        # Visual feedback in drop zone
        self.drop_icon.configure(text="✓", text_color=THEME["success"])
        self.drop_title.configure(
            text=path.name,
            text_color=THEME["success"],
        )
        self.drop_sub.configure(
            text=dur_str if dur_str else "Готов к обработке",
            text_color=THEME["muted"],
        )
        self.drop_frame.configure(
            border_color=THEME["success"],
            fg_color=THEME["drop_bg_active"],
        )

        self._log(f"Файл выбран: {path.name}", tag="info")
        if dur_str:
            self._log(f"Длительность: {dur_str}", tag="muted")

    def _get_audio_info(self, path: Path) -> dict | None:
        try:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=sample_rate,channels,codec_name",
                    "-of",
                    "json",
                    str(path),
                ],
                capture_output=True,
                text=True,
                check=True,
                encoding="utf-8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=15,
            )
            info = json.loads(result.stdout)
            if info.get("streams"):
                return info["streams"][0]
        except Exception:
            pass
        return None

    def _format_audio_info(self, info: dict) -> str:
        sr = info.get("sample_rate", "?")
        ch = info.get("channels", "?")
        codec = info.get("codec_name", "?")
        ch_str = "mono" if ch == 1 else "stereo" if ch == 2 else f"{ch}ch"
        return f"{codec.upper()} · {sr}Hz · {ch_str}"

    def _get_duration(self, path: Path) -> float:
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
                    str(path),
                ],
                capture_output=True,
                text=True,
                check=True,
                encoding="utf-8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=15,
            )
            info = json.loads(result.stdout)
            return float(info["format"]["duration"])
        except Exception:
            return 0.0

    def _format_duration(self, sec: float) -> str:
        m = int(sec // 60)
        s = int(sec % 60)
        if m >= 60:
            h = m // 60
            m = m % 60
            return f"{h}ч {m:02d}м {s:02d}с"
        return f"{m}м {s:02d}с"

    def _detect_device(self) -> str:
        if sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
            return "Apple Silicon · MLX / unified memory"
        try:
            import torch

            if torch.cuda.is_available():
                return f"CUDA · {torch.cuda.get_device_name(0)}"
        except Exception:
            pass
        return "CPU"

    # --- Config ---
    CONFIG_DIR = (
        Path(os.environ.get("LOCALAPPDATA", Path.home())) / "CarpaccioTranscriber"
    )
    CONFIG_PATH = CONFIG_DIR / "config.json"

    def _load_config(self):
        global OUTPUT_DIR
        try:
            self.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            if self.CONFIG_PATH.exists():
                with open(self.CONFIG_PATH, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                path = Path(cfg.get("output_dir", str(OUTPUT_DIR)))
                if path.exists() or path.parent.exists():
                    OUTPUT_DIR = path
                    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                self.prompt_entry.insert(0, cfg.get("vocabulary", ""))
                saved_model = cfg.get("model")
                if saved_model:
                    for label, key in MODELS.items():
                        if key == saved_model:
                            self.model_var.set(label)
                            break
                self.diarize_var.set(bool(cfg.get("diarize", False)))
                saved_speakers = str(cfg.get("num_speakers", "Автоопределение"))
                if saved_speakers in self.speakers_menu.cget("values"):
                    self.speakers_var.set(saved_speakers)
                # Load API provider FIRST (before mode change triggers _load_api_key)
                saved_provider = cfg.get("api_provider")
                if saved_provider:
                    for label, key in API_PROVIDERS.items():
                        if key == saved_provider:
                            self.api_provider_var.set(label)
                            break
                # Load mode
                mode = cfg.get("mode", "local")
                if mode == "api":
                    self.mode_var.set("API (облако)")
                    self._on_mode_changed("API (облако)")
            # Load HF token (outside the config file existence check)
            self._load_hf_token()
        except Exception:
            pass

    def _save_config(self):
        try:
            self.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            cfg = {}
            # Preserve existing config options (like api_keys) when saving
            if self.CONFIG_PATH.exists():
                try:
                    with open(self.CONFIG_PATH, "r", encoding="utf-8") as f:
                        cfg = json.load(f)
                except Exception:
                    cfg = {}

            cfg["vocabulary"] = self.prompt_entry.get().strip()
            cfg["output_dir"] = str(OUTPUT_DIR)
            cfg["model"] = MODELS.get(self.model_var.get(), "gigaam-v3-e2e-rnnt")
            cfg["diarize"] = bool(self.diarize_var.get())
            cfg["num_speakers"] = self.speakers_var.get()
            if self.mode_var.get() == "API (облако)":
                cfg["mode"] = "api"
                provider = API_PROVIDERS.get(self.api_provider_var.get(), "groq")
                cfg["api_provider"] = provider
                key = self.api_key_entry.get().strip()
                if key:
                    if "api_keys" not in cfg:
                        cfg["api_keys"] = {}
                    cfg["api_keys"][provider] = key
            else:
                cfg["mode"] = "local"
            with open(self.CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False)
        except Exception:
            pass

    def _on_model_changed(self, _value=None):
        self._update_model_controls()
        self._save_config()

    def _on_diarization_changed(self):
        self._update_model_controls()
        self._save_config()

    def _update_model_controls(self):
        """Показывает только настройки, которые относятся к выбранному движку."""
        model_key = MODELS.get(self.model_var.get(), "")
        hint = MODEL_DETAILS.get(model_key, "")
        if (
            sys.platform == "darwin"
            and platform.machine().lower() in {"arm64", "aarch64"}
            and model_key.startswith("whisper-")
        ):
            hint += " · ускорение Apple MLX"
        elif (
            sys.platform == "darwin"
            and platform.machine().lower() in {"arm64", "aarch64"}
            and model_key.startswith("gigaam-")
        ):
            hint += " · на Mac работает через CPU"
        self.model_hint.configure(text=hint)
        if model_key.startswith("whisper-"):
            self.prompt_frame.pack(fill="x", pady=(0, 12))
        else:
            self.prompt_frame.pack_forget()

        if model_key.startswith("whisperx-"):
            self.diarize_check.pack_forget()
            self.speakers_frame.pack(anchor="w", pady=(10, 0))
            self.hf_token_frame.pack(anchor="w", pady=(12, 0))
        elif model_key.startswith("gigaam-") or not HAS_NEMO:
            self.diarize_check.pack_forget()
            self.speakers_frame.pack_forget()
            self.hf_token_frame.pack_forget()
        else:
            self.diarize_check.pack(anchor="w")
            if self.diarize_var.get():
                self.speakers_frame.pack(anchor="w", pady=(10, 0))
            else:
                self.speakers_frame.pack_forget()
            self.hf_token_frame.pack_forget()

    def _on_mode_changed(self, value):
        """Показывает/скрывает API настройки при смене режима."""
        if value == "API (облако)":
            self.local_frame.pack_forget()
            self.api_frame.pack(fill="x", pady=(10, 0))
            self._load_api_key()
        else:
            self.api_frame.pack_forget()
            self.local_frame.pack(fill="x", pady=(0, 0))

    def _on_api_provider_changed(self, value):
        """Обновляет подсказку для выбранного провайдера."""
        hints = {
            "Groq (Whisper Large V3)": "💡 Получить ключ на groq.com →",
            "OpenAI (Whisper-1)": "💡 Получить ключ на platform.openai.com →",
            "Deepgram (Nova-2)": "💡 Получить ключ на console.deepgram.com →",
            "AssemblyAI": "💡 Получить ключ на assemblyai.com →",
        }
        self.api_hint_label.configure(text=hints.get(value, ""))
        self._load_api_key()

    def _open_api_url(self):
        """Открывает браузер со страницей получения API ключа."""
        provider = self.api_provider_var.get()
        url = self.API_URLS.get(provider)
        if url:
            webbrowser.open(url, new=2)
            self._log(f"Открыта страница: {url}", tag="info")

    def _load_api_key(self):
        """Загружает сохранённый API ключ для выбранного провайдера."""
        try:
            provider_label = self.api_provider_var.get()
            provider = API_PROVIDERS.get(provider_label, "groq")

            # Update hint label for current provider
            hints = {
                "Groq (Whisper Large V3)": "💡 Получить ключ на groq.com →",
                "OpenAI (Whisper-1)": "💡 Получить ключ на platform.openai.com →",
                "Deepgram (Nova-2)": "💡 Получить ключ на console.deepgram.com →",
                "AssemblyAI": "💡 Получить ключ на assemblyai.com →",
            }
            self.api_hint_label.configure(text=hints.get(provider_label, ""))

            if self.CONFIG_PATH.exists():
                with open(self.CONFIG_PATH, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                keys = cfg.get("api_keys", {})
                if provider in keys and keys[provider]:
                    self.api_key_entry.delete(0, "end")
                    self.api_key_entry.insert(0, keys[provider])
                    self._show_key_status("saved")
                    return

            # If not found in config, check environment variables
            from api_transcribe import PROVIDERS
            env_key = PROVIDERS.get(provider, {}).get("env_key")
            if env_key:
                val = os.environ.get(env_key, "").strip()
                if val:
                    self.api_key_entry.delete(0, "end")
                    self.api_key_entry.insert(0, val)
                    self._show_key_status("env")
                    return

            self.api_key_entry.delete(0, "end")
            self._show_key_status("empty")
        except Exception:
            pass

    def _on_api_key_changed(self):
        """Вызывается при изменении текста в поле ключа."""
        self._show_key_status("modified")

    def _show_key_status(self, status: str):
        """Показывает статус API ключа: 'saved' | 'modified' | 'empty' | 'env'."""
        if status == "saved":
            self.api_key_status.configure(text="✓ Сохранён в конфиге", text_color=THEME["success"])
        elif status == "modified":
            self.api_key_status.configure(text="✎ Изменён", text_color=THEME["info"])
        elif status == "env":
            self.api_key_status.configure(text="✓ Загружен из системы", text_color=THEME["success"])
        else:
            self.api_key_status.configure(text="", text_color=THEME["muted"])

    def _save_hf_token(self):
        """Сохраняет HuggingFace токен для WhisperX диаризации."""
        try:
            token = self.hf_token_entry.get().strip()
            if not token:
                messagebox.showwarning("Пустой токен", "Введите HF токен перед сохранением.")
                return
            self.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            cfg = {}
            if self.CONFIG_PATH.exists():
                with open(self.CONFIG_PATH, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            cfg["hf_token"] = token
            with open(self.CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False)
            self._log("HF токен сохранён", tag="success")
        except Exception as e:
            messagebox.showerror("Ошибка сохранения", str(e))

    def _load_hf_token(self):
        """Загружает сохранённый HF токен."""
        try:
            if self.CONFIG_PATH.exists():
                with open(self.CONFIG_PATH, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                token = cfg.get("hf_token", "")
                if token:
                    self.hf_token_entry.delete(0, "end")
                    self.hf_token_entry.insert(0, token)
                    return
            # Проверить env
            env_token = os.environ.get("HF_TOKEN", "").strip()
            if env_token:
                self.hf_token_entry.delete(0, "end")
                self.hf_token_entry.insert(0, env_token)
        except Exception:
            pass

    def _save_api_key(self):
        """Сохраняет API ключ для выбранного провайдера."""
        try:
            provider = API_PROVIDERS.get(self.api_provider_var.get(), "groq")
            key = self.api_key_entry.get().strip()
            if not key:
                messagebox.showwarning("Пустой ключ", "Введите API ключ перед сохранением.")
                return
            self.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            cfg = {}
            if self.CONFIG_PATH.exists():
                with open(self.CONFIG_PATH, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            if "api_keys" not in cfg:
                cfg["api_keys"] = {}
            cfg["api_keys"][provider] = key
            cfg["api_provider"] = provider
            cfg["mode"] = "api" if self.mode_var.get() == "API (облако)" else "local"
            with open(self.CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False)
            self._show_key_status("saved")
            self._log(f"API ключ сохранён для {provider}", tag="success")
        except Exception as e:
            messagebox.showerror("Ошибка сохранения", str(e))

    def _choose_output_dir(self):
        global OUTPUT_DIR
        if self.processing:
            return
        path = filedialog.askdirectory(
            title="Выберите папку для результатов",
            initialdir=str(OUTPUT_DIR),
        )
        if path:
            OUTPUT_DIR = Path(path)
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            self.out_dir_label.configure(text=str(OUTPUT_DIR))
            self._save_config()
            self._log(f"Папка результатов: {OUTPUT_DIR}", tag="info")

    # --- Actions ---
    def _add_files(self, paths):
        if self.processing or self._batch_active:
            return
        known = {str(p.resolve()).casefold() for p in self.file_queue}
        for path in paths:
            path = Path(path)
            key = str(path.resolve()).casefold()
            if path.is_file() and key not in known:
                self.file_queue.append(path)
                known.add(key)
        self.queue_results = []
        if self.file_queue:
            self._set_file(self.file_queue[0])
        self._refresh_queue()

    def _open_queue_result(self, event):
        index = int(self.queue_box._textbox.index(f"@{event.x},{event.y}").split(".")[0]) - 1
        if 0 <= index < len(self.queue_results):
            target = self.queue_results[index]["output"]
            if target and target.is_file():
                self._show_result(target)
        return "break"

    def _clear_queue(self):
        if self.processing or self._batch_active:
            return
        self.file_queue = []
        self.queue_results = []
        self.current_file = None
        self.transcribe_btn.configure(state="disabled")
        self.drop_title.configure(text="Перетащите файлы или нажмите здесь", text_color=THEME["text"])
        self.drop_sub.configure(text="Можно выбрать несколько файлов сразу")
        self._refresh_queue()

    def _refresh_queue(self):
        self.queue_label.configure(text=f"Файлов: {len(self.file_queue)} · завершено: {len(self.queue_results)} · двойной щелчок — TXT")
        rows = []
        for i, path in enumerate(self.file_queue):
            state = self.queue_results[i]["status"] if i < len(self.queue_results) else (
                "Обработка" if self._batch_active and i == self._batch_index else "Ожидает")
            rows.append(f"{i + 1}. {state}  —  {path.name}")
        self.queue_box.configure(state="normal")
        self.queue_box.delete("1.0", "end")
        self.queue_box.insert("end", "\n".join(rows))
        self.queue_box.configure(state="disabled")

    def _stop_queue(self):
        if not self._batch_active:
            return
        self._batch_stop = True
        self.stop_btn.configure(state="disabled")
        with self._process_lock:
            proc = self._process
        stop_process_tree(proc)
        self._log("Остановка очереди. Готовые результаты сохранены.", tag="warn")

    def _lock_batch_controls(self, locked):
        state = "disabled" if locked else "normal"
        for widget in (self.mode_menu, self.model_menu, self.api_provider_menu,
                       self.speakers_menu, self.prompt_entry, self.api_key_entry,
                       self.hf_token_entry, self.diarize_check, self.out_dir_btn):
            widget.configure(state=state)

    def _start_transcription(self):
        if self.processing or self._batch_active:
            return
        if not self.file_queue and self.current_file:
            self.file_queue = [self.current_file]
        if not self.file_queue:
            messagebox.showwarning("Нет файлов", "Добавьте файлы в очередь.")
            return
        self._batch_active = True
        self._lock_batch_controls(True)
        self._batch_stop = False
        self._batch_index = 0
        self._batch_settings = None
        self._batch_folder = None
        self.last_output_path = None
        self.queue_results = []
        self._next_in_queue()

    def _next_in_queue(self):
        if self._closing:
            return
        if self._batch_stop or self._batch_index >= len(self.file_queue):
            self._batch_active = False
            self._lock_batch_controls(False)
            for record in reversed(self.queue_results):
                if record["output"]:
                    self.last_output_path = record["output"]
                    self.open_dir_btn.configure(text="📂  Показать файл в папке")
                    break
            self.stop_btn.configure(state="disabled")
            ok = sum(r["status"] == "Готово" for r in self.queue_results)
            failed = sum(r["status"] == "Ошибка" for r in self.queue_results)
            prefix = "Остановлено" if self._batch_stop else "Очередь завершена"
            self.status_label.configure(text=f"{prefix} · готово {ok} · ошибок {failed}")
            self._refresh_queue()
            return
        path = self.file_queue[self._batch_index]
        if not path.is_file():
            self.queue_results.append({"status": "Ошибка", "output": None})
            self._log(f"Файл больше не существует: {path}", tag="error")
            self._batch_index += 1
            self.after(0, self._next_in_queue)
            return
        self._set_file(path)
        self._job_success = False
        self._refresh_queue()
        self._start_single_transcription()
        if not self.processing:
            self._batch_active = False  # Preflight failed: keep queue for correction.
            self._lock_batch_controls(False)
            self._refresh_queue()
        else:
            self.stop_btn.configure(state="normal")

    def _start_single_transcription(self):
        if self.processing:
            messagebox.showwarning("Занято", "Идёт обработка другого файла.")
            return
        if not self.current_file:
            messagebox.showwarning("Нет файла", "Сначала выберите аудио/видео файл.")
            return

        # Check API key if in API mode
        if self.mode_var.get() == "API (облако)":
            provider = API_PROVIDERS[self.api_provider_var.get()]
            api_key = self.api_key_entry.get().strip()
            if not api_key:
                from api_transcribe import PROVIDERS
                env_key = PROVIDERS.get(provider, {}).get("env_key")
                if env_key:
                    api_key = os.environ.get(env_key, "").strip()
            if not api_key:
                from api_transcribe import PROVIDERS
                env_key = PROVIDERS.get(provider, {}).get("env_key")
                messagebox.showwarning(
                    "Нет API ключа",
                    f"Введите API ключ для выбранного провайдера и нажмите 💾 Сохранить.\n\n"
                    f"Или укажите его в системных переменных окружения ({env_key})."
                )
                return

        if self.mode_var.get() != 'API (облако)':
            try:
                check_model_ready(MODELS[self.model_var.get()])
            except RuntimeError as exc:
                messagebox.showerror('Модель не готова', str(exc))
                return
        if self._batch_folder is None:
            try:
                self._batch_folder = create_run_folder(OUTPUT_DIR, self.file_queue)
            except OSError as exc:
                messagebox.showerror("Выберите другую папку результатов", str(exc))
                return
            self._log(f"Папка результатов: {self._batch_folder}", tag="info")
        self.processing = True
        self.start_time = datetime.now()
        self._reset_steps()
        self._set_step("file", "done")
        self._update_timer()
        self.progress.pack(fill="x", padx=24, pady=(10, 5), before=self.status_label)
        self.progress.start()
        self.status_label.configure(text="Обработка...", text_color=THEME["accent"])
        self.transcribe_btn.configure(state="disabled", text="⏳  ОБРАБОТКА...")
        self._log("=" * 50, tag="muted")
        self._log(f"Старт: {self.current_file.name}", tag="info")
        if self.mode_var.get() == "API (облако)":
            self._log(f"Режим: API ({self.api_provider_var.get()})", tag="info")
        else:
            self._log(f"Модель: {self.model_var.get()}", tag="info")
        if self.audio_info:
            self._log(f"Аудио: {self._format_audio_info(self.audio_info)}", tag="muted")

        self._job = {
            "prompt": self.prompt_entry.get().strip(),
            "mode": self.mode_var.get(), "model": self.model_var.get(),
            "provider": self.api_provider_var.get(), "api_key": self.api_key_entry.get().strip(),
            "hf_token": self.hf_token_entry.get().strip(), "speakers": self.speakers_var.get(),
            "diarize": HAS_NEMO and self.diarize_var.get(), "input": self.current_file,
            "output": self._batch_folder,
        }
        if self._batch_settings is None:
            self._batch_settings = {k: v for k, v in self._job.items() if k not in ("input", "output")}
        else:
            self._job.update(self._batch_settings)
        thread = threading.Thread(target=self._run_transcription, daemon=True)
        thread.start()

    def _update_timer(self):
        if not self.processing or self.start_time is None:
            return
        elapsed = datetime.now() - self.start_time
        minutes, seconds = divmod(int(elapsed.total_seconds()), 60)
        self.status_timer.configure(text=f"⏱  {minutes:02d}:{seconds:02d}")
        self._timer_id = self.after(1000, self._update_timer)

    def _get_python_executable(self) -> str:
        """Возвращает путь к Python интерпретатору, даже если приложение frozen (PyInstaller)."""
        if getattr(sys, "frozen", False):
            # PyInstaller bundle — sys.executable указывает на .exe, который перезапустит GUI
            candidates = [
                str(SCRIPT_DIR / ".venv" / "Scripts" / "python.exe"),
                str(SCRIPT_DIR / ".venv" / "Scripts" / "pythonw.exe"),
            ]
            import shutil

            path_python = shutil.which("python.exe")
            if path_python:
                candidates.append(path_python)
            for candidate in candidates:
                if Path(candidate).exists():
                    return candidate
        if sys.platform == "win32" and Path(sys.executable).name.lower() == "pythonw.exe":
            console_python = Path(sys.executable).with_name("python.exe")
            if console_python.exists():
                return str(console_python)
        return sys.executable

    def _run_transcription(self):
        try:
            with tempfile.TemporaryDirectory(prefix="carpaccio-result-") as stage:
                self._run_worker(Path(stage))
        except Exception as exc:
            self._post(0, lambda msg=str(exc): self._log(msg, tag="error"))
        finally:
            self._process = None
            self._post(0, self._reset_ui)

    def _run_worker(self, stage):
        try:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUNBUFFERED"] = "1"
            if FFMPEG_DIRS:
                env["PATH"] = (
                    str(FFMPEG_DIRS[0].parent) + os.pathsep + env.get("PATH", "")
                )

            python_exe = self._get_python_executable()

            if getattr(sys, "frozen", False) and python_exe == sys.executable:
                self._post(
                    0,
                    lambda: None if self._batch_active else messagebox.showerror(
                        "Ошибка запуска",
                        "Транскрибация из собранного .exe невозможна: не найден Python интерпретатор.\n\n"
                        "Запустите приложение через start_gui.bat или python gui.py",
                    ),
                )
                return

            if self._job["mode"] == "API (облако)":
                # --- API MODE ---
                provider = API_PROVIDERS[self._job["provider"]]
                api_key = self._job["api_key"]
                from api_transcribe import PROVIDERS
                env_key = PROVIDERS.get(provider, {}).get("env_key")
                if not api_key and env_key:
                    api_key = os.environ.get(env_key, "").strip()
                # Set API key in env for subprocess
                if env_key:
                    env[env_key] = api_key

                cmd = [
                    python_exe,
                    str(SCRIPT_DIR / "api_transcribe.py"),
                    str(self._job["input"]),
                    "--provider",
                    provider,
                    "--output",
                    str(stage),
                ]
                # Detect language from filename or default to ru
                cmd.extend(["--lang", "ru"])

                self._post(0, lambda: self._set_step("audio", "active"))
                self._post(0, lambda: self._set_step("transcribe", "active"))
            else:
                # --- LOCAL MODE ---
                model_key = MODELS[self._job["model"]]
                if model_key.startswith("gigaam-"):
                    script_file = "transcribe_gigaam.py"
                    cmd = [
                        python_exe,
                        str(SCRIPT_DIR / script_file),
                        str(self._job["input"]),
                        "--model",
                        model_key,
                        "--output",
                        str(stage),
                        "--cache",
                        str(SCRIPT_DIR / "models"),
                    ]
                    hf_token = self._job["hf_token"]
                    if hf_token:
                        env["HF_TOKEN"] = hf_token
                elif model_key.startswith("whisperx-"):
                    # WhisperX pipeline: транскрипция + alignment + диаризация
                    script_file = "transcribe_whisperx.py"
                    cmd = [
                        python_exe,
                        str(SCRIPT_DIR / script_file),
                        str(self._job["input"]),
                        "--model",
                        model_key,
                        "--lang",
                        "ru",
                        "--output",
                        str(stage),
                        "--cache",
                        str(SCRIPT_DIR / "models"),
                    ]
                    # HF Token для pyannote диаризации
                    hf_token = self._job["hf_token"]
                    if hf_token:
                        env["HF_TOKEN"] = hf_token
                    speakers_val = self._job["speakers"]
                    if speakers_val != "Автоопределение":
                        cmd.extend(["--num-speakers", speakers_val])
                elif model_key.startswith("whisper-"):
                    # faster-whisper — только транскрипция
                    script_file = "transcribe_whisper.py"
                    cmd = [
                        python_exe,
                        str(SCRIPT_DIR / script_file),
                        str(self._job["input"]),
                        "--model",
                        model_key,
                        "--lang",
                        "ru",
                        "--output",
                        str(stage),
                        "--cache",
                        str(SCRIPT_DIR / "models"),
                    ]
                    if self._job["diarize"]:
                        cmd.append("--diarize")
                        speakers_val = self._job["speakers"]
                        if speakers_val != "Автоопределение":
                            cmd.extend(["--num-speakers", speakers_val])
                else:
                    # NeMo — оригинальный pipeline
                    script_file = "transcribe.py"
                    cmd = [
                        python_exe,
                        str(SCRIPT_DIR / script_file),
                        str(self._job["input"]),
                        "--model",
                        model_key,
                        "--output",
                        str(stage),
                        "--cache",
                        str(SCRIPT_DIR / "models"),
                    ]
                    if self._job["diarize"]:
                        cmd.append("--diarize")
                        speakers_val = self._job["speakers"]
                        if speakers_val != "Автоопределение":
                            cmd.extend(["--num-speakers", speakers_val])

            if self._job["mode"] != "API (облако)" and self._job["prompt"] and model_key.startswith("whisper-"):
                cmd.extend(["--prompt", self._job["prompt"]])
            log_dir = self.CONFIG_DIR / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".log")
            with self._process_lock:
                if self._closing or self._batch_stop:
                    return
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                    errors="replace", env=env,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                self._process = proc
            with log_path.open("w", encoding="utf-8", buffering=1) as log:
                log.write(f"Input: {self._job['input']}\nModel: {self._job['model']}\n")
                for line in proc.stdout:
                    if "[OK] TXT:" in line:
                        continue  # Worker path is temporary. Log the final path below.
                    log.write(line)
                    self._post(0, lambda l=line.strip(): self._parse_log(l))
                proc.wait()
                log.write(f"\nExit code: {proc.returncode}\n")
            proc.stdout.close()
            if self._closing:
                return
            self._post(0, lambda p=log_path: self._log(f"Журнал: {p}", tag="info"))

            elapsed = ""
            if self.start_time:
                delta = datetime.now() - self.start_time
                m, s = divmod(int(delta.total_seconds()), 60)
                elapsed = f" за {m:02d}:{s:02d}"

            if proc.returncode == 0:
                self.last_output_path = publish_transcript(stage, self._job["output"])
                self._job_success = True
                out_name = self.last_output_path.name
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"TXT: {self.last_output_path}\n")
                self._post(0, lambda: self._set_step("save", "done"))
                self._post(0, lambda: self._log(f"✅ УСПЕХ{elapsed}!", tag="success"))
                self._post(
                    0,
                    lambda: self.open_dir_btn.configure(text="📂  Показать файл в папке"),
                )
                self._post(
                    0,
                    lambda: self._log(
                        f"Сохранено: {self._job['output'] / out_name}", tag="success"
                    ),
                )
                self._post(
                    0,
                    lambda: self.status_label.configure(
                        text=f"Готово{elapsed} ✓", text_color=THEME["success"]
                    ),
                )
                self._post(
                    0,
                    lambda: None if self._batch_active else messagebox.showinfo(
                        "Готово", f"Транскрибация завершена{elapsed}!\n\n{out_name}"
                    ),
                )
            else:
                self._post(
                    0,
                    lambda: self._log(
                        f"❌ Ошибка{elapsed}, код: {proc.returncode}", tag="error"
                    ),
                )
                self._post(
                    0,
                    lambda: self.status_label.configure(
                        text=f"Ошибка{elapsed}", text_color=THEME["error"]
                    ),
                )
                self._post(
                    0,
                    lambda: None if self._batch_active else messagebox.showerror(
                        "Ошибка", f"Обработка завершилась с ошибкой{elapsed}."
                    ),
                )

        except Exception as e:
            self._post(0, lambda error=str(e): self._log(f"❌ Исключение: {error}", tag="error"))
            self._post(
                0,
                lambda: self.status_label.configure(
                    text="Ошибка", text_color=THEME["error"]
                ),
            )
            self._post(0, lambda error=str(e): None if self._batch_active else messagebox.showerror("Ошибка", error))

    # --- Spam filters ---
    SKIP_PATTERNS = (
        "Redirects are currently not supported",
        "OneLogger",
        "No exporters were provided",
        "triton not found",
        "flop_counter",
        "num_microbatches_calculator",
        "zarr-based checkpoints",
        "builtin type swigvarlink",
        "use_start_end_token",
        "pretokenize",
        "configuration keys are ignored",
        "Couldn't find ffmpeg",
        "defaulting to ffmpeg",
    )

    # --- API log patterns ---
    API_STEP_PATTERNS = {
        "audio": ["Извлечение аудио"],
        "transcribe": ["Транскрибация", "API] Провайдер"],
        "save": ["Сохранение", "TXT:"],
    }

    def _parse_log(self, line: str):
        # Filter spam warnings
        for pat in self.SKIP_PATTERNS:
            if pat in line:
                return

        # Update step indicators
        is_api_mode = self.mode_var.get() == "API (облако)"

        if is_api_mode:
            # API mode step tracking
            if "[API] Извлечение аудио" in line:
                self._set_step("file", "done")
                self._set_step("audio", "active")
            elif "[API] Провайдер" in line or "[OK] Готово" in line:
                self._set_step("audio", "done")
                self._set_step("diarize", "done")
                self._set_step("transcribe", "done")
                self._set_step("save", "active")
            elif "[OK] TXT:" in line or "РЕЗУЛЬТАТ:" in line:
                self._set_step("save", "done")
        else:
            # Local mode step tracking
            if "[1/" in line or "Извлечение аудио" in line:
                self._set_step("file", "done")
                self._set_step("audio", "active")
            elif "[2/" in line and ("Загрузка Whisper" in line or "Диаризация" in line):
                # WhisperX: загрузка модели | NeMo: диаризация
                self._set_step("audio", "done")
                model_key = MODELS.get(self.model_var.get(), "")
                if model_key.startswith("whisperx-"):
                    self._set_step("diarize", "active")
                elif self.diarize_var.get():
                    self._set_step("diarize", "active")
                else:
                    self._set_step("diarize", "done")
                    self._set_step("transcribe", "active")
            elif "[3/" in line or "Транскрибация" in line or "Alignment" in line:
                self._set_step("audio", "done")
                self._set_step("diarize", "done")
                self._set_step("transcribe", "active")
            elif "[4/" in line or "[5/" in line or "Сохранение" in line or "Привязка" in line:
                self._set_step("transcribe", "done")
                self._set_step("save", "active")
            elif "[OK]" in line or "Готово" in line or "УСПЕХ" in line:
                self._set_step("save", "done")

        tag = "text"
        if "[OK]" in line or "Готово" in line or "УСПЕХ" in line:
            tag = "success"
        elif "[WARN]" in line:
            tag = "warn"
        elif "ОШИБКА" in line or "ERROR" in line:
            tag = "error"
        elif line.startswith("[") and "]" in line:
            tag = "info"
        self._log(line, tag=tag)

    def _reset_ui(self):
        self.processing = False
        if self._timer_id is not None:
            self.after_cancel(self._timer_id)
            self._timer_id = None
        self.progress.stop()
        self.progress.pack_forget()
        self._reset_steps()
        self.start_time = None
        self.status_timer.configure(text="⏱  00:00")
        self.transcribe_btn.configure(state="normal", text="▶  НАЧАТЬ ТРАНСКРИБАЦИЮ")
        if self.current_file:
            duration = self._format_duration(self.duration_sec) if self.duration_sec else "Готов к повторному запуску"
            self.drop_frame.configure(
                border_color=THEME["success"], fg_color=THEME["drop_bg_active"]
            )
            self.drop_icon.configure(text="✓", text_color=THEME["success"])
            self.drop_title.configure(
                text=self.current_file.name, text_color=THEME["success"]
            )
            self.drop_sub.configure(text=duration, text_color=THEME["muted"])

        if self._batch_active:
            state = "Готово" if self._job_success else ("Остановлено" if self._batch_stop else "Ошибка")
            self.queue_results.append({"status": state, "output": self.last_output_path if self._job_success else None})
            self._batch_index += 1
            self._next_in_queue()

    def _open_output_dir(self):
        self._open_path(OUTPUT_DIR)

    def _open_result_or_dir(self):
        self._show_result(self.last_output_path)

    def _show_result(self, target):
        if target and target.is_file():
            try:
                if sys.platform == "win32":
                    subprocess.Popen(f'explorer.exe /select,"{target.resolve()}"')
                elif sys.platform == "darwin":
                    subprocess.Popen(["open", "-R", str(target)])
                else:
                    self._open_path(target.parent)
            except Exception as exc:
                messagebox.showerror("Не удалось показать файл", str(exc))
        else:
            self._open_path(OUTPUT_DIR)

    def _open_path(self, path: Path):
        try:
            if sys.platform == "win32":
                os.startfile(str(path))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            messagebox.showerror("Не удалось открыть", str(exc))

    # --- Steps ---
    def _set_step(self, step_key: str, status: str):
        """status: 'idle' | 'active' | 'done'"""
        if step_key not in self.steps:
            return
        colors = {
            "idle": (THEME["border"], THEME["muted"]),
            "active": (THEME["accent"], THEME["accent"]),
            "done": (THEME["success"], THEME["success"]),
        }
        border_color, text_color = colors.get(status, colors["idle"])
        self.steps[step_key]["frame"].configure(border_color=border_color)
        self.steps[step_key]["label"].configure(text_color=text_color)

    def _reset_steps(self):
        for key in self.steps:
            self._set_step(key, "idle")

    def _copy_log(self):
        self.log_box.configure(state="normal")
        text = self.log_box.get("1.0", "end").strip()
        self.log_box.configure(state="disabled")
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)
            self._log("Лог скопирован в буфер обмена", tag="info")

    # --- Logging ---
    def _log(self, text: str, tag: str = "text"):
        color = THEME["text"]
        if tag == "success":
            color = THEME["success"]
        elif tag == "error":
            color = THEME["error"]
        elif tag == "warn":
            color = "#d9a66c"
        elif tag == "info":
            color = THEME["info"]
        elif tag == "muted":
            color = THEME["muted"]

        self.log_box.configure(state="normal")
        ts = datetime.now().strftime("%H:%M:%S")
        tb = self.log_box._textbox
        tb.insert("end", f"[{ts}] ", "timestamp")
        tb.insert("end", text + "\n", tag)
        tb.tag_config("timestamp", foreground=THEME["muted"])
        tb.tag_config(tag, foreground=color)
        tb.see("end")
        self.log_box.configure(state="disabled")


def main():
    app = None
    try:
        app = TranscriberApp()
        app.mainloop()
    except Exception as e:
        # Destroy partially created main window to avoid phantom windows
        if app is not None:
            try:
                app.destroy()
            except Exception:
                pass
        # Fallback error display when GUI is not yet created
        import tkinter as _tk
        from tkinter import messagebox as _mb

        root = _tk.Tk()
        root.withdraw()
        _mb.showerror(
            "Carpaccio Transcriber — Ошибка запуска",
            f"Не удалось запустить приложение:\n\n{e}\n\n"
            "Закройте приложение и повторите установку. Настройки и записи удалять не нужно.",
        )
        root.destroy()
        raise


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
