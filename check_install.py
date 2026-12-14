"""Run in the newly installed environment, before creating shortcuts."""
import subprocess
import sys
from pathlib import Path
import tkinter
import customtkinter
import psutil
import requests
from tkinterdnd2 import TkinterDnD
from transcribe_gigaam import load_model, speech_chunks
import numpy as np


def main():
    root = tkinter.Tk()
    root.withdraw()
    try:
        TkinterDnD._require(root)
    finally:
        root.destroy()
    for command in ("ffmpeg", "ffprobe"):
        subprocess.run([command, "-version"], check=True, capture_output=True, timeout=15)
    speech_chunks(np.zeros(16000, dtype=np.float32), 16000)
    load_model("gigaam-v3-e2e-rnnt", Path(sys.argv[1]).parent, "cpu")


if __name__ == "__main__":
    main()
