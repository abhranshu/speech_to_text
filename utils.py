# backend/utils.py
import os
import uuid
import logging
import subprocess
from pathlib import Path
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
STORAGE_DIR = BASE_DIR / "storage"
RECORDINGS_DIR = STORAGE_DIR / "recordings"
TRANSCRIPTS_DIR = STORAGE_DIR / "transcripts"
PROCESSED_DIR = STORAGE_DIR / "processed_videos"

# ensure directories exist
for d in [OUTPUT_DIR, STORAGE_DIR, RECORDINGS_DIR, TRANSCRIPTS_DIR, PROCESSED_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------------------------
# Logging Setup
# -------------------------------------------------------------------
def get_logger(name="utils"):
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("[%(levelname)s] %(name)s: %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


logger = get_logger("utils")


# -------------------------------------------------------------------
# Time → SRT timestamp formatter
# -------------------------------------------------------------------
def to_srt_time(t: float):
    """
    Convert seconds → SRT timestamp format 00:00:00,000
    """
    ms = int((t - int(t)) * 1000)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# -------------------------------------------------------------------
# Create random unique filename
# -------------------------------------------------------------------
def random_filename(ext: str):
    """Generate unique filename like 345acfa3b4_file.ext"""
    return f"{uuid.uuid4().hex}{ext}"


# -------------------------------------------------------------------
# Check file type
# -------------------------------------------------------------------
VIDEO_EXTENSIONS = [".mp4", ".mov", ".mkv", ".webm", ".avi"]
AUDIO_EXTENSIONS = [".wav", ".mp3", ".m4a", ".flac", ".aac"]


def is_video(path: str):
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def is_audio(path: str):
    return Path(path).suffix.lower() in AUDIO_EXTENSIONS


# -------------------------------------------------------------------
# FFmpeg audio extractor
# -------------------------------------------------------------------
def extract_audio(video_path: str, out_path: str = None):
    """
    Extract audio (16kHz mono WAV) from video.
    Returns the WAV path.
    """
    video_path = Path(video_path)

    if out_path is None:
        out_path = OUTPUT_DIR / f"{video_path.stem}_audio.wav"
    else:
        out_path = Path(out_path)

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-ac", "1",
        "-ar", "16000",
        "-vn",
        "-loglevel", "error",
        str(out_path)
    ]

    logger.info("Extracting audio with FFmpeg...")
    proc = subprocess.run(cmd)

    if proc.returncode != 0:
        raise RuntimeError("FFmpeg failed to extract audio.")

    logger.info(f"Audio extracted to: {out_path}")
    return str(out_path)


# -------------------------------------------------------------------
# Save UploadFile to disk
# -------------------------------------------------------------------
def save_upload(file_obj, dest: Path):
    """
    Save FastAPI UploadFile to a target path.
    """
    with dest.open("wb") as f:
        f.write(file_obj.read())
    logger.info(f"Saved upload to {dest}")
    return dest


# -------------------------------------------------------------------
# Write SRT file
# -------------------------------------------------------------------
def write_srt(segments, output_path: Path):
    """
    Given segments with "start", "end", "text", create SRT file.
    """
    with output_path.open("w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            start = to_srt_time(seg["start"])
            end = to_srt_time(seg["end"])
            text = seg["text"].strip()

            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")

    logger.info(f"Wrote SRT: {output_path}")
    return str(output_path)


# -------------------------------------------------------------------
# Timestamp helper
# -------------------------------------------------------------------
def timestamp():
    """Return readable timestamp for logging and filenames."""
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


# -------------------------------------------------------------------
# Print banner for CLI (optional)
# -------------------------------------------------------------------
def banner(title: str):
    print("\n" + "="*60)
    print("   " + title)
    print("="*60 + "\n")
