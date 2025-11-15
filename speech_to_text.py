# backend/speech_to_text.py
import os
import uuid
import subprocess
from pathlib import Path

import torch

# Try to import whisperX; if not installed, fallback to whisper
try:
    import whisperx
    WHISPERX_AVAILABLE = True
except Exception:
    WHISPERX_AVAILABLE = False
    import whisper


BASE_DIR = Path(__file__).resolve().parent
TRANSCRIPTS_DIR = BASE_DIR / "output"
TRANSCRIPTS_DIR.mkdir(exist_ok=True)


# --------------------------------------------------------------
# Helper: Extract audio from video using ffmpeg
# --------------------------------------------------------------
def extract_audio(video_path: str) -> str:
    video_path = Path(video_path)
    output_wav = TRANSCRIPTS_DIR / f"{video_path.stem}_extracted.wav"

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-ac", "1",
        "-ar", "16000",
        "-vn",
        "-loglevel", "error",
        str(output_wav)
    ]

    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError("FFmpeg failed to extract audio.")

    return str(output_wav)


# --------------------------------------------------------------
# Convert seconds → SRT timestamp
# --------------------------------------------------------------
def to_srt_time(t: float) -> str:
    ms = int((t - int(t)) * 1000)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# --------------------------------------------------------------
# Create SRT file from segments
# --------------------------------------------------------------
def segments_to_srt(segments, srt_path: Path):
    with srt_path.open("w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            start = to_srt_time(seg["start"])
            end = to_srt_time(seg["end"])
            text = seg["text"].strip()

            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")

    return str(srt_path)


# --------------------------------------------------------------
# MAIN FUNCTION: Transcribe Audio
# --------------------------------------------------------------
def transcribe_audio(audio_path: str, model_size="small"):
    """
    Main function used by app.py & main.py

    Returns:
        {
            "text": "...",
            "text_path": "...",
            "srt_path": "..."
        }
    """
    print("\n[INFO] TRANSCRIBE AUDIO:", audio_path)

    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio not found: {audio_path}")

    # output files
    text_out = TRANSCRIPTS_DIR / f"{audio_path.stem}.txt"
    srt_out = TRANSCRIPTS_DIR / f"{audio_path.stem}.srt"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Running on device: {device}")

    # ----------------------------------------------------------------------
    # OPTION A — WHISPERX (best accuracy, word timestamps)
    # ----------------------------------------------------------------------
    if WHISPERX_AVAILABLE:
        try:
            print("[INFO] Loading WhisperX model:", model_size)
            model = whisperx.load_model(model_size, device)

            print("[INFO] Running transcription...")
            result = model.transcribe(str(audio_path))

            # Word alignment (IMPORTANT)
            print("[INFO] Loading alignment model...")
            align_model, metadata = whisperx.load_align_model(
                device=device,
                language=result["language"]
            )

            print("[INFO] Generating word-level timestamps...")
            aligned = whisperx.align(
                result["segments"],
                align_model,
                str(audio_path),
                device,
                metadata
            )

            final_text = result["text"].strip()

            # Save transcript
            text_out.write_text(final_text, encoding="utf-8")

            # Save SRT from aligned segments
            segments = aligned["segments"]
            srt_path = segments_to_srt(segments, srt_out)

            return {
                "text": final_text,
                "text_path": str(text_out),
                "srt_path": str(srt_path)
            }

        except Exception as e:
            print("[ERROR] WhisperX failed, falling back to Whisper:", e)

    # ----------------------------------------------------------------------
    # OPTION B — FALLBACK: normal Whisper
    # ----------------------------------------------------------------------
    print("[INFO] Loading Whisper fallback model:", model_size)
    model = whisper.load_model(model_size)

    print("[INFO] Running Whisper speech recognition...")
    result = model.transcribe(str(audio_path))

    final_text = result["text"].strip()
    text_out.write_text(final_text, encoding="utf-8")

    # Build SRT from whisper segments
    segments = result.get("segments", [])
    if segments:
        srt_path = segments_to_srt(segments, srt_out)
    else:
        srt_path = None

    return {
        "text": final_text,
        "text_path": str(text_out),
        "srt_path": str(srt_path)
    }


# --------------------------------------------------------------
# Convert video directly to text (wrapper)
# --------------------------------------------------------------
def transcribe_video(video_path: str, model_size="small"):
    """
    Wrapper: extract audio → transcribe → return result dict
    """
    audio_path = extract_audio(video_path)
    return transcribe_audio(audio_path, model_size)


# --------------------------------------------------------------
# Command line testing
# --------------------------------------------------------------
if __name__ == "__main__":
    test_audio = BASE_DIR / "input" / "sample.wav"
    if test_audio.exists():
        print(transcribe_audio(str(test_audio)))
    else:
        print("[WARNING] No sample audio found.")
