# backend/app.py
import os
import shutil
import uuid
import logging
import subprocess
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

# Try to import user pipeline modules; if not available, provide fallbacks.
try:
    from speech_to_text import transcribe_audio as pipeline_transcribe_audio
    from speech_to_text import transcribe_audio_to_srt as pipeline_transcribe_audio_to_srt
except Exception:
    pipeline_transcribe_audio = None
    pipeline_transcribe_audio_to_srt = None

try:
    from face_recognition_module import process_video as pipeline_process_video
except Exception:
    pipeline_process_video = None

# Optional: whisper fallback (only used if speech_to_text not provided)
try:
    import whisper
except Exception:
    whisper = None

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("backend.app")

# App & CORS
app = FastAPI(title="FaceRecognition + SpeechToText Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # in production restrict this
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Storage locations
BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
RECORDINGS_DIR = STORAGE_DIR / "recordings"
TRANSCRIPTS_DIR = STORAGE_DIR / "transcripts"
PROCESSED_DIR = STORAGE_DIR / "processed_videos"

for d in (STORAGE_DIR, RECORDINGS_DIR, TRANSCRIPTS_DIR, PROCESSED_DIR):
    d.mkdir(parents=True, exist_ok=True)


# -------------------------
# Helper utilities
# -------------------------
def save_upload_file(upload_file: UploadFile, dest: Path) -> Path:
    """Save UploadFile to destination path (overwrites if exists)."""
    try:
        with dest.open("wb") as f:
            shutil.copyfileobj(upload_file.file, f)
        logger.info(f"Saved upload to {dest}")
        return dest
    finally:
        upload_file.file.close()


def extract_audio_from_video(video_path: Path, out_wav: Path) -> Path:
    """Use ffmpeg to extract audio to 16kHz mono WAV."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg to extract audio from video.")
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-loglevel", "error",
        str(out_wav)
    ]
    logger.info("Running ffmpeg to extract audio: %s", " ".join(cmd))
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed to extract audio.")
    return out_wav


# -------------------------
# Fallback transcription (if speech_to_text.py missing)
# -------------------------
def whisper_fallback_transcribe(audio_path: Path, model_name: str = "small") -> dict:
    """
    Minimal fallback transcription using openai-whisper.
    Returns { "text": "...", "srt_path": optional Path }
    """
    if whisper is None:
        raise RuntimeError(
            "No pipeline module found and whisper is not installed. "
            "Install 'whisper' or provide speech_to_text.py."
        )

    logger.info("Running fallback whisper model '%s' on %s", model_name, audio_path)
    model = whisper.load_model(model_name)
    result = model.transcribe(str(audio_path))
    text = result.get("text", "")

    # create a naive SRT from segments if available
    srt_path = TRANSCRIPTS_DIR / (audio_path.stem + ".srt")
    try:
        segments = result.get("segments", [])
        with srt_path.open("w", encoding="utf-8") as srtf:
            for i, seg in enumerate(segments, start=1):
                start = seg["start"]
                end = seg["end"]
                content = seg["text"].strip()
                def _fmt(t):
                    ms = int((t - int(t)) * 1000)
                    h = int(t // 3600)
                    m = int((t % 3600) // 60)
                    s = int(t % 60)
                    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
                srtf.write(f"{i}\n{_fmt(start)} --> {_fmt(end)}\n{content}\n\n")
    except Exception as e:
        logger.warning("Failed to write srt from whisper segments: %s", e)
        srt_path = None

    return {"text": text, "srt_path": str(srt_path) if srt_path and srt_path.exists() else None}


# -------------------------
# API Endpoints
# -------------------------

@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...), model: Optional[str] = "small"):
    """
    Upload an audio or video file (multipart/form-data).
    If video, server will extract audio and transcribe.
    Returns JSON: { "transcript": "...", "srt": "path or null", "audio_path": "..."}
    """
    # Save uploaded file
    fname = f"{uuid.uuid4().hex}_{file.filename}"
    saved_path = RECORDINGS_DIR / fname
    save_upload_file(file, saved_path)

    # If video, extract audio
    ext = saved_path.suffix.lower()
    audio_path = None
    if ext in [".mp4", ".mkv", ".mov", ".webm", ".avi"]:
        audio_wav = RECORDINGS_DIR / (saved_path.stem + ".wav")
        try:
            extract_audio_from_video(saved_path, audio_wav)
            audio_path = audio_wav
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Audio extraction failed: {e}")
    else:
        # assume it's audio already
        audio_path = saved_path

    # Transcribe using pipeline if available, else fallback
    try:
        if pipeline_transcribe_audio is not None:
            # expected to return dict { "text":..., "srt_path": ... }
            result = pipeline_transcribe_audio(str(audio_path))
            text = result.get("text") or result.get("transcript") or ""
            srt = result.get("srt_path") or result.get("srt") or None
        else:
            result = whisper_fallback_transcribe(audio_path, model)
            text = result["text"]
            srt = result.get("srt_path")
    except Exception as e:
        logger.exception("Transcription failed")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")

    # Save transcript text file
    transcript_path = TRANSCRIPTS_DIR / (audio_path.stem + ".txt")
    transcript_path.write_text(text, encoding="utf-8")

    return JSONResponse({
        "transcript": text,
        "transcript_path": str(transcript_path),
        "srt_path": srt,
        "audio_path": str(audio_path)
    })


@app.post("/recognize")
async def recognize_video(file: UploadFile = File(...)):
    """
    Upload a video file; runs face recognition pipeline.
    Returns: { "processed_video": path, "frames_processed": n }
    """
    fname = f"{uuid.uuid4().hex}_{file.filename}"
    saved_video = RECORDINGS_DIR / fname
    save_upload_file(file, saved_video)

    if pipeline_process_video is None:
        raise HTTPException(status_code=500, detail=(
            "Face recognition pipeline not available. Create 'face_recognition_module.py' "
            "with a function 'process_video(input_video_path: str) -> dict' that returns "
            "a dict like { 'processed_path': '/path/to/file', 'frames': 123 }."
        ))

    try:
        # Expect pipeline_process_video to be synchronous and return a dict
        result = pipeline_process_video(str(saved_video))
    except Exception as e:
        logger.exception("Face recognition failed")
        raise HTTPException(status_code=500, detail=f"Face recognition failed: {e}")

    return JSONResponse(result)


@app.post("/process_all")
async def process_all(file: UploadFile = File(...), model: Optional[str] = "small"):
    """
    Upload a video file -> run face recognition then transcription.
    Returns: { "processed_video":..., "transcript":..., "srt":... }
    """
    fname = f"{uuid.uuid4().hex}_{file.filename}"
    saved_video = RECORDINGS_DIR / fname
    save_upload_file(file, saved_video)

    # 1) face recognition
    if pipeline_process_video is None:
        raise HTTPException(status_code=500, detail=(
            "Face recognition pipeline not available. Create 'face_recognition_module.py'."
        ))

    try:
        face_result = pipeline_process_video(str(saved_video))
    except Exception as e:
        logger.exception("Face recognition failed")
        raise HTTPException(status_code=500, detail=f"Face recognition failed: {e}")

    # 2) extract audio & transcribe
    try:
        audio_wav = RECORDINGS_DIR / (saved_video.stem + ".wav")
        extract_audio_from_video(saved_video, audio_wav)
        if pipeline_transcribe_audio is not None:
            trans_result = pipeline_transcribe_audio(str(audio_wav))
            text = trans_result.get("text") or ""
            srt = trans_result.get("srt_path") or trans_result.get("srt") or None
        else:
            wf = whisper_fallback_transcribe(audio_wav, model)
            text = wf["text"]
            srt = wf.get("srt_path")
    except Exception as e:
        logger.exception("Transcription failed after face recognition")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")

    transcript_path = TRANSCRIPTS_DIR / (audio_wav.stem + ".txt")
    transcript_path.write_text(text, encoding="utf-8")

    return JSONResponse({
        "face_result": face_result,
        "transcript": text,
        "transcript_path": str(transcript_path),
        "srt_path": srt
    })


@app.get("/download/{kind}/{filename}")
def download(kind: str, filename: str):
    """
    Download stored files:
    kind in: recordings | transcripts | processed
    """
    kind_map = {
        "recordings": RECORDINGS_DIR,
        "transcripts": TRANSCRIPTS_DIR,
        "processed": PROCESSED_DIR
    }
    if kind not in kind_map:
        raise HTTPException(status_code=400, detail="Invalid kind")

    path = kind_map[kind] / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(str(path), filename=path.name)


@app.get("/health")
def health():
    return {"status": "ok"}


# -------------------------
# run with `uvicorn app:app --reload --port 8000` or python app.py
# -------------------------
if __name__ == "__main__":
    import uvicorn
    logger.info("Starting server on http://0.0.0.0:8000")
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
