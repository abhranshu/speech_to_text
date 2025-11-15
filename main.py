# backend/main.py
"""
This file lets you run your pipelines WITHOUT the Chrome extension.

Usage examples:
-------------------------------------------------
python main.py --video input/input_video.mp4
python main.py --audio storage/recordings/sample.wav
python main.py --process-all input/input_video.mp4
-------------------------------------------------
"""

import argparse
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

# import backend modules
from face_recognition import process_video
try:
    from speech_to_text import transcribe_audio, transcribe_audio_to_srt
except Exception:
    transcribe_audio = None
    transcribe_audio_to_srt = None

import subprocess


def extract_audio_ffmpeg(video_path: str, out_path: str):
    """Extract audio WAV from video using ffmpeg."""
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-ac", "1",
        "-ar", "16000",
        "-vn",
        "-loglevel", "error",
        out_path
    ]
    print("[INFO] Extracting audio:", " ".join(cmd))
    p = subprocess.run(cmd)
    if p.returncode != 0:
        raise RuntimeError("FFmpeg failed to extract audio.")
    return out_path


def run_face_recognition(video_path: str):
    print("\n========== FACE RECOGNITION ==========")
    result = process_video(video_path)
    print("\n[RESULT]")
    print("Processed Video:", result["processed_path"])
    print("Frames Processed:", result["frames"])
    print("FPS:", result["fps"])
    return result


def run_speech_to_text(audio_path: str):
    print("\n========== SPEECH TO TEXT ==========")

    if transcribe_audio is None:
        print("[ERROR] speech_to_text.py not found!")
        print("Install whisper OR add speech_to_text.py module.")
        sys.exit(1)

    result = transcribe_audio(audio_path)
    text = result.get("text", "")
    srt = result.get("srt_path")

    print("\n[TRANSCRIPT]")
    print(text)

    print("\n[OUTPUT PATHS]")
    print("Transcript TXT:", result.get("text_path"))
    print("SRT:", srt)

    return result


def run_process_all(video_path: str):
    """
    1. Run face recognition
    2. Extract audio
    3. Run speech to text
    """
    print("\n========== RUNNING FULL PIPELINE ==========")

    face_out = run_face_recognition(video_path)

    output_wav = str(BASE_DIR / "output" / (Path(video_path).stem + ".wav"))
    extract_audio_ffmpeg(video_path, output_wav)

    stt_out = run_speech_to_text(output_wav)

    print("\n========== FINAL RESULT ==========")
    return {
        "face": face_out,
        "speech": stt_out
    }


def main():
    parser = argparse.ArgumentParser(description="Backend Local Runner")
    parser.add_argument("--video", type=str, help="Run face recognition only")
    parser.add_argument("--audio", type=str, help="Run speech to text only")
    parser.add_argument("--process-all", type=str, help="Run full pipeline (faces + STT)")
    args = parser.parse_args()

    if args.video:
        run_face_recognition(args.video)

    elif args.audio:
        run_speech_to_text(args.audio)

    elif args.process_all:
        run_process_all(args.process_all)

    else:
        print("No arguments provided!")
        print("Examples:")
        print(" python main.py --video input/input_video.mp4")
        print(" python main.py --audio storage/recordings/xyz.wav")
        print(" python main.py --process-all input/input_video.mp4")


if __name__ == "__main__":
    main()
