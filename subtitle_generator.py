# backend/subtitle_generator.py
"""
subtitle_generator.py

Utility to generate subtitles:
- SRT subtitles
- VTT subtitles
- Plain text transcript

Accepts Whisper or WhisperX segments:
segments = [
    {"start": 0.0, "end": 1.2, "text": "Hello world"},
    {"start": 1.3, "end": 3.8, "text": "This is a test"}
]

"""

from pathlib import Path
from utils import to_srt_time, logger


# ----------------------------------------------------------
# Convert seconds → VTT format time
# ----------------------------------------------------------
def to_vtt_time(t: float):
    ms = int((t - int(t)) * 1000)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


# ----------------------------------------------------------
# Generate SRT subtitle file
# ----------------------------------------------------------
def generate_srt(segments, output_path: str):
    output_path = Path(output_path)

    with output_path.open("w", encoding="utf-8") as f:
        for idx, seg in enumerate(segments, start=1):
            start = to_srt_time(seg["start"])
            end = to_srt_time(seg["end"])
            text = seg["text"].strip()

            f.write(f"{idx}\n{start} --> {end}\n{text}\n\n")

    logger.info(f"[SRT] Generated SRT file: {output_path}")
    return str(output_path)


# ----------------------------------------------------------
# Generate VTT subtitle file
# ----------------------------------------------------------
def generate_vtt(segments, output_path: str):
    output_path = Path(output_path)

    with output_path.open("w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for seg in segments:
            start = to_vtt_time(seg["start"])
            end = to_vtt_time(seg["end"])
            text = seg["text"].strip()

            f.write(f"{start} --> {end}\n{text}\n\n")

    logger.info(f"[VTT] Generated VTT file: {output_path}")
    return str(output_path)


# ----------------------------------------------------------
# Generate plain text transcript
# ----------------------------------------------------------
def generate_txt(segments, output_path: str):
    output_path = Path(output_path)

    text = "\n".join([seg["text"].strip() for seg in segments])

    output_path.write_text(text, encoding="utf-8")
    logger.info(f"[TXT] Generated TXT transcript: {output_path}")

    return str(output_path)


# ----------------------------------------------------------
# Master function (one call to create all formats)
# ----------------------------------------------------------
def generate_all_subtitles(segments, base_output_path: str):
    """
    Given segments:
        [{start, end, text}, ...]
    Returns dictionary:
        {
          "srt": "...",
          "vtt": "...",
          "txt": "..."
        }
    """

    base = Path(base_output_path).with_suffix("")

    srt_file = generate_srt(segments, str(base) + ".srt")
    vtt_file = generate_vtt(segments, str(base) + ".vtt")
    txt_file = generate_txt(segments, str(base) + ".txt")

    return {
        "srt": srt_file,
        "vtt": vtt_file,
        "txt": txt_file
    }


# ----------------------------------------------------------
# Self-test when run directly
# ----------------------------------------------------------
if __name__ == "__main__":
    test_segments = [
        {"start": 0.0, "end": 1.2, "text": "Hello world"},
        {"start": 1.3, "end": 2.8, "text": "This is a demo subtitle."}
    ]

    out = generate_all_subtitles(test_segments, "demo_output")
    print(out)
