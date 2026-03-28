"""Audio extraction from video files using ffmpeg."""

import os
import shutil
import subprocess


def extract_audio(video_path: str, output_dir: str | None = None) -> str:
    """Extract audio from a video file as 16kHz mono WAV.

    Args:
        video_path: Absolute path to the video file.
        output_dir: Directory for the WAV file. Defaults to same directory as video.

    Returns:
        Absolute path to the extracted .wav file.

    Raises:
        FileNotFoundError: If video_path or ffmpeg not found.
        RuntimeError: If ffmpeg exits with a non-zero code.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError(
            "ffmpeg not found. Please install ffmpeg and ensure it is on your PATH.\n"
            "Download: https://ffmpeg.org/download.html"
        )

    if output_dir is None:
        output_dir = os.path.dirname(video_path)

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    output_path = os.path.join(output_dir, f"{base_name}_audio.wav")

    cmd = [
        "ffmpeg",
        "-i", video_path,
        "-vn",                  # no video
        "-acodec", "pcm_s16le", # 16-bit PCM
        "-ar", "16000",         # 16kHz sample rate (Whisper requirement)
        "-ac", "1",             # mono
        "-y",                   # overwrite if exists
        output_path,
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr}")

    return output_path


def get_audio_duration(audio_path: str) -> float:
    """Return audio duration in seconds using ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        audio_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0
