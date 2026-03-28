"""SRT subtitle generation and parsing."""

import re
from dataclasses import dataclass


@dataclass
class Subtitle:
    index: int
    start: float  # seconds
    end: float    # seconds
    text: str


def format_timestamp(seconds: float) -> str:
    """Convert float seconds to SRT timestamp format: HH:MM:SS,mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def segments_to_subtitles(segments: list[dict]) -> list[Subtitle]:
    """Convert Whisper segment dicts to Subtitle objects."""
    subtitles = []
    for i, seg in enumerate(segments, start=1):
        text = seg["text"].strip()
        if text:
            subtitles.append(Subtitle(
                index=i,
                start=seg["start"],
                end=seg["end"],
                text=text,
            ))
    return subtitles


def subtitles_to_srt(subtitles: list[Subtitle]) -> str:
    """Render a list of Subtitle objects into an SRT-formatted string."""
    blocks = []
    for sub in subtitles:
        block = (
            f"{sub.index}\n"
            f"{format_timestamp(sub.start)} --> {format_timestamp(sub.end)}\n"
            f"{sub.text}\n"
        )
        blocks.append(block)
    return "\n".join(blocks)


def write_srt(subtitles: list[Subtitle], output_path: str) -> str:
    """Write subtitles to an .srt file. Returns the output path."""
    srt_content = subtitles_to_srt(subtitles)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(srt_content)
    return output_path


def parse_srt(srt_text: str) -> list[Subtitle]:
    """Parse an SRT string back into Subtitle objects."""
    pattern = re.compile(
        r"(\d+)\n"
        r"(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})\n"
        r"(.+?)(?=\n\n|\n*$)",
        re.DOTALL,
    )
    subtitles = []
    for match in pattern.finditer(srt_text):
        index = int(match.group(1))
        start = _parse_timestamp(match.group(2))
        end = _parse_timestamp(match.group(3))
        text = match.group(4).strip()
        subtitles.append(Subtitle(index=index, start=start, end=end, text=text))
    return subtitles


def _parse_timestamp(ts: str) -> float:
    """Parse SRT timestamp 'HH:MM:SS,mmm' to float seconds."""
    hours, minutes, rest = ts.split(":")
    seconds, millis = rest.split(",")
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000
