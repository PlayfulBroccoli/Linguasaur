# Linguasaur

A desktop application that converts video files into SRT subtitle files using OpenAI Whisper for transcription, with optional translation support.

## Features

- **Transcription** — Converts speech from video files to timestamped SRT subtitles
- **Dual Whisper backends** — Use original OpenAI Whisper or the faster `faster-whisper` library
- **GPU acceleration** — CUDA support with configurable compute types (`float16`, `int8`)
- **Auto language detection** — Or manually specify the source language
- **Translation** — Optionally translate subtitles using Google Translate (free) or OpenAI GPT
- **99+ languages** — Full Whisper language coverage
- **Progress tracking** — Real-time progress bar with ETA across all pipeline stages
- **Settings persistence** — Your preferences are saved between sessions

## Supported Formats

Input video: `.mp4`, `.mkv`, `.avi`, `.mov`, `.wmv`, `.flv`, `.webm`, `.m4v`, `.mpg`, `.mpeg`

Output: `.{lang}.srt` subtitle files

## Requirements

- Python 3.8+
- [FFmpeg](https://ffmpeg.org/download.html) — must be installed and available on your PATH

## Installation

```bash
git clone https://github.com/your-username/Project_Linguasaur.git
cd Project_Linguasaur
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
pip install -r requirements.txt
```

> **GPU users:** Install PyTorch with CUDA support before installing requirements:
> ```bash
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
> ```

## Usage

```bash
python main.py
```

1. Select your video file
2. Choose a Whisper model size (larger = more accurate, slower)
3. Set the source language or leave on Auto Detect
4. (Optional) Enable translation and pick a target language
5. Click **Start** and wait for the `.srt` file to appear next to your video

### Model Size Guide

| Model  | Speed  | Accuracy | VRAM  |
|--------|--------|----------|-------|
| tiny   | Fast   | Low      | ~1 GB |
| base   | Fast   | Fair     | ~1 GB |
| small  | Medium | Good     | ~2 GB |
| medium | Slow   | Great    | ~5 GB |
| large  | Slow   | Best     | ~10 GB |

## Translation Engines

- **Google Translate** — Free, no API key required
- **OpenAI GPT** — Higher quality, requires an OpenAI API key (set in the app settings)

## Project Structure

```
Project_Linguasaur/
├── main.py                  # Entry point
├── requirements.txt
└── linguasaur/
    ├── gui.py               # Tkinter desktop UI
    ├── pipeline.py          # Main workflow orchestration
    ├── transcriber.py       # Whisper transcription (both backends)
    ├── translator.py        # Google / GPT translation
    ├── audio.py             # FFmpeg audio extraction
    ├── srt.py               # SRT parsing and generation
    └── constants.py         # Languages, formats, model sizes
```

## License

MIT
