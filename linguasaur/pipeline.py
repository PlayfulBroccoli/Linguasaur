"""Orchestrates the full video-to-SRT workflow."""

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto

from linguasaur.audio import extract_audio
from linguasaur.constants import TRANSLATOR_LANGUAGES
from linguasaur.srt import Subtitle, segments_to_subtitles, write_srt
from linguasaur.transcriber import BACKEND_FASTER, transcribe
from linguasaur.translator import ENGINE_GOOGLE, translate_subtitles


class Stage(Enum):
    EXTRACTING_AUDIO = auto()
    LOADING_MODEL = auto()
    TRANSCRIBING = auto()
    GENERATING_SRT = auto()
    TRANSLATING = auto()
    DONE = auto()
    ERROR = auto()


@dataclass
class PipelineResult:
    srt_path: str
    translated_srt_path: str | None
    detected_language: str


def _format_eta(seconds: float) -> str:
    """Format seconds into a human-readable ETA string."""
    if seconds < 5:
        return ""
    if seconds < 60:
        return f"~{int(seconds)}s left"
    minutes = int(seconds / 60)
    secs = int(seconds % 60)
    return f"~{minutes}m {secs:02d}s left"


def run_pipeline(
    video_path: str,
    output_dir: str,
    model_size: str = "base",
    device: str = "auto",
    backend: str = BACKEND_FASTER,
    compute_type: str = "float16",
    source_language: str | None = None,
    target_language: str | None = None,
    translation_engine: str = ENGINE_GOOGLE,
    openai_api_key: str = "",
    openai_model: str = "gpt-4o",
    translation_workers: int = 5,
    on_stage: Callable[[Stage, str, float | None], None] | None = None,
) -> PipelineResult:
    """Full pipeline: extract audio -> transcribe -> SRT -> optionally translate.

    Args:
        video_path: Input video file path.
        output_dir: Where to write output files.
        model_size: Whisper model size.
        source_language: Source lang code or None for auto-detect.
        target_language: Target lang code or None to skip translation.
        on_stage: Callback(stage, message, percent_or_None) for progress reporting.

    Returns:
        PipelineResult with paths to generated files.
    """
    def notify(stage: Stage, message: str, percent: float | None = None):
        if on_stage:
            on_stage(stage, message, percent)

    wav_path = None
    try:
        # Step 1: Extract audio
        notify(Stage.EXTRACTING_AUDIO, "Extracting audio from video...")
        wav_path = extract_audio(video_path, output_dir)

        # Step 2: Transcribe
        from linguasaur.transcriber import get_default_device
        resolved_device = get_default_device() if device == "auto" else device
        device_label = "GPU (CUDA)" if resolved_device == "cuda" else "CPU"
        notify(Stage.LOADING_MODEL, f"Loading Whisper '{model_size}' model on {device_label}...")
        notify(Stage.TRANSCRIBING, "Transcribing audio...  0%", 0.0)

        def on_transcribe_progress(pct: float, eta: float):
            eta_str = _format_eta(eta)
            msg = f"Transcribing audio...  {pct:.0f}%"
            if eta_str:
                msg += f"   ({eta_str})"
            notify(Stage.TRANSCRIBING, msg, pct)

        result = transcribe(
            wav_path,
            model_size=model_size,
            language=source_language,
            device=device,
            backend=backend,
            compute_type=compute_type,
            on_progress=on_transcribe_progress,
        )

        detected_lang = result.get("language", source_language or "unknown")
        segments = result.get("segments", [])

        # Step 3: Generate SRT
        notify(Stage.GENERATING_SRT, "Generating SRT file...")
        subtitles = segments_to_subtitles(segments)
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        srt_path = os.path.join(output_dir, f"{base_name}.{detected_lang}.srt")
        write_srt(subtitles, srt_path)

        # Step 4: Translate (optional)
        translated_srt_path = None
        if target_language and target_language != detected_lang:
            total_subs = len(subtitles)
            notify(Stage.TRANSLATING, f"Translating subtitles...  0/{total_subs}", 0.0)

            trans_start = time.time()

            def on_translate_progress(completed: int, total: int):
                pct = completed / total * 100 if total else 0
                elapsed = time.time() - trans_start
                eta = (elapsed / completed * (total - completed)) if completed > 0 else 0.0
                eta_str = _format_eta(eta)
                msg = f"Translating subtitles...  {completed}/{total} lines"
                if eta_str:
                    msg += f"   ({eta_str})"
                notify(Stage.TRANSLATING, msg, pct)

            from linguasaur.constants import WHISPER_LANGUAGES
            src_code = TRANSLATOR_LANGUAGES.get(detected_lang, "auto")
            tgt_code = TRANSLATOR_LANGUAGES.get(target_language, target_language)
            # GPT works better with full language names
            src_name = WHISPER_LANGUAGES.get(detected_lang, detected_lang)
            tgt_name = WHISPER_LANGUAGES.get(target_language, target_language)
            translated = translate_subtitles(
                subtitles,
                source_lang=src_name if translation_engine != ENGINE_GOOGLE else src_code,
                target_lang=tgt_name if translation_engine != ENGINE_GOOGLE else tgt_code,
                engine=translation_engine,
                api_key=openai_api_key,
                model=openai_model,
                workers=translation_workers,
                on_progress=on_translate_progress,
            )
            translated_srt_path = os.path.join(
                output_dir, f"{base_name}.{target_language}.srt"
            )
            write_srt(translated, translated_srt_path)

        notify(Stage.DONE, "Done!", 100.0)
        return PipelineResult(
            srt_path=srt_path,
            translated_srt_path=translated_srt_path,
            detected_language=detected_lang,
        )

    finally:
        if wav_path and os.path.isfile(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass
