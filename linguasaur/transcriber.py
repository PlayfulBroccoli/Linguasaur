"""Whisper transcription — original or faster-whisper backend."""

import time
from collections.abc import Callable

import torch
import tqdm as tqdm_module

BACKEND_ORIGINAL = "Original Whisper"
BACKEND_FASTER = "Faster Whisper (recommended)"

# Compute types available for faster-whisper on GPU
COMPUTE_TYPES_GPU = ["float16", "int8_float16", "int8"]
COMPUTE_TYPES_CPU = ["int8", "float32"]

_original_cache: dict[tuple[str, str], object] = {}
_faster_cache: dict[tuple[str, str, str], object] = {}


def get_default_device() -> str:
    """Return 'cuda' if a GPU is available, otherwise 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Original Whisper
# ---------------------------------------------------------------------------

def _make_progress_tqdm(on_progress: Callable[[float, float], None]):
    class ProgressTqdm(tqdm_module.tqdm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._prog_start = time.time()

        def update(self, n=1):
            super().update(n)
            if self.total and self.total > 0:
                pct = min(self.n / self.total * 100, 99.0)
                elapsed = time.time() - self._prog_start
                eta = (elapsed / self.n * (self.total - self.n)) if self.n > 0 else 0.0
                on_progress(pct, eta)

    return ProgressTqdm


def _load_original(model_size: str, device: str):
    import whisper
    key = (model_size, device)
    if key not in _original_cache:
        _original_cache[key] = whisper.load_model(model_size, device=device)
    return _original_cache[key]


def _transcribe_original(
    audio_path: str,
    model_size: str,
    language: str | None,
    device: str,
    on_progress: Callable[[float, float], None] | None,
) -> dict:
    model = _load_original(model_size, device)
    options: dict = {"verbose": False}
    if language:
        options["language"] = language

    if on_progress:
        original_cls = tqdm_module.tqdm
        tqdm_module.tqdm = _make_progress_tqdm(on_progress)
        try:
            return model.transcribe(audio_path, **options)
        finally:
            tqdm_module.tqdm = original_cls

    return model.transcribe(audio_path, **options)


# ---------------------------------------------------------------------------
# Faster Whisper
# ---------------------------------------------------------------------------

def _load_faster(model_size: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel
    key = (model_size, device, compute_type)
    if key not in _faster_cache:
        _faster_cache[key] = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _faster_cache[key]


def _transcribe_faster(
    audio_path: str,
    model_size: str,
    language: str | None,
    device: str,
    compute_type: str,
    on_progress: Callable[[float, float], None] | None,
) -> dict:
    from linguasaur.audio import get_audio_duration

    model = _load_faster(model_size, device, compute_type)
    duration = get_audio_duration(audio_path) if on_progress else 0.0

    kwargs: dict = {"beam_size": 5}
    if language:
        kwargs["language"] = language

    segments_gen, info = model.transcribe(audio_path, **kwargs)

    segments = []
    start_time = time.time()

    for seg in segments_gen:
        segments.append({
            "id": len(segments),
            "start": seg.start,
            "end": seg.end,
            "text": seg.text,
        })
        if on_progress and duration > 0:
            pct = min(seg.end / duration * 100, 99.0)
            elapsed = time.time() - start_time
            progress_fraction = seg.end / duration
            eta = (elapsed / progress_fraction * (1 - progress_fraction)) if progress_fraction > 0 else 0.0
            on_progress(pct, eta)

    return {
        "text": " ".join(s["text"] for s in segments),
        "segments": segments,
        "language": info.language,
    }


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def load_model(model_size: str = "base", device: str = "auto",
               backend: str = BACKEND_FASTER, compute_type: str = "float16"):
    """Pre-load a model into cache."""
    resolved = get_default_device() if device == "auto" else device
    if backend == BACKEND_FASTER:
        ct = compute_type or ("float16" if resolved == "cuda" else "int8")
        _load_faster(model_size, resolved, ct)
    else:
        _load_original(model_size, resolved)


def transcribe(
    audio_path: str,
    model_size: str = "base",
    language: str | None = None,
    device: str = "auto",
    backend: str = BACKEND_FASTER,
    compute_type: str = "float16",
    on_progress: Callable[[float, float], None] | None = None,
) -> dict:
    """Transcribe audio. Returns dict with 'text', 'segments', 'language'.

    Args:
        audio_path: Path to audio file.
        model_size: tiny / base / small / medium / large.
        language: ISO 639-1 code or None for auto-detect.
        device: 'auto', 'cpu', or 'cuda'.
        backend: BACKEND_ORIGINAL or BACKEND_FASTER.
        compute_type: float16 / int8_float16 / int8 (faster-whisper only).
        on_progress: Callback(percent 0-100, eta_seconds).
    """
    resolved = get_default_device() if device == "auto" else device

    if backend == BACKEND_FASTER:
        ct = compute_type or ("float16" if resolved == "cuda" else "int8")
        return _transcribe_faster(audio_path, model_size, language, resolved, ct, on_progress)

    return _transcribe_original(audio_path, model_size, language, resolved, on_progress)
