"""Subtitle translation — Google Translate or OpenAI GPT."""

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

from linguasaur.srt import Subtitle

ENGINE_GOOGLE = "Google Translate"
ENGINE_GPT = "OpenAI GPT"


# ---------------------------------------------------------------------------
# Google Translate
# ---------------------------------------------------------------------------

def _translate_google(
    subtitles: list[Subtitle],
    source_lang: str,
    target_lang: str,
    on_progress: Callable[[int, int], None] | None,
) -> list[Subtitle]:
    from deep_translator import GoogleTranslator

    translator = GoogleTranslator(source=source_lang, target=target_lang)
    texts = [sub.text for sub in subtitles]
    translated: list[str] = []
    total = len(texts)
    batch_size = 50

    for i in range(0, total, batch_size):
        batch = texts[i:i + batch_size]
        translated.extend(translator.translate_batch(batch))
        if on_progress:
            on_progress(min(i + batch_size, total), total)
        if i + batch_size < total:
            time.sleep(0.5)

    return [
        Subtitle(s.index, s.start, s.end, t or s.text)
        for s, t in zip(subtitles, translated)
    ]


# ---------------------------------------------------------------------------
# OpenAI GPT (parallel batches)
# ---------------------------------------------------------------------------

def _translate_gpt(
    subtitles: list[Subtitle],
    source_lang: str,
    target_lang: str,
    api_key: str,
    model: str,
    batch_size: int,
    workers: int,
    on_progress: Callable[[int, int], None] | None,
) -> list[Subtitle]:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    total = len(subtitles)
    batches = [subtitles[i:i + batch_size] for i in range(0, total, batch_size)]
    results: list[list[Subtitle] | None] = [None] * len(batches)

    completed = [0]
    lock = threading.Lock()

    system_prompt = (
        f"You are a professional subtitle translator. "
        f"Translate each line from {source_lang} to {target_lang}. "
        f"Rules: preserve the exact number of lines, keep the original tone and style, "
        f"return ONLY the translated lines one per line with no numbering or explanations."
    )

    def translate_batch(idx: int, batch: list[Subtitle]) -> tuple[int, list[Subtitle]]:
        lines_text = "\n".join(sub.text for sub in batch)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": lines_text},
            ],
            temperature=0.3,
        )
        translated_lines = response.choices[0].message.content.strip().split("\n")

        # Safety: if GPT returns wrong count, pad with originals
        while len(translated_lines) < len(batch):
            translated_lines.append(batch[len(translated_lines)].text)
        translated_lines = translated_lines[:len(batch)]

        translated_batch = [
            Subtitle(sub.index, sub.start, sub.end, line.strip() or sub.text)
            for sub, line in zip(batch, translated_lines)
        ]

        with lock:
            completed[0] += len(batch)
            if on_progress:
                on_progress(completed[0], total)

        return idx, translated_batch

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(translate_batch, i, batch): i
            for i, batch in enumerate(batches)
        }
        for future in as_completed(futures):
            idx, translated_batch = future.result()
            results[idx] = translated_batch

    return [sub for batch in results for sub in batch]


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def translate_subtitles(
    subtitles: list[Subtitle],
    source_lang: str,
    target_lang: str,
    engine: str = ENGINE_GOOGLE,
    # GPT options
    api_key: str = "",
    model: str = "gpt-4o",
    batch_size: int = 20,
    workers: int = 5,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[Subtitle]:
    """Translate subtitles using the chosen engine.

    Args:
        subtitles: List of Subtitle objects.
        source_lang: Source language name or code.
        target_lang: Target language name or code.
        engine: ENGINE_GOOGLE or ENGINE_GPT.
        api_key: OpenAI API key (GPT only).
        model: OpenAI model name (GPT only).
        batch_size: Lines per API call (GPT only).
        workers: Concurrent API calls (GPT only).
        on_progress: Callback(completed, total).
    """
    if engine == ENGINE_GPT:
        if not api_key:
            raise ValueError("OpenAI API key is required for GPT translation.")
        return _translate_gpt(
            subtitles, source_lang, target_lang,
            api_key=api_key, model=model,
            batch_size=batch_size, workers=workers,
            on_progress=on_progress,
        )

    return _translate_google(subtitles, source_lang, target_lang, on_progress)
