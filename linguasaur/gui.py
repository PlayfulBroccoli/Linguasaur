"""Tkinter GUI for Linguasaur."""

import json
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from linguasaur.constants import (
    SUPPORTED_VIDEO_EXTENSIONS,
    WHISPER_LANGUAGES,
    WHISPER_MODEL_SIZES,
)
from linguasaur.pipeline import PipelineResult, Stage, run_pipeline
from linguasaur.transcriber import (
    BACKEND_FASTER, BACKEND_ORIGINAL, COMPUTE_TYPES_CPU, COMPUTE_TYPES_GPU,
    get_default_device,
)
from linguasaur.translator import ENGINE_GOOGLE, ENGINE_GPT


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Linguasaur - Video Subtitle Generator")
        self.root.geometry("620x760")
        self.root.resizable(False, False)

        self._processing = False
        self._progress_mode = "indeterminate"

        # Language options for dropdowns
        self._lang_names = ["Auto-detect"] + sorted(WHISPER_LANGUAGES.values())
        self._lang_codes = [None] + [
            code for code, name in sorted(WHISPER_LANGUAGES.items(), key=lambda x: x[1])
        ]
        self._target_lang_names = sorted(WHISPER_LANGUAGES.values())
        self._target_lang_codes = [
            code for code, name in sorted(WHISPER_LANGUAGES.items(), key=lambda x: x[1])
        ]

        self._build_ui()
        self._load_settings()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=20)
        main.pack(fill=tk.BOTH, expand=True)

        row = 0

        # --- Title ---
        ttk.Label(main, text="Linguasaur", font=("Segoe UI", 18, "bold")).grid(
            row=row, column=0, columnspan=3, pady=(0, 10)
        )
        row += 1

        ttk.Label(main, text="Video to SRT Subtitle Generator", font=("Segoe UI", 10)).grid(
            row=row, column=0, columnspan=3, pady=(0, 15)
        )
        row += 1

        # --- Video File ---
        ttk.Label(main, text="Video File:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.video_path_var = tk.StringVar()
        ttk.Entry(main, textvariable=self.video_path_var, width=45, state="readonly").grid(
            row=row, column=1, padx=5, pady=5
        )
        ttk.Button(main, text="Browse...", command=self._select_video).grid(
            row=row, column=2, pady=5
        )
        row += 1

        # --- Whisper Model ---
        ttk.Label(main, text="Whisper Model:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.model_var = tk.StringVar(value="base")
        ttk.Combobox(
            main, textvariable=self.model_var, values=list(WHISPER_MODEL_SIZES),
            state="readonly", width=15,
        ).grid(row=row, column=1, sticky=tk.W, padx=5, pady=5)
        row += 1

        # --- Device ---
        ttk.Label(main, text="Device:").grid(row=row, column=0, sticky=tk.W, pady=5)
        gpu_available = get_default_device() == "cuda"
        gpu_label = "GPU (CUDA) ✓" if gpu_available else "GPU (CUDA) — not available"
        self.device_var = tk.StringVar(value="Auto (GPU if available)")
        device_combo = ttk.Combobox(
            main, textvariable=self.device_var,
            values=["Auto (GPU if available)", gpu_label, "CPU"],
            state="readonly", width=28,
        )
        device_combo.grid(row=row, column=1, sticky=tk.W, padx=5, pady=5)
        row += 1

        # --- Whisper Backend ---
        ttk.Label(main, text="Whisper Backend:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.backend_var = tk.StringVar(value=BACKEND_FASTER)
        ttk.Combobox(
            main, textvariable=self.backend_var,
            values=[BACKEND_FASTER, BACKEND_ORIGINAL],
            state="readonly", width=28,
        ).grid(row=row, column=1, sticky=tk.W, padx=5, pady=5)
        row += 1

        # --- Compute Type (faster-whisper GPU option) ---
        ttk.Label(main, text="Compute Type:").grid(row=row, column=0, sticky=tk.W, pady=5)
        gpu_available = get_default_device() == "cuda"
        self.compute_type_var = tk.StringVar(value="float16" if gpu_available else "int8")
        self._compute_combo = ttk.Combobox(
            main, textvariable=self.compute_type_var,
            values=COMPUTE_TYPES_GPU if gpu_available else COMPUTE_TYPES_CPU,
            state="readonly", width=15,
        )
        self._compute_combo.grid(row=row, column=1, sticky=tk.W, padx=5, pady=5)
        ttk.Label(main, text="(float16 = fastest on GPU)", foreground="#888").grid(
            row=row, column=1, sticky=tk.W, padx=130, pady=5
        )
        row += 1

        # --- Source Language ---
        ttk.Label(main, text="Source Language:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.source_lang_var = tk.StringVar(value="Auto-detect")
        ttk.Combobox(
            main, textvariable=self.source_lang_var, values=self._lang_names,
            state="readonly", width=25,
        ).grid(row=row, column=1, sticky=tk.W, padx=5, pady=5)
        row += 1

        # --- Translate Checkbox ---
        self.translate_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            main, text="Translate subtitles", variable=self.translate_var,
            command=self._toggle_translate,
        ).grid(row=row, column=0, columnspan=2, sticky=tk.W, pady=5)
        row += 1

        # --- Target Language ---
        ttk.Label(main, text="Target Language:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.target_lang_var = tk.StringVar(value="Spanish")
        self.target_combo = ttk.Combobox(
            main, textvariable=self.target_lang_var, values=self._target_lang_names,
            state="disabled", width=25,
        )
        self.target_combo.grid(row=row, column=1, sticky=tk.W, padx=5, pady=5)
        row += 1

        # --- Translation Engine ---
        ttk.Label(main, text="Translation Engine:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.engine_var = tk.StringVar(value=ENGINE_GOOGLE)
        ttk.Combobox(
            main, textvariable=self.engine_var,
            values=[ENGINE_GOOGLE, ENGINE_GPT],
            state="readonly", width=25,
        ).grid(row=row, column=1, sticky=tk.W, padx=5, pady=5)
        self.engine_var.trace_add("write", lambda *_: self._toggle_gpt_fields())
        row += 1

        # --- OpenAI API Key ---
        self._api_key_row = row
        ttk.Label(main, text="OpenAI API Key:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.api_key_var = tk.StringVar()
        self._api_key_entry = ttk.Entry(main, textvariable=self.api_key_var, width=45, show="*")
        self._api_key_entry.grid(row=row, column=1, columnspan=2, padx=5, pady=5, sticky=tk.W)
        row += 1

        # --- OpenAI Model ---
        ttk.Label(main, text="GPT Model:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.gpt_model_var = tk.StringVar(value="gpt-4o")
        self._gpt_model_entry = ttk.Entry(main, textvariable=self.gpt_model_var, width=25)
        self._gpt_model_entry.grid(row=row, column=1, sticky=tk.W, padx=5, pady=5)
        row += 1

        # --- Translation Workers ---
        ttk.Label(main, text="Translation Workers:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.workers_var = tk.IntVar(value=5)
        self._workers_spin = ttk.Spinbox(main, from_=1, to=10, textvariable=self.workers_var, width=5)
        self._workers_spin.grid(row=row, column=1, sticky=tk.W, padx=5, pady=5)
        ttk.Label(main, text="(parallel API calls)", foreground="#888").grid(
            row=row, column=1, sticky=tk.W, padx=60, pady=5
        )
        row += 1

        self._toggle_gpt_fields()  # set initial state

        # --- Output Folder ---
        ttk.Label(main, text="Output Folder:").grid(row=row, column=0, sticky=tk.W, pady=5)
        self.output_dir_var = tk.StringVar()
        ttk.Entry(main, textvariable=self.output_dir_var, width=45, state="readonly").grid(
            row=row, column=1, padx=5, pady=5
        )
        ttk.Button(main, text="Browse...", command=self._select_output_dir).grid(
            row=row, column=2, pady=5
        )
        row += 1

        # --- Start Button ---
        self.start_btn = ttk.Button(
            main, text="Start Processing", command=self._start_processing
        )
        self.start_btn.grid(row=row, column=0, columnspan=3, pady=15)
        row += 1

        # --- Status label (stage name) ---
        self.stage_var = tk.StringVar(value="Ready.")
        ttk.Label(main, textvariable=self.stage_var, font=("Segoe UI", 9, "bold")).grid(
            row=row, column=0, columnspan=3, sticky=tk.W, pady=(5, 0)
        )
        row += 1

        # --- Detail label (percent + ETA) ---
        self.detail_var = tk.StringVar(value="")
        ttk.Label(main, textvariable=self.detail_var, font=("Segoe UI", 9),
                  foreground="#555555").grid(
            row=row, column=0, columnspan=3, sticky=tk.W, pady=(0, 4)
        )
        row += 1

        # --- Progress Bar ---
        self.progress = ttk.Progressbar(main, mode="indeterminate", length=560, maximum=100)
        self.progress.grid(row=row, column=0, columnspan=3, pady=(0, 5))
        row += 1

        # --- Output paths (shown after completion) ---
        self.output_var = tk.StringVar()
        ttk.Label(
            main, textvariable=self.output_var, font=("Segoe UI", 9),
            foreground="green", wraplength=560,
        ).grid(row=row, column=0, columnspan=3, sticky=tk.W, pady=5)

    _SETTINGS_PATH = os.path.join(os.path.expanduser("~"), ".linguasaur_settings.json")

    def _load_settings(self):
        try:
            with open(self._SETTINGS_PATH, encoding="utf-8") as f:
                s = json.load(f)
            if s.get("model"):
                self.model_var.set(s["model"])
            if s.get("device"):
                self.device_var.set(s["device"])
            if s.get("backend"):
                self.backend_var.set(s["backend"])
            if s.get("compute_type"):
                self.compute_type_var.set(s["compute_type"])
            if s.get("engine"):
                self.engine_var.set(s["engine"])
                self._toggle_gpt_fields()
            if s.get("api_key"):
                self.api_key_var.set(s["api_key"])
            if s.get("gpt_model"):
                self.gpt_model_var.set(s["gpt_model"])
            if s.get("workers"):
                self.workers_var.set(s["workers"])
            if s.get("source_lang"):
                self.source_lang_var.set(s["source_lang"])
            if s.get("translate") is not None:
                self.translate_var.set(s["translate"])
                self._toggle_translate()
            if s.get("target_lang"):
                self.target_lang_var.set(s["target_lang"])
            if s.get("output_dir") and os.path.isdir(s["output_dir"]):
                self.output_dir_var.set(s["output_dir"])
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            pass  # first run or corrupt file — just use defaults

    def _save_settings(self):
        try:
            s = {
                "model": self.model_var.get(),
                "device": self.device_var.get(),
                "backend": self.backend_var.get(),
                "compute_type": self.compute_type_var.get(),
                "engine": self.engine_var.get(),
                "api_key": self.api_key_var.get(),
                "gpt_model": self.gpt_model_var.get(),
                "workers": self.workers_var.get(),
                "source_lang": self.source_lang_var.get(),
                "translate": self.translate_var.get(),
                "target_lang": self.target_lang_var.get(),
                "output_dir": self.output_dir_var.get(),
            }
            with open(self._SETTINGS_PATH, "w", encoding="utf-8") as f:
                json.dump(s, f, indent=2)
        except OSError:
            pass

    def _on_close(self):
        self._save_settings()
        self.root.destroy()

    def _toggle_translate(self):
        self.target_combo.config(state="readonly" if self.translate_var.get() else "disabled")

    def _toggle_gpt_fields(self):
        is_gpt = self.engine_var.get() == ENGINE_GPT
        state = "normal" if is_gpt else "disabled"
        self._api_key_entry.config(state=state)
        self._gpt_model_entry.config(state=state)
        self._workers_spin.config(state=state)

    def _select_video(self):
        filetypes = [
            ("Video files", " ".join(f"*{ext}" for ext in SUPPORTED_VIDEO_EXTENSIONS)),
            ("All files", "*.*"),
        ]
        path = filedialog.askopenfilename(title="Select Video File", filetypes=filetypes)
        if path:
            self.video_path_var.set(path)
            if not self.output_dir_var.get():
                self.output_dir_var.set(os.path.dirname(path))

    def _select_output_dir(self):
        path = filedialog.askdirectory(title="Select Output Folder")
        if path:
            self.output_dir_var.set(path)

    def _get_source_lang_code(self) -> str | None:
        idx = self._lang_names.index(self.source_lang_var.get())
        return self._lang_codes[idx]

    def _get_device(self) -> str:
        val = self.device_var.get()
        if "CPU" in val:
            return "cpu"
        if "GPU" in val:
            return "cuda"
        return "auto"

    def _get_target_lang_code(self) -> str | None:
        if not self.translate_var.get():
            return None
        idx = self._target_lang_names.index(self.target_lang_var.get())
        return self._target_lang_codes[idx]

    def _start_processing(self):
        video_path = self.video_path_var.get()
        if not video_path or not os.path.isfile(video_path):
            messagebox.showerror("Error", "Please select a valid video file.")
            return

        output_dir = self.output_dir_var.get()
        if not output_dir or not os.path.isdir(output_dir):
            messagebox.showerror("Error", "Please select a valid output folder.")
            return

        if self._processing:
            return

        self._processing = True
        self.start_btn.config(state="disabled")
        self.output_var.set("")
        self.detail_var.set("")
        self._set_indeterminate()

        threading.Thread(
            target=self._run_worker,
            args=(video_path, output_dir),
            daemon=True,
        ).start()

    def _run_worker(self, video_path: str, output_dir: str):
        try:
            result = run_pipeline(
                video_path=video_path,
                output_dir=output_dir,
                model_size=self.model_var.get(),
                device=self._get_device(),
                backend=self.backend_var.get(),
                compute_type=self.compute_type_var.get(),
                source_language=self._get_source_lang_code(),
                target_language=self._get_target_lang_code(),
                translation_engine=self.engine_var.get(),
                openai_api_key=self.api_key_var.get(),
                openai_model=self.gpt_model_var.get(),
                translation_workers=self.workers_var.get(),
                on_stage=lambda stage, msg, pct=None: self.root.after(
                    0, self._on_stage, stage, msg, pct
                ),
            )
            self.root.after(0, self._on_complete, result)
        except Exception as e:
            self.root.after(0, self._on_error, e)

    def _set_indeterminate(self):
        if self._progress_mode != "indeterminate":
            self.progress.config(mode="indeterminate")
            self._progress_mode = "indeterminate"
        self.progress.start(10)

    def _set_determinate(self, value: float):
        if self._progress_mode == "indeterminate":
            self.progress.stop()
            self.progress.config(mode="determinate")
            self._progress_mode = "determinate"
        self.progress["value"] = value

    def _on_stage(self, stage: Stage, message: str, percent: float | None = None):
        # Split message into stage label vs detail (percent/ETA part after two spaces)
        if "  " in message:
            label, detail = message.split("  ", 1)
            self.stage_var.set(label.strip())
            self.detail_var.set(detail.strip())
        else:
            self.stage_var.set(message)
            self.detail_var.set("")

        if percent is not None:
            self._set_determinate(percent)
        else:
            self._set_indeterminate()

    def _on_complete(self, result: PipelineResult):
        self._save_settings()
        self._set_determinate(100)
        self._processing = False
        self.start_btn.config(state="normal")
        self.stage_var.set("Done!")
        self.detail_var.set("")

        output_text = f"SRT: {result.srt_path}"
        if result.translated_srt_path:
            output_text += f"\nTranslated: {result.translated_srt_path}"
        output_text += f"\nDetected language: {result.detected_language}"
        self.output_var.set(output_text)

    def _on_error(self, error: Exception):
        self.progress.stop()
        self._progress_mode = "indeterminate"
        self._processing = False
        self.start_btn.config(state="normal")
        self.stage_var.set("Error occurred.")
        self.detail_var.set("")
        messagebox.showerror("Error", str(error))
