import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

import EventDetection as ed
import preprocessing as pp

try:
    import winsound
except ImportError:
    winsound = None

BG = "#f4f6f8"
FG = "#1f2933"
ACCENT = "#1f6feb"
MUTED = "#7b8794"
SEG_COL = "#d6e6ff"
ONSET_COL = "#d93025"
WAVE_COL = "#2a4d8f"
SPEC_COL = "#1b7f5c"


class App(tk.Tk):
    def __init__(self, detector, test_dir=None):
        super().__init__()
        self.title("Smart Room Sound Monitor - DSP Audio Event Detection")
        self.geometry("1120x800")
        self.minsize(960, 700)
        self.configure(bg=BG)
        self.detector = detector
        self.test_dir = test_dir
        self.path = None
        self.result = None
        self.denoise_var = tk.BooleanVar(value=True)
        self.noise_var = tk.StringVar(value="None")
        self._build_layout()

    def _build_layout(self):
        style = ttk.Style(self)
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=FG)
        style.configure("TCheckbutton", background=BG)

        toolbar = ttk.Frame(self, padding=(12, 10))
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Open recording...", command=self.open_file).pack(side="left")
        ttk.Button(toolbar, text="Play", command=self.play).pack(side="left", padx=(8, 0))
        ttk.Button(toolbar, text="Stop", command=self.stop).pack(side="left", padx=(4, 0))
        ttk.Button(toolbar, text="Run test set", command=self.run_batch).pack(side="left", padx=(16, 0))
        ttk.Checkbutton(
            toolbar, text="Noise reduction", variable=self.denoise_var, command=self.reanalyze
        ).pack(side="left", padx=(24, 0))
        ttk.Label(toolbar, text="Add test noise (SNR):").pack(side="left", padx=(16, 4))
        noise_box = ttk.Combobox(
            toolbar,
            textvariable=self.noise_var,
            width=8,
            state="readonly",
            values=["None", "20 dB", "10 dB", "5 dB", "0 dB"],
        )
        noise_box.pack(side="left")
        noise_box.bind("<<ComboboxSelected>>", lambda _event: self.reanalyze())
        self.file_lbl = ttk.Label(toolbar, text="No file selected", foreground=MUTED)
        self.file_lbl.pack(side="right")

        body = ttk.Frame(self, padding=(12, 0))
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 12))
        ttk.Label(left, text="Detected event", foreground=MUTED).pack(anchor="w")
        self.lbl_event = ttk.Label(left, text="-", font=("Segoe UI", 24, "bold"), foreground=ACCENT)
        self.lbl_event.pack(anchor="w")
        self.lbl_sim = ttk.Label(left, text="Similarity score: -", font=("Segoe UI", 12))
        self.lbl_sim.pack(anchor="w", pady=(6, 0))
        self.lbl_time = ttk.Label(left, text="Processing time: -", font=("Segoe UI", 12))
        self.lbl_time.pack(anchor="w")
        self.lbl_extra = ttk.Label(left, text="", foreground=MUTED)
        self.lbl_extra.pack(anchor="w", pady=(2, 8))

        ttk.Label(left, text="Similarity per class", foreground=MUTED).pack(anchor="w")
        self.bars = tk.Canvas(
            left, width=300, height=150, bg="white", highlightthickness=1, highlightbackground="#d0d7de"
        )
        self.bars.pack(anchor="w", pady=(2, 10))

        ttk.Label(left, text="Why this decision (top features)", foreground=MUTED).pack(anchor="w")
        self.why = tk.Text(
            left,
            width=44,
            height=14,
            wrap="word",
            bg="white",
            relief="flat",
            highlightthickness=1,
            highlightbackground="#d0d7de",
            font=("Segoe UI", 9),
        )
        self.why.pack(anchor="w", pady=(2, 0), fill="y", expand=True)
        self.why.configure(state="disabled")

        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=3)
        right.rowconfigure(3, weight=2)

        ttk.Label(
            right,
            text="Waveform after pre-processing (blue = active segments, red = onsets)",
            foreground=MUTED,
        ).grid(row=0, column=0, sticky="w")
        self.wave = tk.Canvas(right, bg="white", highlightthickness=1, highlightbackground="#d0d7de")
        self.wave.grid(row=1, column=0, sticky="nsew", pady=(2, 8))

        ttk.Label(
            right,
            text="Average spectrum of the active frames (0 - 8 kHz, dB)",
            foreground=MUTED,
        ).grid(row=2, column=0, sticky="w")
        self.spec = tk.Canvas(right, bg="white", highlightthickness=1, highlightbackground="#d0d7de")
        self.spec.grid(row=3, column=0, sticky="nsew", pady=(2, 8))

        self.wave.bind("<Configure>", lambda _event: self._draw_plots())
        self.spec.bind("<Configure>", lambda _event: self._draw_plots())

        bottom = ttk.Frame(self, padding=(12, 0, 12, 10))
        bottom.pack(fill="x")
        self.batch_lbl = ttk.Label(bottom, text="Test set: not run yet", foreground=MUTED)
        self.batch_lbl.pack(anchor="w")

        columns = ("file", "true", "pred", "sim", "time")
        self.tree = ttk.Treeview(bottom, columns=columns, show="headings", height=6)
        column_specs = (
            ("file", 330, "File"),
            ("true", 130, "True class"),
            ("pred", 130, "Detected"),
            ("sim", 90, "Similarity"),
            ("time", 90, "Time (s)"),
        )
        for col_id, width, title in column_specs:
            self.tree.heading(col_id, text=title)
            self.tree.column(col_id, width=width, anchor="w")
        self.tree.tag_configure("bad", foreground=ONSET_COL)

        scrollbar = ttk.Scrollbar(bottom, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side="left", fill="x", expand=True)
        scrollbar.pack(side="left", fill="y")

    def open_file(self):
        selected = filedialog.askopenfilename(
            title="Choose a recording",
            initialdir=self.test_dir or os.getcwd(),
            filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")],
        )
        if selected:
            self.analyze(selected)

    def reanalyze(self):
        if self.path:
            self.analyze(self.path)

    def analyze(self, path):
        self.path = path
        self.file_lbl.configure(text=os.path.basename(path))
        try:
            snr_text = self.noise_var.get()
            if snr_text == "None":
                res = self.detector.recognize(path=path, denoise=self.denoise_var.get())
            else:
                signal, sample_rate = pp.read_wav(path)
                noisy = pp.add_noise(pp.resample(signal, sample_rate), float(snr_text.split()[0]), "white")
                res = self.detector.recognize(signal=noisy, sr=pp.TARGET_SR, denoise=self.denoise_var.get())
        except Exception as exc:
            messagebox.showerror("Could not analyse file", str(exc))
            return
        self.result = res
        self._render_result()

    def play(self):
        if not self.path:
            return
        if winsound is None:
            messagebox.showinfo("Playback", "Playback is only available on Windows.")
            return
        winsound.PlaySound(self.path, winsound.SND_FILENAME | winsound.SND_ASYNC)

    def stop(self):
        if winsound is not None:
            winsound.PlaySound(None, winsound.SND_PURGE)

    def run_batch(self):
        folder = self.test_dir
        if not folder or not os.path.isdir(folder):
            folder = filedialog.askdirectory(title="Choose the Test folder (with one sub-folder per class)")
            if not folder:
                return
            self.test_dir = folder

        self.tree.delete(*self.tree.get_children())
        self.batch_lbl.configure(text="Running...")

        def on_step(index, total, row):
            is_correct = row["true"] == row["pred"]
            self.tree.insert(
                "",
                "end",
                tags=() if is_correct else ("bad",),
                values=(
                    os.path.basename(row["file"]),
                    ed.PRETTY[row["true"]],
                    ed.PRETTY.get(row["pred"], "-"),
                    "%.0f%%" % (100.0 * row["similarity"]),
                    "%.2f" % row["seconds"],
                ),
            )
            self.tree.yview_moveto(1.0)
            self.batch_lbl.configure(text="Running... %d / %d" % (index, total))
            self.update()

        snr_text = self.noise_var.get()
        snr_value = None if snr_text == "None" else float(snr_text.split()[0])
        rows = ed.evaluate_folder(
            self.detector,
            folder,
            denoise=self.denoise_var.get(),
            snr_db=snr_value,
            progress=on_step,
        )
        if not rows:
            self.batch_lbl.configure(text="No .wav files found in the class sub-folders of: " + folder)
            return

        mean_time = np.mean([row["seconds"] for row in rows])
        noise_suffix = "" if snr_text == "None" else "  (noise %s)" % snr_text
        self.batch_lbl.configure(
            text="Test set: %d files, accuracy %.1f%%, mean processing time %.2f s%s"
            % (len(rows), 100.0 * ed.accuracy(rows), mean_time, noise_suffix)
        )

    def _render_result(self):
        res = self.result
        self.lbl_event.configure(text=res["pretty"])
        self.lbl_sim.configure(text="Similarity score: %.0f%%" % (100.0 * res["similarity"]))
        self.lbl_time.configure(text="Processing time: %.2f seconds" % res["seconds"])

        extra = "Decision margin: %.0f%%" % (100.0 * res["margin"])
        if res["snr"] is not None:
            extra += "   |   estimated SNR: %.0f dB" % res["snr"]
        self.lbl_extra.configure(text=extra if res["label"] else "")

        self._draw_bars()
        self._draw_plots()

        self.why.configure(state="normal")
        self.why.delete("1.0", "end")
        if res["label"]:
            for name, val, med, info in self.detector.explain(res["features"], res["label"]):
                self.why.insert("end", "%s = %.3g (class median %.3g)\n  %s\n\n" % (name, val, med, info))
        self.why.configure(state="disabled")

    def _draw_bars(self):
        canvas = self.bars
        canvas.delete("all")
        scores = self.result["scores"]
        if not scores:
            return
        best = self.result["label"]
        for idx, cls in enumerate(self.detector.classes):
            y = 10 + idx * 27
            canvas.create_text(6, y + 9, text=ed.PRETTY[cls], anchor="w", font=("Segoe UI", 9))
            fill = ACCENT if cls == best else "#c8d1dc"
            canvas.create_rectangle(110, y, 110 + 150 * scores[cls], y + 18, fill=fill, width=0)
            canvas.create_text(268, y + 9, text="%.0f%%" % (100.0 * scores[cls]), anchor="w", font=("Segoe UI", 9))

    def _draw_plots(self):
        for canvas in (self.wave, self.spec):
            canvas.delete("all")
        res = self.result
        if not res or res["ctx"] is None:
            return
        ctx = res["ctx"]

        wave_canvas = self.wave
        width = max(wave_canvas.winfo_width(), 50)
        height = max(wave_canvas.winfo_height(), 50)
        num_samples = len(ctx.x)
        for start, end in ctx.segments:
            x0 = start * pp.HOP / num_samples * width
            x1 = min(end * pp.HOP / num_samples, 1.0) * width
            wave_canvas.create_rectangle(x0, 0, x1, height, fill=SEG_COL, width=0)

        edges = np.linspace(0, num_samples, width + 1).astype(int)
        mid = height / 2.0
        for col in range(width):
            chunk = ctx.x[edges[col]:max(edges[col + 1], edges[col] + 1)]
            y0 = mid - chunk.max() * mid * 0.95
            y1 = mid - chunk.min() * mid * 0.95
            wave_canvas.create_line(col, y0, col, y1, fill=WAVE_COL)

        for onset in getattr(ctx, "onsets", []):
            x_pos = onset * pp.HOP / num_samples * width
            wave_canvas.create_line(x_pos, 0, x_pos, height, fill=ONSET_COL, dash=(3, 3))

        wave_canvas.create_text(4, height - 4, text="0 s", anchor="sw", fill=MUTED, font=("Segoe UI", 8))
        wave_canvas.create_text(
            width - 4, height - 4, text="%.1f s" % (num_samples / ctx.sr), anchor="se", fill=MUTED, font=("Segoe UI", 8)
        )

        spec_canvas = self.spec
        width = max(spec_canvas.winfo_width(), 50)
        height = max(spec_canvas.winfo_height(), 50)
        mean_power = ctx.power[ctx.active].mean(axis=0)
        spec_db = np.clip(10.0 * np.log10(mean_power / (mean_power.max() + pp.EPS) + 1e-9), -80.0, 0.0)
        xs = np.linspace(0, width, len(spec_db))
        ys = height - 6.0 - (spec_db + 80.0) / 80.0 * (height - 14.0)
        points = [coord for xy in zip(xs, ys) for coord in xy]
        spec_canvas.create_line(*points, fill=SPEC_COL, width=1.5)

        for freq in (0, 2000, 4000, 6000, 8000):
            x_pos = freq / (ctx.sr / 2.0) * (width - 1)
            spec_canvas.create_line(x_pos, height - 4, x_pos, height, fill=MUTED)
            spec_canvas.create_text(
                min(max(x_pos, 14), width - 22),
                height - 6,
                text="%g kHz" % (freq / 1000.0),
                anchor="s",
                fill=MUTED,
                font=("Segoe UI", 8),
            )


def run(detector, test_dir=None):
    App(detector, test_dir).mainloop()
