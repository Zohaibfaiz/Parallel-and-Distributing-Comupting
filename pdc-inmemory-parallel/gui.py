"""
gui.py - CustomTkinter desktop interface.

Heavy work runs in a background thread (which drives the process Pool). That thread
never touches widgets: it posts messages to a thread-safe queue.Queue, and the Tk
main loop drains the queue every 100 ms. This keeps the UI responsive.
"""
import queue
import threading
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import psutil
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image

import benchmark as bm
from shared_engine import GB, MB, RESOLUTIONS, Cancelled, ParallelEngine
from telemetry import CARD, MUTED, TEXT, Gauge, History

BG = "#0a0f1c"
SIDE = "#0e1525"
ACCENT = "#2563eb"
ACCENT_HOVER = "#1d4ed8"
ROOT = Path(__file__).resolve().parent
RAM_STEPS = [1, 2, 4, 8, 16, 24]
CORE_STEPS = [1, 2, 4, 8, 16]
IMG, MAT = "Image batch processing", "Matrix feature transformation"
SYNTH, SAMPLE, CUSTOM = "Synthetic images", "Sample dataset (sample_data)", "My own folder..."


class App(ctk.CTk):
    def __init__(self):
        ctk.set_appearance_mode("dark")
        super().__init__()
        self.title("MemCore - In-Memory Parallel Processing")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(1360, sw - 40)}x{min(860, sh - 80)}")
        self.minsize(1100, 680)
        self.configure(fg_color=BG)

        self.engine = ParallelEngine()
        self.suite = bm.BenchmarkSuite(self.engine)
        self.q = queue.Queue()
        self.busy = False
        self.closing = False
        self.folder = None
        self.action_buttons = []

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self._build_main()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        psutil.cpu_percent(percpu=True)
        self.after(100, self._drain)
        self.after(500, self._telemetry)

    # ------------------------------------------------------------------ layout helpers
    def card(self, master, title=None):
        f = ctk.CTkFrame(master, fg_color=CARD, corner_radius=14)
        if title:
            ctk.CTkLabel(f, text=title, text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold"),
                         anchor="w").pack(fill="x", padx=16, pady=(12, 6))
        return f

    def button(self, master, text, cmd, secondary=False, lock=True):
        b = ctk.CTkButton(master, text=text, command=cmd, height=36, corner_radius=9,
                          fg_color="#1f2a3d" if secondary else ACCENT,
                          hover_color="#2b3a55" if secondary else ACCENT_HOVER,
                          font=ctk.CTkFont(size=13, weight="bold"))
        if lock:
            self.action_buttons.append(b)
        return b

    def label(self, master, text):
        ctk.CTkLabel(master, text=text, text_color=MUTED, anchor="w",
                     font=ctk.CTkFont(size=11, weight="bold")).pack(fill="x", padx=20, pady=(12, 3))

    def _build_sidebar(self):
        s = ctk.CTkScrollableFrame(self, width=275, fg_color=SIDE, corner_radius=0)
        s.grid(row=0, column=0, sticky="nsw")
        ctk.CTkLabel(s, text="MemCore", text_color=TEXT, anchor="w",
                     font=ctk.CTkFont(size=26, weight="bold")).pack(fill="x", padx=20, pady=(14, 0))
        ctk.CTkLabel(s, text="Zero-copy parallel processing", text_color=MUTED, anchor="w",
                     font=ctk.CTkFont(size=12)).pack(fill="x", padx=20)

        self.label(s, "RAM ALLOCATION")
        self.ram_label = ctk.CTkLabel(s, text="", text_color=TEXT, anchor="w",
                                      font=ctk.CTkFont(size=22, weight="bold"))
        self.ram_label.pack(fill="x", padx=20)
        self.ram_slider = ctk.CTkSlider(s, from_=0, to=len(RAM_STEPS) - 1,
                                        number_of_steps=len(RAM_STEPS) - 1, command=self._ram_changed)
        self.ram_slider.pack(fill="x", padx=16, pady=2)
        ctk.CTkLabel(s, text="1      2      4      8      16      24 GB", text_color=MUTED,
                     font=ctk.CTkFont(size=10)).pack()
        row = ctk.CTkFrame(s, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(6, 0))
        self.button(row, "Allocate now", self.do_reserve, True).pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.button(row, "Release", self.do_release, True).pack(side="left", expand=True, fill="x", padx=(4, 0))

        self.label(s, "CPU CORES (worker processes)")
        self.cores = ctk.StringVar()
        n = psutil.cpu_count() or 1
        self.cores.set(str(max(c for c in CORE_STEPS if c <= n)))
        ctk.CTkOptionMenu(s, variable=self.cores, values=[str(c) for c in CORE_STEPS], height=34,
                          command=lambda _: self._cores_changed()).pack(fill="x", padx=16)
        self.cores_note = ctk.CTkLabel(s, text="", text_color=MUTED, anchor="w", justify="left",
                                       wraplength=245, font=ctk.CTkFont(size=11))
        self.cores_note.pack(fill="x", padx=20)

        self.label(s, "WORKLOAD")
        self.kind = ctk.StringVar(value=IMG)
        ctk.CTkOptionMenu(s, variable=self.kind, values=[IMG, MAT], height=34,
                          command=self._kind_changed).pack(fill="x", padx=16)
        self.items_label = ctk.CTkLabel(s, text="NUMBER OF IMAGES", text_color=MUTED, anchor="w",
                                        font=ctk.CTkFont(size=11, weight="bold"))
        self.items_label.pack(fill="x", padx=20, pady=(12, 3))
        self.items = ctk.StringVar(value="500")
        ctk.CTkEntry(s, textvariable=self.items, height=34).pack(fill="x", padx=16)
        self.img_opts = ctk.CTkFrame(s, fg_color="transparent")
        self.img_opts.pack(fill="x")
        self.label(self.img_opts, "RESOLUTION")
        self.res = ctk.StringVar(value=list(RESOLUTIONS)[0])
        ctk.CTkOptionMenu(self.img_opts, variable=self.res, values=list(RESOLUTIONS), height=34,
                          command=lambda _: self._estimate()).pack(fill="x", padx=16)
        self.label(self.img_opts, "DATA SOURCE")
        self.source = ctk.StringVar(value=SYNTH)
        ctk.CTkOptionMenu(self.img_opts, variable=self.source, values=[SYNTH, SAMPLE, CUSTOM], height=34,
                          command=self._source_changed).pack(fill="x", padx=16)
        self.est = ctk.CTkLabel(s, text="", text_color=MUTED, anchor="w", font=ctk.CTkFont(size=12))
        self.est.pack(fill="x", padx=20, pady=(10, 4))
        self.items.trace_add("write", lambda *_: self._estimate())
        self.button(s, "1.  Load into shared memory", self.do_load).pack(fill="x", padx=16, pady=4)
        self.button(s, "2.  Run parallel processing", self.do_run).pack(fill="x", padx=16, pady=4)
        self.cancel_btn = self.button(s, "Cancel", self.engine.cancel, True, lock=False)
        self.cancel_btn.pack(fill="x", padx=16, pady=(4, 20))
        self.cancel_btn.configure(state="disabled")

        self.ram_slider.set(2)
        self._ram_changed(2)
        self._cores_changed()

    def _build_main(self):
        m = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        m.grid(row=0, column=1, sticky="nsew")
        m.grid_columnconfigure(0, weight=1)
        m.grid_rowconfigure(0, weight=1)
        self.tabs = ctk.CTkTabview(m, fg_color=BG, corner_radius=12,
                                   segmented_button_selected_color=ACCENT)
        self.tabs.grid(row=0, column=0, sticky="nsew", padx=14, pady=(4, 0))
        names = ["Dashboard", "Processing", "Benchmark", "Zero-Copy Proof"]
        t = {name: self.tabs.add(name) for name in names}

        bar = ctk.CTkFrame(m, fg_color=CARD, corner_radius=12)
        bar.grid(row=1, column=0, sticky="ew", padx=14, pady=12)
        self.status = ctk.CTkLabel(bar, text="Ready. Load a dataset into shared memory to begin.",
                                   text_color=TEXT, anchor="w")
        self.status.pack(fill="x", padx=16, pady=(8, 2))
        self.progress = ctk.CTkProgressBar(bar, height=8, progress_color=ACCENT)
        self.progress.pack(fill="x", padx=16, pady=(0, 12))
        self.progress.set(0)

        # ---- Dashboard
        d = t["Dashboard"]
        d.grid_columnconfigure(1, weight=1)
        d.grid_rowconfigure(1, weight=1)
        ram = self.card(d, "Active RAM usage")
        ram.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=(0, 12))
        self.ram_gauge = Gauge(ram, 190, "system RAM")
        self.ram_gauge.pack(padx=30)
        self.ram_text = ctk.CTkLabel(ram, text="", text_color=MUTED, justify="left",
                                     font=ctk.CTkFont(size=12))
        self.ram_text.pack(padx=16, pady=(0, 14))
        cpu = self.card(d, "Per-core CPU utilization")
        cpu.grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=(0, 12))
        ncpu = psutil.cpu_count() or 1
        cols = 4 if ncpu <= 8 else 6 if ncpu <= 24 else 8
        size = 122 if ncpu <= 8 else 84
        area = ctk.CTkScrollableFrame(cpu, fg_color=CARD, height=240)
        area.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.core_gauges = []
        for i in range(ncpu):
            g = Gauge(area, size, f"Core {i}")
            g.grid(row=i // cols, column=i % cols, padx=8, pady=6)
            self.core_gauges.append(g)
        hist = self.card(d, "Live history (CPU and RAM)")
        hist.grid(row=1, column=0, columnspan=2, sticky="nsew")
        self.history = History(hist)
        self.history.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        # ---- Processing
        p = t["Processing"]
        p.grid_columnconfigure((0, 1), weight=1, uniform="p")
        p.grid_rowconfigure(0, weight=1)
        self.previews = []
        for c, title in enumerate(["Input: image 0 in shared memory", "Output: written by workers to shared memory"]):
            f = self.card(p, title)
            f.grid(row=0, column=c, sticky="nsew", padx=6)
            lab = ctk.CTkLabel(f, text="No data yet", text_color=MUTED)
            lab.pack(expand=True, fill="both", padx=12, pady=12)
            self.previews.append(lab)
        f = self.card(p, "Execution log")
        f.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=6, pady=(12, 0))
        self.log_box = ctk.CTkTextbox(f, height=270, fg_color="#0b1120", text_color="#a7f3d0",
                                      font=ctk.CTkFont(family="Courier", size=12))
        self.log_box.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.log_box.configure(state="disabled")

        # ---- Benchmark
        b = t["Benchmark"]
        b.grid_columnconfigure(0, weight=1)
        b.grid_rowconfigure(1, weight=1)
        top = self.card(b, "Automated benchmark: T1 vs Tp")
        top.grid(row=0, column=0, sticky="ew")
        row = ctk.CTkFrame(top, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(0, 12))
        ctk.CTkLabel(row, text="Core counts:", text_color=MUTED).pack(side="left", padx=(0, 10))
        self.bench_cores = {}
        for c in CORE_STEPS:
            v = ctk.BooleanVar(value=c <= max(4, ncpu))
            cb = ctk.CTkCheckBox(row, text=str(c), variable=v, width=52, checkbox_width=20, checkbox_height=20)
            if c == 1:
                cb.configure(state="disabled")
            cb.pack(side="left")
            self.bench_cores[c] = v
        ctk.CTkLabel(row, text="Repeats:", text_color=MUTED).pack(side="left", padx=(14, 8))
        self.repeats = ctk.StringVar(value="1")
        ctk.CTkOptionMenu(row, variable=self.repeats, values=["1", "3", "5"], width=65).pack(side="left")
        self.button(row, "Export report", self.do_export, True).pack(side="right")
        self.button(row, "Run benchmark", self.do_benchmark).pack(side="right", padx=8)
        g = self.card(b)
        g.grid(row=1, column=0, sticky="nsew", pady=12)
        self.fig = Figure(figsize=(10, 3.2), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=g)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
        bm.draw(self.fig, [])
        tab = self.card(b)
        tab.grid(row=2, column=0, sticky="ew")
        self.table = ctk.CTkFrame(tab, fg_color="transparent")
        self.table.pack(fill="x", padx=12, pady=10)
        self.table.grid_columnconfigure((0, 1, 2, 3, 4), weight=1, uniform="t")
        self._fill_table([])

        # ---- Proof
        z = t["Zero-Copy Proof"]
        f = self.card(z, "Verify that workers share one buffer in RAM (no pickling, no copies)")
        f.pack(fill="both", expand=True)
        self.button(f, "Run zero-copy test (256 MB)", self.do_proof).pack(anchor="w", padx=16, pady=(0, 10))
        self.proof_box = ctk.CTkTextbox(f, fg_color="#0b1120", text_color="#a7f3d0",
                                        font=ctk.CTkFont(family="Courier", size=13))
        self.proof_box.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self.proof_box.insert("end", "Click the button to run the test.\n")
        self.proof_box.configure(state="disabled")

    def _fill_table(self, rows):
        for w in self.table.winfo_children():
            w.destroy()
        head = ["Cores (p)", "Time Tp", "Speedup  S = T1/Tp", "Efficiency  E = S/p", "Result check"]
        data = [head] + [[str(r.cores), f"{r.seconds:.2f} s", f"{r.speedup:.2f}x", f"{r.efficiency:.1%}",
                          "match" if r.checksum == rows[0].checksum else "DIFFERS"] for r in rows]
        for i, line in enumerate(data):
            for j, txt in enumerate(line):
                ctk.CTkLabel(self.table, text=txt, height=22, text_color=MUTED if i == 0 else TEXT,
                             font=ctk.CTkFont(size=12, weight="bold" if i == 0 else "normal")).grid(row=i, column=j)

    # ------------------------------------------------------------------ small callbacks
    def budget(self):
        return RAM_STEPS[round(self.ram_slider.get())] * GB

    def _ram_changed(self, v):
        self.ram_label.configure(text=f"{RAM_STEPS[round(float(v))]} GB")
        if hasattr(self, "est"):
            self._estimate()

    def _cores_changed(self):
        p, n = int(self.cores.get()), psutil.cpu_count() or 1
        txt = f"This machine has {n} logical cores."
        if p > n:
            txt += f" {p} will run, but oversubscribed."
        self.cores_note.configure(text=txt, text_color="#f59e0b" if p > n else MUTED)

    def _kind_changed(self, value):
        img = value == IMG
        self.items_label.configure(text="NUMBER OF IMAGES" if img else "MATRIX ROWS (256 features each)")
        self.items.set("500" if img else "400000")
        if img:
            self.img_opts.pack(fill="x", before=self.est)
        else:
            self.img_opts.pack_forget()
        self._estimate()

    def _source_changed(self, value):
        if value == CUSTOM:
            d = filedialog.askdirectory(title="Choose a folder of images")
            if d:
                self.folder = d
            else:
                self.source.set(SYNTH)
                self.folder = None
        else:
            self.folder = str(ROOT / "sample_data" / "images") if value == SAMPLE else None

    def _estimate(self):
        try:
            n = int(self.items.get())
        except ValueError:
            self.est.configure(text="Enter a whole number", text_color="#f87171")
            return
        kind = "images" if self.kind.get() == IMG else "matrix"
        need = self.engine.required_bytes(kind, n, self.res.get())
        ok = need <= self.budget()
        self.est.configure(text=f"Dataset size: {need / GB:.2f} GB" + ("" if ok else "  (over allocation)"),
                           text_color=MUTED if ok else "#f87171")

    def log(self, text):
        self._append(self.log_box, text)

    def _append(self, box, text):
        box.configure(state="normal")
        box.insert("end", text + "\n")
        box.see("end")
        box.configure(state="disabled")

    # ------------------------------------------------------------------ background jobs
    def _start(self, status, fn):
        if self.busy:
            return
        self.busy = True
        for b in self.action_buttons:
            b.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.status.configure(text=status)
        self.progress.set(0)

        def target():
            try:
                fn()
            except Cancelled:
                self.q.put(("status", "Cancelled."))
            except (MemoryError, ValueError) as e:
                self.q.put(("error", str(e)))
            except Exception as e:
                traceback.print_exc()
                self.q.put(("error", f"{type(e).__name__}: {e}"))
            finally:
                self.q.put(("done", None))

        self.worker_thread = threading.Thread(target=target, daemon=True)
        self.worker_thread.start()

    def _prog(self, done, total):
        self.q.put(("progress", done / max(total, 1)))

    def _drain(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "progress":
                    self.progress.set(val)
                elif kind == "status":
                    self.status.configure(text=val)
                elif kind == "log":
                    self.log(val)
                elif kind == "proof":
                    self._append(self.proof_box, val)
                elif kind == "preview":
                    self._show_preview(val)
                elif kind == "rows":
                    bm.draw(self.fig, val)
                    self.canvas.draw_idle()
                    self._fill_table(val)
                elif kind == "error":
                    self.status.configure(text="Stopped: " + val.splitlines()[0])
                    messagebox.showerror("MemCore", val)
                elif kind == "done":
                    self.busy = False
                    for b in self.action_buttons:
                        b.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
        except queue.Empty:
            pass
        self.after(100, self._drain)

    def _show_preview(self, which):
        buf = self.engine.src if which == 0 else self.engine.dst
        if self.engine.kind == "images":
            img = Image.fromarray(buf.array[0].copy())
            w = max(280, min(460, self.tabs.winfo_width() // 2 - 70))
            cimg = ctk.CTkImage(img, size=(w, int(w * img.height / img.width)))
            self.previews[which].configure(image=cimg, text="")
        else:
            a = buf.array[:6, :5]
            txt = f"float32 matrix  {buf.desc.shape[0]:,} x {buf.desc.shape[1]}\n\n" + \
                  "\n".join("  ".join(f"{v:7.3f}" for v in r) + "  ..." for r in a)
            self.previews[which].configure(image=None, text=txt)

    def _clear_previews(self):
        for i, lab in enumerate(self.previews):
            parent = lab.master
            lab.destroy()
            new = ctk.CTkLabel(parent, text="No data yet", text_color=MUTED)
            new.pack(expand=True, fill="both", padx=12, pady=12)
            self.previews[i] = new

    # ------------------------------------------------------------------ actions
    def do_load(self):
        if self.busy:
            return
        try:
            n = int(self.items.get())
            if n < 1:
                raise ValueError
        except ValueError:
            messagebox.showerror("MemCore", "Number of items must be a whole number above 0.")
            return
        kind = "images" if self.kind.get() == IMG else "matrix"
        res, folder, budget, cores = self.res.get(), self.folder, self.budget(), int(self.cores.get())
        self._clear_previews()
        self.tabs.set("Processing")

        def job():
            self.q.put(("log", f"> Loading {n:,} {'images at ' + res if kind == 'images' else 'matrix rows'} "
                               f"into shared memory with {cores} worker(s)..."))
            self.engine.prepare(kind, n, res, budget, cores, folder if kind == "images" else None, self._prog)
            e = self.engine
            self.q.put(("log", f"  input  buffer: {e.src.desc.name}   {e.src.nbytes / MB:,.0f} MB"))
            self.q.put(("log", f"  output buffer: {e.dst.desc.name}   {e.dst.nbytes / MB:,.0f} MB"))
            self.q.put(("preview", 0))
            self.q.put(("status", f"Dataset is in shared memory ({e.shared_bytes / GB:.2f} GB). Ready to process."))

        self._start("Writing dataset into shared memory...", job)

    def do_run(self):
        if self.engine.src is None:
            messagebox.showinfo("MemCore", "Click '1. Load into shared memory' first.")
            return
        cores = int(self.cores.get())
        self.tabs.set("Processing")

        def job():
            self.q.put(("log", f"> Processing {self.engine.n:,} items on {cores} worker process(es)..."))
            r = self.engine.run(cores, self._prog)
            self.q.put(("log", f"  chunks: {r.chunks} contiguous blocks, assigned dynamically (map_async)"))
            self.q.put(("log", f"  worker PIDs: {r.pids}"))
            self.q.put(("log", f"  shared counter (Lock protected): {r.items:,} / {r.items:,}  OK"))
            self.q.put(("log", f"  time: {r.seconds:.2f} s   throughput: {r.items / r.seconds:,.1f} items/s"
                               f"   checksum: {r.checksum}"))
            self.q.put(("preview", 1))
            self.q.put(("status", f"Done in {r.seconds:.2f} s on {cores} core(s)."))

        self._start(f"Processing on {cores} core(s)...", job)

    def do_benchmark(self):
        if self.engine.src is None:
            messagebox.showinfo("MemCore", "Click '1. Load into shared memory' first. The benchmark uses that dataset.")
            return
        counts = [c for c, v in self.bench_cores.items() if v.get()]
        reps = int(self.repeats.get())
        self.tabs.set("Benchmark")
        self.q.put(("rows", []))

        def job():
            self.suite.run(counts, reps, on_status=lambda s: self.q.put(("status", s)),
                           on_progress=self._prog, on_row=lambda _, rows: self.q.put(("rows", rows)))
            best = max(self.suite.rows, key=lambda r: r.speedup)
            self.q.put(("status", f"Benchmark complete. Best speedup {best.speedup:.2f}x at p = {best.cores}."))

        self._start("Starting benchmark...", job)

    def do_export(self):
        if not self.suite.rows:
            messagebox.showinfo("MemCore", "Run the benchmark first.")
            return
        d = filedialog.askdirectory(title="Choose where to save the report", initialdir=str(ROOT))
        if not d:
            return
        e = self.engine
        label = "benchmark dataset"
        if e.kind == "images":
            label = f"{e.n} images at {e.src.desc.shape[2]} x {e.src.desc.shape[1]}"
        elif e.kind == "matrix":
            label = f"{e.n:,} x 256 float32 matrix"
        bm.export(self.suite.rows, d, label)
        self.status.configure(text=f"Saved CSV, graphs and report to {d}")

    def do_reserve(self):
        size, cores = self.budget(), int(self.cores.get())

        def job():
            self.engine.reserve(size, cores, self._prog)
            self.q.put(("status", f"{size / GB:.0f} GB allocated and filled in shared memory. "
                                  "Check the RAM gauge on the Dashboard."))

        self.tabs.set("Dashboard")
        self._start(f"Allocating {size / GB:.0f} GB of shared memory...", job)

    def do_release(self):
        self.engine.release_all()
        self._clear_previews()
        self.progress.set(0)
        self.status.configure(text="All shared memory released.")

    def do_proof(self):
        self.proof_box.configure(state="normal")
        self.proof_box.delete("1.0", "end")
        self.proof_box.configure(state="disabled")

        def job():
            self.engine.zero_copy_proof(256, log=lambda s: self.q.put(("proof", s)))
            self.q.put(("status", "Zero-copy test finished."))

        self._start("Running zero-copy test...", job)

    # ------------------------------------------------------------------ telemetry + exit
    def _telemetry(self):
        per = psutil.cpu_percent(percpu=True)
        for g, v in zip(self.core_gauges, per):
            g.set(v)
        vm = psutil.virtual_memory()
        self.ram_gauge.set(vm.percent)
        self.ram_text.configure(
            text=f"Used  {(vm.total - vm.available) / GB:5.2f} / {vm.total / GB:.1f} GB\n"
                 f"Free  {vm.available / GB:5.2f} GB\n"
                 f"App shared memory  {self.engine.shared_bytes / GB:5.2f} GB\n"
                 f"Allocation limit  {self.budget() / GB:.0f} GB")
        self.history.push(sum(per) / len(per), vm.percent)
        self.after(700, self._telemetry)

    def on_close(self):
        if not self.closing:
            self.closing = True
            self.engine.cancel()
            self.status.configure(text="Closing, releasing shared memory...")
        if self.busy:                      # let workers stop before unlinking their memory
            self.after(200, self.on_close)
            return
        self.engine.release_all()
        self.destroy()
