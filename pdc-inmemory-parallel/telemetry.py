"""telemetry.py - Live gauge widgets (Task 1). Data comes from psutil."""
import tkinter as tk

CARD = "#111827"
TRACK = "#1f2a3d"
TEXT = "#f1f5f9"
MUTED = "#94a3b8"


def load_color(pct):
    return "#34d399" if pct < 60 else "#f59e0b" if pct < 85 else "#f87171"


class Gauge(tk.Canvas):
    """A circular percentage gauge."""

    def __init__(self, master, size, label, scale=1.0):
        s = int(size * scale)
        super().__init__(master, width=s, height=s, bg=CARD, highlightthickness=0)
        w = max(5, s // 12)
        pad = w
        box = (pad, pad, s - pad, s - pad)
        self.create_arc(*box, start=225, extent=-270, style="arc", width=w, outline=TRACK)
        self.arc = self.create_arc(*box, start=225, extent=-1, style="arc", width=w)
        self.val = self.create_text(s / 2, s * .44, fill=TEXT, font=("Helvetica", -int(s * .19), "bold"))
        self.create_text(s / 2, s * .80, text=label, fill=MUTED, font=("Helvetica", -int(s * .105)))
        self.set(0)

    def set(self, pct):
        pct = max(0, min(100, pct))
        self.itemconfigure(self.arc, extent=-max(.5, 270 * pct / 100), outline=load_color(pct),
                           state="hidden" if pct < 1 else "normal")
        self.itemconfigure(self.val, text=f"{pct:.0f}%")


class History(tk.Canvas):
    """Scrolling line chart of total CPU % and RAM % (last 120 samples)."""

    def __init__(self, master, height=150):
        super().__init__(master, height=height, bg=CARD, highlightthickness=0)
        self.cpu, self.ram = [], []

    def push(self, cpu, ram):
        self.cpu = (self.cpu + [cpu])[-120:]
        self.ram = (self.ram + [ram])[-120:]
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        left, top, bottom = 38, 26, 10
        for pct in (0, 50, 100):
            y = h - bottom - (h - top - bottom) * pct / 100
            self.create_line(left, y, w - 8, y, fill=TRACK)
            self.create_text(left - 6, y, text=f"{pct}", fill=MUTED, anchor="e", font=("Helvetica", 8))
        for data, color in ((self.cpu, "#38bdf8"), (self.ram, "#a78bfa")):
            if len(data) > 1:
                pts = []
                for i, v in enumerate(data):
                    pts += [left + (w - 8 - left) * i / 119, h - bottom - (h - top - bottom) * v / 100]
                self.create_line(*pts, fill=color, width=2)
        self.create_text(left, 10, text=f"■ CPU {cpu:.0f}%", fill="#38bdf8", anchor="w", font=("Helvetica", 9))
        self.create_text(left + 90, 10, text=f"■ RAM {ram:.0f}%", fill="#a78bfa", anchor="w", font=("Helvetica", 9))
