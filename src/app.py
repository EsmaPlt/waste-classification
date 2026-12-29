"""
WasteSort - sorting-station console for waste management staff.

Every classified item is stored in a local SQLite database (data/wastesort.db),
so history, statistics and the review queue are kept between sessions.

Views:
  Classify item  - one photo: bin decision, confidence, probabilities, Grad-CAM, live counters
  Batch sort     - classify every image in a folder, results table
  Review queue   - items below the confidence threshold, confirmed by a staff member
  Dashboard      - live KPIs and charts, updated after every classified image
  History        - all stored records with filters and CSV export
  System         - confidence threshold, model details, database

Usage:
    python src/app.py
Needs only the libraries in requirements.txt (Tkinter and sqlite3 are part of Python).
"""
import csv
import json
import os
import sqlite3
import threading
import time
import tkinter as tk
from datetime import datetime, timedelta
from tkinter import filedialog, messagebox, ttk

# gradcam.py turns oneDNN off and hides TensorFlow info messages before TensorFlow loads
from gradcam import CLASS_NAMES, DEFAULT_MODEL, ROOT, gradcam, load_image, load_model

import numpy as np
import tensorflow as tf
from matplotlib import colormaps
from PIL import Image, ImageOps, ImageTk

STATION = "Sorting Station 01"
DB_PATH = os.path.join(ROOT, "data", "wastesort.db")
IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")
VIEW = 250

BIN = {
    "cardboard": "Paper & Cardboard",
    "paper": "Paper & Cardboard",
    "glass": "Glass",
    "metal": "Metal",
    "plastic": "Plastic",
    "trash": "General Waste",
}
BINS = ["Paper & Cardboard", "Glass", "Metal", "Plastic", "General Waste"]
CLASS_COLOURS = {"cardboard": "#a16207", "glass": "#0284c7", "metal": "#64748b",
                 "paper": "#f59e0b", "plastic": "#dc2626", "trash": "#1f2937"}

MODEL_INFO = [
    ("Model", "EfficientNetB0, transfer learning from ImageNet"),
    ("Training data", "TrashNet: 2,527 images, 6 classes"),
    ("Test accuracy", "89.5%  (macro F1 0.885 on 380 test images)"),
    ("Baseline", "HOG + colour histogram + SVM: 74.5%"),
    ("Speed", "about 50 ms per image on a laptop CPU"),
    ("Limitations", "one item per photo; trained on plain backgrounds"),
]

# ---------- colours ----------
SIDEBAR = "#111827"
SIDEBAR_ACTIVE = "#1f2937"
BG = "#f3f4f6"
CARD = "#ffffff"
INK = "#111827"
TEXT = "#374151"
MUTED = "#6b7280"
LINE = "#e5e7eb"
TRACK = "#f3f4f6"
ACCENT = "#f59e0b"
OK = "#15803d"
CHECK = "#b91c1c"
FONT = "Segoe UI"

AUTO, NEEDS, CONFIRMED = "Auto-sorted", "Needs check", "Confirmed by staff"


# =====================================================================
# Local database
# =====================================================================
class Database:
    """Small SQLite store: one row per classified item, plus settings."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.con = sqlite3.connect(path)
        self.con.execute("""CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,              -- time of classification
            file TEXT NOT NULL,            -- image path
            source TEXT NOT NULL,          -- 'single' or 'batch'
            predicted TEXT NOT NULL,       -- class predicted by the model
            confidence REAL NOT NULL,      -- probability of the predicted class
            final_class TEXT,              -- set when a staff member confirms an item
            inference_ms REAL NOT NULL,
            probs TEXT NOT NULL            -- JSON list of the 6 class probabilities
        )""")
        self.con.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)")
        self.con.commit()

    def add(self, ts, file, source, predicted, confidence, ms, probs):
        cur = self.con.execute(
            "INSERT INTO items (ts, file, source, predicted, confidence, inference_ms, probs) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (ts, file, source, predicted, confidence, ms, json.dumps([round(float(p), 6) for p in probs])))
        self.con.commit()
        return cur.lastrowid

    def items(self):
        rows = self.con.execute("SELECT id, ts, file, source, predicted, confidence, final_class, "
                                "inference_ms, probs FROM items ORDER BY id").fetchall()
        return [dict(id=r[0], ts=r[1], path=r[2], file=os.path.basename(r[2]), source=r[3],
                     pred=r[4], conf=r[5], final=r[6], ms=r[7], probs=np.array(json.loads(r[8])))
                for r in rows]

    def confirm(self, item_id, final_class):
        self.con.execute("UPDATE items SET final_class = ? WHERE id = ?", (final_class, item_id))
        self.con.commit()

    def clear(self):
        self.con.execute("DELETE FROM items")
        self.con.execute("DELETE FROM sqlite_sequence WHERE name = 'items'")
        self.con.commit()

    def get_setting(self, key, default):
        row = self.con.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key, value):
        self.con.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, str(value)))
        self.con.commit()


# =====================================================================
# Application
# =====================================================================
class StationApp:
    def __init__(self, root):
        self.root = root
        self.model = None
        self.infer = None
        self.photo_refs = []
        self.busy = False
        self.current = None

        self.db = Database(DB_PATH)
        self.threshold = tk.DoubleVar(value=float(self.db.get_setting("threshold", 0.70)))
        self.log = self.db.items()
        self.by_id = {e["id"]: e for e in self.log}
        for e in self.log:
            self._apply_threshold(e)

        root.title(f"WasteSort - {STATION}")
        root.configure(bg=BG)
        root.geometry("1240x700")
        root.minsize(1240, 700)
        self._style()

        self._build_sidebar()
        main = tk.Frame(root, bg=BG)
        main.pack(side="left", fill="both", expand=True)
        self._build_topbar(main)
        self.content = tk.Frame(main, bg=BG)
        self.content.pack(fill="both", expand=True, padx=22, pady=(6, 16))

        self.views = {
            "classify": self._build_classify(),
            "batch": self._build_batch(),
            "review": self._build_review(),
            "dashboard": self._build_dashboard(),
            "history": self._build_history(),
            "system": self._build_system(),
        }
        self.show("classify")
        self._stats_changed()
        self._tick()
        threading.Thread(target=self.load, daemon=True).start()

    # ================= look =================
    def _style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", font=(FONT, 10), rowheight=26, background=CARD,
                        fieldbackground=CARD, foreground=TEXT, borderwidth=0)
        style.configure("Treeview.Heading", font=(FONT, 10, "bold"), background="#f9fafb",
                        foreground=INK, relief="flat", padding=6)
        style.map("Treeview", background=[("selected", "#fde68a")], foreground=[("selected", INK)])
        style.configure("Horizontal.TProgressbar", troughcolor=LINE, background=ACCENT,
                        bordercolor=LINE, lightcolor=ACCENT, darkcolor=ACCENT)

    def _card(self, parent, title=None, **kw):
        card = tk.Frame(parent, bg=CARD, highlightbackground=LINE, highlightthickness=1, **kw)
        if title:
            tk.Label(card, text=title.upper(), font=(FONT, 9, "bold"), bg=CARD, fg=MUTED).pack(
                anchor="w", padx=14, pady=(10, 2))
        return card

    def _button(self, parent, text, command, primary=True):
        bg, fg, hover = (INK, "white", "#374151") if primary else (CARD, INK, "#f9fafb")
        b = tk.Label(parent, text=text, font=(FONT, 10, "bold"), bg=bg, fg=fg, padx=16, pady=7,
                     cursor="hand2", highlightbackground="#d1d5db", highlightthickness=0 if primary else 1)
        b.enabled, b.normal_bg = True, bg
        b.bind("<Button-1>", lambda e: command() if b.enabled else None)
        b.bind("<Enter>", lambda e: b.configure(bg=hover) if b.enabled else None)
        b.bind("<Leave>", lambda e: b.configure(bg=bg) if b.enabled else None)
        return b

    def _enable(self, button, on):
        button.enabled = on
        button.configure(bg=button.normal_bg if on else "#d1d5db", cursor="hand2" if on else "watch")

    def _table(self, parent, columns):
        """columns: list of (key, heading, width, stretch)."""
        table = ttk.Treeview(parent, columns=[c[0] for c in columns], show="headings", selectmode="browse")
        for key, head, width, stretch in columns:
            table.heading(key, text=head, anchor="w")
            table.column(key, width=width, anchor="w", stretch=stretch)
        table.tag_configure("check", foreground=CHECK)
        table.tag_configure("confirmed", foreground=OK)
        table.tag_configure("odd", background="#fafafa")
        scroll = ttk.Scrollbar(parent, orient="vertical", command=table.yview)
        table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        table.pack(fill="both", expand=True, padx=1, pady=1)
        return table

    # ================= sidebar and top bar =================
    def _build_sidebar(self):
        side = tk.Frame(self.root, bg=SIDEBAR, width=220)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        brand = tk.Frame(side, bg=SIDEBAR)
        brand.pack(fill="x", padx=18, pady=(20, 22))
        tk.Label(brand, text="♻", font=(FONT, 20), bg=SIDEBAR, fg=ACCENT).pack(side="left")
        txt = tk.Frame(brand, bg=SIDEBAR)
        txt.pack(side="left", padx=8)
        tk.Label(txt, text="WasteSort", font=(FONT, 15, "bold"), bg=SIDEBAR, fg="white").pack(anchor="w")
        tk.Label(txt, text="AI sorting console", font=(FONT, 9), bg=SIDEBAR, fg="#9ca3af").pack(anchor="w")

        self.nav = {}
        sections = [("OPERATIONS", [("classify", "Classify item"), ("batch", "Batch sort"),
                                    ("review", "Review queue")]),
                    ("ANALYTICS", [("dashboard", "Dashboard"), ("history", "History")]),
                    ("SETTINGS", [("system", "System")])]
        for heading, items in sections:
            tk.Label(side, text=heading, font=(FONT, 8, "bold"), bg=SIDEBAR, fg="#6b7280").pack(
                anchor="w", padx=22, pady=(10, 2))
            for key, label in items:
                item = tk.Frame(side, bg=SIDEBAR, cursor="hand2")
                item.pack(fill="x")
                bar = tk.Frame(item, bg=SIDEBAR, width=4)
                bar.pack(side="left", fill="y")
                lbl = tk.Label(item, text=label, font=(FONT, 11), bg=SIDEBAR, fg="#d1d5db",
                               anchor="w", padx=18, pady=8)
                lbl.pack(side="left", fill="x", expand=True)
                badge = tk.Label(item, text="", font=(FONT, 9, "bold"), bg=SIDEBAR, fg="white", padx=6)
                badge.pack(side="right", padx=14)
                for w in (item, lbl, badge):
                    w.bind("<Button-1>", lambda e, k=key: self.show(k))
                self.nav[key] = (item, bar, lbl, badge)

        foot = tk.Frame(side, bg=SIDEBAR)
        foot.pack(side="bottom", fill="x", padx=18, pady=16)
        self.side_counts = tk.Label(foot, text="", font=(FONT, 9), bg=SIDEBAR, fg="#9ca3af",
                                    justify="left", anchor="w")
        self.side_counts.pack(anchor="w", pady=(0, 8))
        row = tk.Frame(foot, bg=SIDEBAR)
        row.pack(anchor="w")
        self.model_dot = tk.Label(row, text="●", font=(FONT, 10), bg=SIDEBAR, fg=ACCENT)
        self.model_dot.pack(side="left")
        self.model_state = tk.Label(row, text="Loading model...", font=(FONT, 9), bg=SIDEBAR, fg="#d1d5db")
        self.model_state.pack(side="left", padx=4)

    def _build_topbar(self, parent):
        top = tk.Frame(parent, bg=BG)
        top.pack(fill="x", padx=22, pady=(14, 4))
        self.title = tk.Label(top, text="", font=(FONT, 18, "bold"), bg=BG, fg=INK)
        self.title.pack(side="left")
        self.clock = tk.Label(top, text="", font=(FONT, 10), bg=BG, fg=MUTED)
        self.clock.pack(side="right")
        tk.Label(top, text=STATION + "   |", font=(FONT, 10, "bold"), bg=BG, fg=TEXT).pack(side="right", padx=6)

    def _tick(self):
        self.clock.configure(text=datetime.now().strftime("%d.%m.%Y  %H:%M"))
        self.root.after(15000, self._tick)

    def show(self, key):
        titles = {"classify": "Classify item", "batch": "Batch sort", "review": "Review queue",
                  "dashboard": "Dashboard", "history": "History", "system": "System"}
        for k, view in self.views.items():
            view.pack_forget()
            item, bar, lbl, badge = self.nav[k]
            active = k == key
            for w in (item, lbl):
                w.configure(bg=SIDEBAR_ACTIVE if active else SIDEBAR)
            if not badge.cget("text"):
                badge.configure(bg=SIDEBAR_ACTIVE if active else SIDEBAR)
            bar.configure(bg=ACCENT if active else SIDEBAR)
            lbl.configure(fg="white" if active else "#d1d5db", font=(FONT, 11, "bold" if active else "normal"))
        self.current = key
        self.title.configure(text=titles[key])
        self.views[key].pack(fill="both", expand=True)
        self._refresh_view(key)

    # ================= model and data =================
    def load(self):
        try:
            model = load_model(DEFAULT_MODEL)

            @tf.function
            def infer(batch):
                return model(batch, training=False)

            infer(tf.zeros((1, 224, 224, 3)))  # warm-up: the first call is slow
            self.model, self.infer = model, infer
            self.root.after(0, self._model_ready)
        except Exception as e:
            self.root.after(0, lambda: (self.model_state.configure(text="Model error"),
                                        self.model_dot.configure(fg=CHECK),
                                        self.single_status.configure(text=f"Error: {e}", fg=CHECK)))

    def _model_ready(self):
        self.model_dot.configure(fg="#22c55e")
        self.model_state.configure(text="Model ready")
        self._enable(self.choose_btn, True)
        self._enable(self.folder_btn, True)
        self.single_status.configure(text="Ready. Choose an image of one waste item.")

    def predict(self, path):
        """Class probabilities, inference time in ms and the model input for one image."""
        img = load_image(path)
        t0 = time.perf_counter()
        probs = self.infer(tf.expand_dims(img, 0)).numpy()[0]
        return probs, (time.perf_counter() - t0) * 1000, img

    def add_item(self, path, probs, ms, source):
        """Store one classification in the database and update all statistics."""
        top = int(np.argmax(probs))
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        item_id = self.db.add(ts, path, source, CLASS_NAMES[top], float(probs[top]), ms, probs)
        e = dict(id=item_id, ts=ts, path=path, file=os.path.basename(path), source=source,
                 pred=CLASS_NAMES[top], conf=float(probs[top]), final=None, ms=ms, probs=np.asarray(probs))
        self._apply_threshold(e)
        self.log.append(e)
        self.by_id[item_id] = e
        self._stats_changed()
        return e

    def _apply_threshold(self, e):
        if e["final"]:
            e["status"] = CONFIRMED
        elif e["conf"] >= self.threshold.get():
            e["status"] = AUTO
        else:
            e["status"] = NEEDS

    @staticmethod
    def final_class(e):
        return e["final"] or e["pred"]

    def _stats_changed(self):
        """Called after every change: refresh counters and the visible view."""
        today = datetime.now().strftime("%Y-%m-%d")
        n_today = sum(e["ts"].startswith(today) for e in self.log)
        needs = sum(e["status"] == NEEDS for e in self.log)
        self.side_counts.configure(text=f"Today: {n_today} items\nIn database: {len(self.log)} items")
        badge = self.nav["review"][3]
        badge.configure(text=str(needs) if needs else "",
                        bg=CHECK if needs else (SIDEBAR_ACTIVE if self.current == "review" else SIDEBAR))
        self._refresh_live()
        if self.current in ("dashboard", "history", "review", "system"):
            self._refresh_view(self.current)

    def _refresh_view(self, key):
        {"review": self._refresh_review, "dashboard": self._refresh_dashboard,
         "history": self._refresh_history, "system": self._refresh_system}.get(key, lambda: None)()

    # ================= view: classify one item =================
    def _build_classify(self):
        view = tk.Frame(self.content, bg=BG)
        bar = tk.Frame(view, bg=BG)
        bar.pack(fill="x", pady=(0, 10))
        self.choose_btn = self._button(bar, "Choose image...", self.choose_image)
        self.choose_btn.pack(side="left")
        self._enable(self.choose_btn, False)
        self.single_status = tk.Label(bar, text="Loading the model...", font=(FONT, 10), bg=BG, fg=MUTED)
        self.single_status.pack(side="left", padx=14)

        body = tk.Frame(view, bg=BG)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(1, weight=1)

        images = self._card(body, "Camera image   /   Grad-CAM: where the model looked")
        images.grid(row=0, column=0, sticky="nw")
        row = tk.Frame(images, bg=CARD)
        row.pack(padx=14, pady=(4, 14))
        self.input_panel = tk.Label(row, bg="#f9fafb")
        self.input_panel.pack(side="left")
        self.cam_panel = tk.Label(row, bg="#f9fafb")
        self.cam_panel.pack(side="left", padx=(10, 0))
        self._set_image(self.input_panel, None)
        self._set_image(self.cam_panel, None)

        right = tk.Frame(body, bg=BG)
        right.grid(row=0, column=1, sticky="nsew", padx=(14, 0))
        self.decision = tk.Frame(right, bg=SIDEBAR, height=118)
        self.decision.pack(fill="x")
        self.decision.pack_propagate(False)
        self.d_caption = tk.Label(self.decision, text="DECISION", font=(FONT, 9, "bold"), bg=SIDEBAR, fg="#9ca3af")
        self.d_caption.pack(anchor="w", padx=16, pady=(12, 0))
        self.d_bin = tk.Label(self.decision, text="—", font=(FONT, 22, "bold"), bg=SIDEBAR, fg="white")
        self.d_bin.pack(anchor="w", padx=16)
        self.d_detail = tk.Label(self.decision, text="No item classified yet", font=(FONT, 10),
                                 bg=SIDEBAR, fg="#d1d5db")
        self.d_detail.pack(anchor="w", padx=16)

        probs = self._card(right, "Class probabilities")
        probs.pack(fill="x", pady=(10, 0))
        grid = tk.Frame(probs, bg=CARD)
        grid.pack(fill="x", padx=14, pady=(0, 10))
        grid.columnconfigure(1, weight=1)
        self.bars = {}
        for i, name in enumerate(CLASS_NAMES):
            tk.Label(grid, text=name, width=10, anchor="w", font=(FONT, 10), bg=CARD, fg=TEXT).grid(
                row=i, column=0, sticky="w", pady=2)
            c = tk.Canvas(grid, height=10, bg=TRACK, highlightthickness=0)
            c.grid(row=i, column=1, sticky="ew")
            v = tk.Label(grid, text="", width=7, anchor="e", font=(FONT, 10), bg=CARD, fg=INK)
            v.grid(row=i, column=2)
            self.bars[name] = (c, v)
        self.d_meta = tk.Label(right, text="", font=(FONT, 9), bg=BG, fg=MUTED, anchor="w")
        self.d_meta.pack(fill="x", pady=(6, 0))

        # live panels under the images
        today = self._card(body, "Today at this station  ·  updates with every item")
        today.grid(row=1, column=0, sticky="nsew", pady=(12, 0))
        self.today_canvas = tk.Canvas(today, height=120, bg=CARD, highlightthickness=0)
        self.today_canvas.pack(fill="both", expand=True, padx=14, pady=(0, 10))
        self.today_canvas.bind("<Configure>", lambda e: self._refresh_live())

        recent = self._card(body, "Recent items")
        recent.grid(row=1, column=1, sticky="nsew", padx=(14, 0), pady=(12, 0))
        self.recent_table = self._table(recent, [("id", "#", 45, False), ("file", "File", 150, True),
                                                 ("bin", "Decision", 140, False)])
        return view

    def choose_image(self):
        start = os.path.join(ROOT, "samples")
        path = filedialog.askopenfilename(
            title="Choose an image of one waste item",
            initialdir=start if os.path.isdir(start) else ROOT,
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")])
        if path:
            self.classify_single(path)

    def classify_single(self, path):
        self._enable(self.choose_btn, False)
        self.single_status.configure(text=f"Classifying {os.path.basename(path)} ...", fg=MUTED)

        def work():
            try:
                probs, ms, img = self.predict(path)
                cam, _, _ = gradcam(self.model, img)
                self.root.after(0, lambda: self._show_single(path, img, cam, probs, ms))
            except Exception as e:
                self.root.after(0, lambda: (self.single_status.configure(text=f"Error: {e}", fg=CHECK),
                                            self._enable(self.choose_btn, True)))
        threading.Thread(target=work, daemon=True).start()

    def _show_single(self, path, img, cam, probs, ms, entry=None):
        if entry is None:
            entry = self.add_item(path, probs, ms, "single")
        original = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        original.thumbnail((VIEW, VIEW))
        self._set_image(self.input_panel, original)

        model_input = Image.fromarray(np.asarray(img).astype(np.uint8))
        heat = Image.fromarray(np.uint8(cam * 255)).resize(model_input.size, Image.BILINEAR)
        heat_rgb = Image.fromarray(np.uint8(colormaps["jet"](np.asarray(heat) / 255.0)[..., :3] * 255))
        self._set_image(self.cam_panel, Image.blend(model_input, heat_rgb, 0.45).resize(original.size))

        name, conf = entry["pred"], entry["conf"]
        if entry["status"] == AUTO:
            colour, caption = SIDEBAR, f"AUTO-SORTED  ·  {conf:.0%} CONFIDENT"
            main, detail = f"→  {BIN[name]} bin", f"Detected material: {name}"
        elif entry["status"] == CONFIRMED:
            colour, caption = OK, "CONFIRMED BY STAFF"
            main, detail = f"→  {BIN[entry['final']]} bin", f"Material: {entry['final']} (model: {name})"
        else:
            colour, caption = CHECK, f"BELOW THE {self.threshold.get():.0%} THRESHOLD"
            main, detail = "→  Manual check", f"Best guess: {name} ({conf:.0%}) · added to review queue"
        for w in (self.decision, self.d_caption, self.d_bin, self.d_detail):
            w.configure(bg=colour)
        self.d_caption.configure(text=caption)
        self.d_bin.configure(text=main)
        self.d_detail.configure(text=detail)

        top = int(np.argmax(probs))
        for i, cls in enumerate(CLASS_NAMES):
            c, v = self.bars[cls]
            c.update_idletasks()
            w = max(c.winfo_width(), 100)
            c.delete("all")
            c.create_rectangle(0, 0, int(w * probs[i]), 10, fill=ACCENT if i == top else "#9ca3af", width=0)
            v.configure(text=f"{probs[i]:.1%}")
        self.d_meta.configure(text=f"Item #{entry['id']}  ·  {entry['file']}  ·  {entry['ms']:.0f} ms")
        self.single_status.configure(text="Ready.", fg=MUTED)
        self._enable(self.choose_btn, True)

    def _refresh_live(self):
        """'Today' bars and the recent-items list on the classify view."""
        today = datetime.now().strftime("%Y-%m-%d")
        items = [e for e in self.log if e["ts"].startswith(today)]
        counts = {b: 0 for b in BINS}
        needs = 0
        for e in items:
            if e["status"] == NEEDS:
                needs += 1
            else:
                counts[BIN[self.final_class(e)]] += 1
        counts["Manual check"] = needs
        self._hbars(self.today_canvas, counts, row_h=17, label_w=125)

        t = self.recent_table
        t.delete(*t.get_children())
        for e in reversed(self.log[-12:]):
            decision = "Manual check" if e["status"] == NEEDS else BIN[self.final_class(e)]
            t.insert("", "end", values=(e["id"], e["file"], decision),
                     tags=("check",) if e["status"] == NEEDS else ())

    # ================= view: batch sort =================
    def _build_batch(self):
        view = tk.Frame(self.content, bg=BG)
        bar = tk.Frame(view, bg=BG)
        bar.pack(fill="x", pady=(0, 10))
        self.folder_btn = self._button(bar, "Choose folder...", self.choose_folder)
        self.folder_btn.pack(side="left")
        self._enable(self.folder_btn, False)
        self.batch_info = tk.Label(bar, text="Classify every image in a folder. Results are saved to the database.",
                                   font=(FONT, 10), bg=BG, fg=MUTED)
        self.batch_info.pack(side="left", padx=12)
        self.progress = ttk.Progressbar(view, mode="determinate", style="Horizontal.TProgressbar")
        self.progress.pack(fill="x", pady=(0, 10))
        card = self._card(view)
        card.pack(fill="both", expand=True)
        self.batch_table = self._table(card, [("id", "#", 50, False), ("file", "File", 260, True),
                                              ("pred", "Detected material", 150, False),
                                              ("conf", "Confidence", 110, False),
                                              ("bin", "Bin", 170, False), ("status", "Status", 160, False)])
        self.batch_table.bind("<Double-1>", lambda e: self._open_item(self.batch_table))
        tk.Label(view, text="Double-click a row to open the item with its Grad-CAM.", font=(FONT, 9),
                 bg=BG, fg=MUTED).pack(anchor="w", pady=(6, 0))
        return view

    def choose_folder(self):
        if self.busy:
            return
        start = os.path.join(ROOT, "samples")
        folder = filedialog.askdirectory(title="Choose a folder of waste images",
                                         initialdir=start if os.path.isdir(start) else ROOT)
        if not folder:
            return
        files = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMAGE_TYPES))
        if not files:
            self.batch_info.configure(text="No images found in this folder.", fg=CHECK)
            return
        self.busy = True
        self._enable(self.folder_btn, False)
        self.batch_table.delete(*self.batch_table.get_children())
        self.progress.configure(maximum=len(files), value=0)
        threading.Thread(target=self._run_batch, args=(files,), daemon=True).start()

    def _run_batch(self, files):
        t0 = time.time()
        done = threading.Event()
        for i, path in enumerate(files, start=1):
            try:
                probs, ms, _ = self.predict(path)
                done.clear()
                self.root.after(0, lambda p=path, pr=probs, m=ms, i=i: (self._batch_row(p, pr, m, i, len(files)),
                                                                       done.set()))
                done.wait(5)  # let the window draw each row: the dashboard updates live
            except Exception as e:
                self.root.after(0, lambda p=path, e=e: self.batch_info.configure(
                    text=f"Skipped {os.path.basename(p)}: {e}", fg=CHECK))
        self.root.after(0, self._batch_done, len(files), time.time() - t0)

    def _batch_row(self, path, probs, ms, i, n):
        e = self.add_item(path, probs, ms, "batch")
        tags = ["odd"] if i % 2 else []
        if e["status"] == NEEDS:
            tags.append("check")
        self.batch_table.insert("", "end", iid=str(e["id"]), tags=tags, values=self._row_values(e))
        self.batch_table.see(str(e["id"]))
        self.progress.configure(value=i)
        self.batch_info.configure(text=f"Processing {i} / {n} ...", fg=MUTED)

    def _row_values(self, e):
        bin_ = "—" if e["status"] == NEEDS else BIN[self.final_class(e)]
        return (e["id"], e["file"], e["pred"], f"{e['conf']:.1%}", bin_, e["status"])

    def _batch_done(self, n, seconds):
        rows = [self.by_id[int(i)] for i in self.batch_table.get_children()]
        auto = sum(r["status"] == AUTO for r in rows)
        self.batch_info.configure(text=f"Done: {n} items in {seconds:.1f} s  ·  {auto} auto-sorted  ·  "
                                       f"{n - auto} sent to the review queue", fg=INK)
        self.busy = False
        self._enable(self.folder_btn, True)

    def _open_item(self, table):
        sel = table.selection()
        if not sel or self.model is None:
            return
        e = self.by_id[int(sel[0])]
        if not os.path.exists(e["path"]):
            return
        img = load_image(e["path"])
        cam, _, _ = gradcam(self.model, img)
        self.show("classify")
        self._show_single(e["path"], img, cam, e["probs"], e["ms"], entry=e)

    # ================= view: review queue =================
    def _build_review(self):
        view = tk.Frame(self.content, bg=BG)
        tk.Label(view, text="Items below the confidence threshold. Check the item, choose the correct material "
                            "and confirm. The queue is stored in the database.",
                 font=(FONT, 10), bg=BG, fg=MUTED).pack(anchor="w")
        body = tk.Frame(view, bg=BG)
        body.pack(fill="both", expand=True, pady=(10, 0))
        card = self._card(body)
        card.pack(side="left", fill="both", expand=True)
        self.review_table = self._table(card, [("id", "#", 50, False), ("time", "Time", 140, False),
                                               ("file", "File", 200, True), ("guess", "Best guess", 110, False),
                                               ("conf", "Confidence", 105, False),
                                               ("second", "Second guess", 130, False)])
        self.review_table.bind("<<TreeviewSelect>>", self._review_selected)

        side = self._card(body, "Selected item", width=300)
        side.pack(side="left", fill="y", padx=(14, 0))
        side.pack_propagate(False)
        self.review_img = tk.Label(side, bg="#f9fafb")
        self.review_img.pack(padx=14, pady=(4, 10))
        self._set_image(self.review_img, None, size=260)
        tk.Label(side, text="Correct material", font=(FONT, 10, "bold"), bg=CARD, fg=INK).pack(anchor="w", padx=14)
        self.review_choice = ttk.Combobox(side, values=CLASS_NAMES, state="readonly", font=(FONT, 10))
        self.review_choice.pack(fill="x", padx=14, pady=(4, 10))
        self._button(side, "Confirm and sort", self.confirm_review).pack(fill="x", padx=14)
        self.review_msg = tk.Label(side, text="", font=(FONT, 9), bg=CARD, fg=MUTED, wraplength=260, justify="left")
        self.review_msg.pack(anchor="w", padx=14, pady=8)
        return view

    def _refresh_review(self):
        t = self.review_table
        selected = t.selection()
        t.delete(*t.get_children())
        for e in self.log:
            if e["status"] == NEEDS:
                order = np.argsort(e["probs"])[::-1]
                t.insert("", "end", iid=str(e["id"]), values=(
                    e["id"], e["ts"][5:16], e["file"], e["pred"], f"{e['conf']:.1%}",
                    f"{CLASS_NAMES[order[1]]} ({e['probs'][order[1]]:.0%})"))
        if selected and t.exists(selected[0]):
            t.selection_set(selected[0])
        n = len(t.get_children())
        if not selected:
            self.review_msg.configure(text="Queue is empty." if n == 0 else f"{n} item(s) waiting.")

    def _review_selected(self, _event):
        sel = self.review_table.selection()
        if not sel:
            return
        e = self.by_id[int(sel[0])]
        if os.path.exists(e["path"]):
            img = ImageOps.exif_transpose(Image.open(e["path"])).convert("RGB")
            img.thumbnail((260, 260))
            self._set_image(self.review_img, img, size=260)
        self.review_choice.set(e["pred"])
        self.review_msg.configure(text=f"Model best guess: {e['pred']} ({e['conf']:.0%})")

    def confirm_review(self):
        sel = self.review_table.selection()
        if not sel or not self.review_choice.get():
            self.review_msg.configure(text="Select an item in the list first.")
            return
        e = self.by_id[int(sel[0])]
        e["final"] = self.review_choice.get()
        self.db.confirm(e["id"], e["final"])
        self._apply_threshold(e)
        if self.batch_table.exists(str(e["id"])):
            self.batch_table.item(str(e["id"]), values=self._row_values(e), tags=())
        self.review_table.selection_remove(sel)
        self._set_image(self.review_img, None, size=260)
        self._stats_changed()
        self.review_msg.configure(text=f"Item #{e['id']} confirmed as {e['final']} → {BIN[e['final']]} bin.")

    # ================= view: dashboard =================
    def _build_dashboard(self):
        view = tk.Frame(self.content, bg=BG)
        kpis = tk.Frame(view, bg=BG)
        kpis.pack(fill="x")
        self.kpi = {}
        for i, (key, label) in enumerate((("total", "Items in database"), ("today", "Today"),
                                          ("auto", "Auto-sort rate"), ("check", "Open manual checks"),
                                          ("conf", "Avg. confidence"), ("ms", "Avg. inference"))):
            card = self._card(kpis)
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 10, 0))
            kpis.columnconfigure(i, weight=1)
            tk.Label(card, text=label.upper(), font=(FONT, 8, "bold"), bg=CARD, fg=MUTED).pack(
                anchor="w", padx=14, pady=(10, 0))
            value = tk.Label(card, text="0", font=(FONT, 19, "bold"), bg=CARD, fg=INK)
            value.pack(anchor="w", padx=14)
            sub = tk.Label(card, text="", font=(FONT, 8), bg=CARD, fg=MUTED)
            sub.pack(anchor="w", padx=14, pady=(0, 10))
            self.kpi[key] = (value, sub)

        grid = tk.Frame(view, bg=BG)
        grid.pack(fill="both", expand=True, pady=(10, 0))
        for c in (0, 1):
            grid.columnconfigure(c, weight=1, uniform="col")
        for r in (0, 1):
            grid.rowconfigure(r, weight=1, uniform="row")
        self.charts = {}
        for (r, c), (key, title) in zip(((0, 0), (0, 1), (1, 0), (1, 1)),
                                        (("bins", "Items per bin"), ("days", "Items per day (last 14 days)"),
                                         ("conf", "Confidence distribution"), ("share", "Detected materials"))):
            card = self._card(grid, title)
            card.grid(row=r, column=c, sticky="nsew", padx=(0 if c == 0 else 10, 0), pady=(0 if r == 0 else 10, 0))
            canvas = tk.Canvas(card, bg=CARD, highlightthickness=0)
            canvas.pack(fill="both", expand=True, padx=14, pady=(0, 10))
            canvas.bind("<Configure>", lambda e: self.current == "dashboard" and self._refresh_dashboard())
            self.charts[key] = canvas
        return view

    def _refresh_dashboard(self):
        n = len(self.log)
        today = datetime.now().strftime("%Y-%m-%d")
        n_today = sum(e["ts"].startswith(today) for e in self.log)
        auto = sum(e["status"] == AUTO for e in self.log)
        confirmed = sum(e["status"] == CONFIRMED for e in self.log)
        needs = n - auto - confirmed
        self.kpi["total"][0].configure(text=str(n))
        self.kpi["total"][1].configure(text=f"{confirmed} confirmed by staff")
        self.kpi["today"][0].configure(text=str(n_today))
        self.kpi["today"][1].configure(text=datetime.now().strftime("%d.%m.%Y"))
        self.kpi["auto"][0].configure(text=f"{auto / n:.0%}" if n else "—", fg=OK if n else INK)
        self.kpi["auto"][1].configure(text=f"{auto} of {n} items" if n else "no items yet")
        self.kpi["check"][0].configure(text=str(needs), fg=CHECK if needs else INK)
        self.kpi["check"][1].configure(text="in the review queue")
        self.kpi["conf"][0].configure(text=f"{np.mean([e['conf'] for e in self.log]):.0%}" if n else "—")
        self.kpi["conf"][1].configure(text=f"threshold {self.threshold.get():.0%}")
        self.kpi["ms"][0].configure(text=f"{np.mean([e['ms'] for e in self.log]):.0f} ms" if n else "—")
        self.kpi["ms"][1].configure(text="per image, CPU")

        counts = {b: 0 for b in BINS}
        for e in self.log:
            if e["status"] != NEEDS:
                counts[BIN[self.final_class(e)]] += 1
        counts["Manual check"] = needs
        self._hbars(self.charts["bins"], counts, label_w=130)
        self._days_chart(self.charts["days"])
        self._confidence_chart(self.charts["conf"])
        self._donut(self.charts["share"])

    # ---------- chart drawing ----------
    def _hbars(self, c, counts, row_h=None, label_w=130):
        c.delete("all")
        w, h = max(c.winfo_width(), 200), max(c.winfo_height(), 100)
        rows = len(counts)
        step = row_h + 4 if row_h else (h - 4) / rows
        bar_h = min(18, step - 6)
        bar_max = w - label_w - 40
        top = max(counts.values()) or 1
        for i, (name, value) in enumerate(counts.items()):
            y = 2 + i * step
            c.create_text(0, y + bar_h / 2, text=name, anchor="w", font=(FONT, 9), fill=TEXT)
            c.create_rectangle(label_w, y, label_w + bar_max, y + bar_h, fill=TRACK, width=0)
            colour = CHECK if name == "Manual check" else ("#4b5563" if value < top else ACCENT)
            if value:
                c.create_rectangle(label_w, y, label_w + bar_max * value / top, y + bar_h, fill=colour, width=0)
            c.create_text(label_w + bar_max + 8, y + bar_h / 2, text=str(value), anchor="w",
                          font=(FONT, 9, "bold"), fill=INK)

    def _days_chart(self, c):
        c.delete("all")
        w, h = max(c.winfo_width(), 200), max(c.winfo_height(), 100)
        days = [(datetime.now() - timedelta(days=d)).strftime("%Y-%m-%d") for d in range(13, -1, -1)]
        counts = [sum(e["ts"].startswith(d) for e in self.log) for d in days]
        top = max(counts) or 1
        base, left = h - 20, 8
        slot = (w - left) / len(days)
        for i, (d, v) in enumerate(zip(days, counts)):
            x0 = left + i * slot + slot * 0.18
            x1 = left + (i + 1) * slot - slot * 0.18
            bar = (base - 18) * v / top
            c.create_rectangle(x0, base - (base - 18), x1, base, fill=TRACK, width=0)
            if v:
                c.create_rectangle(x0, base - bar, x1, base, fill=ACCENT if i == len(days) - 1 else "#4b5563",
                                   width=0)
                c.create_text((x0 + x1) / 2, base - bar - 8, text=str(v), font=(FONT, 8, "bold"), fill=INK)
            if i % 2 == 1 or i == len(days) - 1:
                c.create_text((x0 + x1) / 2, base + 10, text=d[8:10] + "." + d[5:7], font=(FONT, 8), fill=MUTED)

    def _confidence_chart(self, c):
        c.delete("all")
        w, h = max(c.winfo_width(), 200), max(c.winfo_height(), 100)
        edges = np.linspace(0, 1, 11)
        confs = [e["conf"] for e in self.log]
        counts, _ = np.histogram(confs, bins=edges) if confs else (np.zeros(10, int), None)
        top = counts.max() or 1
        base, left = h - 20, 8
        slot = (w - left) / 10
        th = self.threshold.get()
        for i, v in enumerate(counts):
            x0, x1 = left + i * slot + 3, left + (i + 1) * slot - 3
            bar = (base - 34) * v / top
            c.create_rectangle(x0, 34, x1, base, fill=TRACK, width=0)
            if v:
                colour = CHECK if edges[i + 1] <= th + 1e-9 else "#4b5563"
                c.create_rectangle(x0, base - bar, x1, base, fill=colour, width=0)
                c.create_text((x0 + x1) / 2, base - bar - 8, text=str(v), font=(FONT, 8, "bold"), fill=INK)
            c.create_text((x0 + x1) / 2, base + 10, text=f"{edges[i]:.1f}", font=(FONT, 8), fill=MUTED)
        x = left + th * (w - left)
        c.create_line(x, 14, x, base, fill=ACCENT, width=2, dash=(4, 3))
        c.create_text(x - 4, 8, text=f"threshold {th:.0%}  ·  red = sent to manual check", anchor="e",
                      font=(FONT, 8, "bold"), fill=ACCENT)

    def _donut(self, c):
        c.delete("all")
        w, h = max(c.winfo_width(), 200), max(c.winfo_height(), 100)
        counts = {k: 0 for k in CLASS_NAMES}
        for e in self.log:
            counts[self.final_class(e)] += 1
        total = sum(counts.values())
        size = min(h - 10, w * 0.45)
        x0, y0 = 10, (h - size) / 2
        if total == 0:
            c.create_oval(x0, y0, x0 + size, y0 + size, outline=LINE, width=14)
        else:
            start = 90
            for k, v in counts.items():
                if v:
                    extent = -360 * v / total
                    if abs(extent) >= 359.99:
                        c.create_oval(x0, y0, x0 + size, y0 + size, fill=CLASS_COLOURS[k], width=0)
                    else:
                        c.create_arc(x0, y0, x0 + size, y0 + size, start=start, extent=extent,
                                     fill=CLASS_COLOURS[k], outline=CARD, width=2)
                    start += extent
        hole = size * 0.32
        cx, cy = x0 + size / 2, y0 + size / 2
        c.create_oval(cx - hole, cy - hole, cx + hole, cy + hole, fill=CARD, width=0)
        c.create_text(cx, cy - 7, text=str(total), font=(FONT, 15, "bold"), fill=INK)
        c.create_text(cx, cy + 12, text="items", font=(FONT, 8), fill=MUTED)
        lx = x0 + size + 24
        for i, (k, v) in enumerate(counts.items()):
            y = y0 + 6 + i * (size - 6) / 6
            c.create_rectangle(lx, y, lx + 10, y + 10, fill=CLASS_COLOURS[k], width=0)
            share = f"{v / total:.0%}" if total else "0%"
            c.create_text(lx + 16, y + 5, text=f"{k:<10}", anchor="w", font=(FONT, 9), fill=TEXT)
            c.create_text(w - 4, y + 5, text=f"{v}  ({share})", anchor="e", font=(FONT, 9, "bold"), fill=INK)

    # ================= view: history =================
    def _build_history(self):
        view = tk.Frame(self.content, bg=BG)
        bar = tk.Frame(view, bg=BG)
        bar.pack(fill="x", pady=(0, 10))
        tk.Label(bar, text="Status", font=(FONT, 10), bg=BG, fg=TEXT).pack(side="left")
        self.f_status = ttk.Combobox(bar, values=["All", AUTO, NEEDS, CONFIRMED], state="readonly", width=18)
        self.f_status.set("All")
        self.f_status.pack(side="left", padx=(6, 14))
        tk.Label(bar, text="Material", font=(FONT, 10), bg=BG, fg=TEXT).pack(side="left")
        self.f_class = ttk.Combobox(bar, values=["All"] + CLASS_NAMES, state="readonly", width=12)
        self.f_class.set("All")
        self.f_class.pack(side="left", padx=(6, 14))
        tk.Label(bar, text="Search file", font=(FONT, 10), bg=BG, fg=TEXT).pack(side="left")
        self.f_text = tk.StringVar()
        tk.Entry(bar, textvariable=self.f_text, width=18, font=(FONT, 10), relief="solid", bd=1).pack(
            side="left", padx=(6, 14))
        for w in (self.f_status, self.f_class):
            w.bind("<<ComboboxSelected>>", lambda e: self._refresh_history())
        self.f_text.trace_add("write", lambda *a: self._refresh_history())
        self._button(bar, "Export CSV", self.export_csv, primary=False).pack(side="right")
        self.hist_info = tk.Label(view, text="", font=(FONT, 9), bg=BG, fg=MUTED)
        self.hist_info.pack(anchor="w", pady=(0, 6))
        card = self._card(view)
        card.pack(fill="both", expand=True)
        self.hist_table = self._table(card, [("id", "#", 50, False), ("time", "Time", 150, False),
                                             ("file", "File", 220, True), ("source", "Source", 70, False),
                                             ("pred", "Model", 90, False), ("conf", "Confidence", 105, False),
                                             ("final", "Final bin", 150, False), ("status", "Status", 150, False)])
        self.hist_table.bind("<Double-1>", lambda e: self._open_item(self.hist_table))
        return view

    def _filtered(self):
        status, cls, text = self.f_status.get(), self.f_class.get(), self.f_text.get().lower()
        return [e for e in self.log
                if (status == "All" or e["status"] == status)
                and (cls == "All" or self.final_class(e) == cls)
                and (not text or text in e["file"].lower())]

    def _refresh_history(self):
        t = self.hist_table
        t.delete(*t.get_children())
        rows = self._filtered()
        for i, e in enumerate(reversed(rows)):
            tags = ["odd"] if i % 2 else []
            if e["status"] == NEEDS:
                tags.append("check")
            elif e["status"] == CONFIRMED:
                tags.append("confirmed")
            final = "—" if e["status"] == NEEDS else BIN[self.final_class(e)]
            t.insert("", "end", iid=str(e["id"]), tags=tags, values=(
                e["id"], e["ts"], e["file"], e["source"], e["pred"], f"{e['conf']:.1%}", final, e["status"]))
        self.hist_info.configure(text=f"Showing {len(rows)} of {len(self.log)} records  ·  "
                                      f"double-click a row to open it")

    def export_csv(self):
        rows = self._filtered() if self.current == "history" else self.log
        if not rows:
            self.hist_info.configure(text="Nothing to export.")
            return
        os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
        path = os.path.join(ROOT, "results", f"wastesort_export_{datetime.now():%Y%m%d_%H%M%S}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "time", "file", "source", "predicted", "confidence", "status", "final_class",
                        "bin", "inference_ms"] + [f"p_{c}" for c in CLASS_NAMES])
            for e in rows:
                final = "" if e["status"] == NEEDS else self.final_class(e)
                w.writerow([e["id"], e["ts"], e["path"], e["source"], e["pred"], f"{e['conf']:.4f}", e["status"],
                            final, BIN[final] if final else "", f"{e['ms']:.1f}"] + [f"{p:.4f}" for p in e["probs"]])
        self.hist_info.configure(text=f"Exported {len(rows)} records to {os.path.relpath(path, ROOT)}")

    # ================= view: system =================
    def _build_system(self):
        view = tk.Frame(self.content, bg=BG)
        left = tk.Frame(view, bg=BG)
        left.pack(side="left", fill="both", expand=True)

        setting = self._card(left, "Confidence threshold")
        setting.pack(fill="x")
        row = tk.Frame(setting, bg=CARD)
        row.pack(fill="x", padx=14, pady=(0, 4))
        self.th_value = tk.Label(row, text="", font=(FONT, 18, "bold"), bg=CARD, fg=INK, width=5, anchor="w")
        self.th_value.pack(side="left")
        tk.Scale(row, from_=0.50, to=0.95, resolution=0.05, orient="horizontal", variable=self.threshold,
                 showvalue=False, bg=CARD, highlightthickness=0, troughcolor=LINE, length=320,
                 command=self._threshold_changed).pack(side="left", padx=8)
        tk.Label(setting, text="Items below this confidence are not sorted automatically. They go to the "
                               "review queue for a staff member. A higher threshold means fewer sorting "
                               "mistakes but more manual checks. Saved in the database.",
                 font=(FONT, 9), bg=CARD, fg=MUTED, wraplength=520, justify="left").pack(anchor="w", padx=14, pady=(0, 12))

        db = self._card(left, "Database")
        db.pack(fill="x", pady=(12, 0))
        self.db_info = tk.Label(db, text="", font=(FONT, 10), bg=CARD, fg=TEXT, justify="left", anchor="w")
        self.db_info.pack(fill="x", padx=14, pady=(0, 8))
        btns = tk.Frame(db, bg=CARD)
        btns.pack(fill="x", padx=14, pady=(0, 12))
        self._button(btns, "Export all (CSV)", lambda: (self.show("history"), self.export_csv()),
                     primary=False).pack(side="left")
        self._button(btns, "Clear history", self.clear_history, primary=False).pack(side="left", padx=8)

        info = self._card(view, "Model", width=430)
        info.pack(side="left", fill="y", padx=(14, 0))
        info.pack_propagate(False)
        for k, v in MODEL_INFO:
            r = tk.Frame(info, bg=CARD)
            r.pack(fill="x", padx=14, pady=4)
            tk.Label(r, text=k, font=(FONT, 9, "bold"), bg=CARD, fg=INK, width=13, anchor="nw").pack(side="left", anchor="n")
            tk.Label(r, text=v, font=(FONT, 9), bg=CARD, fg=TEXT, wraplength=280, justify="left",
                     anchor="w").pack(side="left", fill="x")
        return view

    def _refresh_system(self):
        self.th_value.configure(text=f"{self.threshold.get():.0%}")
        first = self.log[0]["ts"] if self.log else "—"
        self.db_info.configure(text=f"File: {os.path.relpath(DB_PATH, ROOT)}\nRecords: {len(self.log)}\n"
                                    f"First record: {first}")

    def _threshold_changed(self, _value):
        self.db.set_setting("threshold", f"{self.threshold.get():.2f}")
        for e in self.log:
            self._apply_threshold(e)
        self._stats_changed()

    def clear_history(self):
        if not self.log or not messagebox.askyesno("Clear history",
                                                   f"Delete all {len(self.log)} records from the database?"):
            return
        self.db.clear()
        self.log, self.by_id = [], {}
        self.batch_table.delete(*self.batch_table.get_children())
        self._stats_changed()

    # ================= helpers =================
    def _set_image(self, label, pil_image, size=VIEW):
        canvas = Image.new("RGB", (size, size), "#f9fafb")
        if pil_image is not None:
            canvas.paste(pil_image, ((size - pil_image.width) // 2, (size - pil_image.height) // 2))
        photo = ImageTk.PhotoImage(canvas)
        self.photo_refs.append(photo)
        self.photo_refs = self.photo_refs[-12:]
        label.configure(image=photo)


def make_sharp_on_windows():
    """Without this, Windows display scaling (125%, 150%) stretches the window and the text looks blurry."""
    if os.name != "nt":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)   # Windows 8.1 and newer
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()     # older Windows
        except Exception:
            pass


if __name__ == "__main__":
    make_sharp_on_windows()
    root = tk.Tk()
    root.tk.call("tk", "scaling", 96 / 72)  # keep the tested layout: 1 point = 96/72 pixels
    app = StationApp(root)
    root.mainloop()
    app.db.con.close()
    # exit right away: closing while TensorFlow is still loading the model can otherwise crash
    os._exit(0)
