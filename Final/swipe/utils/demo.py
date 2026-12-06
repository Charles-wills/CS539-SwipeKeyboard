"""
    `swipe demo`: a QWERTY panel to swipe on with the mouse or trackpad (Tkinter, from the standard library).

    The keys are drawn from the training layout (the dataset's qwerty.json: centres and half-sizes in the
    normalized frame). A drag is recorded as (x / canvas width, y / canvas height, milliseconds), the frame the
    dataset's touches are in, and decoded by SwipePipeline: the training resampling to 64 points at 60 Hz, the
    encoder, the decoder if one is trained, the trie beam search, and the LM given the sentence so far. The resampled
    points the encoder saw are drawn over the trace. Clicking a candidate (or pressing 1-9) appends it to the sentence,
    which becomes the context of the next swipe.

    The panel's aspect ratio is the median canvas of swipe-1's training split (`swipe demo --measure-aspect`), so key
    shapes match what the model saw. A mouse is not a finger: speeds and the absence of touch jitter differ from the
    recorded swipes, so decoding can be worse than the test accuracy suggests.

        swipe demo                  the window
        swipe demo --self-test      open it, swipe --word along its keys, check candidates appear, pick one, close
        swipe demo --dry-run        no window: decode the ideal swipe of --word and print the candidates
"""
import math
import queue
import threading
import time

from ..data.layout import qwerty

SURFACE, INK, INK_2, KEY, KEY_EDGE = "#ffffff", "#191919", "#666666", "#f2f2f2", "#c2c2c2"
TRACE, RESAMPLED, ACCENT = "#257de0", "#f47230", "#257de0"


# ------------------------------------------------------------------------------------------------ swipes
def ideal_swipe(word, layout=None, aspect=2.383, hz=60, speed=1.5, start=1_700_000_000_000):
    """
        A synthetic swipe of word: straight segments through its letters' key centres (repeated letters collapse),
        sampled at hz with a constant speed (canvas widths per second, in physical units), as dataset points.
    """
    layout = layout or qwerty()
    letters = [c for i, c in enumerate(word.lower()) if c in layout.char_to_idx and (i == 0 or c != word.lower()[i - 1])]
    if not letters:
        raise ValueError(f"{word!r} has no key on this layout")

    centres = [layout.keys[layout.char_to_idx[c] - 1].tolist() for c in letters]
    if len(centres) == 1:
        centres = [centres[0], [centres[0][0] + 0.004, centres[0][1]]]  # a tap: a tiny movement, as on a phone

    points, t = [], 0.0
    step = 1000.0 / hz
    for (x0, y0), (x1, y1) in zip(centres, centres[1:]):
        length = math.hypot((x1 - x0) * aspect, y1 - y0) / aspect   # physical, in canvas widths
        frames = max(2, round(length / speed * hz))
        for f in range(frames):
            s = f / frames
            points.append({"x": x0 + (x1 - x0) * s, "y": y0 + (y1 - y0) * s, "t": start + round(t)})
            t += step
    points.append({"x": centres[-1][0], "y": centres[-1][1], "t": start + round(t)})

    return points


def measure_aspect(config):
    """The median canvas_width / canvas_height over swipe-1's training split (configs/demo.toml's aspect)."""
    import numpy as np

    from ..data.dataset import load_splits

    train = load_splits(config, names=("train",))["train"].select_columns(["canvas_width", "canvas_height"])
    ratio = np.asarray(train["canvas_width"], dtype=float) / np.asarray(train["canvas_height"], dtype=float)
    median = float(np.median(ratio))

    print(f"median canvas aspect (width / height) over {len(ratio):,} training swipes: {median:.3f} "
          f"(5th-95th percentile {np.percentile(ratio, 5):.3f}-{np.percentile(ratio, 95):.3f})")
    print(f"configs/demo.toml [window] aspect is {config['demo']['window']['aspect']}")

    return median


def format_candidates(decoded):
    lines = [f"{'':>3} {'word':<16} {'S(w)':>8} {'log P_swipe':>12} {'log P_LM':>10}"]
    for i, c in enumerate(decoded.candidates, 1):
        lm = "-" if math.isnan(c.lm_logp) else f"{c.lm_logp:.3f}"
        lines.append(f"{i:>3} {c.display:<16} {c.combined:>8.3f} {c.swipe_logp:>12.3f} {lm:>10}")
    return "\n".join(lines)


def load_pipeline(config, use_lm=True, verbose=True):
    """The pipeline, warmed up: the first decode on a GPU compiles its kernels (~10 s on MPS), the next take ~0.1 s."""
    from ..pipeline.pipeline import SwipePipeline

    pipeline = SwipePipeline.load(config, use_lm=use_lm, verbose=verbose)
    pipeline.decode(ideal_swipe("the", pipeline.layout), context="")

    return pipeline


def headless(config, word="hello", context="", use_lm=True):
    """`swipe demo --dry-run`: no window; decode the ideal swipe of word and print the candidates."""
    pipeline = load_pipeline(config, use_lm=use_lm)
    points = ideal_swipe(word, pipeline.layout, config["demo"]["window"]["aspect"])

    started = time.time()
    decoded = pipeline.decode(points, context=context, top_k=config["demo"]["decode"]["top_k"])
    print(f"ideal swipe of {word!r} ({len(points)} points at 60 Hz), context {context!r}: "
          f"{(time.time() - started) * 1000:.0f} ms")
    print(format_candidates(decoded))

    return decoded


# ---------------------------------------------------------------------------------------------------- window
class Demo:
    def __init__(self, root, config, use_lm=True):
        import tkinter as tk
        from tkinter import font

        self.tk, self.root, self.config = tk, root, config
        window = config["demo"]["window"]
        self.width = int(window["width"])
        self.height = round(self.width / float(window["aspect"]))
        self.top_k = int(config["demo"]["decode"]["top_k"])
        self.layout = qwerty()

        self.pipeline = None
        self.words = []                      # the sentence so far: the context of the next swipe
        self.points = []
        self.trace = None
        self.decoded = None
        self.busy = False
        self.results = queue.Queue()

        root.title("Swipe keyboard")
        root.configure(bg=SURFACE)
        root.resizable(False, False)
        self.fonts = {"text": font.Font(family="Helvetica", size=14), "key": font.Font(family="Helvetica", size=16),
                      "word": font.Font(family="Helvetica", size=14, weight="bold"),
                      "small": font.Font(family="Helvetica", size=11), "mono": font.Font(family="Menlo", size=11)}

        top = tk.Frame(root, bg=SURFACE, padx=14, pady=10)
        top.pack(fill="x")
        self.sentence = tk.Label(top, text="", anchor="w", bg=SURFACE, fg=INK, font=self.fonts["text"])
        self.sentence.pack(side="left", fill="x", expand=True)
        for label, command in (("Clear", self.clear), ("Backspace", self.backspace)):
            tk.Button(top, text=label, command=command, font=self.fonts["small"]).pack(side="right", padx=(6, 0))

        self.canvas = tk.Canvas(root, width=self.width, height=self.height, bg=SURFACE, highlightthickness=0)
        self.canvas.pack(padx=14)
        self.draw_keys()
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", self.release)

        self.list = tk.Frame(root, bg=SURFACE, padx=14, pady=8)
        self.list.pack(fill="x")
        self.rows = []

        self.status = tk.Label(root, text="loading the models…", anchor="w", justify="left", bg=SURFACE, fg=INK_2,
                               font=self.fonts["small"], padx=14, pady=8)
        self.status.pack(fill="x")

        root.bind("<BackSpace>", lambda _: self.backspace())
        root.bind("<Escape>", lambda _: self.clear())
        for i in range(1, 10):
            root.bind(str(i), lambda _, i=i: self.choose(i - 1))

        self.update_sentence()
        threading.Thread(target=self._load, args=(use_lm,), daemon=True).start()
        root.after(50, self.poll)

    # ------------------------------------------------------------------------------------------- drawing
    def to_canvas(self, x, y):
        return x * self.width, y * self.height

    def draw_keys(self):
        radii = self.layout.radii
        for i, letter in enumerate(self.layout.letters):
            cx, cy = self.layout.keys[i].tolist()
            rx, ry = radii[i].tolist() if radii is not None else (0.05, 0.1667)
            x0, y0 = self.to_canvas(cx - rx, cy - ry)
            x1, y1 = self.to_canvas(cx + rx, cy + ry)
            self.canvas.create_rectangle(x0 + 3, y0 + 3, x1 - 3, y1 - 3, fill=KEY, outline=KEY_EDGE, width=1)
            self.canvas.create_text(*self.to_canvas(cx, cy), text=letter.upper(), fill=INK, font=self.fonts["key"])

    def update_sentence(self):
        text = " ".join(self.words)
        self.sentence.configure(text=text + " ▏" if text else "swipe a word…", fg=INK if text else INK_2)

    def set_status(self, extra=""):
        if self.pipeline is None:
            return
        s = self.pipeline.status
        lines = [f"encoder: {s['encoder']}", f"decoder: {s['decoder']}", f"LM: {s['lm']}  ·  {s['alpha']}"]
        if extra:
            lines.append(extra)
        self.status.configure(text="\n".join(lines))

    # ------------------------------------------------------------------------------------------- input
    def press(self, event):
        if self.busy or self.pipeline is None:
            return
        self.canvas.delete("swipe")
        self.points = []
        self.trace = None
        self.move(event)

    def move(self, event):
        if self.busy or self.pipeline is None:
            return
        x, y = event.x / self.width, event.y / self.height
        self.points.append({"x": x, "y": y, "t": round(time.monotonic() * 1000)})
        coords = [c for p in self.points for c in self.to_canvas(p["x"], p["y"])]
        if len(coords) >= 4:
            if self.trace is None:
                self.trace = self.canvas.create_line(*coords, fill=TRACE, width=3, capstyle="round",
                                                     joinstyle="round", tags="swipe")
            else:
                self.canvas.coords(self.trace, *coords)

    def release(self, event):
        if self.busy or self.pipeline is None:
            return
        self.move(event)
        points, context = list(self.points), " ".join(self.words)
        if len(points) < 2:
            return
        self.busy = True
        self.status.configure(text="decoding…")
        threading.Thread(target=self._decode, args=(points, context), daemon=True).start()

    # -------------------------------------------------------------------------------- work off the UI thread
    def _load(self, use_lm):
        try:
            self.results.put(("loaded", load_pipeline(self.config, use_lm=use_lm)))
        except Exception as error:  # shown in the window
            self.results.put(("error", f"could not load the models: {type(error).__name__}: {error}"))

    def _decode(self, points, context):
        try:
            started = time.time()
            decoded = self.pipeline.decode(points, context=context, top_k=self.top_k)
            self.results.put(("decoded", (decoded, len(points), time.time() - started)))
        except Exception as error:
            self.results.put(("error", f"{type(error).__name__}: {error}"))

    def poll(self):
        while not self.results.empty():
            kind, value = self.results.get()
            if kind == "loaded":
                self.pipeline = value
                self.set_status("ready: swipe across the keys")
            elif kind == "decoded":
                self.show(*value)
            else:
                self.busy = False
                self.status.configure(text=value)
        self.root.after(30, self.poll)

    # ------------------------------------------------------------------------------------------- results
    def show(self, decoded, n_points, seconds):
        self.busy = False
        self.decoded = decoded

        for x, y in decoded.trajectory.T.tolist():  # what the encoder saw: 64 points at 60 Hz
            cx, cy = self.to_canvas(x, y)
            self.canvas.create_oval(cx - 3, cy - 3, cx + 3, cy + 3, fill=RESAMPLED, outline=SURFACE, tags="swipe")

        for row in self.rows:
            row.destroy()
        self.rows = []

        header = self.tk.Label(self.list, text=f"{'':>2}  {'word':<16}{'S(w)':>9}{'log P_swipe':>13}{'log P_LM':>11}",
                               anchor="w", bg=SURFACE, fg=INK_2, font=self.fonts["mono"])
        header.pack(fill="x")
        self.rows.append(header)

        for i, c in enumerate(decoded.candidates):
            lm = "      -" if math.isnan(c.lm_logp) else f"{c.lm_logp:>11.2f}"
            text = f"{i + 1:>2}  {c.display:<16}{c.combined:>9.2f}{c.swipe_logp:>13.2f}{lm}"
            row = self.tk.Label(self.list, text=text, anchor="w", bg=SURFACE, fg=INK, cursor="hand2",
                                font=self.fonts["mono"])
            row.bind("<Button-1>", lambda _, i=i: self.choose(i))
            row.pack(fill="x")
            self.rows.append(row)

        if not decoded.candidates:
            self.rows.append(self.tk.Label(self.list, text="no word found", bg=SURFACE, fg=INK_2))
            self.rows[-1].pack(fill="x")

        context = f"context {decoded.context!r}" if decoded.context else "start of a sentence"
        self.set_status(f"{n_points} points -> 64 resampled (orange)  ·  {context}  ·  {seconds * 1000:.0f} ms")

    def choose(self, index):
        if self.busy or self.decoded is None or index >= len(self.decoded.candidates):
            return
        self.words.append(self.decoded.candidates[index].display)
        self.decoded = None
        self.canvas.delete("swipe")
        for row in self.rows:
            row.destroy()
        self.rows = []
        self.update_sentence()
        self.set_status("next word: swipe again")

    def backspace(self):
        if self.words:
            self.words.pop()
        self.update_sentence()

    def clear(self):
        self.words = []
        self.decoded = None
        self.canvas.delete("swipe")
        for row in self.rows:
            row.destroy()
        self.rows = []
        self.update_sentence()

    # ------------------------------------------------------------------------------------------- self-test
    def inject(self, word, done):
        """Swipe word along its keys with real mouse events, one every 16 ms, then call done()."""
        points = ideal_swipe(word, self.layout, self.width / self.height)
        events = [("<ButtonPress-1>", points[0])] + [("<B1-Motion>", p) for p in points[1:-1]] + \
                 [("<ButtonRelease-1>", points[-1])]

        def send(i):
            if i == len(events):
                return done()
            name, p = events[i]
            x, y = self.to_canvas(p["x"], p["y"])
            self.canvas.event_generate(name, x=round(x), y=round(y), warp=False)
            self.root.after(16, send, i + 1)

        send(0)


def launch(config, self_test=False, word="hello", use_lm=True, timeout=180):
    import tkinter as tk

    root = tk.Tk()
    demo = Demo(root, config, use_lm=use_lm)
    outcome = {"ok": None, "message": ""}

    if self_test:
        started = time.time()

        def fail(message):
            outcome.update(ok=False, message=message)
            root.destroy()

        def wait_for(condition, then, what):
            if condition():
                return then()
            if time.time() - started > timeout:
                return fail(f"timed out waiting for {what}")
            root.after(100, wait_for, condition, then, what)

        def after_load():
            if demo.pipeline is None:
                return fail(demo.status.cget("text"))
            # the release starts decoding (busy) at once; it ends with candidates shown or an error in the status
            demo.inject(word, lambda: wait_for(lambda: not demo.busy, check, "candidates"))

        def check():
            decoded = demo.decoded
            if decoded is None or not decoded.candidates:
                return fail(f"no candidates: {demo.status.cget('text')}")
            words = [c.word for c in decoded.candidates]
            print(f"swiped {word!r} with {len(demo.points)} mouse events; candidates: {', '.join(words)}")
            print(format_candidates(decoded))
            demo.choose(0)
            if demo.words != [decoded.candidates[0].display]:
                return fail(f"choosing a candidate did not extend the sentence: {demo.words}")
            print(f"sentence after choosing: {' '.join(demo.words)!r}")
            outcome.update(ok=True, message=f"{word!r} in the top {len(words)}: {word in words}")
            root.after(300, root.destroy)

        root.after(200, wait_for, lambda: demo.pipeline is not None or "could not" in demo.status.cget("text"),
                   after_load, "the models")

    if self_test:
        def closed():
            outcome.update(ok=False, message=outcome["message"] or "the window was closed before the self-test finished")
            root.destroy()

        root.protocol("WM_DELETE_WINDOW", closed)

    root.mainloop()

    if self_test:
        if not outcome["ok"]:
            outcome["message"] = outcome["message"] or "the window closed before the self-test finished"
            raise SystemExit(f"demo self-test failed: {outcome['message']}")
        print(f"demo self-test passed: {outcome['message']}")

    return outcome
