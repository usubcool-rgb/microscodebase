"""Fusion Microscope Workbench.

A live, scale-aware microscope ruler with a tabbed desktop interface and a
full calibration editor. The original OpenCV command-line workflow is kept,
while the default launch now opens a modern Tkinter application.

Requirements: opencv-python, numpy and Tkinter (included with most Python
installations on Windows). Pillow is optional and used only to speed up
image-to-widget conversion when it is available.
"""

import argparse
import copy
import json
import math
import os
import shutil
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    import cv2
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "Fusion Microscope Workbench needs OpenCV and NumPy.\n"
        "Install them with: pip install opencv-python numpy\n"
        f"Missing module: {exc.name}"
    ) from exc

try:  # Pillow is optional; the Tk PhotoImage PNG fallback works without it.
    from PIL import Image as PILImage
    from PIL import ImageTk
except Exception:  # pragma: no cover - depends on the local Python install
    PILImage = None
    ImageTk = None


DEFAULT_CAL_FILE = "calibrations.json"
DEFAULT_CAL_DIR = "calibration_images"

DEFAULT_DATA = {
    "active_objective": "10x",
    "objectives": {
        "4x": {
            "magnification": 4,
            "image_path": os.path.join(DEFAULT_CAL_DIR, "calib_4x.png"),
            "um_per_px": 1.38889,
            "nm_per_px": 1388.89,
            "resolution_um": 8.769,
            "resolution_nm": 8769.2,
            "target_label": "USAF 1951 G5-E6",
        },
        "10x": {
            "magnification": 10,
            "image_path": os.path.join(DEFAULT_CAL_DIR, "calib_10x.png"),
            "um_per_px": 0.60096,
            "nm_per_px": 600.96,
            "resolution_um": 2.762,
            "resolution_nm": 2762.1,
            "target_label": "USAF 1951 G7-E4",
        },
        "40x": {
            "magnification": 40,
            "image_path": os.path.join(DEFAULT_CAL_DIR, "calib_40x.png"),
            "um_per_px": 7.10227,
            "nm_per_px": 7102.27,
            "resolution_um": 2.192,
            "resolution_nm": 2192.3,
            "target_label": "USAF 1951 G7-E6",
        },
        "100x": {
            "magnification": 100,
            "image_path": os.path.join(DEFAULT_CAL_DIR, "calib_100x.png"),
            "um_per_px": 0.05769,
            "nm_per_px": 57.69,
            "resolution_um": 2.192,
            "resolution_nm": 2192.3,
            "target_label": "USAF 1951 G7-E6",
        },
    },
}

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------

C = {
    "bg": "#08101E",
    "panel": "#0C1729",
    "card": "#111E33",
    "card_alt": "#182A45",
    "input": "#0B1628",
    "border": "#223753",
    "border_soft": "#192B44",
    "text": "#EAF2FC",
    "muted": "#91A7C4",
    "subtle": "#647D9D",
    "accent": "#32D6C5",
    "accent_hover": "#5EE8DA",
    "accent_dark": "#0F4C4A",
    "accent_soft": "#10343C",
    "accent_text": "#052321",
    "blue": "#64B2FF",
    "amber": "#F5BC52",
    "purple": "#B79AFF",
    "green": "#5DE3A4",
    "danger": "#FF7180",
    "danger_bg": "#3E1D2B",
    "danger_hover": "#542735",
}

UI_FONT = "Segoe UI"
MONO_FONT = "Consolas"

# OpenCV works in BGR.
BGR_ACCENT = (197, 214, 50)
BGR_AMBER = (82, 188, 245)
BGR_GREEN = (164, 227, 93)
BGR_TEXT = (252, 242, 234)
BGR_MUTED = (196, 168, 146)
BGR_HUD_BG = (33, 16, 9)


# ---------------------------------------------------------------------------
# Measurement / calibration model
# ---------------------------------------------------------------------------


class LineRulerState:
    def __init__(self):
        self.drawing = False
        self.p1: tuple[int, int] | None = None
        self.p2: tuple[int, int] | None = None

    def clear(self):
        self.drawing = False
        self.p1 = None
        self.p2 = None

    def length_px(self) -> float | None:
        if self.p1 is None or self.p2 is None:
            return None
        return math.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1])


def on_mouse(event, x, y, flags, param):
    """Original OpenCV mouse callback, retained for API compatibility."""
    state: LineRulerState = param
    if event == cv2.EVENT_LBUTTONDOWN:
        state.drawing = True
        state.p1 = (x, y)
        state.p2 = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and state.drawing:
        state.p2 = (x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        state.drawing = False
        if state.p1 is not None:
            state.p2 = (x, y)


def calibration_base_dir(cal_file: str) -> str:
    """Directory that relative calibration image paths are resolved against."""
    return os.path.dirname(os.path.abspath(cal_file))


def resolve_calibration_path(cal_file: str, path: str) -> str:
    if not path:
        return ""
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(calibration_base_dir(cal_file), path))


def load_calibrations(path: str) -> dict:
    if not os.path.exists(path):
        save_calibrations(path, DEFAULT_DATA)
        return copy.deepcopy(DEFAULT_DATA)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data.get("objectives"), dict) or not data["objectives"]:
        return copy.deepcopy(DEFAULT_DATA)
    return data


def save_calibrations(path: str, data: dict) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{os.path.abspath(path)}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        os.replace(tmp_path, os.path.abspath(path))
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _normalise_objectives(cal: dict) -> None:
    """Fill in missing optional keys so the UI always has usable values."""
    objectives = cal.get("objectives")
    if not isinstance(objectives, dict) or not objectives:
        raise ValueError("The calibration file does not contain any objectives.")
    for key, entry in list(objectives.items()):
        if not isinstance(entry, dict):
            entry = {}
            objectives[key] = entry
        entry.setdefault("magnification", key)
        try:
            um = float(entry.get("um_per_px"))
            if not math.isfinite(um) or um <= 0:
                raise ValueError
        except (TypeError, ValueError):
            entry["um_per_px"] = 1.0
        try:
            res = float(entry.get("resolution_um"))
            if not math.isfinite(res) or res <= 0:
                raise ValueError
        except (TypeError, ValueError):
            entry["resolution_um"] = 1.0
        entry.setdefault("nm_per_px", round(float(entry["um_per_px"]) * 1000.0, 2))
        entry.setdefault("resolution_nm", round(float(entry["resolution_um"]) * 1000.0, 1))
        entry.setdefault("target_label", "Calibration reference")
        entry.setdefault("image_path", os.path.join(DEFAULT_CAL_DIR, f"calib_{key}.png"))


def fast_edge_estimate(gray: np.ndarray, um_px: float, step: int = 2):
    """Fast vectorized feature FWHM estimate on a central crop."""
    h, w = gray.shape
    crop = gray[h // 4 : (3 * h) // 4 : step, w // 4 : (3 * w) // 4 : step]
    if crop.size == 0:
        return None
    prof = crop.mean(axis=1).astype(np.float32)
    bg = float(np.percentile(prof, 85))
    dark = float(np.min(prof))
    contrast = bg - dark
    if contrast < 12.0:
        return None

    half = 0.5 * (bg + dark)
    inside = np.flatnonzero(prof < half)
    if inside.size < 2:
        return None

    fwhm_px = float((inside[-1] - inside[0] + 1) * step)
    return {
        "fwhm_px": fwhm_px,
        "fwhm_um": fwhm_px * um_px,
        "fwhm_nm": fwhm_px * um_px * 1000.0,
        "contrast": contrast,
    }


# ---------------------------------------------------------------------------
# OpenCV HUD rendering
# ---------------------------------------------------------------------------


def _overlay_rect(frame, x1, y1, x2, y2, color, alpha):
    fh, fw = frame.shape[:2]
    x1 = max(0, min(fw, int(x1)))
    y1 = max(0, min(fh, int(y1)))
    x2 = max(0, min(fw, int(x2)))
    y2 = max(0, min(fh, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)


def _draw_chip(
    frame,
    x,
    y,
    text,
    fg,
    bg=BGR_HUD_BG,
    border=None,
    font_scale=0.56,
    thickness=1,
    pad_x=12,
    pad_y=8,
    anchor="nw",
):
    """Draw a compact translucent HUD chip and return its bounds."""
    (tw, th), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    bw = tw + pad_x * 2
    bh = th + baseline + pad_y * 2
    fh, fw = frame.shape[:2]
    if anchor in ("ne", "se"):
        x -= bw
    elif anchor == "center":
        x -= bw // 2
    if anchor in ("sw", "se"):
        y -= bh
    elif anchor == "center":
        y -= bh // 2
    x = int(max(6, min(x, fw - bw - 6)))
    y = int(max(6, min(y, fh - bh - 6)))
    x2 = min(fw - 1, x + bw)
    y2 = min(fh - 1, y + bh)
    _overlay_rect(frame, x, y, x2 + 1, y2 + 1, bg, 0.80)
    if border is not None:
        cv2.rectangle(frame, (x, y), (x2, y2), border, 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        text,
        (x + pad_x, y + pad_y + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        fg,
        thickness,
        cv2.LINE_AA,
    )
    return x, y, x2, y2


def draw_ruler_and_hud(
    frame: np.ndarray,
    obj_key: str,
    obj: dict,
    ruler: LineRulerState,
    edge: dict | None,
    fps: float,
) -> np.ndarray:
    """Return a copy of *frame* with a modern, corner-anchored HUD and ruler."""
    out = frame.copy()
    h, w = out.shape[:2]
    um_px = float(obj["um_per_px"])
    fov_w_um = w * um_px
    fov_h_um = h * um_px

    # Ruler line with a dark outline so it stays readable on bright samples.
    line_px = ruler.length_px()
    if ruler.p1 is not None and ruler.p2 is not None and line_px is not None:
        p1 = (
            int(max(0, min(w - 1, ruler.p1[0]))),
            int(max(0, min(h - 1, ruler.p1[1]))),
        )
        p2 = (
            int(max(0, min(w - 1, ruler.p2[0]))),
            int(max(0, min(h - 1, ruler.p2[1]))),
        )
        cv2.line(out, p1, p2, (8, 4, 3), 7, cv2.LINE_AA)
        cv2.line(out, p1, p2, BGR_ACCENT, 2, cv2.LINE_AA)
        cv2.circle(out, p1, 7, (8, 4, 3), -1, cv2.LINE_AA)
        cv2.circle(out, p1, 4, BGR_ACCENT, -1, cv2.LINE_AA)
        cv2.circle(out, p2, 7, (8, 4, 3), -1, cv2.LINE_AA)
        cv2.circle(out, p2, 4, BGR_AMBER, -1, cv2.LINE_AA)

        if line_px >= 2.0:
            line_um = line_px * um_px
            line_nm = line_um * 1000.0
            label = f"{line_um:.3f} um  |  {line_nm:.0f} nm  |  {line_px:.1f} px"
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 1
            )
            mid_x = (p1[0] + p2[0]) // 2
            mid_y = (p1[1] + p2[1]) // 2
            box_w = tw + 24
            box_h = th + 16
            chip_x = mid_x - box_w // 2
            chip_y = mid_y - box_h - 16 if mid_y > 112 else mid_y + 22
            _draw_chip(
                out,
                chip_x,
                chip_y,
                label,
                BGR_ACCENT,
                border=BGR_ACCENT,
                font_scale=0.56,
                thickness=1,
            )

    # Top-left: objective + pixel scale, with a smaller field-of-view chip.
    obj_text = f"{obj_key}  |  {um_px:.4f} um/px"
    _, _, _, chip_bottom = _draw_chip(
        out,
        14,
        14,
        obj_text,
        BGR_TEXT,
        border=BGR_ACCENT,
        font_scale=0.60,
        pad_x=14,
        pad_y=9,
    )
    fov_text = f"FOV  {fov_w_um:.1f} x {fov_h_um:.1f} um"
    _draw_chip(
        out,
        14,
        chip_bottom + 8,
        fov_text,
        BGR_MUTED,
        border=None,
        font_scale=0.48,
        pad_x=11,
        pad_y=6,
    )

    # Top-right: live frame-rate badge.
    fps_color = BGR_GREEN if fps > 0 else BGR_AMBER
    fps_text = f"LIVE  {fps:.1f} FPS" if fps > 0 else "LIVE  -- FPS"
    _draw_chip(
        out,
        w - 14,
        14,
        fps_text,
        fps_color,
        border=fps_color,
        font_scale=0.56,
        pad_x=12,
        pad_y=8,
        anchor="ne",
    )

    # Bottom-left: concise shortcut reminder.
    hint = "Drag to measure   |   [1-4] Objective   [C] Clear   [S] Capture"
    _draw_chip(
        out,
        14,
        h - 14,
        hint,
        BGR_MUTED,
        border=None,
        font_scale=0.46,
        pad_x=11,
        pad_y=6,
        anchor="sw",
    )

    # Bottom-right: center-crop FWHM readout.
    if edge is not None:
        edge_text = (
            f"Center FWHM  {edge['fwhm_um']:.2f} um  |  {edge['fwhm_px']:.1f} px"
        )
        _draw_chip(
            out,
            w - 14,
            h - 14,
            edge_text,
            BGR_GREEN,
            border=BGR_GREEN,
            font_scale=0.48,
            pad_x=11,
            pad_y=6,
            anchor="se",
        )
    return out


# ---------------------------------------------------------------------------
# Camera capture worker
# ---------------------------------------------------------------------------


class CameraStream:
    """Background OpenCV capture thread that always exposes the newest frame."""

    def __init__(self, camera: int, width: int, height: int, fps: int):
        self.camera = camera
        self.requested_width = width
        self.requested_height = height
        self.requested_fps = fps
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._capture = None
        self._frame = None
        self._frame_id = 0
        self._fps = 0.0
        self._error: str | None = None
        self._width = width
        self._height = height
        self._last_frame_time: float | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="fusion-camera-stream", daemon=True
        )
        self._thread.start()

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._error = message

    def _run(self) -> None:
        cap = None
        try:
            cap = self._open_capture()
            with self._lock:
                self._capture = cap
            failures = 0
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= 60:
                        self._set_error(
                            "The camera stopped returning frames. Reconnect it and press Retry."
                        )
                        break
                    time.sleep(0.02)
                    continue

                failures = 0
                now = time.perf_counter()
                with self._lock:
                    if self._last_frame_time is not None:
                        dt = max(now - self._last_frame_time, 1e-6)
                        instant = 1.0 / dt
                        if self._fps == 0.0:
                            self._fps = instant
                        else:
                            self._fps = 0.85 * self._fps + 0.15 * instant
                    self._last_frame_time = now
                    self._frame = frame
                    self._frame_id += 1
                    self._width = int(frame.shape[1])
                    self._height = int(frame.shape[0])
            if not self._stop_event.is_set():
                with self._lock:
                    if self._error is None:
                        self._error = "The camera stream ended unexpectedly."
        except Exception as exc:  # camera/backend errors are shown in the UI
            self._set_error(str(exc) or exc.__class__.__name__)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            with self._lock:
                self._capture = None

    def _open_capture(self):
        if os.name == "nt":
            cap = cv2.VideoCapture(self.camera, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.camera)
        else:
            cap = cv2.VideoCapture(self.camera)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open camera {self.camera}.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_height)
        cap.set(cv2.CAP_PROP_FPS, self.requested_fps)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "frame": self._frame,
                "frame_id": self._frame_id,
                "fps": self._fps,
                "error": self._error,
                "width": self._width,
                "height": self._height,
            }

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            cap = self._capture
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if (
            self._thread is not None
            and self._thread.is_alive()
            and self._thread is not threading.current_thread()
        ):
            self._thread.join(timeout=1.0)


# ---------------------------------------------------------------------------
# Image / formatting helpers
# ---------------------------------------------------------------------------


def _bgr_to_photo(bgr: np.ndarray, master: tk.Misc):
    """Convert a BGR OpenCV image into a Tk-compatible PhotoImage."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if PILImage is not None and ImageTk is not None:
        return ImageTk.PhotoImage(PILImage.fromarray(rgb), master=master)
    # Tk 8.6 reads binary PPM (P6) directly and much faster than PNG encoding.
    rgb = np.ascontiguousarray(rgb)
    height, width = rgb.shape[:2]
    try:
        ppm = f"P6\n{width} {height}\n255\n".encode("ascii") + rgb.tobytes()
        return tk.PhotoImage(master=master, data=ppm)
    except tk.TclError:
        ok, buffer = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError("Could not encode the camera frame for display.")
        return tk.PhotoImage(master=master, data=buffer.tobytes())


def _read_image(path: str):
    """Read an image even when its path contains non-ASCII characters."""
    if not os.path.isfile(path):
        return None
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _write_image(path: str, frame: np.ndarray) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    ext = os.path.splitext(path)[1].lower() or ".png"
    ok, buffer = cv2.imencode(ext, frame)
    if not ok:
        raise OSError(f"OpenCV could not encode a {ext} image.")
    buffer.tofile(path)


def _format_input_number(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.8f}".rstrip("0").rstrip(".")


def _safe_filename(value: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in value)
    return cleaned.strip("._") or "objective"


def _physical_values(um: float) -> tuple[str, str]:
    """Return (primary value with unit, alternate unit string)."""
    if um < 1.0:
        return f"{um * 1000.0:.1f} nm", f"{um:.4f} µm"
    return f"{um:.3f} µm", f"{um * 1000.0:,.0f} nm"


def _button_palette(kind: str):
    palettes = {
        "primary": (C["accent"], C["accent_hover"], C["accent_text"]),
        "secondary": (C["card_alt"], "#223B5C", C["text"]),
        "accent_soft": (C["accent_soft"], "#174650", C["accent"]),
        "danger": (C["danger_bg"], C["danger_hover"], "#FFD8DD"),
    }
    return palettes.get(kind, palettes["secondary"])


def make_button(parent, text, command, kind="secondary", **kwargs):
    bg, hover, fg = _button_palette(kind)
    pad_x = kwargs.pop("padx", 14)
    pad_y = kwargs.pop("pady", 8)
    btn = tk.Button(
        parent,
        text=text,
        command=command,
        bg=bg,
        fg=fg,
        activebackground=hover,
        activeforeground=fg,
        disabledforeground=C["subtle"],
        relief="flat",
        bd=0,
        highlightthickness=0,
        cursor="hand2",
        font=(UI_FONT, 10, "bold"),
        padx=pad_x,
        pady=pad_y,
        takefocus=0,
        **kwargs,
    )
    btn._base_bg = bg
    btn._hover_bg = hover
    btn._base_fg = fg

    def _enter(_event, b=btn):
        if str(b["state"]) != "disabled":
            b.configure(bg=b._hover_bg)

    def _leave(_event, b=btn):
        if str(b["state"]) != "disabled":
            b.configure(bg=b._base_bg)

    btn.bind("<Enter>", _enter)
    btn.bind("<Leave>", _leave)
    return btn


def _set_button_enabled(btn: tk.Button, enabled: bool) -> None:
    if enabled:
        btn.configure(
            state="normal",
            bg=btn._base_bg,
            fg=btn._base_fg,
            cursor="hand2",
        )
    else:
        btn.configure(
            state="disabled",
            bg=C["input"],
            fg=C["subtle"],
            cursor="arrow",
        )


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------


class MicroscopeApp:
    def __init__(self, root: tk.Tk, args, cal: dict):
        self.root = root
        self.args = args
        self.cal_file = args.cal_file
        self.cal = cal
        _normalise_objectives(self.cal)
        self.objectives: dict = self.cal["objectives"]

        requested_active = args.objective
        if requested_active not in self.objectives:
            requested_active = self.cal.get("active_objective")
        if requested_active not in self.objectives:
            requested_active = next(iter(self.objectives))
        self.active_key = requested_active

        self.ruler = LineRulerState()
        self.raw_frame = None
        self.cached_edge = None
        self.stream_width: int | None = None
        self.stream_height: int | None = None
        self._current_fps = 0.0
        self._frame_counter = 0
        self._last_stream_frame_id = -1
        self._error_shown: str | None = None
        self._canvas_map: dict | None = None
        self._video_photo = None
        self._preview_photo = None
        self._overlay_visible = False
        self._closing = False
        self._poll_id = None
        self._status_after_id = None
        self._resize_after_id = None
        self._preview_after_id = None
        self._syncing_tree = False
        self._loading_form = False
        self._tree_iids: dict[str, str] = {}
        self._new_tree_iid = "__new_profile__"

        self.current_tab = "live"
        self.cal_mode = "edit"
        self.selected_key: str | None = self.active_key
        self.status_default = (
            f"Ready  ·  {len(self.objectives)} objective profiles loaded"
        )

        self._build_variables()
        self._configure_window()
        self._setup_styles()
        self._build_ui()
        self._bind_keys()

        self._refresh_objective_tree(select=self.active_key)
        self._update_metrics()
        self._update_measurement_readouts()
        self._show_tab("live")
        self._start_camera()

    # ------------------------------------------------------------------ setup

    def _build_variables(self):
        self.objective_var = tk.StringVar(value=self.active_key)
        self.cal_vars = {
            "id": tk.StringVar(),
            "magnification": tk.StringVar(),
            "um_per_px": tk.StringVar(),
            "resolution_um": tk.StringVar(),
            "target_label": tk.StringVar(),
            "image_path": tk.StringVar(),
        }
        for var in self.cal_vars.values():
            var.trace_add("write", self._on_cal_form_changed)

    def _configure_window(self):
        self.root.title("Fusion Microscope Workbench")
        self.root.configure(bg=C["bg"])
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        width = min(1440, max(1080, sw - 80))
        height = min(900, max(700, sh - 110))
        x = max(20, (sw - width) // 2)
        y = max(20, (sh - height) // 2 - 10)
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        self.root.minsize(min(1180, width), min(700, height))

    def _setup_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Fusion.TCombobox",
            fieldbackground=C["input"],
            background=C["input"],
            foreground=C["text"],
            arrowcolor=C["accent"],
            bordercolor=C["border"],
            lightcolor=C["border"],
            darkcolor=C["border"],
            padding=7,
            font=(UI_FONT, 11),
        )
        style.map(
            "Fusion.TCombobox",
            fieldbackground=[("readonly", C["input"])],
            foreground=[("readonly", C["text"])],
            selectbackground=[("readonly", C["input"])],
            selectforeground=[("readonly", C["text"])],
            bordercolor=[("focus", C["accent"])],
            arrowcolor=[("active", C["accent_hover"])],
        )
        self.root.option_add("*TCombobox*Listbox.background", C["input"])
        self.root.option_add("*TCombobox*Listbox.foreground", C["text"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", C["accent_dark"])
        self.root.option_add("*TCombobox*Listbox.selectForeground", C["text"])
        self.root.option_add("*TCombobox*Listbox.font", (UI_FONT, 10))

        style.configure(
            "Fusion.Treeview",
            background=C["input"],
            fieldbackground=C["input"],
            foreground=C["text"],
            font=(UI_FONT, 10),
            rowheight=42,
            borderwidth=0,
            relief="flat",
        )
        style.map(
            "Fusion.Treeview",
            background=[("selected", C["accent_dark"])],
            foreground=[("selected", C["text"])],
        )
        style.configure(
            "Fusion.Treeview.Heading",
            background=C["panel"],
            foreground=C["muted"],
            font=(UI_FONT, 8, "bold"),
            relief="flat",
            padding=(10, 9),
            borderwidth=0,
        )
        style.map(
            "Fusion.Treeview.Heading",
            background=[("active", C["card_alt"])],
            foreground=[("active", C["text"])],
        )
        style.configure(
            "Fusion.Vertical.TScrollbar",
            background=C["card_alt"],
            troughcolor=C["input"],
            bordercolor=C["input"],
            arrowcolor=C["muted"],
            lightcolor=C["card_alt"],
            darkcolor=C["card_alt"],
            relief="flat",
        )
        style.map(
            "Fusion.Vertical.TScrollbar",
            background=[("disabled", C["card_alt"]), ("active", C["border"])],
            arrowcolor=[("disabled", C["subtle"]), ("active", C["text"])],
            troughcolor=[("disabled", C["input"])],
            bordercolor=[("disabled", C["input"])],
            lightcolor=[("disabled", C["card_alt"])],
            darkcolor=[("disabled", C["card_alt"])],
        )

    def _build_ui(self):
        self._build_header()
        self._build_status_bar()

        self.content = tk.Frame(self.root, bg=C["bg"])
        self.content.pack(fill="both", expand=True)
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)

        self.live_tab = tk.Frame(self.content, bg=C["bg"])
        self.cal_tab = tk.Frame(self.content, bg=C["bg"])
        self.live_tab.grid(row=0, column=0, sticky="nsew")
        self.cal_tab.grid(row=0, column=0, sticky="nsew")

        self._build_live_tab(self.live_tab)
        self._build_calibration_tab(self.cal_tab)

    def _build_header(self):
        header = tk.Frame(self.root, bg=C["panel"], height=76)
        header.pack(side="top", fill="x")
        header.pack_propagate(False)

        brand = tk.Frame(header, bg=C["panel"])
        brand.pack(side="left", padx=(24, 42), pady=12)
        logo = tk.Label(
            brand,
            text="F",
            bg=C["accent"],
            fg=C["accent_text"],
            font=(UI_FONT, 20, "bold"),
            padx=11,
            pady=3,
        )
        logo.pack(side="left")
        title_stack = tk.Frame(brand, bg=C["panel"])
        title_stack.pack(side="left", padx=(12, 0))
        tk.Label(
            title_stack,
            text="Fusion",
            bg=C["panel"],
            fg=C["text"],
            font=(UI_FONT, 17, "bold"),
        ).pack(anchor="w", pady=(1, 0))
        tk.Label(
            title_stack,
            text="MICROSCOPE WORKBENCH",
            bg=C["panel"],
            fg=C["muted"],
            font=(UI_FONT, 7, "bold"),
        ).pack(anchor="w")

        self.tab_buttons = {}
        self.tab_underlines = {}
        tabs = tk.Frame(header, bg=C["panel"])
        tabs.pack(side="left", fill="y")
        for key, label in (("live", "Live microscope"), ("calibration", "Calibration")):
            wrap = tk.Frame(tabs, bg=C["panel"])
            wrap.pack(side="left", padx=(0, 6), anchor="s")
            btn = tk.Button(
                wrap,
                text=label,
                command=lambda k=key: self._show_tab(k),
                bg=C["panel"],
                fg=C["muted"],
                activebackground=C["card_alt"],
                activeforeground=C["text"],
                relief="flat",
                bd=0,
                highlightthickness=0,
                font=(UI_FONT, 10, "bold"),
                padx=19,
                pady=10,
                cursor="hand2",
                takefocus=0,
            )
            btn.pack()
            underline = tk.Frame(wrap, bg=C["panel"], height=3)
            underline.pack(fill="x")
            self.tab_buttons[key] = btn
            self.tab_underlines[key] = underline
            btn.bind(
                "<Enter>",
                lambda _e, k=key: self.tab_buttons[k].configure(
                    bg=C["card_alt"] if self.current_tab != k else C["card_alt"]
                ),
            )
            btn.bind(
                "<Leave>",
                lambda _e, k=key: self.tab_buttons[k].configure(
                    bg=C["card_alt"] if self.current_tab == k else C["panel"]
                ),
            )

        pill = tk.Frame(
            header,
            bg=C["card"],
            highlightbackground=C["border"],
            highlightthickness=1,
        )
        pill.pack(side="right", padx=24)
        self.conn_dot = tk.Label(
            pill,
            text="●",
            bg=C["card"],
            fg=C["amber"],
            font=(UI_FONT, 10),
        )
        self.conn_dot.pack(side="left", padx=(12, 4), pady=7)
        self.conn_label = tk.Label(
            pill,
            text="CONNECTING",
            bg=C["card"],
            fg=C["text"],
            font=(UI_FONT, 8, "bold"),
        )
        self.conn_label.pack(side="left", padx=(0, 12), pady=7)

        tk.Frame(self.root, bg=C["border"], height=1).pack(side="top", fill="x")

    def _build_status_bar(self):
        bar = tk.Frame(self.root, bg=C["panel"], height=32)
        bar.pack(side="bottom", fill="x")
        bar.pack_propagate(False)
        tk.Frame(bar, bg=C["border"], height=1).pack(side="top", fill="x")
        self.status_label = tk.Label(
            bar,
            text=self.status_default,
            bg=C["panel"],
            fg=C["muted"],
            font=(UI_FONT, 9),
            anchor="w",
        )
        self.status_label.pack(side="left", padx=(24, 8), pady=(5, 0))
        cal_name = os.path.basename(os.path.abspath(self.cal_file))
        self.status_file_label = tk.Label(
            bar,
            text=f"Calibration file  ·  {cal_name}",
            bg=C["panel"],
            fg=C["subtle"],
            font=(UI_FONT, 9),
            anchor="e",
        )
        self.status_file_label.pack(side="right", padx=(8, 24), pady=(5, 0))

    # -------------------------------------------------------------- live tab

    def _build_live_tab(self, tab):
        tab.grid_rowconfigure(0, weight=0)
        tab.grid_rowconfigure(1, weight=1)
        tab.grid_columnconfigure(0, weight=1)

        metrics = tk.Frame(tab, bg=C["bg"])
        metrics.grid(row=0, column=0, sticky="ew", padx=22, pady=(18, 0))
        for col in range(5):
            metrics.grid_columnconfigure(col, weight=1, uniform="metric")

        specs = [
            ("objective", "OBJECTIVE", C["accent"]),
            ("pixel", "PIXEL SIZE", C["blue"]),
            ("fov", "FIELD OF VIEW", C["amber"]),
            ("resolution", "RESOLUTION", C["purple"]),
            ("fps", "FRAME RATE", C["green"]),
        ]
        self.metric_labels = {}
        for col, (key, title, accent) in enumerate(specs):
            card = tk.Frame(
                metrics,
                bg=C["card"],
                highlightbackground=C["border"],
                highlightthickness=1,
            )
            card.grid(
                row=0,
                column=col,
                sticky="nsew",
                padx=(0 if col == 0 else 8, 0),
            )
            tk.Frame(card, bg=accent, height=3).pack(fill="x")
            inner = tk.Frame(card, bg=C["card"])
            inner.pack(fill="both", expand=True, padx=16, pady=(9, 11))
            tk.Label(
                inner,
                text=title,
                bg=C["card"],
                fg=C["muted"],
                font=(UI_FONT, 8, "bold"),
                anchor="w",
            ).pack(fill="x")
            value = tk.Label(
                inner,
                text="—",
                bg=C["card"],
                fg=C["text"],
                font=(UI_FONT, 17 if key == "fov" else 18, "bold"),
                anchor="w",
            )
            value.pack(fill="x", pady=(4, 1))
            sub = tk.Label(
                inner,
                text="",
                bg=C["card"],
                fg=C["muted"],
                font=(UI_FONT, 9),
                anchor="w",
                justify="left",
                wraplength=205,
            )
            sub.pack(fill="x")
            self.metric_labels[key] = {"value": value, "sub": sub}

        main = tk.Frame(tab, bg=C["bg"])
        main.grid(row=1, column=0, sticky="nsew", padx=22, pady=(14, 16))
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=1)
        main.grid_columnconfigure(1, minsize=332, weight=0)
        self.live_main = main
        main.bind("<Configure>", self._on_live_main_configure)

        video_card = tk.Frame(
            main,
            bg=C["card"],
            highlightbackground=C["border"],
            highlightthickness=1,
        )
        video_card.grid(row=0, column=0, sticky="nsew")

        video_header = tk.Frame(video_card, bg=C["card"])
        video_header.pack(fill="x", padx=18, pady=(12, 10))
        vh_left = tk.Frame(video_header, bg=C["card"])
        vh_left.pack(side="left", fill="x", expand=True)
        tk.Label(
            vh_left,
            text="Live field of view",
            bg=C["card"],
            fg=C["text"],
            font=(UI_FONT, 12, "bold"),
            anchor="w",
        ).pack(anchor="w")
        self.video_subtitle = tk.Label(
            vh_left,
            text="",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 9),
            anchor="w",
        )
        self.video_subtitle.pack(anchor="w", pady=(2, 0))
        self.video_hint = tk.Label(
            video_header,
            text="Click & drag to measure",
            bg=C["card"],
            fg=C["accent"],
            font=(UI_FONT, 9, "bold"),
        )
        self.video_hint.pack(side="right", padx=(10, 0))
        tk.Frame(video_card, bg=C["border_soft"], height=1).pack(fill="x")

        self.video_stage = tk.Frame(video_card, bg="#040A13")
        self.video_stage.pack(fill="both", expand=True)
        self.video_canvas = tk.Canvas(
            self.video_stage,
            bg="#040A13",
            highlightthickness=0,
            bd=0,
            cursor="crosshair",
        )
        self.video_canvas.pack(fill="both", expand=True)
        self.video_canvas.bind("<Configure>", self._on_canvas_configure)
        self.video_canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.video_canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.video_canvas.bind("<ButtonRelease-1>", self._on_canvas_release)

        # Camera placeholder/error overlay.
        self.video_overlay = tk.Frame(
            self.video_stage,
            bg="#0E1C30",
            highlightbackground=C["border"],
            highlightthickness=1,
        )
        self.overlay_icon = tk.Label(
            self.video_overlay,
            text="●",
            bg="#0E1C30",
            fg=C["amber"],
            font=(UI_FONT, 23),
        )
        self.overlay_icon.pack(pady=(18, 2))
        self.overlay_title = tk.Label(
            self.video_overlay,
            text="Starting camera…",
            bg="#0E1C30",
            fg=C["text"],
            font=(UI_FONT, 15, "bold"),
        )
        self.overlay_title.pack(padx=30)
        self.overlay_detail = tk.Label(
            self.video_overlay,
            text="",
            bg="#0E1C30",
            fg=C["muted"],
            font=(UI_FONT, 9),
            justify="center",
            wraplength=450,
        )
        self.overlay_detail.pack(padx=30, pady=(7, 14))
        self.overlay_buttons = tk.Frame(self.video_overlay, bg="#0E1C30")
        self.overlay_buttons.pack(padx=24, pady=(0, 18))
        self.overlay_retry_btn = make_button(
            self.overlay_buttons,
            "Retry camera",
            self._retry_camera,
            kind="primary",
        )
        self.overlay_cal_btn = make_button(
            self.overlay_buttons,
            "Open calibration",
            lambda: self._show_tab("calibration"),
            kind="secondary",
        )
        self._overlay_visible = True
        self.video_overlay.place(relx=0.5, rely=0.5, anchor="center")

        video_footer = tk.Frame(video_card, bg=C["card"])
        video_footer.pack(fill="x", padx=18, pady=(8, 10))
        self.video_ruler_caption = tk.Label(
            video_footer,
            text="Line  ·  —",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 9),
            anchor="w",
        )
        self.video_ruler_caption.pack(side="left")
        self.video_fwhm_caption = tk.Label(
            video_footer,
            text="Center FWHM  ·  —",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 9),
            anchor="e",
        )
        self.video_fwhm_caption.pack(side="right")

        rail = tk.Frame(main, bg=C["bg"])
        rail.grid(row=0, column=1, sticky="ns", padx=(16, 0))
        self._build_measurement_card(rail)
        self._build_shortcuts_card(rail)

    def _build_measurement_card(self, parent):
        card = tk.Frame(
            parent,
            bg=C["card"],
            highlightbackground=C["border"],
            highlightthickness=1,
        )
        card.pack(fill="x")
        inner = tk.Frame(card, bg=C["card"])
        inner.pack(fill="x", padx=18, pady=(11, 12))

        tk.Label(
            inner,
            text="Control deck",
            bg=C["card"],
            fg=C["text"],
            font=(UI_FONT, 12, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            inner,
            text="Scale-aware measurements and capture.",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 9),
            anchor="w",
        ).pack(fill="x", pady=(2, 9))

        tk.Label(
            inner,
            text="ACTIVE OBJECTIVE",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 8, "bold"),
            anchor="w",
        ).pack(fill="x")
        self.objective_combo = ttk.Combobox(
            inner,
            textvariable=self.objective_var,
            values=list(self.objectives.keys()),
            state="readonly",
            style="Fusion.TCombobox",
            font=(UI_FONT, 11, "bold"),
        )
        self.objective_combo.pack(fill="x", pady=(5, 5), ipady=2)
        self.objective_combo.bind("<<ComboboxSelected>>", self._on_objective_combo)
        self.active_target_label = tk.Label(
            inner,
            text="",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 9),
            anchor="w",
        )
        self.active_target_label.pack(fill="x")

        button_row = tk.Frame(inner, bg=C["card"])
        button_row.pack(fill="x", pady=(9, 0))
        button_row.grid_columnconfigure(0, weight=1, uniform="control_buttons")
        button_row.grid_columnconfigure(1, weight=1, uniform="control_buttons")
        self.capture_button = make_button(
            button_row,
            "Capture frame",
            self._capture_live_reference,
            kind="primary",
            pady=6,
        )
        self.capture_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.clear_button = make_button(
            button_row,
            "Clear line",
            self.clear_measurement,
            kind="secondary",
            pady=6,
        )
        self.clear_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        tk.Frame(inner, bg=C["border_soft"], height=1).pack(fill="x", pady=(10, 8))

        tk.Label(
            inner,
            text="LINE DISTANCE",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 8, "bold"),
            anchor="w",
        ).pack(fill="x")
        self.line_value_label = tk.Label(
            inner,
            text="—",
            bg=C["card"],
            fg=C["accent"],
            font=(UI_FONT, 18, "bold"),
            anchor="w",
        )
        self.line_value_label.pack(fill="x", pady=(1, 0))
        self.line_sub_label = tk.Label(
            inner,
            text="Drag on the live image to measure",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 9),
            anchor="w",
        )
        self.line_sub_label.pack(fill="x")

        tk.Frame(inner, bg=C["border_soft"], height=1).pack(fill="x", pady=(7, 7))

        tk.Label(
            inner,
            text="CENTER FWHM",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 8, "bold"),
            anchor="w",
        ).pack(fill="x")
        self.fwhm_value_label = tk.Label(
            inner,
            text="—",
            bg=C["card"],
            fg=C["blue"],
            font=(UI_FONT, 18, "bold"),
            anchor="w",
        )
        self.fwhm_value_label.pack(fill="x", pady=(1, 0))
        self.fwhm_sub_label = tk.Label(
            inner,
            text="Waiting for camera data",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 9),
            anchor="w",
        )
        self.fwhm_sub_label.pack(fill="x")

    def _build_shortcuts_card(self, parent):
        card = tk.Frame(
            parent,
            bg=C["card"],
            highlightbackground=C["border"],
            highlightthickness=1,
        )
        self.shortcuts_card = card
        self._shortcuts_visible = True
        card.pack(fill="x", pady=(11, 0))
        inner = tk.Frame(card, bg=C["card"])
        inner.pack(fill="x", padx=18, pady=(9, 9))
        tk.Label(
            inner,
            text="Keyboard shortcuts",
            bg=C["card"],
            fg=C["text"],
            font=(UI_FONT, 10, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 4))
        shortcuts = [
            ("1 - 4", "Switch objective"),
            ("C", "Clear ruler line"),
            ("S", "Capture reference frame"),
            ("R", "Reload calibrations"),
            ("Q / Esc", "Quit"),
        ]
        for key, description in shortcuts:
            row = tk.Frame(inner, bg=C["card"])
            row.pack(fill="x", pady=1)
            tk.Label(
                row,
                text=key,
                bg=C["input"],
                fg=C["accent"],
                font=(MONO_FONT, 8, "bold"),
                padx=8,
                pady=2,
            ).pack(side="left")
            tk.Label(
                row,
                text=description,
                bg=C["card"],
                fg=C["muted"],
                font=(UI_FONT, 9),
                anchor="w",
            ).pack(side="left", padx=(10, 0))
        tk.Label(
            inner,
            text="Shortcuts pause while you are typing.",
            bg=C["card"],
            fg=C["subtle"],
            font=(UI_FONT, 8),
            anchor="w",
        ).pack(fill="x", pady=(4, 0))

    def _on_live_main_configure(self, event):
        if self._closing or not hasattr(self, "shortcuts_card"):
            return
        should_show = event.height >= 612
        if should_show == self._shortcuts_visible:
            return
        self._shortcuts_visible = should_show
        if should_show:
            self.shortcuts_card.pack(fill="x", pady=(11, 0))
        else:
            self.shortcuts_card.pack_forget()

    # ------------------------------------------------------- calibration tab

    def _make_entry(self, parent, textvariable, **kwargs):
        return tk.Entry(
            parent,
            textvariable=textvariable,
            font=(UI_FONT, 10),
            bg=C["input"],
            fg=C["text"],
            insertbackground=C["text"],
            disabledbackground="#0B1423",
            disabledforeground=C["muted"],
            readonlybackground=C["input"],
            selectbackground=C["accent_dark"],
            selectforeground=C["text"],
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=C["border"],
            highlightcolor=C["accent"],
            **kwargs,
        )

    def _build_calibration_tab(self, parent):
        body = tk.Frame(parent, bg=C["bg"])
        body.pack(fill="both", expand=True, padx=22, pady=(18, 16))
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, minsize=260, weight=0)
        body.grid_columnconfigure(1, minsize=430, weight=5)
        body.grid_columnconfigure(2, minsize=360, weight=6)

        # ----- Left: objective profiles
        left = tk.Frame(
            body,
            bg=C["card"],
            highlightbackground=C["border"],
            highlightthickness=1,
        )
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        left_inner = tk.Frame(left, bg=C["card"])
        left_inner.pack(fill="both", expand=True, padx=18, pady=(16, 16))
        left_inner.grid_columnconfigure(0, weight=1)
        left_inner.grid_rowconfigure(2, weight=1)
        tk.Label(
            left_inner,
            text="Objective profiles",
            bg=C["card"],
            fg=C["text"],
            font=(UI_FONT, 13, "bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="ew")
        tk.Label(
            left_inner,
            text="Select a profile to inspect or edit its calibration.",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 9),
            justify="left",
            anchor="w",
            wraplength=240,
        ).grid(row=1, column=0, sticky="ew", pady=(3, 12))

        tree_wrap = tk.Frame(
            left_inner,
            bg=C["input"],
            highlightbackground=C["border"],
            highlightthickness=1,
        )
        tree_wrap.grid(row=2, column=0, sticky="nsew", pady=(0, 12))
        self.cal_tree = ttk.Treeview(
            tree_wrap,
            columns=("profile", "scale"),
            show="headings",
            selectmode="browse",
            height=8,
            style="Fusion.Treeview",
        )
        self.cal_tree.heading("profile", text="PROFILE", anchor="w")
        self.cal_tree.heading("scale", text="µm / PX", anchor="e")
        self.cal_tree.column("profile", width=125, minwidth=105, anchor="w", stretch=True)
        self.cal_tree.column("scale", width=100, minwidth=85, anchor="e", stretch=True)
        scrollbar = ttk.Scrollbar(
            tree_wrap,
            orient="vertical",
            command=self.cal_tree.yview,
            style="Fusion.Vertical.TScrollbar",
        )
        self.cal_tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.cal_tree.pack(side="left", fill="both", expand=True)
        self.cal_tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        btn_row = tk.Frame(left_inner, bg=C["card"])
        btn_row.grid(row=3, column=0, sticky="ew")
        btn_row.grid_columnconfigure(0, weight=1, uniform="profile_buttons")
        btn_row.grid_columnconfigure(1, weight=1, uniform="profile_buttons")
        self.new_profile_button = make_button(
            btn_row,
            "+ New profile",
            self._start_new_profile,
            kind="secondary",
        )
        self.new_profile_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.delete_profile_button = make_button(
            btn_row,
            "Delete",
            self._delete_selected_profile,
            kind="danger",
        )
        self.delete_profile_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        self.set_active_button = make_button(
            left_inner,
            "Set as live objective",
            self._activate_selected_profile,
            kind="primary",
        )
        self.set_active_button.grid(row=4, column=0, sticky="ew", pady=(10, 0))

        tip = tk.Frame(left_inner, bg=C["input"])
        tip.grid(row=5, column=0, sticky="ew", pady=(14, 0))
        tk.Frame(tip, bg=C["accent"], width=3).pack(side="left", fill="y")
        tk.Label(
            tip,
            text=(
                "Saved values drive the live ruler, field of view and "
                "FWHM readouts instantly."
            ),
            bg=C["input"],
            fg=C["muted"],
            font=(UI_FONT, 8),
            justify="left",
            anchor="w",
            wraplength=225,
        ).pack(side="left", padx=10, pady=9)

        # ----- Middle: calibration editor
        middle = tk.Frame(
            body,
            bg=C["card"],
            highlightbackground=C["border"],
            highlightthickness=1,
        )
        middle.grid(row=0, column=1, sticky="nsew", padx=(0, 14))
        mid = tk.Frame(middle, bg=C["card"])
        mid.pack(fill="both", expand=True, padx=18, pady=(16, 15))

        header_row = tk.Frame(mid, bg=C["card"])
        header_row.pack(fill="x")
        tk.Label(
            header_row,
            text="Calibration details",
            bg=C["card"],
            fg=C["text"],
            font=(UI_FONT, 13, "bold"),
        ).pack(side="left")
        self.cal_badge = tk.Label(
            header_row,
            text="EDITING",
            bg=C["accent_soft"],
            fg=C["accent"],
            font=(UI_FONT, 7, "bold"),
            padx=8,
            pady=3,
        )
        self.cal_badge.pack(side="right")
        self.editor_hint = tk.Label(
            mid,
            text="Edit the scale and resolution used by the live microscope.",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 9),
            anchor="w",
            justify="left",
            wraplength=430,
        )
        self.editor_hint.pack(fill="x", pady=(3, 6))

        form = tk.Frame(mid, bg=C["card"])
        form.pack(fill="x")
        form.grid_columnconfigure(0, weight=1, uniform="cal_field")
        form.grid_columnconfigure(1, weight=1, uniform="cal_field")

        def add_field(label_text, var, row, col, columnspan=1, padx=(0, 0)):
            group = tk.Frame(form, bg=C["card"])
            group.grid(
                row=row,
                column=col,
                columnspan=columnspan,
                sticky="ew",
                padx=padx,
                pady=(7, 0),
            )
            tk.Label(
                group,
                text=label_text,
                bg=C["card"],
                fg=C["muted"],
                font=(UI_FONT, 8, "bold"),
                anchor="w",
            ).pack(fill="x", pady=(0, 4))
            entry = self._make_entry(group, var)
            entry.pack(fill="x", ipady=7)
            return entry

        self.entry_id = add_field(
            "Profile ID", self.cal_vars["id"], 0, 0, columnspan=2
        )
        self.entry_mag = add_field(
            "Magnification (×)", self.cal_vars["magnification"], 1, 0, padx=(0, 6)
        )
        self.entry_um = add_field(
            "Pixel size (µm / px)", self.cal_vars["um_per_px"], 1, 1, padx=(6, 0)
        )
        self.entry_res = add_field(
            "Lateral resolution (µm)", self.cal_vars["resolution_um"], 2, 0, padx=(0, 6)
        )
        self.entry_target = add_field(
            "Reference target label", self.cal_vars["target_label"], 2, 1, padx=(6, 0)
        )

        image_group = tk.Frame(form, bg=C["card"])
        image_group.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        tk.Label(
            image_group,
            text="Calibration image path",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 8, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 4))
        image_row = tk.Frame(image_group, bg=C["card"])
        image_row.pack(fill="x")
        self.entry_image = self._make_entry(image_row, self.cal_vars["image_path"])
        self.entry_image.pack(side="left", fill="x", expand=True, ipady=7)
        self.browse_button = make_button(
            image_row,
            "Browse…",
            self._browse_calibration_image,
            kind="secondary",
            padx=12,
            pady=7,
        )
        self.browse_button.pack(side="left", padx=(8, 0))

        self.cal_error_label = tk.Label(
            mid,
            text="",
            bg=C["card"],
            fg=C["danger"],
            font=(UI_FONT, 9),
            anchor="w",
            justify="left",
            wraplength=430,
        )
        self.cal_error_label.pack(fill="x", pady=(8, 0))

        derived = tk.Frame(
            mid,
            bg=C["input"],
            highlightbackground=C["border"],
            highlightthickness=1,
        )
        derived.pack(fill="x", pady=(10, 0))
        derived_inner = tk.Frame(derived, bg=C["input"])
        derived_inner.pack(fill="x", padx=13, pady=(9, 10))
        tk.Label(
            derived_inner,
            text="DERIVED VALUES",
            bg=C["input"],
            fg=C["muted"],
            font=(UI_FONT, 7, "bold"),
            anchor="w",
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 5))
        for col in range(3):
            derived_inner.grid_columnconfigure(col, weight=1, uniform="derived")
        self.derived_value_labels = {}
        derived_specs = [
            ("nm", "NM / PIXEL", C["blue"]),
            ("res_nm", "RESOLUTION", C["purple"]),
            ("fov", "FIELD OF VIEW", C["amber"]),
        ]
        self.derived_title_labels = {}
        for col, (key, title, accent) in enumerate(derived_specs):
            title_label = tk.Label(
                derived_inner,
                text=title,
                bg=C["input"],
                fg=C["subtle"],
                font=(UI_FONT, 7, "bold"),
                anchor="w",
            )
            title_label.grid(row=1, column=col, sticky="w", padx=(0, 6))
            value_label = tk.Label(
                derived_inner,
                text="—",
                bg=C["input"],
                fg=accent,
                font=(UI_FONT, 9, "bold"),
                anchor="w",
            )
            value_label.grid(row=2, column=col, sticky="w", padx=(0, 6), pady=(2, 0))
            self.derived_value_labels[key] = value_label
            self.derived_title_labels[key] = title_label

        guide = tk.Frame(mid, bg=C["card"])
        self.cal_guide = guide
        guide.pack(fill="x", pady=(14, 0))
        tk.Label(
            guide,
            text="HOW THESE VALUES ARE USED",
            bg=C["card"],
            fg=C["subtle"],
            font=(UI_FONT, 7, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            guide,
            text=(
                "Pixel size scales every ruler and FWHM measurement. Lateral "
                "resolution is the smallest feature this objective can resolve. "
                "The reference label travels with the live readouts."
            ),
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 8),
            anchor="w",
            justify="left",
            wraplength=430,
        ).pack(fill="x", pady=(3, 0))

        actions = tk.Frame(mid, bg=C["card"])
        self.cal_actions = actions
        actions.pack(side="bottom", fill="x", pady=(12, 0))
        actions.grid_columnconfigure(0, weight=3, uniform="cal_actions")
        actions.grid_columnconfigure(1, weight=2, uniform="cal_actions")
        actions.grid_columnconfigure(2, weight=2, uniform="cal_actions")
        self.save_button = make_button(
            actions,
            "Save changes",
            self._save_calibration,
            kind="primary",
            padx=10,
        )
        self.save_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.revert_button = make_button(
            actions,
            "Revert",
            self._revert_form,
            kind="secondary",
            padx=10,
        )
        self.revert_button.grid(row=0, column=1, sticky="ew", padx=4)
        self.cal_capture_button = make_button(
            actions,
            "Capture frame",
            self._capture_calibration_frame,
            kind="accent_soft",
            padx=10,
        )
        self.cal_capture_button.grid(row=0, column=2, sticky="ew", padx=(4, 0))

        # ----- Right: reference image preview
        right = tk.Frame(
            body,
            bg=C["card"],
            highlightbackground=C["border"],
            highlightthickness=1,
        )
        right.grid(row=0, column=2, sticky="nsew")
        right_inner = tk.Frame(right, bg=C["card"])
        right_inner.pack(fill="both", expand=True, padx=18, pady=(16, 15))
        tk.Label(
            right_inner,
            text="Reference image",
            bg=C["card"],
            fg=C["text"],
            font=(UI_FONT, 13, "bold"),
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            right_inner,
            text="The saved frame that documents this objective's calibration.",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 9),
            anchor="w",
            justify="left",
            wraplength=380,
        ).pack(fill="x", pady=(3, 12))

        preview_wrap = tk.Frame(
            right_inner,
            bg="#040A13",
            highlightbackground=C["border"],
            highlightthickness=1,
        )
        preview_wrap.pack(fill="both", expand=True)
        self.preview_canvas = tk.Canvas(
            preview_wrap,
            bg="#040A13",
            highlightthickness=0,
            bd=0,
            height=300,
        )
        self.preview_canvas.pack(fill="both", expand=True)
        self.preview_canvas.bind("<Configure>", self._on_preview_configure)

        self.image_meta_label = tk.Label(
            right_inner,
            text="No image selected",
            bg=C["card"],
            fg=C["muted"],
            font=(UI_FONT, 9),
            anchor="w",
        )
        self.image_meta_label.pack(fill="x", pady=(9, 0))

        tip_box = tk.Frame(right_inner, bg=C["input"])
        self.preview_tip = tip_box
        tip_box.pack(fill="x", pady=(12, 0))
        tk.Frame(tip_box, bg=C["accent"], width=3).pack(side="left", fill="y")
        tk.Label(
            tip_box,
            text=(
                "Use a sharp reference target, such as a USAF 1951 chart, and "
                "keep the saved scale in sync with the objective."
            ),
            bg=C["input"],
            fg=C["muted"],
            font=(UI_FONT, 8),
            justify="left",
            anchor="w",
            wraplength=360,
        ).pack(side="left", padx=10, pady=10)

        self._compact_cal = False
        parent.bind("<Configure>", self._on_cal_tab_configure)

    def _on_cal_tab_configure(self, event):
        if self._closing or not hasattr(self, "cal_guide"):
            return
        compact = event.height < 625
        if compact == self._compact_cal:
            return
        self._compact_cal = compact
        if compact:
            self.cal_guide.pack_forget()
            self.preview_tip.pack_forget()
        else:
            self.cal_guide.pack(
                fill="x", pady=(14, 0), before=self.cal_actions
            )
            self.preview_tip.pack(fill="x", pady=(12, 0))
        self.root.after_idle(self._render_reference_preview)

    # ------------------------------------------------------------- navigation

    def _show_tab(self, name: str):
        if name not in ("live", "calibration"):
            return
        self.current_tab = name
        if name == "live":
            self.live_tab.tkraise()
        else:
            self.cal_tab.tkraise()
        for key, btn in self.tab_buttons.items():
            selected = key == name
            bg = C["card_alt"] if selected else C["panel"]
            btn.configure(
                bg=bg,
                fg=C["text"] if selected else C["muted"],
                activebackground=C["card_alt"],
            )
            btn._base_bg = bg
            btn._hover_bg = C["card_alt"]
            self.tab_underlines[key].configure(
                bg=C["accent"] if selected else C["panel"]
            )
        if name == "live":
            self.root.after_idle(self._render_live_frame)
        else:
            self.root.after_idle(self._render_reference_preview)

    def _typing_focus(self) -> bool:
        focus = self.root.focus_get()
        return isinstance(focus, (tk.Entry, ttk.Entry, tk.Text, ttk.Combobox))

    def _bind_keys(self):
        self.root.bind("<KeyPress>", self._on_keypress)

    def _on_keypress(self, event):
        key = event.keysym
        ctrl = bool(event.state & 0x0004)
        if ctrl and key in ("1", "2"):
            self._show_tab("live" if key == "1" else "calibration")
            return "break"

        if key == "Escape":
            if self._typing_focus():
                self.root.focus_set()
                return "break"
            self._on_close()
            return "break"
        if key.lower() == "q":
            if self._typing_focus():
                return None
            self._on_close()
            return "break"

        if self._typing_focus():
            return None

        if key in ("1", "2", "3", "4"):
            keys = list(self.objectives.keys())
            index = int(key) - 1
            if 0 <= index < len(keys):
                self._set_active_key(keys[index])
                return "break"
            return None

        if self.current_tab == "live":
            lower = key.lower()
            if lower == "c":
                self.clear_measurement()
                return "break"
            if lower == "s":
                self._capture_live_reference()
                return "break"
            if lower == "r":
                self._reload_calibrations()
                return "break"
        return None

    # ------------------------------------------------------------ status / UI

    def _set_status(self, message: str, tone: str = "info"):
        tone_colors = {
            "info": C["muted"],
            "success": C["accent"],
            "warning": C["amber"],
            "error": C["danger"],
        }
        self.status_label.configure(
            text=message, fg=tone_colors.get(tone, C["muted"])
        )
        if self._status_after_id is not None:
            try:
                self.root.after_cancel(self._status_after_id)
            except Exception:
                pass
            self._status_after_id = None
        if message != self.status_default:
            self._status_after_id = self.root.after(
                6500, self._reset_status_after_delay
            )

    def _reset_status_after_delay(self):
        self._status_after_id = None
        if self._closing:
            return
        self.status_label.configure(text=self.status_default, fg=C["muted"])

    def _set_connection_state(self, text: str, color: str):
        self.conn_dot.configure(fg=color)
        self.conn_label.configure(text=text.upper())

    def _set_form_error(self, message: str):
        self.cal_error_label.configure(text=message, fg=C["danger"])

    def _clear_form_error(self):
        if self.cal_error_label.cget("text"):
            self.cal_error_label.configure(text="")

    def _display_dimensions(self) -> tuple[int, int]:
        if self.stream_width and self.stream_height:
            return self.stream_width, self.stream_height
        return int(self.args.width), int(self.args.height)

    # ----------------------------------------------------------- live metrics

    def _update_metrics(self):
        if not hasattr(self, "metric_labels"):
            return
        obj = self.objectives[self.active_key]
        key = self.active_key
        target = str(obj.get("target_label") or "Calibration reference")

        raw_mag = obj.get("magnification", key)
        try:
            mag_text = f"{float(raw_mag):g}×"
        except (TypeError, ValueError):
            mag_text = f"{raw_mag}×" if not str(raw_mag).endswith("x") else str(raw_mag)
        self.metric_labels["objective"]["value"].configure(text=mag_text)
        self.metric_labels["objective"]["sub"].configure(text=target)

        um = float(obj.get("um_per_px", 1.0))
        res = float(obj.get("resolution_um", 1.0))
        res_nm = float(obj.get("resolution_nm", res * 1000.0))
        self.metric_labels["pixel"]["value"].configure(text=f"{um:.4f} µm/px")
        self.metric_labels["pixel"]["sub"].configure(
            text=f"{um * 1000.0:,.1f} nm / px"
        )

        width, height = self._display_dimensions()
        fov_w = width * um
        fov_h = height * um
        if max(fov_w, fov_h) >= 1000.0:
            fov_value = f"{fov_w / 1000.0:.2f} × {fov_h / 1000.0:.2f} mm"
            fov_sub = f"{fov_w:.1f} × {fov_h:.1f} µm  ·  {width} × {height} px"
        else:
            fov_value = f"{fov_w:.1f} × {fov_h:.1f} µm"
            fov_sub = (
                f"{fov_w / 1000.0:.3f} × {fov_h / 1000.0:.3f} mm  ·  "
                f"{width} × {height} px"
            )
        self.metric_labels["fov"]["value"].configure(text=fov_value)
        self.metric_labels["fov"]["sub"].configure(text=fov_sub)

        self.metric_labels["resolution"]["value"].configure(text=f"{res:.3f} µm")
        self.metric_labels["resolution"]["sub"].configure(
            text=f"{res_nm:,.0f} nm  ·  {target}"
        )

        fps = self._current_fps
        self.metric_labels["fps"]["value"].configure(
            text=f"{fps:.1f} fps" if fps > 0 else "— fps"
        )
        source = "stream" if self.stream_width else "requested"
        self.metric_labels["fps"]["sub"].configure(
            text=f"{width} × {height} px {source}"
        )

        if hasattr(self, "video_subtitle"):
            self.video_subtitle.configure(text=f"Objective {key}  ·  {target}")
        if hasattr(self, "active_target_label"):
            self.active_target_label.configure(text=f"Target  ·  {target}")
        if hasattr(self, "derived_value_labels"):
            self._refresh_cal_derived()

    def _update_measurement_readouts(self):
        if not hasattr(self, "line_value_label"):
            return
        obj = self.objectives[self.active_key]
        um_px = float(obj["um_per_px"])
        line_px = self.ruler.length_px()
        if line_px is not None and line_px >= 0.5:
            line_um = line_px * um_px
            big, alternate = _physical_values(line_um)
            self.line_value_label.configure(text=big)
            self.line_sub_label.configure(text=f"{alternate}  ·  {line_px:.1f} px")
            self.video_ruler_caption.configure(
                text=f"Line  ·  {big}  ·  {line_px:.1f} px"
            )
        else:
            self.line_value_label.configure(text="—")
            self.line_sub_label.configure(text="Drag on the live image to measure")
            self.video_ruler_caption.configure(
                text="Line  ·  drag on the image to measure"
            )

        edge = self.cached_edge
        if edge is not None:
            fwhm_um = float(edge["fwhm_um"])
            fwhm_px = float(edge["fwhm_px"])
            big, alternate = _physical_values(fwhm_um)
            contrast = float(edge.get("contrast", 0.0))
            self.fwhm_value_label.configure(text=big)
            self.fwhm_sub_label.configure(
                text=f"{alternate}  ·  {fwhm_px:.1f} px  ·  contrast {contrast:.0f}"
            )
            self.video_fwhm_caption.configure(
                text=f"Center FWHM  ·  {big}  ·  {fwhm_px:.1f} px"
            )
        else:
            self.fwhm_value_label.configure(text="—")
            self.fwhm_sub_label.configure(
                text=(
                    "Waiting for camera data"
                    if self.raw_frame is None
                    else "Low contrast in the center crop"
                )
            )
            self.video_fwhm_caption.configure(text="Center FWHM  ·  —")

    def _set_active_key(self, key: str, save: bool = True):
        if key not in self.objectives:
            return
        changed = key != self.active_key
        self.active_key = key
        self.cal["active_objective"] = key
        if save:
            try:
                save_calibrations(self.cal_file, self.cal)
            except OSError as exc:
                self._set_status(f"Could not save the active objective: {exc}", "error")
        if changed:
            self.ruler.clear()
        self.cached_edge = None
        self.objective_var.set(key)
        self._update_metrics()
        self._update_measurement_readouts()
        self._refresh_tree_active_marker()
        self._update_active_button()
        if self.current_tab == "live":
            self._render_live_frame()
        if changed:
            self._set_status(f"Live view switched to {key}.", "success")

    def _on_objective_combo(self, _event=None):
        key = self.objective_var.get()
        if key in self.objectives and key != self.active_key:
            self._set_active_key(key)

    def clear_measurement(self):
        self.ruler.clear()
        self._update_measurement_readouts()
        self._render_live_frame()
        self._set_status("Ruler measurement cleared.")

    # ----------------------------------------------------------- camera loop

    def _start_camera(self):
        self._show_video_overlay(
            "Starting camera…",
            f"Connecting to camera {self.args.camera} at up to "
            f"{self.args.width} × {self.args.height} / {self.args.fps} fps.",
            icon="●",
            icon_color=C["amber"],
            show_retry=False,
            show_cal=False,
        )
        self._set_connection_state("CONNECTING", C["amber"])
        self.camera = CameraStream(
            self.args.camera, self.args.width, self.args.height, self.args.fps
        )
        self.camera.start()
        self._set_status(f"Connecting to camera {self.args.camera}…")
        if self._poll_id is None:
            self._poll_id = self.root.after(35, self._poll_camera)

    def _retry_camera(self):
        if self._closing:
            return
        try:
            self.camera.stop()
        except Exception:
            pass
        self._last_stream_frame_id = -1
        self._current_fps = 0.0
        self._error_shown = None
        self._show_video_overlay(
            "Reconnecting camera…",
            f"Opening camera {self.args.camera} again.",
            icon="●",
            icon_color=C["amber"],
            show_retry=False,
            show_cal=False,
        )
        self._set_connection_state("CONNECTING", C["amber"])
        self.camera = CameraStream(
            self.args.camera, self.args.width, self.args.height, self.args.fps
        )
        self.camera.start()
        self._set_status(f"Reconnecting to camera {self.args.camera}…")

    def _show_video_overlay(
        self,
        title: str,
        detail: str,
        icon: str = "●",
        icon_color: str | None = None,
        show_retry: bool = False,
        show_cal: bool = False,
    ):
        self.overlay_icon.configure(text=icon, fg=icon_color or C["amber"])
        self.overlay_title.configure(text=title)
        self.overlay_detail.configure(text=detail)
        self.overlay_retry_btn.pack_forget()
        self.overlay_cal_btn.pack_forget()
        if show_retry:
            self.overlay_retry_btn.pack(side="left", padx=4)
        if show_cal:
            self.overlay_cal_btn.pack(side="left", padx=4)
        self.video_overlay.place(relx=0.5, rely=0.5, anchor="center")
        self.video_overlay.lift()
        self._overlay_visible = True

    def _hide_video_overlay(self):
        if self._overlay_visible:
            self.video_overlay.place_forget()
            self._overlay_visible = False

    def _poll_camera(self):
        self._poll_id = None
        if self._closing:
            return
        try:
            snap = self.camera.snapshot()
            if snap["error"]:
                error = snap["error"]
                if self._error_shown != error:
                    self._error_shown = error
                    self.raw_frame = None
                    self.cached_edge = None
                    self._current_fps = 0.0
                    self.video_canvas.delete("all")
                    self._update_measurement_readouts()
                    self._update_metrics()
                    self._show_video_overlay(
                        "Camera unavailable",
                        f"{error}\n\nChoose another camera index from the command line, "
                        "close any app using the camera, or retry. Your calibration "
                        "profiles are still available in the Calibration tab.",
                        icon="!",
                        icon_color=C["danger"],
                        show_retry=True,
                        show_cal=True,
                    )
                    self._set_connection_state("CAMERA OFFLINE", C["danger"])
                    self._set_status(f"Camera error: {error}", "error")
            elif (
                snap["frame"] is not None
                and snap["frame_id"] != self._last_stream_frame_id
            ):
                self._error_shown = None
                self._last_stream_frame_id = snap["frame_id"]
                self.raw_frame = snap["frame"]
                self._current_fps = float(snap["fps"])
                self.stream_width = int(snap["width"])
                self.stream_height = int(snap["height"])
                self._frame_counter += 1
                self._hide_video_overlay()
                self._set_connection_state("LIVE", C["green"])
                if self._frame_counter == 1:
                    if str(self.status_label.cget("text")).startswith(
                        ("Connecting", "Reconnecting")
                    ):
                        self._set_status(self.status_default)
                    self._update_metrics()

                if self._frame_counter % 3 == 0:
                    gray = cv2.cvtColor(self.raw_frame, cv2.COLOR_BGR2GRAY)
                    self.cached_edge = fast_edge_estimate(
                        gray,
                        um_px=float(self.objectives[self.active_key]["um_per_px"]),
                        step=3,
                    )
                    self._update_measurement_readouts()

                if self.current_tab == "live":
                    self._render_live_frame()
                if self._frame_counter % 6 == 0:
                    self._update_metrics()
        finally:
            if not self._closing:
                self._poll_id = self.root.after(33, self._poll_camera)

    # ------------------------------------------------------- live canvas/mouse

    def _on_canvas_configure(self, _event=None):
        if self.raw_frame is not None and self.current_tab == "live":
            if self._resize_after_id is not None:
                try:
                    self.root.after_cancel(self._resize_after_id)
                except Exception:
                    pass
            self._resize_after_id = self.root.after(30, self._redraw_after_resize)

    def _redraw_after_resize(self):
        self._resize_after_id = None
        if not self._closing:
            self._render_live_frame()

    def _render_live_frame(self):
        if self._closing or self.raw_frame is None or self.current_tab != "live":
            return
        canvas = self.video_canvas
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        if cw <= 2 or ch <= 2:
            return
        frame = self.raw_frame
        fh, fw = frame.shape[:2]
        obj = self.objectives[self.active_key]
        annotated = draw_ruler_and_hud(
            frame.copy(),
            self.active_key,
            obj,
            self.ruler,
            self.cached_edge,
            self._current_fps,
        )
        scale = min(cw / fw, ch / fh)
        dw = max(1, int(round(fw * scale)))
        dh = max(1, int(round(fh * scale)))
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        display = cv2.resize(annotated, (dw, dh), interpolation=interpolation)
        try:
            photo = _bgr_to_photo(display, self.root)
        except Exception as exc:
            self._set_status(f"Could not display the camera frame: {exc}", "error")
            return
        self._video_photo = photo
        canvas.delete("all")
        canvas.create_image(cw // 2, ch // 2, image=photo, anchor="center")
        self._canvas_map = {
            "cw": cw,
            "ch": ch,
            "dw": dw,
            "dh": dh,
            "sw": fw,
            "sh": fh,
            "scale": scale,
            "ox": (cw - dw) / 2.0,
            "oy": (ch - dh) / 2.0,
        }

    def _canvas_to_frame(self, x, y, clamp: bool = False):
        mapping = self._canvas_map
        if mapping is None:
            return None
        sx = (x - mapping["ox"]) / mapping["scale"]
        sy = (y - mapping["oy"]) / mapping["scale"]
        if not clamp and not (0 <= sx <= mapping["sw"] - 1 and 0 <= sy <= mapping["sh"] - 1):
            return None
        sx = max(0.0, min(float(mapping["sw"] - 1), sx))
        sy = max(0.0, min(float(mapping["sh"] - 1), sy))
        return int(round(sx)), int(round(sy))

    def _on_canvas_press(self, event):
        if self.current_tab != "live" or self.raw_frame is None:
            return
        point = self._canvas_to_frame(event.x, event.y)
        if point is None:
            return
        self.ruler.drawing = True
        self.ruler.p1 = point
        self.ruler.p2 = point
        self._update_measurement_readouts()
        self._render_live_frame()

    def _on_canvas_drag(self, event):
        if not self.ruler.drawing or self.raw_frame is None:
            return
        point = self._canvas_to_frame(event.x, event.y, clamp=True)
        if point is None:
            return
        self.ruler.p2 = point
        self._update_measurement_readouts()
        self._render_live_frame()

    def _on_canvas_release(self, event):
        if not self.ruler.drawing:
            return
        if self.raw_frame is not None:
            point = self._canvas_to_frame(event.x, event.y, clamp=True)
            if point is not None:
                self.ruler.p2 = point
        self.ruler.drawing = False
        length = self.ruler.length_px()
        if length is None or length < 1.0:
            self.ruler.clear()
        self._update_measurement_readouts()
        self._render_live_frame()

    # ----------------------------------------------------- reference preview

    def _on_preview_configure(self, _event=None):
        if self._preview_after_id is not None:
            try:
                self.root.after_cancel(self._preview_after_id)
            except Exception:
                pass
        self._preview_after_id = self.root.after(80, self._render_preview_after_delay)

    def _render_preview_after_delay(self):
        self._preview_after_id = None
        if not self._closing:
            self._render_reference_preview()

    def _schedule_preview_render(self):
        if self._preview_after_id is not None:
            try:
                self.root.after_cancel(self._preview_after_id)
            except Exception:
                pass
        self._preview_after_id = self.root.after(120, self._render_preview_after_delay)

    def _preview_placeholder(self, title: str, detail: str, color: str | None = None):
        canvas = self.preview_canvas
        w = max(canvas.winfo_width(), 1)
        h = max(canvas.winfo_height(), 1)
        canvas.delete("all")
        self._preview_photo = None
        cx, cy = w // 2, h // 2 - 18
        color = color or C["subtle"]
        canvas.create_rectangle(
            cx - 38, cy - 26, cx + 38, cy + 26, outline=color, width=2
        )
        canvas.create_oval(
            cx - 27, cy - 18, cx - 13, cy - 4, outline=color, width=2
        )
        canvas.create_line(
            cx - 35, cy + 20, cx - 12, cy - 2, cx + 6, cy + 13,
            cx + 17, cy + 3, cx + 36, cy + 20,
            fill=color, width=2
        )
        canvas.create_text(
            cx,
            cy + 54,
            text=title,
            fill=C["text"],
            font=(UI_FONT, 11, "bold"),
            width=max(120, w - 40),
            justify="center",
        )
        canvas.create_text(
            cx,
            cy + 82,
            text=detail,
            fill=C["muted"],
            font=(UI_FONT, 9),
            width=max(120, w - 44),
            justify="center",
        )

    def _render_reference_preview(self):
        if self._closing or not hasattr(self, "preview_canvas"):
            return
        canvas = self.preview_canvas
        w = canvas.winfo_width()
        h = canvas.winfo_height()
        if w <= 10 or h <= 10:
            return
        path_value = self.cal_vars["image_path"].get().strip()
        if not path_value:
            self._preview_placeholder(
                "No reference image",
                "Choose an image with Browse… or capture a frame from the live camera.",
            )
            self.image_meta_label.configure(text="No image selected")
            return
        resolved = resolve_calibration_path(self.cal_file, path_value)
        if not os.path.isfile(resolved):
            self._preview_placeholder(
                "Reference image not found",
                os.path.basename(path_value) or path_value,
                color=C["amber"],
            )
            self.image_meta_label.configure(text="Missing file")
            return
        image = _read_image(resolved)
        if image is None:
            self._preview_placeholder(
                "Could not read this image",
                "Choose a PNG, JPG, BMP or TIFF reference image.",
                color=C["danger"],
            )
            self.image_meta_label.configure(text="Unreadable image")
            return

        ih, iw = image.shape[:2]
        scale = min((w - 24) / iw, (h - 24) / ih, 1.0)
        dw = max(1, int(round(iw * scale)))
        dh = max(1, int(round(ih * scale)))
        if (dw, dh) != (iw, ih):
            interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            resized = cv2.resize(image, (dw, dh), interpolation=interpolation)
        else:
            resized = image
        try:
            photo = _bgr_to_photo(resized, self.root)
        except Exception as exc:
            self._preview_placeholder("Could not preview this image", str(exc))
            self.image_meta_label.configure(text="Preview unavailable")
            return
        self._preview_photo = photo
        canvas.delete("all")
        cx, cy = w // 2, h // 2
        canvas.create_image(cx, cy, image=photo, anchor="center")
        if dw < w - 20 and dh < h - 20:
            canvas.create_rectangle(
                cx - dw // 2 - 1,
                cy - dh // 2 - 1,
                cx + dw // 2 + 1,
                cy + dh // 2 + 1,
                outline=C["border"],
                width=1,
            )
        try:
            size_bytes = os.path.getsize(resolved)
            if size_bytes >= 1024 * 1024:
                size_text = f"{size_bytes / (1024 * 1024):.1f} MB"
            else:
                size_text = f"{size_bytes / 1024:.0f} KB"
        except OSError:
            size_text = ""
        ext = os.path.splitext(resolved)[1].lstrip(".").upper() or "IMAGE"
        meta = f"{iw} × {ih} px  ·  {ext}"
        if size_text:
            meta += f"  ·  {size_text}"
        self.image_meta_label.configure(text=meta)

    # ----------------------------------------------------- profile selection

    def _refresh_objective_tree(self, select: str | None = None):
        tree = self.cal_tree
        self._syncing_tree = True
        try:
            for iid in tree.get_children():
                tree.delete(iid)
            self._tree_iids = {}
            for index, (key, obj) in enumerate(self.objectives.items()):
                iid = f"objective_{index}"
                self._tree_iids[key] = iid
                is_active = key == self.active_key
                prefix = "●  " if is_active else "    "
                scale = f"{float(obj.get('um_per_px', 0.0)):.4f}"
                tree.insert(
                    "",
                    "end",
                    iid=iid,
                    values=(prefix + str(key), scale),
                    tags=("active",) if is_active else (),
                )
            tree.tag_configure("active", foreground=C["accent"])
            if select in self._tree_iids:
                iid = self._tree_iids[select]
                tree.selection_set(iid)
                tree.focus(iid)
                tree.see(iid)
            elif select == "__new__":
                self._new_tree_iid = tree.insert(
                    "",
                    "end",
                    iid="__new_profile__",
                    values=("    New profile", "—"),
                )
                tree.selection_set(self._new_tree_iid)
        finally:
            self._syncing_tree = False

        if select in self.objectives:
            self.selected_key = select
            self._load_form(select)
        elif select == "__new__":
            self._update_active_button()

    def _refresh_tree_active_marker(self):
        if not hasattr(self, "cal_tree"):
            return
        for key, iid in self._tree_iids.items():
            if key not in self.objectives:
                continue
            obj = self.objectives[key]
            is_active = key == self.active_key
            values = (
                ("●  " if is_active else "    ") + str(key),
                f"{float(obj.get('um_per_px', 0.0)):.4f}",
            )
            self.cal_tree.item(
                iid,
                values=values,
                tags=("active",) if is_active else (),
            )

    def _on_tree_select(self, _event=None):
        if self._syncing_tree:
            return
        selection = self.cal_tree.selection()
        if not selection:
            return
        iid = selection[0]
        if iid == self._new_tree_iid:
            self._start_new_profile()
            return
        key = next((k for k, v in self._tree_iids.items() if v == iid), None)
        if key is None:
            return
        self.selected_key = key
        self._load_form(key)

    def _load_form(self, key: str):
        if key not in self.objectives:
            return
        obj = self.objectives[key]
        self.cal_mode = "edit"
        self.selected_key = key
        self._loading_form = True
        try:
            self.cal_vars["id"].set(str(key))
            self.cal_vars["magnification"].set(_format_input_number(obj.get("magnification", key)))
            self.cal_vars["um_per_px"].set(_format_input_number(obj.get("um_per_px", 1.0)))
            self.cal_vars["resolution_um"].set(
                _format_input_number(obj.get("resolution_um", 1.0))
            )
            self.cal_vars["target_label"].set(str(obj.get("target_label", "")))
            self.cal_vars["image_path"].set(str(obj.get("image_path", "")))
            self.entry_id.configure(state="disabled")
            self.cal_badge.configure(text=f"EDITING  {key}")
            self.editor_hint.configure(
                text="Edit the scale and resolution used by the live microscope."
            )
            self.save_button.configure(text="Save changes")
            self.revert_button.configure(text="Revert")
        finally:
            self._loading_form = False
        self._clear_form_error()
        self._refresh_cal_derived()
        self._render_reference_preview()
        self._update_active_button()

    def _start_new_profile(self):
        self.cal_mode = "new"
        self.selected_key = None
        self._loading_form = True
        try:
            self.cal_vars["id"].set("")
            self.cal_vars["magnification"].set("10")
            self.cal_vars["um_per_px"].set("1.0")
            self.cal_vars["resolution_um"].set("1.0")
            self.cal_vars["target_label"].set("")
            self.cal_vars["image_path"].set("")
            self.entry_id.configure(state="normal")
            self.cal_badge.configure(text="NEW PROFILE")
            self.editor_hint.configure(
                text="Name the profile and set its calibration values, then save it."
            )
            self.save_button.configure(text="Create profile")
            self.revert_button.configure(text="Cancel")
            self._syncing_tree = True
            for iid in self.cal_tree.selection():
                self.cal_tree.selection_remove(iid)
            self._syncing_tree = False
        finally:
            self._loading_form = False
        self._clear_form_error()
        self._refresh_cal_derived()
        self._render_reference_preview()
        self._update_active_button()
        self.entry_id.focus_set()
        self._set_status("New profile draft started. Enter a unique name and values.")

    def _update_active_button(self):
        if not hasattr(self, "set_active_button"):
            return
        exists = (
            self.cal_mode == "edit"
            and self.selected_key is not None
            and self.selected_key in self.objectives
        )
        if not exists:
            _set_button_enabled(self.set_active_button, False)
            self.set_active_button.configure(text="Save profile to activate")
            return
        if self.selected_key == self.active_key:
            _set_button_enabled(self.set_active_button, False)
            self.set_active_button.configure(text="Active in live view")
        else:
            _set_button_enabled(self.set_active_button, True)
            self.set_active_button.configure(
                text=f"Set {self.selected_key} as live objective"
            )

    # ------------------------------------------------------- calibration form

    def _on_cal_form_changed(self, *_args):
        if self._loading_form:
            return
        self._clear_form_error()
        self._refresh_cal_derived()
        self._schedule_preview_render()

    def _refresh_cal_derived(self):
        if not hasattr(self, "derived_value_labels"):
            return
        width, height = self._display_dimensions()

        def positive(var):
            try:
                value = float(var.get().strip())
            except (TypeError, ValueError):
                return None
            return value if math.isfinite(value) and value > 0 else None

        um = positive(self.cal_vars["um_per_px"])
        res = positive(self.cal_vars["resolution_um"])
        self.derived_value_labels["nm"].configure(
            text=f"{um * 1000.0:,.2f} nm" if um is not None else "—"
        )
        self.derived_value_labels["res_nm"].configure(
            text=f"{res * 1000.0:,.1f} nm" if res is not None else "—"
        )
        self.derived_value_labels["fov"].configure(
            text=(
                f"{width * um:,.0f} × {height * um:,.0f} µm"
                if um is not None
                else "—"
            )
        )
        self.derived_title_labels["fov"].configure(
            text=f"FOV  ·  {width} × {height}"
        )

    def _save_calibration(self):
        key = self.cal_vars["id"].get().strip()
        if self.cal_mode == "new":
            if not key:
                self._set_form_error("Enter a profile name, for example 20x.")
                self.entry_id.focus_set()
                return
            if key in self.objectives:
                self._set_form_error(
                    f'A profile named "{key}" already exists. Choose another name.'
                )
                self.entry_id.focus_set()
                return
            if any(ch in key for ch in '\\/:*?"<>|'):
                self._set_form_error(
                    "Profile names cannot contain \\ / : * ? \" < > | characters."
                )
                self.entry_id.focus_set()
                return
        else:
            if self.selected_key not in self.objectives:
                self._load_form(self.active_key)
                return
            key = self.selected_key

        numeric_fields = [
            ("magnification", self.entry_mag, "Magnification", "greater than 0"),
            ("um_per_px", self.entry_um, "Pixel size (µm / px)", "greater than 0"),
            ("resolution_um", self.entry_res, "Lateral resolution (µm)", "greater than 0"),
        ]
        values = {}
        for var_key, entry, label, condition in numeric_fields:
            raw = self.cal_vars[var_key].get().strip()
            try:
                value = float(raw)
            except (TypeError, ValueError):
                self._set_form_error(f"{label} must be a number {condition}.")
                entry.focus_set()
                return
            if not math.isfinite(value) or value <= 0:
                self._set_form_error(f"{label} must be a number {condition}.")
                entry.focus_set()
                return
            values[var_key] = value

        target = self.cal_vars["target_label"].get().strip()
        image_path = self.cal_vars["image_path"].get().strip()
        if not image_path:
            image_path = os.path.join(
                DEFAULT_CAL_DIR, f"calib_{_safe_filename(key)}.png"
            )

        new_cal = copy.deepcopy(self.cal)
        objectives = new_cal["objectives"]
        if self.cal_mode == "new":
            entry = {}
            objectives[key] = entry
        else:
            entry = objectives.setdefault(key, {})
        mag_value = values["magnification"]
        entry["magnification"] = (
            int(mag_value) if float(mag_value).is_integer() else mag_value
        )
        entry["image_path"] = image_path
        entry["um_per_px"] = values["um_per_px"]
        entry["nm_per_px"] = round(values["um_per_px"] * 1000.0, 2)
        entry["resolution_um"] = values["resolution_um"]
        entry["resolution_nm"] = round(values["resolution_um"] * 1000.0, 1)
        entry["target_label"] = target
        new_cal["active_objective"] = self.active_key

        try:
            save_calibrations(self.cal_file, new_cal)
        except OSError as exc:
            self._set_form_error(f"Could not save the calibration file: {exc}")
            self._set_status("Calibration was not saved.", "error")
            return

        self.cal = new_cal
        self.objectives = objectives
        self.cal_mode = "edit"
        self.selected_key = key
        self.objective_combo.configure(values=list(self.objectives.keys()))
        self.objective_var.set(self.active_key)
        self._refresh_objective_tree(select=key)
        if key == self.active_key:
            self.cached_edge = None
        self._update_metrics()
        self._update_measurement_readouts()
        if self.current_tab == "live":
            self._render_live_frame()
        if self.current_tab == "calibration":
            self._render_reference_preview()
        self._set_status(
            f"Saved {key}  ·  {values['um_per_px']:.4f} µm/px  ·  "
            f"{values['resolution_um']:.3f} µm resolution.",
            "success",
        )

    def _revert_form(self):
        if self.cal_mode == "new":
            self._refresh_objective_tree(select=self.active_key)
            self._set_status("New profile draft discarded.")
            return
        if self.selected_key in self.objectives:
            self._load_form(self.selected_key)
            self._set_status(f"Reverted {self.selected_key} to its saved values.")

    def _browse_calibration_image(self):
        current = self.cal_vars["image_path"].get().strip()
        resolved = resolve_calibration_path(self.cal_file, current) if current else ""
        initial = os.path.dirname(resolved) if resolved and os.path.isdir(os.path.dirname(resolved)) else calibration_base_dir(self.cal_file)
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Choose a calibration reference image",
            initialdir=initial,
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.cal_vars["image_path"].set(path)
            self._set_status("Reference image selected. Save changes to keep it.")

    def _capture_reference_frame(self, key: str, for_form: bool) -> bool:
        if self.raw_frame is None:
            message = "No live frame is available yet. Check the camera, then try again."
            if for_form:
                self._set_form_error(message)
                self._set_status(message, "warning")
            else:
                self._set_status(message, "warning")
            return False

        if for_form:
            path_value = self.cal_vars["image_path"].get().strip()
        else:
            path_value = str(
                self.objectives.get(key, {}).get("image_path", "")
            ).strip()
        if not path_value:
            path_value = os.path.join(
                DEFAULT_CAL_DIR, f"calib_{_safe_filename(key or 'objective')}.png"
            )
        destination = resolve_calibration_path(self.cal_file, path_value)
        try:
            _write_image(destination, self.raw_frame)
        except Exception as exc:
            message = f"Could not save the reference frame: {exc}"
            if for_form:
                self._set_form_error(message)
            self._set_status(message, "error")
            return False

        if for_form:
            if self.cal_vars["image_path"].get().strip() != path_value:
                self._loading_form = True
                try:
                    self.cal_vars["image_path"].set(path_value)
                finally:
                    self._loading_form = False
            self._clear_form_error()
            self._set_status(
                f"Captured a fresh reference frame  ·  {path_value}. "
                "Save changes to attach it to this profile.",
                "success",
            )
            self._render_reference_preview()
            return True

        new_cal = copy.deepcopy(self.cal)
        new_cal["objectives"].setdefault(key, {})["image_path"] = path_value
        new_cal["active_objective"] = self.active_key
        try:
            save_calibrations(self.cal_file, new_cal)
        except OSError as exc:
            self._set_status(f"Could not save the calibration file: {exc}", "error")
            return False
        self.cal = new_cal
        self.objectives = new_cal["objectives"]
        if self.cal_mode == "edit" and self.selected_key == key:
            self._loading_form = True
            try:
                self.cal_vars["image_path"].set(path_value)
            finally:
                self._loading_form = False
            self._render_reference_preview()
        self._set_status(f"Reference frame saved for {key}  ·  {path_value}", "success")
        return True

    def _capture_live_reference(self):
        self._capture_reference_frame(self.active_key, for_form=False)

    def _capture_calibration_frame(self):
        if self.cal_mode == "new":
            key = self.cal_vars["id"].get().strip()
            if not key:
                self._set_form_error(
                    "Enter a profile name before capturing its reference frame."
                )
                self.entry_id.focus_set()
                return
            if key in self.objectives:
                self._set_form_error(
                    f'A profile named "{key}" already exists. Choose another name.'
                )
                self.entry_id.focus_set()
                return
            self._capture_reference_frame(key, for_form=True)
            return
        if self.selected_key not in self.objectives:
            self._set_form_error("Select a saved calibration profile first.")
            return
        self._capture_reference_frame(self.selected_key, for_form=True)

    def _activate_selected_profile(self):
        if self.cal_mode != "edit" or self.selected_key not in self.objectives:
            return
        self._set_active_key(self.selected_key)

    def _delete_selected_profile(self):
        key = self.selected_key
        if self.cal_mode != "edit" or key not in self.objectives:
            self._set_form_error("Select a saved profile to delete.")
            return
        if len(self.objectives) <= 1:
            self._set_form_error("At least one objective profile is required.")
            return
        confirmed = messagebox.askyesno(
            "Delete objective profile",
            f'Delete the "{key}" calibration profile?\n\n'
            "Its reference image file will be kept on disk.",
            parent=self.root,
        )
        if not confirmed:
            return
        new_cal = copy.deepcopy(self.cal)
        del new_cal["objectives"][key]
        if new_cal.get("active_objective") not in new_cal["objectives"]:
            new_cal["active_objective"] = next(iter(new_cal["objectives"]))
        try:
            save_calibrations(self.cal_file, new_cal)
        except OSError as exc:
            self._set_status(f"Could not save the calibration file: {exc}", "error")
            return
        self.cal = new_cal
        self.objectives = new_cal["objectives"]
        if self.active_key == key:
            self.active_key = new_cal["active_objective"]
            self.ruler.clear()
            self.cached_edge = None
        self.cal_mode = "edit"
        self.selected_key = self.active_key
        self.objective_combo.configure(values=list(self.objectives.keys()))
        self.objective_var.set(self.active_key)
        self._refresh_objective_tree(select=self.active_key)
        self._update_metrics()
        self._update_measurement_readouts()
        if self.current_tab == "live":
            self._render_live_frame()
        self._set_status(f'Deleted profile "{key}".', "success")

    def _reload_calibrations(self):
        try:
            cal = load_calibrations(self.cal_file)
            _normalise_objectives(cal)
        except Exception as exc:
            self._set_status(f"Could not reload calibrations: {exc}", "error")
            return
        self.cal = cal
        self.objectives = cal["objectives"]
        if self.active_key not in self.objectives:
            candidate = cal.get("active_objective")
            self.active_key = (
                candidate if candidate in self.objectives else next(iter(self.objectives))
            )
        self.objective_combo.configure(values=list(self.objectives.keys()))
        self.objective_var.set(self.active_key)
        self.ruler.clear()
        self.cached_edge = None
        select = (
            self.selected_key
            if self.cal_mode == "edit" and self.selected_key in self.objectives
            else self.active_key
        )
        self._refresh_objective_tree(select=select)
        self._update_metrics()
        self._update_measurement_readouts()
        if self.current_tab == "live":
            self._render_live_frame()
        self._set_status("Reloaded calibrations from disk.", "success")

    # ------------------------------------------------------------------- exit

    def _on_close(self):
        if self._closing:
            return
        self._closing = True
        for attr in ("_poll_id", "_resize_after_id", "_preview_after_id", "_status_after_id"):
            after_id = getattr(self, attr, None)
            if after_id is not None:
                try:
                    self.root.after_cancel(after_id)
                except Exception:
                    pass
                setattr(self, attr, None)
        camera = getattr(self, "camera", None)
        if camera is not None:
            try:
                camera.stop()
            except Exception:
                pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass


# ---------------------------------------------------------------------------
# Command line / application entry point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Fast live microscope ruler & calibration workbench"
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Capture height (default: 720)")
    parser.add_argument("--fps", type=int, default=60, help="Requested camera FPS (default: 60)")
    parser.add_argument("--objective", type=str, default=None, help="Select objective (4x, 10x, 40x, 100x)")
    parser.add_argument("--cal-file", type=str, default=DEFAULT_CAL_FILE, help="Path to calibrations JSON")
    parser.add_argument("--list-calibrations", action="store_true", help="Print calibrations and exit")
    parser.add_argument(
        "--set-calibration",
        nargs=4,
        metavar=("OBJ", "UM_PER_PX", "RES_UM", "MAG"),
        help="Update an objective calibration and save JSON",
    )
    parser.add_argument(
        "--set-image",
        nargs=2,
        metavar=("OBJ", "IMAGE_PATH"),
        help="Replace an objective's saved calibration image and update JSON",
    )
    args = parser.parse_args()

    cal = load_calibrations(args.cal_file)

    if args.set_calibration:
        obj_name, um_s, res_s, mag_s = args.set_calibration
        try:
            um_val = float(um_s)
            res_val = float(res_s)
        except ValueError:
            parser.error("UM_PER_PX and RES_UM must be numbers.")
        try:
            mag_val = float(mag_s)
            if mag_val.is_integer():
                mag_val = int(mag_val)
        except ValueError:
            mag_val = mag_s

        entry = cal["objectives"].setdefault(
            obj_name,
            {"image_path": os.path.join(DEFAULT_CAL_DIR, f"calib_{obj_name}.png")},
        )
        entry["magnification"] = mag_val
        entry["um_per_px"] = um_val
        entry["nm_per_px"] = round(um_val * 1000.0, 2)
        entry["resolution_um"] = res_val
        entry["resolution_nm"] = round(res_val * 1000.0, 1)
        cal["active_objective"] = obj_name
        save_calibrations(args.cal_file, cal)
        print(f"Updated {obj_name} in {args.cal_file}.")

    if args.set_image:
        obj_name, src_img = args.set_image
        if not os.path.exists(src_img):
            raise FileNotFoundError(f"Calibration image not found: {src_img}")
        relative_dst = os.path.join(DEFAULT_CAL_DIR, f"calib_{obj_name}.png")
        dst_img = resolve_calibration_path(args.cal_file, relative_dst)
        os.makedirs(os.path.dirname(dst_img), exist_ok=True)
        shutil.copy2(src_img, dst_img)
        entry = cal["objectives"].setdefault(
            obj_name, {"magnification": obj_name, "um_per_px": 1.0, "resolution_um": 1.0}
        )
        entry["image_path"] = relative_dst
        cal["active_objective"] = obj_name
        save_calibrations(args.cal_file, cal)
        print(f"Saved {src_img} -> {dst_img} for {obj_name}.")

    if args.list_calibrations:
        print(json.dumps(cal, indent=2))
        return

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f"Could not start the graphical interface: {exc}") from exc
    app = MicroscopeApp(root, args, cal)
    root.mainloop()
    return app


if __name__ == "__main__":
    main()
