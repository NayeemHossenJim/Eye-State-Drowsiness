"""Eye open/closed + drowsiness demo (Gradio).

Run:  python app.py            (local, http://127.0.0.1:7860)
      python app.py --share    (temporary public link)
"""
import argparse
import inspect
import sys
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from tracker import DrowsinessTracker

APP_DIR = Path(__file__).parent.resolve()
WEIGHTS_DIR = APP_DIR / "weights"
sys.path.insert(0, str(APP_DIR))

CLAHE_CLIP, CLAHE_TILE = 2.0, 8          # same values as the training notebook
NMS_IOU = 0.70
COLOR_OPEN, COLOR_CLOSED = (0, 200, 0), (0, 0, 255)   # BGR

_MODELS = {}


# ----------------------------------------------------------------- model utils
def list_weights():
    return sorted(p.name for p in WEIGHTS_DIR.glob("*.pt"))


def get_model(name):
    if not name:
        raise gr.Error("No model found. Copy your best.pt into the weights/ folder and restart.")
    if name not in _MODELS:
        # The proposed model contains custom layers: make them importable first.
        import custom_attention
        import ultralytics.nn.tasks as ultra_tasks
        ultra_tasks.ECA = custom_attention.ECA
        ultra_tasks.CBAMAttn = custom_attention.CBAMAttn
        from ultralytics import YOLO
        _MODELS[name] = YOLO(str(WEIGHTS_DIR / name))
    return _MODELS[name]


def apply_clahe(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_TILE, CLAHE_TILE))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def is_closed(name):
    return str(name).lower().startswith("clos")


def run_model(frame_rgb, model_name, use_clahe, conf, imgsz):
    model = get_model(model_name)
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    inp = apply_clahe(bgr) if use_clahe else bgr
    t0 = time.perf_counter()
    res = model.predict(inp, imgsz=int(imgsz), conf=float(conf), iou=NMS_IOU, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    dets = []
    for b in res.boxes:
        x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
        dets.append((x1, y1, x2, y2, model.names[int(b.cls[0])], float(b.conf[0])))
    return bgr, dets, ms


def draw(bgr, dets, border=False):
    out = bgr.copy()
    h, w = out.shape[:2]
    for x1, y1, x2, y2, name, c in dets:
        col = COLOR_CLOSED if is_closed(name) else COLOR_OPEN
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        label = f"{name} {c:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), col, -1)
        cv2.putText(out, label, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if border:
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), COLOR_CLOSED, 12)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------- UI pieces
CARD = "background:{bg};border:1px solid {bd};border-radius:12px;padding:16px;font-family:system-ui,-apple-system,'Segoe UI',sans-serif"


def status_html(info):
    if info is None:
        dot, bg, bd, tc, title, sub = "#9ca3af", "#fff", "#e5e7eb", "#111827", "Waiting for camera", "Press the camera button to start"
    elif info["alerting"]:
        dot, bg, bd, tc, title, sub = "#dc2626", "#fef2f2", "#fecaca", "#991b1b", "Drowsiness alert", f"Eyes closed for {info['closed_for']:.1f} s"
    elif info["eye_state"] == "closed":
        dot, bg, bd, tc, title, sub = "#ea580c", "#fff7ed", "#fed7aa", "#9a3412", "Eyes closed", f"{info['closed_for']:.1f} s"
    elif info["eye_state"] == "open":
        dot, bg, bd, tc, title, sub = "#16a34a", "#fff", "#e5e7eb", "#111827", "Eyes open", "No drowsiness detected"
    else:
        dot, bg, bd, tc, title, sub = "#9ca3af", "#fff", "#e5e7eb", "#111827", "No eyes detected", "Face the camera"
    return (f"<div style=\"{CARD.format(bg=bg, bd=bd)};color:{tc}\">"
            f"<div style='display:flex;align-items:center;gap:8px;font-size:16px;font-weight:600'>"
            f"<span style='width:10px;height:10px;border-radius:50%;background:{dot};display:inline-block'></span>{title}</div>"
            f"<div style='font-size:13px;margin-top:4px;opacity:.8'>{sub}</div></div>")


def metrics_html(info, ms):
    if info is None:
        vals = [("Blinks", "-"), ("Alerts", "-"), ("PERCLOS (10 s)", "-"), ("FPS", "-"), ("Inference", "-")]
    else:
        vals = [("Blinks", info["blinks"]), ("Alerts", info["alerts"]), ("PERCLOS (10 s)", f"{info['perclos'] * 100:.0f}%"),
                ("FPS", f"{info['fps']:.0f}"), ("Inference", f"{ms:.0f} ms")]
    rows = "".join(
        f"<div style='display:flex;justify-content:space-between;font-size:13px;padding:8px 0;"
        f"{'border-top:1px solid #eef0f2;' if i else ''}'><span style='color:#5b6470'>{k}</span>"
        f"<span style='font-weight:600;color:#111827'>{v}</span></div>" for i, (k, v) in enumerate(vals))
    return f"<div style=\"{CARD.format(bg='#fff', bd='#e5e7eb').replace('padding:16px', 'padding:6px 16px')}\">{rows}</div>"


def stream_frame(frame, model_name, use_clahe, conf, imgsz, alert_s, tracker):
    if frame is None:
        return None, status_html(None), metrics_html(None, 0), tracker
    bgr, dets, ms = run_model(frame, model_name, use_clahe, conf, imgsz)
    n_closed = sum(is_closed(d[4]) for d in dets)
    info = tracker.update(len(dets) - n_closed, n_closed, time.time(), float(alert_s))
    return draw(bgr, dets, border=info["alerting"]), status_html(info), metrics_html(info, ms), tracker


def predict_image(img, model_name, use_clahe, conf, imgsz):
    if img is None:
        return None, []
    bgr, dets, _ = run_model(img, model_name, use_clahe, conf, imgsz)
    rows = [[n, round(c, 3), x1, y1, x2, y2] for x1, y1, x2, y2, n, c in dets]
    return draw(bgr, dets), rows


ABOUT = """
### Models compared (test split, 308 images)
| Model | mAP50 | mAP50-95 | Eye-state acc. | Loc. F1 | Params | FPS (Colab T4) |
|---|---|---|---|---|---|---|
| **Proposed (CLAHE + ECA)** | 0.972 | 0.556 | **0.983** | **0.955** | 3.01 M | 142.6 |
| YOLOv8n | 0.976 | 0.559 | 0.978 | 0.951 | 3.01 M | 138.4 |
| YOLO11n | **0.984** | 0.539 | 0.980 | 0.946 | 2.59 M | 142.0 |
| Haar cascade | n/a | n/a | n/a | 0.303 | n/a | 5.7 |

**How to read this:** the proposed model is on par with the YOLO baselines (differences are
within a few eyes on a 412-eye test set, single seed) and far better than the classical Haar baseline.

**How the alert works:** a single "closed" frame is just a blink. The alert fires only when
the eyes stay closed longer than the chosen threshold. PERCLOS is the share of recent frames with closed eyes.

**Known limitations:** closed eyes are the minority class; very low light, heavy glare,
and strong head rotation reduce accuracy. FPS above was measured on a GPU; laptop CPU will be lower.

*(Numbers come from the earlier Colab run. If you retrained on Kaggle, update this table.)*
"""

# ---- look: "Minimal" (light, thin borders, one teal accent)
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal, neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_md, font=tuple(gr.themes.Font(f) for f in ("system-ui", "-apple-system", "Segoe UI", "sans-serif")),   # system fonts: works offline
).set(
    body_background_fill="#fafafa", block_background_fill="#ffffff", block_border_width="1px",
    block_border_color="#e5e7eb", block_shadow="none", block_radius="12px",
    button_primary_background_fill="#0f766e", button_primary_background_fill_hover="#115e59",
    button_primary_text_color="#ffffff",
)

CSS = """
.gradio-container {max-width: 1040px !important; margin: 0 auto !important;}
footer {display: none !important;}
#head h1 {font-size: 18px; font-weight: 600; margin: 0; color: #111827;}
#head p {font-size: 13px; color: #5b6470; margin: 2px 0 0;}
#controls {gap: 8px;}
#controls label span, #controls label {font-size: 13px;}
button[role="tab"] {font-size: 14px !important;}
button[role="tab"][aria-selected="true"], button[role="tab"].selected {color: #0f766e !important; border-color: #0f766e !important; font-weight: 600;}
#stage {border-radius: 12px; overflow: hidden; background: #e5e8ec;}
"""

# the app is designed light-only: force Gradio's light theme even if the OS is in dark mode
JS = """() => {
  const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.toString()); }
}"""


def ui_kwargs():
    """Gradio 6 moved theme/css/js from Blocks() to launch(); support both."""
    params = inspect.signature(gr.Blocks.launch).parameters
    blocks_kw, launch_kw = {}, {}
    for k, v in {"theme": THEME, "css": CSS, "js": JS}.items():
        (launch_kw if k in params else blocks_kw)[k] = v
    return blocks_kw, launch_kw


def build_ui(blocks_kw=None):
    weights = list_weights()
    default = next((w for w in weights if "proposed" in w.lower()), weights[0] if weights else None)
    clahe_for = lambda n: bool(n and "proposed" in n.lower())

    with gr.Blocks(title="Eye State & Drowsiness", **(blocks_kw or {})) as demo:
        gr.Markdown("# Eye State & Drowsiness\nReal-time open/closed eye detection with a drowsiness alert.", elem_id="head")
        tracker = gr.State(DrowsinessTracker())

        with gr.Row(elem_id="controls", equal_height=True):
            model_dd = gr.Dropdown(weights, value=default, label="Model", scale=3, min_width=200)
            clahe_cb = gr.Checkbox(value=clahe_for(default), label="CLAHE", scale=1, min_width=90)
            conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence", scale=2, min_width=160)
            alert_s = gr.Slider(0.5, 5.0, value=1.5, step=0.1, label="Alert after (s)", scale=2, min_width=160)
            imgsz = gr.Dropdown([320, 416, 480, 640], value=640, label="Size (px)", scale=1, min_width=100)
        model_dd.input(clahe_for, model_dd, clahe_cb)      # CLAHE on for the proposed model, off for baselines
        demo.load(clahe_for, model_dd, clahe_cb)

        with gr.Tabs():
            with gr.Tab("Live"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        out = gr.Image(type="numpy", interactive=False, show_label=False, height=470, elem_id="stage",
                                       placeholder="Allow camera access, then press the camera button on the right")
                    with gr.Column(scale=1, min_width=232):
                        status = gr.HTML(status_html(None))
                        metrics = gr.HTML(metrics_html(None, 0))
                        cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Camera", height=170)
                        reset = gr.Button("Reset counters")
                cam.stream(stream_frame,
                           [cam, model_dd, clahe_cb, conf, imgsz, alert_s, tracker],
                           [out, status, metrics, tracker],
                           stream_every=0.1, time_limit=1800)
                reset.click(lambda: (DrowsinessTracker(), status_html(None), metrics_html(None, 0)),
                            None, [tracker, status, metrics])

            with gr.Tab("Upload"):
                with gr.Row():
                    up = gr.Image(sources=["upload"], type="numpy", label="Input image", height=420)
                    up_out = gr.Image(type="numpy", interactive=False, label="Detections", height=420)
                table = gr.Dataframe(headers=["class", "conf", "x1", "y1", "x2", "y2"], interactive=False)
                gr.Button("Detect", variant="primary").click(
                    predict_image, [up, model_dd, clahe_cb, conf, imgsz], [up_out, table])

            with gr.Tab("About"):
                gr.Markdown(ABOUT)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a temporary public link")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    if not list_weights():
        print(f"[!] No .pt files in {WEIGHTS_DIR}. Copy your best.pt there (e.g. weights/proposed_best.pt).")
    blocks_kw, launch_kw = ui_kwargs()
    build_ui(blocks_kw).queue().launch(server_name="127.0.0.1", server_port=args.port, share=args.share, **launch_kw)