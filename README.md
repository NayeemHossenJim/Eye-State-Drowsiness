# Eye State & Drowsiness Demo (Gradio)

## Setup
1. From your results zip, copy `runs/Proposed_CLAHE_ECA/weights/best.pt` into `weights/` and rename it `proposed_best.pt`.
   (Optional: add baselines, e.g. `yolov8n_best.pt`, `yolo11n_best.pt`; the dropdown lists every .pt in `weights/`.)
2. If your notebook's `code/custom_attention.py` differs from the one here, replace this one with yours.
3. `pip install -r requirements.txt`
4. `python app.py` then open http://127.0.0.1:7860

## Tips for the presentation
- Run it locally on your laptop (no Wi-Fi needed). `--share` gives a temporary public link as backup.
- If it lags on CPU, set Inference size to 416 or 320.
- Keep the "Upload image" tab ready in case the webcam fails.
- Record a screen capture of a perfect run as a last-resort backup.
- Proposed model: CLAHE on. Baseline models: CLAHE off.
