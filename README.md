# Eye State and Drowsiness Detection

A real-time eye-state and drowsiness monitoring demo built with **Ultralytics YOLO**, **OpenCV**, and **Gradio**. The application detects open and closed eyes from a webcam or uploaded image and uses continuous eye-state history to estimate blinks, PERCLOS, and sustained closure alerts.


## Features

- Live webcam and image-upload inference
- Open-eye and closed-eye detection
- Configurable drowsiness alert threshold
- Blink counting and 10-second PERCLOS estimation
- Optional CLAHE contrast enhancement
- Adjustable confidence threshold and inference resolution
- Support for any Ultralytics `.pt` model placed in `weights/`
- Local-first operation with no required cloud API

## Model

The proposed model combines CLAHE preprocessing with an Efficient Channel Attention (ECA) module. Its implementation is included in `custom_attention.py`, and the model weight is stored at:

```text
weights/Proposed_CLAHE_ECA_best.pt
```

Additional models can be added to the `weights/` directory. They will appear automatically in the Gradio model selector.

### Evaluation Summary

Evaluation was performed on a test split containing 308 images.

| Model | mAP50 | mAP50-95 | Eye-state accuracy | Localization F1 | Parameters | FPS (Colab T4) |
|---|---:|---:|---:|---:|---:|---:|
| **Proposed: CLAHE + ECA** | 0.972 | 0.556 | **0.983** | **0.955** | 3.01 M | 142.6 |
| YOLOv8n | 0.976 | 0.559 | 0.978 | 0.951 | 3.01 M | 138.4 |
| YOLO11n | **0.984** | 0.539 | 0.980 | 0.946 | 2.59 M | 142.0 |
| Haar cascade | Not reported | Not reported | Not reported | 0.303 | Not applicable | 5.7 |

The proposed model is competitive with the YOLO baselines and substantially outperforms the classical Haar cascade baseline. FPS varies significantly with hardware and inference resolution.

## Requirements

- Python 3.12 or later
- A webcam for live monitoring
- A modern browser with camera permission support
- Optional: CUDA-compatible GPU for faster inference

## Installation

### Using `uv`

```powershell
uv sync
```

### Using `pip`

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The provided environment requires the proposed model weight at `weights/Proposed_CLAHE_ECA_best.pt`. If retraining produces a new weight, copy it into `weights/` or replace the existing file.

## Run the Application

Start the local Gradio server:

```powershell
python app.py
```

Open <http://127.0.0.1:7860> in a browser and allow camera access when prompted.

Run on a custom port:

```powershell
python app.py --port 7861
```

Create a temporary public link:

```powershell
python app.py --share
```

For the public-link option, use caution when sharing live camera data or images.

## Using the Interface

1. Select a model from the **Model** dropdown.
2. Enable **CLAHE** when using the proposed model.
3. Adjust **Confidence** to control detection sensitivity.
4. Set **Alert after** to the sustained closed-eye duration that should trigger an alert.
5. Choose an inference size to balance speed and accuracy.

The app provides two modes:

- **Live:** continuous webcam monitoring, blink counts, PERCLOS, FPS, and drowsiness alerts
- **Upload:** single-image inference with bounding boxes and a detection table

## Drowsiness Logic

Short eye closures are classified as blinks. An alert is triggered only after closed-eye detections remain sustained for the configured duration.

- **Blink:** closure lasting between 0.05 and 0.60 seconds
- **Drowsiness alert:** sustained closure exceeding the configured threshold
- **PERCLOS:** percentage of recent frames in which closed eyes were the dominant state
- **Lost detections:** briefly ignored to reduce false resets when eyes are missed

PERCLOS and alert thresholds should be calibrated for the intended environment and are not clinically validated.

## Project Structure

```text
Eye-State-Drowsiness/
├── app.py                  # Gradio application and inference UI
├── tracker.py              # Blink, PERCLOS, and alert tracking
├── custom_attention.py     # ECA and CBAM attention modules
├── requirements.txt        # Runtime dependencies
├── pyproject.toml          # Package and environment configuration
├── weights/
│   └── Proposed_CLAHE_ECA_best.pt
└── src/
    └── eye_demo/
        └── __init__.py
```

## Troubleshooting

**No model appears in the selector**

Confirm that at least one `.pt` file exists in `weights/`, then restart the application.

**The model does not load**

The proposed checkpoint requires `custom_attention.py`. Keep the file in the repository root and do not modify the `ECA` or `CBAMAttn` class names used during loading.

**The webcam is unavailable**

Allow browser camera permissions, confirm that another application is not using the camera, and try the **Upload** tab.

**Inference is slow**

Lower the **Size** setting to 416 or 320, reduce the browser viewport size, or use a CUDA-compatible GPU.

**No detections are shown**

Improve lighting, face the camera directly, and lower the confidence threshold.

## Privacy

By default, the application processes webcam frames locally in the running Python process and browser session. It does not include a remote database or image-upload service. If `--share` is enabled or a third-party deployment is used, network access and retention policies should be reviewed before using personal images or video.

## License

This project is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE) for the full license text.
