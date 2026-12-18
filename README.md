# Face Log-In

A lightweight, real-time facial registration and recognition desktop application built to run locally on **CPU** using ONNX Runtime, FAISS vector search, temporal face tracking, and passive anti-spoofing.

---

## Features

- **Face Registration Window**
  - Live webcam feed with face detection, 5-point facial landmark alignment, and quality checks (minimum face size, Laplacian sharpness, and frontal pose).
  - Optional passive liveness verification during enrollment to reject screen or printed-photo spoofs.
  - Supports single-shot or automated multi-sample capture (`Auto-Capture`) per person, saving L2-normalized 512-d embeddings and a face thumbnail locally.
- **Live Recognition Window**
  - Real-time bounding boxes, recognized **Name**, and key diagnostic telemetry:
    - **Similarity Score (%)** — Cosine similarity from `FAISS` (`IndexFlatIP` on normalized vectors).
    - **Liveness Status (`REAL` / `SPOOF`)** — One-shot anti-spoofing evaluation per tracked face.
    - **Track ID** — Persistent ID across frames via `ByteTrack` to reduce redundant inference and prevent label flickering.
    - **Runtime Telemetry** — Live FPS and per-stage latency breakdown (detection, tracking, liveness, embedding).
    - **Profile & Event Log** — Role label, enrollment date, sample count, adjustable similarity threshold slider, and timestamped recognition log.
- **Local-First Storage**
  - All embeddings (`data/faces.index`), user metadata (`data/users.json`), and thumbnails (`data/thumbnails/`) remain strictly on local disk.

---

## Architecture & Software Stack

| Component | Technology / Model | Purpose |
| :--- | :--- | :--- |
| **Inference Runtime** | **ONNX Runtime** (`onnxruntime`, CPU Execution Provider) | Lightweight cross-platform CPU inference without GPU or heavy training framework overhead. |
| **Face Detection & Landmarks** | **SCRFD-500M** (`det_500m.onnx`) | Single-pass bounding-box detection and 5 facial landmarks (eyes, nose, mouth corners) for `112×112` affine alignment. |
| **Face Embeddings** | **MobileFaceNet** (`w600k_mbf.onnx`) | Extracts L2-normalized 512-d feature vectors from aligned face crops. |
| **Temporal Tracking** | **ByteTrack** (`NumPy` + `SciPy` Kalman / IoU) | Two-stage IoU/Kalman association assigning stable `track_id`s across frames (no visual ReID model). |
| **Anti-Spoofing (Liveness)** | **MiniFASNetV2** (`MiniFASNetV2.onnx`) | Passive liveness check run once per `track_id` (and re-triggered on major scale/aspect changes). |
| **Vector Search** | **FAISS** (`faiss-cpu`, `IndexFlatIP`) | Exact inner-product / cosine-similarity search (~2 MB RAM per 1,000 normalized 512-d FP32 vectors). |
| **Desktop GUI & Video** | **CustomTkinter**, **OpenCV**, **Pillow** | Responsive desktop interface with dedicated registration and live recognition windows. |
| **Testing** | **pytest** | Automated unit tests for detection, alignment, embeddings, FAISS store, tracking, liveness, and overlays. |

### Pipeline Overview

```text
Webcam Frame
   │
   ▼
SCRFD-500M (ONNX Runtime CPU) ──► Bounding Boxes + 5 Landmarks
   │
   ▼
ByteTrack (Kalman + 2-Stage IoU) ──► Stable track_id
   │
   ├──► [New track / major scale shift] MiniFASNetV2 ──► Liveness (REAL / SPOOF)
   │
   └──► [New track / refresh interval]
           5-Point Alignment (112×112) ─► MobileFaceNet ─► 512-d Vector ─► FAISS IndexFlatIP ─► Identity + Score
```

---

## Minimum Hardware Requirements

This system is designed to execute on standard CPU-only hardware (no dedicated GPU required):

| Requirement | Minimum |
| :--- | :--- |
| **Processor (CPU)** | 64-bit `x86_64` CPU with **AVX2** support (or `ARM64`), 2+ cores |
| **Memory (RAM)** | **4 GB** system RAM (~400 MB free during execution) |
| **Storage** | **500 MB** free disk space (Python dependencies, ~18 MB ONNX weights, and local FAISS index) |
| **Camera** | Built-in or USB webcam supporting at least `640×480` at 15+ FPS |
| **Operating System** | Windows 10/11 (64-bit), Linux (`x86_64` with Tk / X11 or Wayland), or macOS |
| **Network** | Internet access required once during installation to fetch Python packages and ONNX models; runs offline afterward |

---

## Project Structure

```text
Face_log_in/
├── app/
│   ├── main.py                # Application entry point, launcher & profile manager
│   ├── camera.py              # Webcam capture helper (DirectShow on Windows)
│   ├── renderer.py            # OpenCV overlay rendering for registration & recognition
│   ├── ui_register.py         # Face registration window
│   └── ui_recognize.py        # Live recognition window
├── core/
│   ├── config.py              # Paths, thresholds, and ONNX Runtime session configuration
│   ├── detector.py            # SCRFD-500M detector, 5-point alignment & quality checks
│   ├── embedder.py            # MobileFaceNet (w600k_mbf) embedding extractor
│   ├── tracker.py             # ByteTrack Kalman + two-stage IoU tracker
│   ├── antispoof.py           # MiniFASNetV2 passive anti-spoofing classifier
│   ├── vector_store.py        # FAISS IndexFlatIP + JSON metadata & thumbnail storage
│   └── pipeline.py            # End-to-end recognition and registration pipeline
├── models/                    # ONNX weights (git-ignored; populated by download script)
├── data/                      # Local FAISS index, metadata & thumbnails (git-ignored)
├── scripts/
│   └── download_models.py     # Downloads SCRFD-500M, w600k_mbf, and MiniFASNetV2 ONNX models
├── tests/                     # Unit tests
├── pyproject.toml             # Project dependencies and pytest configuration
└── README.md
```

---

## Installation Guide

### Prerequisites

- **Git**
- **Python `3.11` or `3.12`** (Python `3.12` with Tkinter is recommended so prebuilt wheels for `faiss-cpu` and `onnxruntime` install without C++ compilation)
- **`uv`** (recommended) or standard **`pip`**

### Option A — Install with `uv` (Recommended)

```powershell
# 1. Clone the repository
git clone https://github.com/LAguirr/Face_log_in.git
cd Face_log_in

# 2. Create and activate a virtual environment (Python 3.12)
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
# On macOS / Linux: source .venv/bin/activate

# 3. Install project and test dependencies
uv pip install -r pyproject.toml --extra dev

# 4. Download the ONNX models into ./models/
python scripts/download_models.py
```

### Option B — Install with `venv` and `pip`

```powershell
# 1. Clone the repository
git clone https://github.com/LAguirr/Face_log_in.git
cd Face_log_in

# 2. Create and activate a virtual environment (Python 3.11 or 3.12)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
# On macOS / Linux: python3.12 -m venv .venv && source .venv/bin/activate

# 3. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install customtkinter>=5.2.2 faiss-cpu>=1.8.0 "numpy>=1.26.0,<2.3.0" onnxruntime>=1.18.0 opencv-python>=4.9.0 pillow>=10.3.0 scipy>=1.13.0 pytest>=8.0.0

# 4. Download the ONNX models into ./models/
python scripts/download_models.py
```

> **Windows PowerShell tip:** If activating `.venv\Scripts\Activate.ps1` is blocked by execution policy, you can either run commands directly with `.venv\Scripts\python.exe` or enable user scripts via `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

---

## Usage

1. **Start the application:**
   ```powershell
   python -m app.main
   ```
2. **Register a face:**
   - Click **Register New Face**.
   - Enter a **Full Name** (and optional Role/Label).
   - Center your face in front of the camera until the status turns green (`Ready to capture`), then click **Auto-Capture (5)** or **Capture 1 Sample**.
   - Click **Save Face Profile**.
3. **Run live recognition:**
   - Close the registration window and click **Start Live Recognition**.
   - View the live bounding box, matched **Name**, **Similarity (%)**, **Liveness (`REAL` / `SPOOF`)**, **Track ID**, **FPS / latency**, and the **Recognition Log**.
   - Use the **Similarity Threshold** slider (`0.30`–`0.75`) or toggle **Liveness** / **Mirror** live as needed.
   - If you have multiple cameras, adjust the **Camera Index** (`0`, `1`, ...) on the main launcher before opening a window.

### Running Tests

```powershell
pytest -v
```

---

## Privacy Notice

All video processing occurs locally on your device. Only mathematical face embeddings (512-d vectors), user labels, and optional aligned thumbnails are stored in `data/`, which is excluded from Git by [.gitignore](.gitignore).
