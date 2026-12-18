# Face Log-In — Real-Time CPU Facial Recognition System

A lightweight, real-time facial registration and recognition desktop application designed to run efficiently on **CPU-only hardware** (no dedicated GPU required). Built with ONNX Runtime, FAISS vector search, temporal multi-face tracking, and passive liveness (anti-spoofing) detection.

> **Status:** MVP Implemented (Phases 1–5 complete; see [Roadmap](#roadmap))

---

## Key Features

- **Register Face Window**
  - Live webcam feed with real-time face detection, 5-point landmark alignment, and quality checks (minimum face size, sharpness/blur, and frontal alignment).
  - Captures one or multiple face samples per user, runs anti-spoofing verification, extracts L2-normalized 512-d embeddings, and saves the profile (name + metadata + vector) locally.
- **Live Recognition Window**
  - Real-time camera stream displaying bounding boxes, recognized **Name**, and key diagnostic/security telemetry:
    - **Similarity Score (%)** — Cosine similarity from FAISS (`IndexFlatIP` on normalized vectors).
    - **Liveness Status (`REAL` / `SPOOF` / `CHECKING`)** — One-shot anti-spoofing check per tracked face ID.
    - **Track ID** — Persistent ID across frames via ByteTrack to prevent identity flickering and avoid redundant inference.
    - **Performance Metrics** — Live FPS and per-stage latency (ms).
    - **Profile & Event Details** — Registration date, matched sample count, and recent recognition log with timestamps.
- **Local-First & Lightweight**
  - All models, FAISS index files, and user metadata stay strictly on disk.
  - Designed for ~8 GB RAM laptops using `onnxruntime` CPU instead of heavy training frameworks.

---

## System Architecture & Model Stack

| Stage | Chosen Component | Why This Choice (CPU-Optimized) |
| :--- | :--- | :--- |
| **Detection & Alignment** | **SCRFD-500M** (`det_500m.onnx`, ONNX Runtime CPU) | Fast single-pass face bounding box + 5 facial landmarks (eyes, nose, mouth corners) for affine alignment (`112×112`). |
| **Temporal Tracking** | **ByteTrack** (motion/IoU Kalman tracking, no visual ReID) | Assigns stable `track_id`s across frames so recognition & liveness run only when needed rather than on every frame. |
| **Anti-Spoofing (Liveness)** | **MiniFASNetV2** (ONNX, triggered 1× per `track_id`) | Detects screen/print replay attacks when a track enters or changes pose significantly, minimizing CPU overhead. |
| **Feature Extraction** | **MobileFaceNet (`w600k_mbf.onnx`)** (InsightFace ONNX) | Outputs L2-normalized 512-d embeddings in milliseconds on CPU (~13 MB model; swappable with ArcFace R50 INT8). |
| **Vector Search** | **FAISS (`IndexFlatIP`)** in-memory + disk persistence | Exact cosine similarity search over normalized 512-d FP32 vectors (~2 MB RAM per 1,000 users). |
| **Desktop UI** | **CustomTkinter** + **OpenCV** + **Pillow** | Native, responsive webcam rendering with separate **Register** and **Recognize** windows and zero web-server overhead. |

### Processing Pipeline

```text
Webcam Frame
   │
   ▼
SCRFD-500M (ONNX CPU) ──► Bounding Boxes + 5 Landmarks
   │
   ▼
ByteTrack (IoU + Kalman) ──► Assigns stable track_id
   │
   ├──► [New track / pose change] MiniFASNetV2 ──► Liveness (REAL / SPOOF)
   │
   └──► [New track / refresh interval]
           Align (112×112) ─► MobileFaceNet (w600k_mbf) ─► 512-d L2 Vector ─► FAISS IndexFlatIP ─► Identity + Score
```

---

## Project Structure

```text
Face_log_in/
├── app/
│   ├── main.py                # Application entry point, launcher & profile management
│   ├── camera.py              # Low-latency webcam capture helper (DirectShow on Windows)
│   ├── renderer.py            # OpenCV bounding-box, landmark, and telemetry overlays
│   ├── ui_register.py         # Face registration window (name + quality/liveness + multi-sample capture)
│   └── ui_recognize.py        # Live recognition window (overlays + telemetry + event log)
├── core/
│   ├── config.py              # Thresholds, model paths, camera & ORT CPU settings
│   ├── detector.py            # SCRFD-500M ONNX inference, 5-point alignment & quality check
│   ├── embedder.py            # MobileFaceNet (w600k_mbf) ONNX inference
│   ├── tracker.py             # Lightweight ByteTrack implementation (track_id management)
│   ├── antispoof.py           # MiniFASNetV2 ONNX liveness check (1x per track_id)
│   ├── vector_store.py        # FAISS IndexFlatIP + JSON metadata + thumbnail persistence
│   └── pipeline.py            # Orchestrator connecting detector, tracker, liveness, embedder & FAISS
├── models/                    # Local ONNX weights (git-ignored, downloaded via script)
├── data/                      # Local FAISS index, metadata & face thumbnails (git-ignored)
├── scripts/
│   └── download_models.py     # Helper to fetch ONNX weights
├── tests/                     # Unit tests for detector, embedder, tracker, liveness, FAISS & UI overlays
├── pyproject.toml             # Project dependencies (uv / pip)
├── set up.txt                 # Initial architecture notes
└── README.md
```

---

## Minimum & Recommended Device Requirements

Face Log-In runs **100% locally on CPU** without a dedicated GPU.

| Component | Minimum | Recommended (Tested Baseline) |
| :--- | :--- | :--- |
| **Operating System** | Windows 10/11 (64-bit), Linux (x86_64 with Tk), or macOS | Windows 11 (64-bit) |
| **Processor (CPU)** | 64-bit x86_64 (AVX2) or ARM64, 2+ cores | Intel Core i5-1235U (12th Gen) or equivalent (~20 ms/frame detection) |
| **Memory (RAM)** | 4 GB system RAM (~350 MB free for app) | 8 GB+ system RAM |
| **Storage** | ~500 MB free space (dependencies + ~18 MB ONNX models + local FAISS DB) | 1 GB+ SSD |
| **Camera** | Any built-in or USB webcam (640×480 @ 15+ FPS) | 720p webcam with good front lighting |
| **Python** | Python `3.11` or `3.12` (with Tkinter) | Python `3.12` via `uv` |
| **Internet** | Required once for package & model download | Offline after setup |

---

## Installation Guide

### Prerequisites

- **Git** (`git --version`)
- **Python 3.11 or 3.12** (Python 3.12 is recommended so prebuilt wheels for `faiss-cpu` and `onnxruntime` install cleanly without C++ build tools)
- **`uv`** (recommended, fast Python package manager) *or* standard **`pip`**

### Option A — Install with `uv` (Recommended)

```powershell
# 1. Clone the repository
git clone https://github.com/LAguirr/Face_log_in.git
cd Face_log_in

# 2. Create and activate an isolated Python 3.12 virtual environment
uv venv --python 3.12 .venv
.venv\Scripts\Activate.ps1
# (macOS / Linux: source .venv/bin/activate)

# 3. Install dependencies (including pytest for tests)
uv pip install -r pyproject.toml --extra dev

# 4. Download the ONNX models into ./models/
python scripts/download_models.py
```

### Option B — Install with Standard `venv` + `pip`

```powershell
# 1. Clone the repository
git clone https://github.com/LAguirr/Face_log_in.git
cd Face_log_in

# 2. Create and activate a virtual environment (Python 3.11 or 3.12)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
# (macOS / Linux: python3.12 -m venv .venv && source .venv/bin/activate)

# 3. Install dependencies
python -m pip install --upgrade pip
pip install customtkinter>=5.2.2 faiss-cpu>=1.8.0 "numpy>=1.26.0,<2.3.0" onnxruntime>=1.18.0 opencv-python>=4.9.0 pillow>=10.3.0 scipy>=1.13.0 pytest>=8.0.0

# 4. Download the ONNX models into ./models/
python scripts/download_models.py
```

> **Windows PowerShell note:** If `.venv\Scripts\Activate.ps1` is blocked by execution policy, either run `.venv\Scripts\python.exe -m app.main` directly or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

---

## Quick Start & Usage

1. **Launch the app:**
   ```powershell
   python -m app.main
   ```
2. **Register your face:**
   - Click **Register New Face**.
   - Enter your **Full Name** (and optional Role/Label).
   - Center your face in the camera until the overlay turns green (`Ready to capture`), then click **Auto-Capture (5)** (or **Capture 1 Sample**).
   - Click **Save Face Profile**.
3. **Run live recognition:**
   - Close the registration window and click **Start Live Recognition**.
   - Your bounding box, **Name**, **Similarity (%)**, **Liveness (`REAL`/`SPOOF`)**, **Track ID**, live **FPS / latency**, and **Recognition Log** will appear in real time.
   - If using an external webcam, change the **Camera Index** (`0`, `1`, ...) on the launcher before opening a window.
4. **Run automated tests:**
   ```powershell
   pytest -v
   ```

---

## Recognition Display Data

In addition to the person's **Name**, the recognition window surfaces:

1. **Cosine Similarity (%)** & match decision (`Known` vs `Unknown` below threshold, e.g., `0.45–0.55`).
2. **Liveness Verdict** (`REAL` vs `SPOOF` + liveness confidence score).
3. **Track ID** (verifies temporal stability across frames).
4. **System Telemetry** (live FPS, detection/embedding latency in ms).
5. **User & Session Info** (enrollment timestamp, number of registered embeddings, and a live recognition event feed).

---

## Roadmap

- [x] **Phase 1 — Environment & Models:** Create `.venv` (Python 3.12), install dependencies (`onnxruntime`, `faiss-cpu`, `opencv-python`, `customtkinter`), and add model download script.
- [x] **Phase 2 — Core Vision Pipeline:** Implement `SCRFD-500M` detector + 5-point similarity alignment + `w600k_mbf` embedder.
- [x] **Phase 3 — Vector Database:** Implement `FAISS IndexFlatIP` store with L2 normalization and persistent JSON metadata & thumbnails.
- [x] **Phase 4 — Tracking & Anti-Spoofing:** Integrate `ByteTrack` (track-level identity caching) and one-shot `MiniFASNetV2` liveness detection per `track_id`.
- [x] **Phase 5 — Desktop UI (MVP):** Build launcher with **Register Face** window (name + multi-frame capture) and **Recognize Face** window (live overlay + telemetry panel + event log).
- [ ] **Phase 6 — Live Webcam QA & Extensions:** Optional CSV/attendance export, multi-user tuning, and real-camera threshold calibration.

---

## Privacy & Security Note

This project processes video frames locally and stores only mathematical facial embeddings (512-d vectors) and optional user thumbnails on your local machine. Ensure you have consent before enrolling individuals and keep `data/` excluded from version control.
