"""Central configuration and ONNX Runtime session factory."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import onnxruntime as ort

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass(slots=True)
class AppConfig:
    """Runtime paths, model parameters, and recognition thresholds."""

    root_dir: Path = ROOT_DIR
    models_dir: Path = field(default_factory=lambda: ROOT_DIR / "models")
    data_dir: Path = field(default_factory=lambda: ROOT_DIR / "data")

    # Model filenames
    detector_model_name: str = "det_500m.onnx"
    embedder_model_name: str = "w600k_mbf.onnx"
    antispoof_model_name: str = "MiniFASNetV2.onnx"

    # ONNX Runtime CPU tuning (balanced for Intel 12th-gen hybrid P/E cores)
    ort_intra_op_threads: int = 4
    ort_inter_op_threads: int = 1

    # SCRFD detector parameters
    det_input_size: tuple[int, int] = (640, 640)
    det_conf_threshold: float = 0.50
    det_nms_threshold: float = 0.40

    # Embedder & FAISS matching parameters
    embedding_dim: int = 512
    similarity_threshold: float = 0.45
    register_samples: int = 5
    min_face_size_px: int = 60
    min_sharpness_var: float = 40.0

    # Tracking & anti-spoofing parameters (used in Phase 4)
    refresh_interval_frames: int = 20
    liveness_threshold: float = 0.50

    # Camera defaults
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480

    @property
    def detector_model_path(self) -> Path:
        return self.models_dir / self.detector_model_name

    @property
    def embedder_model_path(self) -> Path:
        return self.models_dir / self.embedder_model_name

    @property
    def antispoof_model_path(self) -> Path:
        return self.models_dir / self.antispoof_model_name

    @property
    def faiss_index_path(self) -> Path:
        return self.data_dir / "faces.index"

    @property
    def metadata_path(self) -> Path:
        return self.data_dir / "users.json"

    @property
    def thumbnails_dir(self) -> Path:
        return self.data_dir / "thumbnails"


def create_ort_session(model_path: Path, config: AppConfig | None = None) -> ort.InferenceSession:
    """Create a CPU-optimized ONNX Runtime inference session."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Missing ONNX model: {model_path}. Run 'python scripts/download_models.py' first."
        )
    cfg = config or AppConfig()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = cfg.ort_intra_op_threads
    opts.inter_op_num_threads = cfg.ort_inter_op_threads
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
