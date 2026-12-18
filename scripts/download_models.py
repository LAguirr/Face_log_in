"""Download ONNX models required for Face Log-In into the local `models/` directory."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"

BUFFALO_SC_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
)
MINIFASNET_V2_URL = (
    "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx"
)

BUFFALO_FILES = ("det_500m.onnx", "w600k_mbf.onnx")
USER_AGENT = "FaceLogIn-ModelDownloader/0.1"


def _download_file(url: str, dest: Path) -> None:
    """Download a file from `url` to `dest` using a temporary `.part` file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    print(f"Downloading {url} -> {dest}")
    with urllib.request.urlopen(req, timeout=120) as response, tmp_path.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        downloaded = 0
        chunk_size = 1024 * 256
        while chunk := response.read(chunk_size):
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = downloaded * 100 / total
                print(
                    f"\r  {downloaded / (1024 * 1024):.2f} / {total / (1024 * 1024):.2f} MB ({pct:.1f}%)",
                    end="",
                    flush=True,
                )
    if total > 0:
        print()
    tmp_path.replace(dest)


def download_buffalo_sc(models_dir: Path, force: bool = False) -> None:
    """Download and extract SCRFD-500M and MobileFaceNet (`w600k_mbf`) ONNX weights."""
    missing = [
        name for name in BUFFALO_FILES if force or not (models_dir / name).is_file()
    ]
    if not missing:
        print("SCRFD-500M and w600k_mbf already present; skipping buffalo_sc.zip.")
        return

    tmp_dir = models_dir / "_tmp"
    zip_path = tmp_dir / "buffalo_sc.zip"
    try:
        _download_file(BUFFALO_SC_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.namelist()
            for target_name in BUFFALO_FILES:
                matches = [m for m in members if Path(m).name == target_name]
                if not matches:
                    raise FileNotFoundError(
                        f"Expected '{target_name}' inside buffalo_sc.zip, found: {members}"
                    )
                dest = models_dir / target_name
                with zf.open(matches[0]) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                print(f"Extracted {dest}")
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def download_minifasnet(models_dir: Path, force: bool = False) -> None:
    """Download MiniFASNetV2 ONNX anti-spoofing weights."""
    dest = models_dir / "MiniFASNetV2.onnx"
    if not force and dest.is_file() and dest.stat().st_size > 0:
        print("MiniFASNetV2.onnx already present; skipping.")
        return
    _download_file(MINIFASNET_V2_URL, dest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ONNX models for Face Log-In.")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help="Destination directory for ONNX models (default: ./models).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download models even if they already exist.",
    )
    args = parser.parse_args()

    args.models_dir.mkdir(parents=True, exist_ok=True)
    download_buffalo_sc(args.models_dir, force=args.force)
    download_minifasnet(args.models_dir, force=args.force)
    print("All models ready in:", args.models_dir)


if __name__ == "__main__":
    main()
