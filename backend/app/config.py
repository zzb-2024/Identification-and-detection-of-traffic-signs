from __future__ import annotations

import os
from pathlib import Path


APP_ROOT = Path(__file__).resolve().parent
BACKEND_ROOT = APP_ROOT.parent
PROJECT_ROOT = BACKEND_ROOT.parent

DATA_DIR = APP_ROOT / "data"
RUNS_DIR = PROJECT_ROOT / "runs-clean"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
GALLERY_DIR = DATA_DIR / "gallery"
ULTRALYTICS_DIR = DATA_DIR / "ultralytics"

os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_DIR))

ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

DEFAULT_CORS_ORIGINS = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:5174",
    "http://localhost:5174",
]


def get_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "")
    if not raw.strip():
        return DEFAULT_CORS_ORIGINS
    return [item.strip() for item in raw.split(",") if item.strip()]


def ensure_data_dirs() -> None:
    for path in (DATA_DIR, UPLOAD_DIR, OUTPUT_DIR, GALLERY_DIR, ULTRALYTICS_DIR):
        path.mkdir(parents=True, exist_ok=True)
