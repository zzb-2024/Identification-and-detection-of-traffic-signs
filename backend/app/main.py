from __future__ import annotations

import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import ALLOWED_IMAGE_SUFFIXES, DATA_DIR, RUNS_DIR, UPLOAD_DIR, ensure_data_dirs, get_cors_origins
from app.schemas import (
    GalleryResponse,
    HealthResponse,
    InferenceResponse,
    ModelInfo,
    ModelsResponse,
    RunCurveResponse,
    RunsSummaryResponse,
)
from app.services.gallery_service import load_gallery_items
from app.services.inference_service import run_inference
from app.services.experiment_registry import (
    get_default_model_id, get_model_or_none, list_models,
    load_run_curve, load_runs_summary,
)


ensure_data_dirs()

app = FastAPI(title="Night Traffic Sign Demo API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/media", StaticFiles(directory=str(DATA_DIR)), name="media")
app.mount("/runs", StaticFiles(directory=str(RUNS_DIR)), name="runs")


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.get("/api/models", response_model=ModelsResponse)
def models() -> ModelsResponse:
    model_items = [
        ModelInfo(
            model_id=model.model_id,
            display_name=model.display_name,
            description=model.description,
            available=model.exists,
            weight_path=str(model.weight_path),
        )
        for model in list_models()
    ]
    return ModelsResponse(default_model_id=get_default_model_id(), models=model_items)


@app.get("/api/runs/summary", response_model=RunsSummaryResponse)
def runs_summary() -> RunsSummaryResponse:
    return RunsSummaryResponse(runs=load_runs_summary())


@app.get("/api/runs/{run_id}/curve", response_model=RunCurveResponse)
def run_curve(run_id: str) -> RunCurveResponse:
    payload = load_run_curve(run_id)
    if payload is None:
        raise HTTPException(status_code=404, detail=f"训练记录不存在: {run_id}")
    return RunCurveResponse(**payload)


@app.get("/api/runs/{run_id}/assets")
def run_assets(run_id: str) -> dict:
    entry = get_model_or_none(run_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"实验不存在: {run_id}")
    png_url = f"/runs/{run_id}/results.png" if (RUNS_DIR / run_id / "results.png").is_file() else None
    csv_url = f"/runs/{run_id}/results.csv" if (RUNS_DIR / run_id / "results.csv").is_file() else None
    return {"run_id": run_id, "results_png_url": png_url, "results_csv_url": csv_url}


@app.get("/api/gallery", response_model=GalleryResponse)
def gallery() -> GalleryResponse:
    return GalleryResponse(items=load_gallery_items())


def _save_upload(file: UploadFile) -> tuple[Path, str]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_IMAGE_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"不支持的图片格式: {suffix}")

    request_id = uuid.uuid4().hex
    output_path = UPLOAD_DIR / f"{request_id}{suffix}"
    with output_path.open("wb") as fp:
        shutil.copyfileobj(file.file, fp)
    return output_path, f"/media/uploads/{output_path.name}"


@app.post("/api/infer/image", response_model=InferenceResponse)
def infer_image(
    image: UploadFile = File(...),
    model_id: Optional[str] = Form(None),
    conf: float = Form(0.25),
    iou: float = Form(0.7),
    imgsz: int = Form(640),
) -> InferenceResponse:
    selected_model_id = model_id or get_default_model_id()
    if not selected_model_id:
        raise HTTPException(status_code=503, detail="无可用模型，请先准备权重文件。")

    model_def = get_model_or_none(selected_model_id)
    if model_def is None:
        raise HTTPException(status_code=400, detail=f"模型不存在: {selected_model_id}")
    if not model_def.exists:
        raise HTTPException(status_code=400, detail=f"模型权重缺失: {model_def.weight_path}")

    if conf <= 0 or conf > 1:
        raise HTTPException(status_code=400, detail="conf 必须在 (0, 1] 范围内。")
    if iou <= 0 or iou > 1:
        raise HTTPException(status_code=400, detail="iou 必须在 (0, 1] 范围内。")
    if imgsz < 320 or imgsz > 2048:
        raise HTTPException(status_code=400, detail="imgsz 必须在 [320, 2048] 范围内。")

    image_path, image_url = _save_upload(image)
    try:
        result = run_inference(
            image_path=image_path,
            image_url=image_url,
            model_id=selected_model_id,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"推理失败: {exc}") from exc

    return InferenceResponse(
        request_id=result.request_id,
        model_id=result.model_id,
        model_name=result.model_name,
        original_image_url=result.original_image_url,
        overlay_image_url=result.overlay_image_url,
        mask_image_url=result.mask_image_url,
        image_width=result.image_width,
        image_height=result.image_height,
        detection_count=result.detection_count,
        mask_count=result.mask_count,
        inference_ms=result.inference_ms,
        detections=result.detections,
    )

