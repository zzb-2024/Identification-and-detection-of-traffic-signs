from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    timestamp: str


class ModelInfo(BaseModel):
    model_id: str
    display_name: str
    description: str
    task: str = "segment"
    available: bool
    weight_path: str


class ModelsResponse(BaseModel):
    default_model_id: Optional[str]
    models: list[ModelInfo]


class MetricSet(BaseModel):
    box_map50: float = Field(description="Percentage value.")
    box_map50_95: float = Field(description="Percentage value.")
    mask_map50: float = Field(description="Percentage value.")
    mask_map50_95: float = Field(description="Percentage value.")


class RunSummaryItem(BaseModel):
    run_id: str
    display_name: str
    epochs: int
    status: str
    final_metrics: MetricSet
    best_metrics: MetricSet
    best_epoch: int
    score_final: float
    score_best: float


class RunsSummaryResponse(BaseModel):
    runs: list[RunSummaryItem]


class RunCurvePoint(BaseModel):
    epoch: int
    box_map50: float
    box_map50_95: float
    mask_map50: float
    mask_map50_95: float


class RunCurveResponse(BaseModel):
    run_id: str
    display_name: str
    points: list[RunCurvePoint]


class GalleryItem(BaseModel):
    item_id: str
    title: str
    note: str
    original_url: str
    overlay_url: str
    mask_url: Optional[str] = None


class GalleryResponse(BaseModel):
    items: list[GalleryItem]


class DetectionItem(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class InferenceResponse(BaseModel):
    request_id: str
    model_id: str
    model_name: str
    original_image_url: str
    overlay_image_url: str
    mask_image_url: str
    image_width: int
    image_height: int
    detection_count: int
    mask_count: int
    inference_ms: float
    detections: list[DetectionItem]
