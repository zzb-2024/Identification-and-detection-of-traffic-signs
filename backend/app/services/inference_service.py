from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import OUTPUT_DIR
from app.services.experiment_registry import ExperimentEntry as ModelDefinition, get_model_or_none
from app.services import compat_modules  # noqa: F401  注入自定义 nn.Module 到 __main__


@dataclass
class InferenceResult:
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
    detections: list[dict]


_MODEL_CACHE: dict[str, object] = {}
_MODEL_LOCK = threading.Lock()


def _load_model(model_def: ModelDefinition):
    with _MODEL_LOCK:
        if model_def.model_id in _MODEL_CACHE:
            return _MODEL_CACHE[model_def.model_id]

        from ultralytics import YOLO

        model = YOLO(str(model_def.weight_path))
        _MODEL_CACHE[model_def.model_id] = model
        return model


def _build_mask_image(result, output_path: Path) -> int:
    if result.masks is None or result.masks.data is None:
        h, w = result.orig_shape
        empty = np.zeros((h, w), dtype=np.uint8)
        Image.fromarray(empty, mode="L").save(output_path)
        return 0

    mask_data = result.masks.data.detach().cpu().numpy()
    union_mask = (mask_data.max(axis=0) * 255).astype(np.uint8)
    Image.fromarray(union_mask, mode="L").save(output_path)
    return int(mask_data.shape[0])


def _extract_detections(result) -> list[dict]:
    if result.boxes is None or result.boxes.xyxy is None:
        return []

    boxes = result.boxes.xyxy.detach().cpu().numpy()
    confs = result.boxes.conf.detach().cpu().numpy() if result.boxes.conf is not None else np.zeros(len(boxes))
    class_ids = (
        result.boxes.cls.detach().cpu().numpy().astype(int) if result.boxes.cls is not None else np.zeros(len(boxes), dtype=int)
    )
    names = result.names if isinstance(result.names, dict) else {}

    detections: list[dict] = []
    for idx, box in enumerate(boxes):
        cls_id = int(class_ids[idx]) if idx < len(class_ids) else 0
        detections.append(
            {
                "class_id": cls_id,
                "class_name": str(names.get(cls_id, f"class_{cls_id}")),
                "confidence": round(float(confs[idx]), 4) if idx < len(confs) else 0.0,
                "x1": round(float(box[0]), 2),
                "y1": round(float(box[1]), 2),
                "x2": round(float(box[2]), 2),
                "y2": round(float(box[3]), 2),
            }
        )
    return detections


def run_inference(
    *,
    image_path: Path,
    image_url: str,
    model_id: str,
    conf: float,
    iou: float,
    imgsz: int,
) -> InferenceResult:
    model_def = get_model_or_none(model_id)
    if model_def is None:
        raise ValueError(f"未知模型 ID: {model_id}")
    if not model_def.exists:
        raise FileNotFoundError(f"模型权重不存在: {model_def.weight_path}")

    model = _load_model(model_def)
    results = model.predict(
        source=str(image_path),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        verbose=False,
    )
    if not results:
        raise RuntimeError("推理结果为空")

    result = results[0]
    request_id = uuid.uuid4().hex

    overlay_path = OUTPUT_DIR / f"{request_id}_overlay.jpg"
    mask_path = OUTPUT_DIR / f"{request_id}_mask.png"

    overlay_bgr = result.plot()
    overlay_rgb = overlay_bgr[..., ::-1]
    Image.fromarray(overlay_rgb).save(overlay_path)

    mask_count = _build_mask_image(result, mask_path)
    detections = _extract_detections(result)
    inference_ms = round(float(result.speed.get("inference", 0.0)), 2) if isinstance(result.speed, dict) else 0.0

    return InferenceResult(
        request_id=request_id,
        model_id=model_def.model_id,
        model_name=model_def.display_name,
        original_image_url=image_url,
        overlay_image_url=f"/media/outputs/{overlay_path.name}",
        mask_image_url=f"/media/outputs/{mask_path.name}",
        image_width=int(result.orig_shape[1]),
        image_height=int(result.orig_shape[0]),
        detection_count=len(detections),
        mask_count=mask_count,
        inference_ms=inference_ms,
        detections=detections,
    )
