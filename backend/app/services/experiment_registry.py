from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from app.config import PROJECT_ROOT


@dataclass(frozen=True)
class ExperimentEntry:
    exp_id: str
    display_name: str
    description: str
    weight_path: Path
    csv_path: Path

    # ── 兼容 inference_service 使用的字段名 ──
    @property
    def model_id(self) -> str:
        return self.exp_id

    @property
    def exists(self) -> bool:
        return self.weight_path.is_file()


def _r(exp_id: str) -> str:
    return f"runs-clean/{exp_id}"


def _w(exp_id: str) -> Path:
    return PROJECT_ROOT / _r(exp_id) / "weights" / "best.pt"


def _c(exp_id: str) -> Path:
    return PROJECT_ROOT / _r(exp_id) / "results.csv"


EXPERIMENTS: tuple[ExperimentEntry, ...] = (
    ExperimentEntry(
        exp_id="v8_overall_best",
        display_name="综合最优（EMA 注意力）",
        description="Box mAP50-95 73.90% · Mask mAP50-95 35.83% · 综合得分最高，推荐部署",
        weight_path=_w("v8_overall_best"),
        csv_path=_c("v8_overall_best"),
    ),
    ExperimentEntry(
        exp_id="v8_detection_best",
        display_name="检测最优（Dice + Focal 损失）",
        description="Box mAP50-95 73.98% · 检测框定位最准",
        weight_path=_w("v8_detection_best"),
        csv_path=_c("v8_detection_best"),
    ),
    ExperimentEntry(
        exp_id="v8_segmentation_best",
        display_name="分割最优（Wise-IoU v3）",
        description="Mask mAP50 85.10% · Mask mAP50-95 40.13% · 实例分割边界最佳",
        weight_path=_w("v8_segmentation_best"),
        csv_path=_c("v8_segmentation_best"),
    ),
    ExperimentEntry(
        exp_id="v8_baseline",
        display_name="YOLOv8 基线",
        description="标准 YOLOv8n-seg，未做任何改进，作为消融对照",
        weight_path=_w("v8_baseline"),
        csv_path=_c("v8_baseline"),
    ),
    ExperimentEntry(
        exp_id="v11_baseline",
        display_name="YOLO11 基线（对照）",
        description="YOLO11n-seg 原版，不同主干结构的横向对照",
        weight_path=_w("v11_baseline"),
        csv_path=_c("v11_baseline"),
    ),
    ExperimentEntry(
        exp_id="v11_ema",
        display_name="YOLO11 + EMA 注意力",
        description="YOLO11n-seg 引入 EMA 注意力机制",
        weight_path=_w("v11_ema"),
        csv_path=_c("v11_ema"),
    ),
    ExperimentEntry(
        exp_id="v11_focaleriou_ema",
        display_name="YOLO11 + Focal-EIoU + EMA",
        description="YOLO11n-seg 同时引入 Focal-EIoU 损失与 EMA 注意力",
        weight_path=_w("v11_focaleriou_ema"),
        csv_path=_c("v11_focaleriou_ema"),
    ),
    ExperimentEntry(
        exp_id="v8_baseline_scratch",
        display_name="YOLOv8 从零训练基线",
        description="yolov8n-seg.yaml 从零训练，无预训练权重，作为对照",
        weight_path=_w("v8_baseline_scratch"),
        csv_path=_c("v8_baseline_scratch"),
    ),
    ExperimentEntry(
        exp_id="v8_nightseg_v3",
        display_name="YOLOv8 夜间分割 v3",
        description="自定义夜间分割架构 yolov8n-nightseg-v3，早期探索版本",
        weight_path=_w("v8_nightseg_v3"),
        csv_path=_c("v8_nightseg_v3"),
    ),
    ExperimentEntry(
        exp_id="v8_pretrained_focaleriou",
        display_name="YOLOv8 + Focal-EIoU",
        description="YOLOv8n-seg 预训练权重 + Focal-EIoU 损失函数",
        weight_path=_w("v8_pretrained_focaleriou"),
        csv_path=_c("v8_pretrained_focaleriou"),
    ),
    ExperimentEntry(
        exp_id="v8_pretrained_wiseiou_v2",
        display_name="YOLOv8 + Wise-IoU v2",
        description="YOLOv8n-seg 预训练权重 + Wise-IoU v2，v3 的前一版本",
        weight_path=_w("v8_pretrained_wiseiou_v2"),
        csv_path=_c("v8_pretrained_wiseiou_v2"),
    ),
    ExperimentEntry(
        exp_id="v11_archive_focaleriou_ema",
        display_name="YOLO11 + Focal-EIoU + EMA（归档版）",
        description="YOLO11n-seg-ema 架构 + Focal-EIoU，归档早期实验",
        weight_path=_w("v11_archive_focaleriou_ema"),
        csv_path=_c("v11_archive_focaleriou_ema"),
    ),
)


# ── 供 inference_service / main.py 使用 ──

def list_models() -> list[ExperimentEntry]:
    return list(EXPERIMENTS)


def get_model_or_none(model_id: str) -> ExperimentEntry | None:
    return next((e for e in EXPERIMENTS if e.exp_id == model_id), None)


def get_default_model_id() -> str | None:
    return next((e.exp_id for e in EXPERIMENTS if e.exists), None)


# ── 训练曲线 / 汇总（原 runs_summary_service 逻辑） ──

def _to_pct(value: str) -> float:
    try:
        return round(float(value) * 100.0, 2)
    except (TypeError, ValueError):
        return 0.0


def _metrics_from_row(row: dict[str, str]) -> dict[str, float]:
    return {
        "box_map50": _to_pct(row.get("metrics/mAP50(B)", "0")),
        "box_map50_95": _to_pct(row.get("metrics/mAP50-95(B)", "0")),
        "mask_map50": _to_pct(row.get("metrics/mAP50(M)", "0")),
        "mask_map50_95": _to_pct(row.get("metrics/mAP50-95(M)", "0")),
    }


def _score(metrics: dict[str, float]) -> float:
    return round(metrics["box_map50_95"] + metrics["mask_map50_95"], 2)


def load_run_curve(run_id: str, max_points: int = 240) -> dict | None:
    entry = get_model_or_none(run_id)
    if entry is None or not entry.csv_path.is_file():
        return None

    points: list[dict] = []
    with entry.csv_path.open("r", encoding="utf-8", newline="") as fp:
        for row in csv.DictReader(fp):
            try:
                epoch = int(float(row.get("epoch", "0")))
            except (TypeError, ValueError):
                continue
            points.append({"epoch": epoch, **_metrics_from_row(row)})

    if len(points) > max_points:
        step = max(1, len(points) // max_points)
        points = points[::step]

    return {"run_id": entry.exp_id, "display_name": entry.display_name, "points": points}


def load_runs_summary() -> list[dict]:
    summaries: list[dict] = []
    for entry in EXPERIMENTS:
        if not entry.csv_path.is_file():
            continue

        rows: list[dict[str, str]] = []
        with entry.csv_path.open("r", encoding="utf-8", newline="") as fp:
            rows = list(csv.DictReader(fp))

        if not rows:
            continue

        final_row = rows[-1]
        best_row = max(
            rows,
            key=lambda r: _to_pct(r.get("metrics/mAP50-95(B)", "0"))
            + _to_pct(r.get("metrics/mAP50-95(M)", "0")),
        )
        final_metrics = _metrics_from_row(final_row)
        best_metrics = _metrics_from_row(best_row)

        summaries.append({
            "run_id": entry.exp_id,
            "display_name": entry.display_name,
            "epochs": int(float(final_row.get("epoch", "0"))),
            "status": "finished" if int(float(final_row.get("epoch", "0"))) >= 120 else "partial",
            "final_metrics": final_metrics,
            "best_metrics": best_metrics,
            "best_epoch": int(float(best_row.get("epoch", "0"))),
            "score_final": _score(final_metrics),
            "score_best": _score(best_metrics),
        })

    return summaries
