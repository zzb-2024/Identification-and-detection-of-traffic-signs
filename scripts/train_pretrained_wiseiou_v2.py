"""
YOLOv8n-seg 预训练 + Wise-IoU v3 + box权重校准

基于 v8_pretrained_wiseiou 的结果调整：
  - 分割已经很好（Mask mAP50=85.10%, mAP50-95=40.13%）→ 完全不动
  - 检测掉了（Box mAP50-95: 73.89→69.38）→ 原因是 Wise-IoU loss 量级比 CIoU 高26%
  - 修复方式：将 box 权重从 7.5 降到 6.0，使 box loss 的等效贡献对齐 jichu

计算依据：
  jichu (CIoU):   box=7.5 × box_loss=0.79 = 5.93（等效贡献）
  wiseiou 旧版:   box=7.5 × box_loss=1.00 = 7.50（偏高26%，挤压了其他loss）
  wiseiou 本版:   box=6.0 × box_loss=1.00 = 6.00（对齐jichu）

与上一版唯一差异：box=7.5 → box=6.0
分割相关的所有配置（cos_lr、mixup、degrees、hsv_v、seg loss）完全不动
"""
import os
import math

tsr_path = r"D:\Anaconda\envs\tsr"
os.environ["PATH"] = os.pathsep.join([
    tsr_path,
    os.path.join(tsr_path, "Scripts"),
    os.path.join(tsr_path, "Library", "bin"),
    r"D:\Anaconda\condabin",
])
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_YAML  = os.path.join(PROJECT_ROOT, "dataset", "data.yaml")
RUN_DIR    = os.path.join(PROJECT_ROOT, "runs-clean", "v8")
RUN_NAME   = "v8_pretrained_wiseiou_v2"
SEG_PT     = os.path.join(PROJECT_ROOT, "yolov8n-seg.pt")

os.makedirs(RUN_DIR, exist_ok=True)


# ============================================================
#  Wise-IoU v3 实现（与上一版完全一致）
# ============================================================
def wise_iou_v3(box1, box2, xywh=False, eps=1e-7):
    """Wise-IoU v3: 动态非单调聚焦机制 (arXiv:2301.10051)"""
    if xywh:
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        w1_, h1_, w2_, h2_ = w1 / 2, h1 / 2, w2 / 2, h2 / 2
        b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1_, x1 + w1_, y1 - h1_, y1 + h1_
        b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2_, x2 + w2_, y2 - h2_, y2 + h2_
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps

    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * \
            (b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)).clamp_(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
    ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
    c2 = cw.pow(2) + ch.pow(2) + eps
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2) +
            (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)) / 4

    with torch.no_grad():
        loss_base = 1.0 - iou + rho2 / c2
        mean_loss = loss_base.mean().clamp(min=eps)
        focusing = (mean_loss / loss_base.clamp(min=eps)).clamp(min=0.01, max=2.0)

    wise_loss = focusing * (1.0 - iou + rho2 / c2)
    return 1.0 - wise_loss


# ============================================================
#  Patch BboxLoss: CIoU → Wise-IoU v3
# ============================================================
def patch_bbox_loss():
    from ultralytics.utils.loss import BboxLoss

    def new_forward(self, pred_dist, pred_bboxes, anchor_points,
                    target_bboxes, target_scores, target_scores_sum, fg_mask):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)

        iou = wise_iou_v3(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        if self.dfl_loss:
            from ultralytics.utils.tal import bbox2dist
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max),
                                     target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl

    BboxLoss.forward = new_forward
    print("✓ 已替换 BboxLoss: CIoU → Wise-IoU v3")


# ============================================================
#  训练
# ============================================================
def train():
    print("=" * 60)
    print("YOLOv8n-seg 预训练 + Wise-IoU v3 + box权重校准")
    print("与上一版唯一差异: box=7.5 → box=6.0")
    print("分割配置完全不动")
    print(f"输出: {os.path.join(RUN_DIR, RUN_NAME)}")
    print("=" * 60)

    patch_bbox_loss()

    from ultralytics import YOLO
    model = YOLO(SEG_PT)

    model.train(
        data            = DATA_YAML,
        epochs          = 120,
        imgsz           = 640,
        batch           = 16,
        device          = 0,
        workers         = 8,
        amp             = True,
        cache           = False,
        # --- 学习率（不动）---
        lr0             = 0.01,
        lrf             = 0.01,
        cos_lr          = True,
        warmup_epochs   = 3.0,
        warmup_momentum = 0.8,
        # --- 优化器（不动）---
        optimizer       = "auto",
        momentum        = 0.937,
        weight_decay    = 0.0005,
        # --- loss 权重 ---
        box             = 6.0,             # ★ 唯一改动：7.5→6.0，补偿Wise-IoU量级偏高
        # --- 数据增强（完全不动）---
        hsv_h           = 0.015,
        hsv_s           = 0.7,
        hsv_v           = 0.5,
        mosaic          = 1.0,
        mixup           = 0.1,
        degrees         = 5.0,
        translate       = 0.1,
        scale           = 0.5,
        fliplr          = 0.5,
        erasing         = 0.4,
        close_mosaic    = 10,
        patience        = 100,
        project         = RUN_DIR,
        name            = RUN_NAME,
        exist_ok        = True,
        val             = True,
        save            = True,
        plots           = True,
    )

    print("=" * 60)
    print(f"训练完成！结果: {os.path.join(RUN_DIR, RUN_NAME)}")
    print("=" * 60)


if __name__ == "__main__":
    train()
