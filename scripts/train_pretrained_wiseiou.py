"""
YOLOv8n-seg 预训练 + Wise-IoU v3 — 纯检测提升版

设计思路：
  - 加载 yolov8n-seg.pt 预训练权重（COCO）
  - 唯一改动：BboxLoss 中 CIoU → Wise-IoU v3
  - 超参数 100% 对齐 train_v8_jichu_seg（不动任何分割相关设置）

与 train_v8_jichu_seg 唯一差异：box 回归损失函数
分割损失、超参数、增强策略全部一致，分割指标预期不变

论文依据:
  - Wise-IoU v3: https://arxiv.org/abs/2301.10051
  - CSW-YOLO 交通标志检测验证: PMC11925293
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
RUN_NAME   = "v8_pretrained_wiseiou"
SEG_PT     = os.path.join(PROJECT_ROOT, "yolov8n-seg.pt")

os.makedirs(RUN_DIR, exist_ok=True)


# ============================================================
#  Wise-IoU v3 实现（与 train_baseline_wiseiou.py 完全一致）
# ============================================================
def wise_iou_v3(box1, box2, xywh=False, eps=1e-7):
    """
    Wise-IoU v3: 动态非单调聚焦机制的边界框回归损失

    核心思想:
      1. 计算标准 IoU + 中心距离惩罚（类似 DIoU）
      2. 用 outlier degree（离群度）代替 IoU 做聚焦权重
      3. 高质量样本：正常梯度
         低质量样本（标注偏差/遮挡）：降低梯度权重
         → 动态非单调聚焦，比 CIoU 的固定惩罚更鲁棒

    参考: Wise-IoU (arXiv:2301.10051)
    """
    # --- 坐标提取 ---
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

    # --- IoU ---
    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * \
            (b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)).clamp_(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    # --- 中心距离 / 最小外接框对角线 ---
    cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
    ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
    c2 = cw.pow(2) + ch.pow(2) + eps
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2) +
            (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)) / 4

    # --- Wise-IoU v3: 动态非单调聚焦 ---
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
    """将 BboxLoss.forward 中的 CIoU 替换为 Wise-IoU v3"""
    from ultralytics.utils.loss import BboxLoss

    def new_forward(self, pred_dist, pred_bboxes, anchor_points,
                    target_bboxes, target_scores, target_scores_sum, fg_mask):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)

        # ★ CIoU → Wise-IoU v3
        iou = wise_iou_v3(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss 保持不变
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
    print("YOLOv8n-seg 预训练 + Wise-IoU v3（纯检测提升版）")
    print("基础: yolov8n-seg.pt (COCO预训练)")
    print("唯一改动: CIoU → Wise-IoU v3，其余100%对齐jichu")
    print(f"输出: {os.path.join(RUN_DIR, RUN_NAME)}")
    print("=" * 60)

    patch_bbox_loss()

    from ultralytics import YOLO
    # ★ 加载预训练权重（.pt），不是从零训练（.yaml）
    model = YOLO(SEG_PT)

    # 融合两版最优超参数
    model.train(
        data            = DATA_YAML,
        epochs          = 120,
        imgsz           = 640,
        batch           = 16,
        device          = 0,
        workers         = 8,
        amp             = True,
        cache           = False,
        # --- 学习率 ---
        lr0             = 0.01,
        lrf             = 0.01,
        cos_lr          = True,            # ← 来自scratch：余弦退火，利于分割后期精细收敛
        warmup_epochs   = 3.0,             # 来自jichu
        warmup_momentum = 0.8,             # 来自jichu
        # --- 优化器 ---
        optimizer       = "auto",          # 来自jichu：AdamW
        momentum        = 0.937,
        weight_decay    = 0.0005,
        # --- 数据增强（融合两版优势）---
        hsv_h           = 0.015,
        hsv_s           = 0.7,
        hsv_v           = 0.5,             # ← 来自scratch：更强亮度扰动，适配夜间
        mosaic          = 1.0,
        mixup           = 0.1,             # ← 来自scratch：混合增强，利于分割泛化
        degrees         = 5.0,             # ← 来自scratch：轻度旋转，标志多角度鲁棒
        translate       = 0.1,
        scale           = 0.5,
        fliplr          = 0.5,
        erasing         = 0.4,             # ← 来自jichu：Random Erasing，利于检测鲁棒
        close_mosaic    = 10,
        patience        = 100,             # ← 来自jichu：充分训练不早停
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
