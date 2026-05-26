"""
YOLOv8n-seg 预训练 + Focaler-IoU（Focaler-CIoU）

论文: Focaler-IoU: More Focused Intersection over Union Loss
      arXiv:2401.10525 (2024)

核心思想:
  - 通过线性区间映射 [d, u] 重构 IoU 值
  - IoU < d 的极难样本被截断（避免噪声梯度）
  - IoU > u 的已收敛样本被截断（避免梯度消失区间的无效优化）
  - d ≤ IoU ≤ u 的有效回归范围被线性拉伸到 [0,1]
  - CIoU 的距离惩罚和宽高比惩罚完全保留，只替换 IoU 分量

为什么不影响分割:
  - 只替换 BboxLoss.forward() 中的 IoU 计算
  - seg loss (BCE on masks) 走完全独立的代码路径
  - Scientific Reports 2025 实测: 检测+1.9%, 分割+1.3%, 零负面影响

配置 100% 对齐 train_v8_jichu_seg（当前检测最强版本）
唯一差异: CIoU → Focaler-CIoU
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
RUN_NAME   = "v8_pretrained_focaleriou"
SEG_PT     = os.path.join(PROJECT_ROOT, "yolov8n-seg.pt")

os.makedirs(RUN_DIR, exist_ok=True)


# ============================================================
#  Focaler-CIoU 实现
#  论文: arXiv:2401.10525
#  官方代码: github.com/malagoutou/Focaler-IoU
# ============================================================
def focaler_ciou(box1, box2, d=0.0, u=0.95, xywh=False, eps=1e-7):
    """
    Focaler-CIoU: 线性区间映射聚焦机制 + CIoU 惩罚

    流程:
      1. 计算标准 IoU
      2. 线性映射: IoU_focaler = clamp((IoU - d) / (u - d), 0, 1)
         - IoU < d → 0（截断极难样本的噪声梯度）
         - d ≤ IoU ≤ u → 线性拉伸到 [0,1]（聚焦有效回归范围）
         - IoU > u → 1（截断已收敛样本）
      3. 用 IoU_focaler 替换 CIoU 中的 IoU 分量
      4. 保留 CIoU 的中心距离惩罚 + 宽高比惩罚（从原始 bbox 计算）

    参数:
      d: 下界，默认 0.0（不截断难样本）
      u: 上界，默认 0.95（截断 IoU>0.95 的已收敛样本）
      夜间小目标建议: d=0.0, u=0.95（论文默认值，适合大多数场景）

    Returns: focaler_ciou 值（越大越好），loss = 1.0 - focaler_ciou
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

    # --- 标准 IoU ---
    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * \
            (b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)).clamp_(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    # --- ★ Focaler 线性区间映射 ---
    iou_focaler = ((iou - d) / (u - d)).clamp(0, 1)

    # --- CIoU 惩罚项（从原始 bbox 计算，不受映射影响）---
    # 中心距离 / 最小外接框对角线
    cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
    ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
    c2 = cw.pow(2) + ch.pow(2) + eps
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2) +
            (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)) / 4

    # 宽高比一致性惩罚
    v = (4 / (math.pi ** 2)) * (torch.atan(w2 / (h2 + eps)) -
                                  torch.atan(w1 / (h1 + eps))).pow(2)
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)

    # --- Focaler-CIoU = IoU_focaler - 距离惩罚 - 宽高比惩罚 ---
    return iou_focaler - rho2 / c2 - alpha * v


# ============================================================
#  Patch BboxLoss: CIoU → Focaler-CIoU
# ============================================================
def patch_bbox_loss():
    """将 BboxLoss.forward 中的 CIoU 替换为 Focaler-CIoU"""
    from ultralytics.utils.loss import BboxLoss

    def new_forward(self, pred_dist, pred_bboxes, anchor_points,
                    target_bboxes, target_scores, target_scores_sum, fg_mask):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)

        # ★ CIoU → Focaler-CIoU
        iou = focaler_ciou(pred_bboxes[fg_mask], target_bboxes[fg_mask],
                           d=0.0, u=0.95, xywh=False)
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
    print("✓ 已替换 BboxLoss: CIoU → Focaler-CIoU (d=0.0, u=0.95)")


# ============================================================
#  训练（100% 对齐 train_v8_jichu_seg 配置）
# ============================================================
def train():
    print("=" * 60)
    print("YOLOv8n-seg 预训练 + Focaler-CIoU")
    print("论文: arXiv:2401.10525 (Focaler-IoU, 2024)")
    print("基线: train_v8_jichu_seg（当前检测最强版本）")
    print("唯一改动: CIoU → Focaler-CIoU (d=0.0, u=0.95)")
    print(f"输出: {os.path.join(RUN_DIR, RUN_NAME)}")
    print("=" * 60)

    patch_bbox_loss()

    from ultralytics import YOLO
    model = YOLO(SEG_PT)

    # 100% 对齐 train_v8_jichu_seg 的配置（args.yaml 逐项对齐）
    model.train(
        data            = DATA_YAML,
        epochs          = 120,
        imgsz           = 640,
        batch           = 16,
        device          = 0,
        workers         = 8,
        amp             = True,
        cache           = False,
        # --- 学习率（对齐 jichu）---
        lr0             = 0.01,
        lrf             = 0.01,
        cos_lr          = False,            # jichu 用线性退火
        warmup_epochs   = 3.0,
        warmup_momentum = 0.8,
        # --- 优化器（对齐 jichu）---
        optimizer       = "auto",           # AdamW
        momentum        = 0.937,
        weight_decay    = 0.0005,
        # --- loss 权重（对齐 jichu，不动）---
        box             = 7.5,
        cls             = 0.5,
        dfl             = 1.5,
        # --- 数据增强（对齐 jichu）---
        hsv_h           = 0.015,
        hsv_s           = 0.7,
        hsv_v           = 0.4,              # jichu 是 0.4
        mosaic          = 1.0,
        mixup           = 0.0,              # jichu 不用 mixup
        degrees         = 0.0,              # jichu 不用旋转
        translate       = 0.1,
        scale           = 0.5,
        fliplr          = 0.5,
        erasing         = 0.4,              # jichu 用 Random Erasing
        close_mosaic    = 10,
        patience        = 100,              # jichu 的 patience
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
