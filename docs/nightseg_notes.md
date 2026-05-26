# YOLOv8-NightSeg 改进方案说明

## 概述

基于 YOLOv8n-seg（noP2 结构）针对夜间交通标志分割任务的改进方案。采用"小而精"策略，不破坏原始 v8 结构稳定性，每个改进均有论文支撑。

总参数量：3.44M | 单阶段训练 | 支持断点续训

## 文件结构

- `train_nightseg.py` — 主训练脚本（包含所有自定义模块、损失补丁、训练入口）
- `models/yolov8n-nightseg.yaml` — 模型结构配置

## 四项改进

### 改进1: LightAdaptiveEnhance — 低光自适应增强前端（~3K 参数）

**论文来源：**
- YOLO-LLTS (2025) 的 PGFE 模块 — 亮度门控思想
  - 论文：*YOLO-LLTS: Real-Time Low-Light Traffic Sign Detection via Prior-Guided Enhancement and Multibranch Feature Interaction*
  - 链接：https://arxiv.org/html/2503.13883v4
- Zero-DCE (2020) — 迭代曲线映射公式
  - 论文：*Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement*
  - 链接：https://arxiv.org/abs/2001.06826

**原理：**
- 轻量 CNN 估计像素级增强曲线参数 α
- 4 次迭代曲线映射：`x = x + gate × α × x × (1 - x)`
- 亮度门控机制：计算图像整体亮度，夜间图像（暗）→ 门控≈1 → 充分增强；白天图像（亮）→ 门控≈0 → 几乎不动
- 端到端可训练，无需分阶段

**在模型中的位置：** Backbone 最前端（Layer 0），输入 3 通道 → 输出 3 通道

---

### 改进2: C2f_CBAM — 带 CBAM 注意力的 C2f 模块

**论文来源：**
- CBAM (ECCV 2018) — 通道注意力 + 空间注意力
  - 论文：*CBAM: Convolutional Block Attention Module*
  - 链接：https://openaccess.thecvf.com/content_ECCV_2018/papers/Sanghyun_Woo_Convolutional_Block_Attention_ECCV_2018_paper.pdf
- 改进 Zero-DCE++ 低光检测 (2025) — 验证 CBAM 在低光场景 YOLOv8 中的有效性
  - 论文：*Based on an improved Zero-DCE++ low-light enhanced object detection algorithm*
  - 链接：https://doi.org/10.1117/12.3064933
- DarkYOLOv8 (2025) — 多注意力集成到 YOLOv8 的思路
  - 论文：*Low-light object detection via adaptive enhancement and dynamic feature fusion*
  - 链接：https://www.sciencedirect.com/science/article/pii/S1110016825005320

**原理：**
- 在标准 C2f 输出后接 CBAM 注意力
- 通道注意力：AvgPool + MaxPool → 共享 MLP → Sigmoid，学习"哪些通道重要"
- 空间注意力：通道维度 AvgPool + MaxPool → 7×7 Conv → Sigmoid，学习"哪些位置重要"
- 相比之前用的 SimAM（零参数、无空间建模），CBAM 显式建模空间维度，更适合低光场景

**在模型中的位置：** Backbone P3/P4/P5 的 C2f 和 Neck 所有 C2f（共 7 处）

---

### 改进3: Wise-IoU 损失函数

**论文来源：**
- Wise-IoU v3 (2023) — 动态非单调聚焦机制
  - 论文：*Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing Mechanism*
  - 链接：https://arxiv.org/abs/2301.10051

**原理：**
- 在 CIoU 基础上加入动态聚焦权重：`w = exp((1 - IoU) × IoU)`
- 高质量锚框（IoU 高）→ 正常优化
- 低质量锚框（夜间模糊目标，IoU 低）→ 自动降低梯度权重
- 避免低质量样本产生有害梯度，对夜间场景特别有效

**实现方式：** Patch `ultralytics.utils.loss.BboxLoss.forward`，替换原始 CIoU 为 Wise-IoU

---

### 改进4: Dice Loss（权重 0.3）

**论文来源：**
- V-Net (2016) — Dice Loss 原始提出
  - 论文：*V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation*
  - 链接：https://arxiv.org/abs/1606.04797

**原理：**
- 在原始 BCE 分割损失基础上叠加 0.3 倍 Dice Loss
- Dice Loss 直接优化前景/背景的重叠度，改善分割边界质量
- 权重 0.3（比之前的 0.5 更保守，避免影响训练稳定性）

**实现方式：** Patch `v8SegmentationLoss.single_mask_loss`，组合损失 = BCE + 0.3 × Dice

---

## 与之前方案（三合一优化）的对比

| 维度 | 三合一优化 | NightSeg（本方案） |
|------|-----------|-------------------|
| Conv 替换 | 全部替换为 PinwheelConv | 不替换任何 Conv |
| 增强头 | 频域+空域双分支（EnhanceHeadV2） | 轻量曲线映射+亮度门控 |
| 注意力 | SimAM（零参数，无空间建模） | CBAM（通道+空间双维度） |
| BBox 损失 | CIoU（默认） | Wise-IoU（动态聚焦） |
| 分割损失 | BCE + 0.5×Dice | BCE + 0.3×Dice |
| 训练策略 | 两阶段（先增强头→再联合） | 单阶段直接训练 |
| 基线对比 | mAP50(B) 0.967→0.945 ↓ | 待验证 |

三合一方案掉点的主要原因分析：
1. PinwheelConv 全局替换所有 Conv 过于激进，破坏了预训练权重的兼容性
2. 两阶段训练中增强头和检测头的梯度不协调
3. SimAM 缺乏空间维度建模，对低光场景帮助有限

---

## 模型结构

```
Layer 0:  LightAdaptiveEnhance  (3,205 params)     ← 低光增强前端
Layer 1:  Conv P1/2             (464 params)
Layer 2:  Conv P2/4             (4,672 params)
Layer 3:  C2f                   (7,360 params)       ← P2 保持原始 C2f
Layer 4:  Conv P3/8             (18,560 params)
Layer 5:  C2f_CBAM              (50,786 params)      ← CBAM 增强
Layer 6:  Conv P4/16            (73,984 params)
Layer 7:  C2f_CBAM              (199,778 params)     ← CBAM 增强
Layer 8:  Conv P5/32            (295,424 params)
Layer 9:  C2f_CBAM              (468,578 params)     ← CBAM 增强
Layer 10: SPPF                  (164,608 params)
Layer 13: C2f_CBAM (Neck)       (150,370 params)     ← CBAM 增强
Layer 16: C2f_CBAM (Neck)       (38,370 params)      ← CBAM 增强
Layer 19: C2f_CBAM (Neck)       (125,794 params)     ← CBAM 增强
Layer 22: C2f_CBAM (Neck)       (501,346 params)     ← CBAM 增强
Layer 23: Segment               (1,150,432 params)
```

---

## 训练配置

| 参数 | 值 | 说明 |
|------|-----|------|
| epochs | 120 | |
| imgsz | 640 | |
| batch | 16 | |
| optimizer | SGD | momentum=0.937 |
| lr0 | 0.01 | 初始学习率 |
| lrf | 0.01 | 最终学习率比例 |
| cos_lr | True | 余弦退火 |
| warmup_epochs | 5 | |
| hsv_v | 0.5 | 增大亮度抖动，模拟夜间变化 |
| mosaic | 1.0 | |
| mixup | 0.1 | |
| patience | 30 | 早停 |

## 运行方式

```bash
python train_nightseg.py
```

结果保存到 `runs-clean/v8/v8_nightseg/`，支持断点续训。
