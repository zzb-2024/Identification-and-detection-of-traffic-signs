# 训练与推理说明

## 模型功能

训练得到的模型在推理时可实现：
1. **夜间图像增强**
2. **目标检测**
3. **实例分割**

---

## 两种方案

### 方案 A：端到端（推荐，真正一体化）

- **夜间增强**由模型内的可学习增强头完成，与检测/分割联合训练，**不依赖 Zero-DCE**。
- 单模型：增强头 + YOLOv8-seg，一次前向即可完成 增强→检测→分割。

| 步骤 | 命令 |
|------|------|
| 标签转分割 | `python convert_bbox_to_seg.py` |
| 训练 | `python train_yolo_seg_endo2end.py` |
| 推理 | `python inference_endo2end.py [输入] [输出]` |

- 训练输出：`runs/detect/train_seg_endo2end/`
- 推理输出：`enhanced/`（纯增强图）、`predict/`（增强+检测+分割）

### 方案 B：两阶段（Zero-DCE + YOLOv8-seg）

- 夜间增强用 **Zero-DCE**（需 `zero_dce/weights/Epoch99.pth`），检测/分割用 YOLOv8-seg。
- 推理时先跑 Zero-DCE 再跑 YOLOv8-seg。

| 步骤 | 命令 |
|------|------|
| 标签转分割 | `python convert_bbox_to_seg.py` |
| 训练 | `python train_yolo_seg.py` |
| 推理 | `python inference_pipeline.py [输入] [输出]` |

---

## 一、训练前准备

### 1. 标签格式转换（必须）

```bash
conda activate tsr
python convert_bbox_to_seg.py
```

- 会覆盖 `dataset/labels/` 中的标签
- 原始 bbox 备份在 `dataset/labels_bbox_backup/`

### 2. 预训练权重

- 端到端 / 纯分割：首次训练时若无 `yolov8n-seg.pt` 会自动下载。
- 方案 B 推理：需将 Zero-DCE 权重 `Epoch99.pth` 放入 `zero_dce/weights/`。

---

## 二、训练

**端到端（增强+检测+分割 一体）：**

```bash
python train_yolo_seg_endo2end.py
```

**仅分割（方案 B 时使用）：**

```bash
python train_yolo_seg.py
```

---

## 三、推理

**端到端模型：**

```bash
python inference_endo2end.py [图像或目录] [输出目录]
```

**两阶段（Zero-DCE + YOLOv8-seg）：**

```bash
python inference_pipeline.py [图像或目录] [输出目录]
```

---

## 四、步骤总览

| 顺序 | 步骤 | 命令 |
|------|------|------|
| 1 | 标签转分割格式 | `python convert_bbox_to_seg.py` |
| 2 | 训练（二选一） | `python train_yolo_seg_endo2end.py` 或 `python train_yolo_seg.py` |
| 3 | 推理 | `python inference_endo2end.py` 或 `python inference_pipeline.py` |
