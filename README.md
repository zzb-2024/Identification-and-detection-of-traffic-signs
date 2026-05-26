# 夜间交通标志识别 —— YOLOv8-seg 改进

基于 YOLOv8-seg 的夜间交通标志检测与实例分割改进项目，论文配套工程。

## 核心改进

| 改进 | 位置 | 效果 |
|------|------|------|
| C2f-EMA 跨空间注意力 | P4/P5 深层 C2f | Box mAP50-95 73.90%（综合最优） |
| Wise-IoU v3 回归损失 | Detect Head | Mask mAP50-95 40.13%（分割最优） |
| Dice + Focal 分割损失 | Segment Head | Box mAP50-95 73.98%（检测最优） |

## 目录结构

```
├── scripts/            训练与推理脚本（11个，覆盖全部13个实验）
├── pretrained/         预训练权重放置说明（权重文件不随 Git 提交）
├── models/             模型架构 yaml 配置（10个）
├── dataset/            数据集配置与放置说明（images/ + labels/ 不随 Git 提交）
├── runs-clean/         轻量训练曲线（results.csv / results.png）
├── best_models/        本地最优权重存档（不随 Git 提交）
├── _archive/           本地历史实验归档（不随 Git 提交）
├── backend/            FastAPI 推理后端
├── frontend-react/     React 可视化前端（5个页面）
└── docs/               项目文档
```

## 前端页面

| 页面 | 路径 | 说明 |
|------|------|------|
| 首页 | `/` | 项目介绍、指标对比表、雷达图、收敛曲线 |
| 算法详解 | `/algorithm` | 三条改进线论文出处与消融数据 |
| 效果展示 | `/gallery` | 原图 vs 检测+分割对比滑块 |
| 训练记录 | `/runs` | 各实验 results.png 曲线图 + CSV 下载 |
| 在线测试 | `/test` | 上传图片实时推理，支持选择全部13个模型 |

## 快速开始

> GitHub 仓库默认只保存源码、配置、文档、展示样例和轻量训练曲线。完整数据集、`.pt/.pth` 权重和完整训练输出请通过 GitHub Releases、Git LFS 或外部链接分发；本地运行在线推理时，将权重放回 `runs-clean/<实验ID>/weights/best.pt`。

### 训练

```bash
# 消融实验（EMA / Dice+Focal / 低光增强）
python scripts/train_ablation.py

# Wise-IoU v3
python scripts/train_pretrained_wiseiou.py

# YOLO11 基线对照
python scripts/train_yolo11_baseline.py
```

### 推理

```bash
python scripts/inference_pipeline.py
```

### 启动后端

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload
# API: http://127.0.0.1:8000
```

### 启动前端

```bash
cd frontend-react
npm install
npm run dev
# 访问: http://localhost:5173
```

## 实验结果（13个模型）

| 实验 ID | 模型 | Box mAP50-95 | Mask mAP50-95 |
|---------|------|-------------|---------------|
| v8_overall_best | YOLOv8 + EMA（综合最优） | **73.90%** | 35.83% |
| v8_detection_best | YOLOv8 + Dice+Focal（检测最优） | **73.98%** | 35.51% |
| v8_segmentation_best | YOLOv8 + Wise-IoU v3（分割最优） | 69.38% | **40.13%** |
| v8_baseline | YOLOv8 基线 | 73.89% | 35.58% |
| v8_baseline_scratch | YOLOv8 从零训练 | 66.90% | 37.30% |
| v8_pretrained_focaleriou | YOLOv8 + Focal-EIoU | 73.69% | 35.40% |
| v8_pretrained_wiseiou_v2 | YOLOv8 + Wise-IoU v2 | 69.93% | 38.61% |
| v8_nightseg_v3 | YOLOv8 夜间分割 v3 | 70.50% | 34.15% |
| v8_low_light_enhance | 低光增强（20轮） | 63.33% | 31.19% |
| v11_baseline | YOLO11 基线 | 73.74% | 36.70% |
| v11_ema | YOLO11 + EMA | 70.64% | 34.61% |
| v11_focaleriou_ema | YOLO11 + Focal-EIoU + EMA | 69.98% | 33.75% |
| v11_archive_focaleriou_ema | YOLO11 + Focal-EIoU + EMA（归档） | 70.25% | 33.76% |

## 依赖

```bash
pip install -r requirements.txt              # 训练脚本
pip install -r backend/requirements.txt      # 后端服务
```

## GitHub 上传

上传清单见 [GITHUB_UPLOAD_CHECKLIST.md](GITHUB_UPLOAD_CHECKLIST.md)。普通提交不要包含 `dataset/images/`、`dataset/labels/`、`*.pt`、`best_models/`、完整 `runs-clean/`、`frontend-react/node_modules/`、`.vendor/`、IDE 配置和运行时输出。

## 引用

```bibtex
@misc{zhang2026nighttraffic,
  title  = {Night Traffic Sign Detection and Segmentation Based on Improved YOLOv8-seg},
  author = {张智林},
  year   = {2026}
}
```
