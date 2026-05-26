# PythonProject1 项目说明书

## 一、项目概述

### 1.1 项目背景

本项目为毕业设计项目，题目为：**基于图像增强与分割的夜间交通标志识别算法研究**。围绕夜间交通场景，结合图像增强与目标检测实现交通标志的自动识别。

### 1.2 项目类型

- **类型**：Python 深度学习项目
- **主要技术**：YOLOv8 目标检测 + Zero-DCE 低照度图像增强
- **应用场景**：夜间交通标志检测与识别

### 1.3 开发环境

- **IDE**：PyCharm / Cursor（`.idea` 配置）
- **Python 环境**：Anaconda，使用 `tsr` 环境
- **硬件**：RTX 3060 Laptop（支持 CUDA）

---

## 二、项目结构

```
h:\PythonProject1\
├── train_yolo.py              # YOLO 训练主入口（原始数据）
├── train_yolo_enhanced.py     # YOLO 训练（增强后数据）
├── enhance_dataset.py         # Zero-DCE 增强整个数据集
├── run_enhancement_comparison.py  # 增强 vs 未增强 对比实验
├── compare_training_results.py   # 训练结果指标对比
├── run_zero_dce_workflow.py   # Zero-DCE 单张/少量图增强+对比
├── 准备数据集.py               # 数据集划分与复制
├── 说明书.md                  # 项目说明书
├── 目前进度.md                 # 项目进度说明
├── yolov8n.pt                 # YOLOv8 预训练权重（需手动下载）
│
├── dataset/                   # 数据集（运行 准备数据集.py 后生成）
│   ├── data.yaml
│   ├── images/
│   │   ├── train/             # 训练集图像
│   │   ├── val/               # 验证集图像
│   │   └── test/              # 测试集图像
│   ├── labels/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── README_数据集放置说明.txt
│
├── dataset_enhanced/          # Zero-DCE 增强后的数据集（运行 enhance_dataset.py 生成）
│   ├── data.yaml
│   ├── images/train, val
│   └── labels/train, val
│
├── zero_dce/                  # 图像增强模块（Zero-DCE）
│   ├── model.py               # 网络模型 enhance_net_nopool
│   ├── inference.py           # 批量图像增强推理
│   ├── compare_before_after.py # 前后对比图生成
│   ├── Zero_DCE工作说明.md    # Zero-DCE 模块说明
│   ├── weights/               # 模型权重（Epoch99.pth）
│   └── data/
│       ├── test_data/         # 输入：待增强图像
│       ├── result/            # 输出：增强结果
│       └── comparison/        # 输出：前后对比图
│
├── runs/detect/
│   ├── train_final/           # 原始数据训练结果
│   └── train_enhanced/        # 增强数据训练结果
│   ├── args.yaml
│   ├── results.csv
│   ├── best.pt
│   └── last.pt
│
└── .idea/                     # IDE 配置
```

---

## 三、功能说明

### 3.1 数据集准备（`准备数据集.py`）

- 从原始目录复制图片与 YOLO 标签到项目 `dataset`
- 按比例划分为训练集 / 验证集 / 测试集（默认 70% : 15% : 15%）
- 支持 jpg、jpeg、png、bmp 格式
- 需配置 `IMAGE_DIR`、`LABEL_DIR`、`TRAIN_RATIO`、`VAL_RATIO`、`TEST_RATIO`

### 3.2 YOLO 训练（`train_yolo.py`）

- 基于 YOLOv8n 训练交通标志检测模型
- 解决 Windows 下 DLL / OpenMP 冲突
- 使用 `tsr` 环境的 Python 和库
- 训练参数：50 epochs，batch 16，图像尺寸 640

### 3.3 图像增强（`zero_dce/inference.py`）

- 使用 Zero-DCE 对低照度图像进行增强
- 读取 `data/test_data`，输出到 `data/result`
- 支持 png、jpg、jpeg 格式
- 使用 `enhance_net_nopool` 和 8 次曲线调整

### 3.4 增强 vs 未增强 训练对比实验

- **enhance_dataset.py**：使用 Zero-DCE 增强 `dataset` 中所有训练/验证图像，输出到 `dataset_enhanced`
- **train_yolo_enhanced.py**：在增强后的 `dataset_enhanced` 上训练 YOLO
- **run_enhancement_comparison.py**：一键执行「增强数据集 → 训练」，用于对比实验
- **compare_training_results.py**：读取 train_final 与 train_enhanced 的 results.csv，输出指标对比

### 3.5 数据集配置（`dataset/data.yaml`）

- 训练/验证路径
- 类别数：3 类（class0、class1、class2）

---

## 四、安装与运行

### 4.1 依赖安装

项目未提供 `requirements.txt`，建议安装以下依赖：

```
torch
ultralytics
torchvision
Pillow (PIL)
numpy
```

安装命令：

```bash
conda activate tsr
pip install torch torchvision ultralytics Pillow numpy
```

### 4.2 环境与路径

- 使用 Anaconda 的 `tsr` 环境（路径：`D:\Anaconda\envs\tsr`）
- 设置 `KMP_DUPLICATE_LIB_OK=TRUE` 避免 OpenMP 冲突

### 4.3 运行步骤

**步骤 1：准备数据集**

```bash
python 准备数据集.py
```

需先修改脚本中的 `IMAGE_DIR`、`LABEL_DIR` 等路径。

**步骤 2：训练 YOLO**

```bash
python train_yolo.py
```

需提前将 `yolov8n.pt` 放在项目根目录 `H:\PythonProject1\`。

**步骤 3：图像增强（含前后对比）**

```bash
python run_zero_dce_workflow.py
```

或分步执行：`python zero_dce/inference.py` 再 `python zero_dce/compare_before_after.py`。需在 `zero_dce/weights/` 下放置 `Epoch99.pth` 权重文件。

**步骤 4：增强 vs 未增强 训练对比实验**

```bash
python run_enhancement_comparison.py
```

会依次完成：Zero-DCE 增强整个训练/验证集 → 在增强数据上训练 YOLO。训练完成后运行 `python compare_training_results.py` 查看 mAP、Precision、Recall 等指标对比。

---

## 五、配置说明

### 5.1 数据集配置（`dataset/data.yaml`）

```yaml
train: H:/PythonProject1/dataset/images/train
val: H:/PythonProject1/dataset/images/val
nc: 3
names: ['class0', 'class1', 'class2']
```

### 5.2 数据集准备脚本（`准备数据集.py`）

```python
IMAGE_DIR = r"C:\Users\张智林\Desktop\毕设数据集\train_img"
LABEL_DIR = r"C:\Users\张智林\Desktop\毕设数据集\train_labels"
OUTPUT_ROOT = r"H:\PythonProject1\dataset"
TRAIN_RATIO = 0.85
```

### 5.3 YOLO 训练（`train_yolo.py`）

- 预训练权重：`H:/PythonProject1/yolov8n.pt`
- 数据配置：`H:/PythonProject1/dataset/data.yaml`
- 训练轮数：50
- 批量大小：16
- 输出目录：`runs/detect/train_final`

### 5.4 Zero-DCE 推理（`zero_dce/inference.py`）

- 权重文件：`H:/PythonProject1/zero_dce/weights/Epoch99.pth`
- 输入目录：`H:/PythonProject1/zero_dce/data/test_data`
- 输出目录：`H:/PythonProject1/zero_dce/data/result`

---

## 六、使用说明

### 6.1 数据标注格式

标签为 YOLO 格式，每行：`class_id x_center y_center width height`（归一化到 0–1）。

示例：`1 0.816015625 0.22083333333333335 0.08984375 0.2`

### 6.2 训练效果（以 train_final 为例）

- **mAP@0.5**：约 96.9%
- **mAP@0.5:0.95**：约 75.4%
- **Precision / Recall**：均 > 92%

### 6.3 注意事项

1. 图像增强请使用 `inference.py` 或 `run_zero_dce_workflow.py`（含前后对比）。
2. 多处路径为绝对路径，更换电脑或目录时需相应修改。
3. 项目无 `requirements.txt`，建议根据实际环境补充并保存依赖列表。

---

## 七、当前进度（参考 `目前进度.md`）

- **已完成**：基线检测、训练、评估、环境搭建等（约 70%）
- **进行中**：论文结构与实验设计
- **待完成**：夜间图像增强模块集成、目标区域分割、对比与消融实验、论文撰写

---

*本说明书根据项目实际结构和代码自动生成，如有更新请同步修改。*
