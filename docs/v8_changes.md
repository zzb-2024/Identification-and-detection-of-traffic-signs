# YOLOv8 模块改动说明书（删除 P2 连接 + Pinwheel Convolution）

## 目标

你提出的两项改动对应到 YOLOv8 的实现层面是：

1. **删除 P2 的连接，并修改 Detect/Segment 层输入**  
   - 将 head 的输出尺度从 **(P2, P3, P4, P5)** 改为 **(P3, P4, P5)**  
   - 也就是移除 P2/4 这一层的小目标分支，并调整最终头部输入索引

2. **把卷积换成 Pinwheel Convolution（风车卷积）**  
   - 在不改动你本机 `site-packages/ultralytics` 源码的前提下  
   - 训练时“运行时打补丁”，把 Ultralytics 的 `Conv` 解析替换为 `PinwheelConv`

---

## 文件清单（本次新增）

### 1) Pinwheel 卷积与补丁

- `pinwheel_conv.py`  
  - 定义 `PinwheelConv`（接口兼容 Ultralytics `Conv(c1,c2,k,s,...)`）
  - 实现思路：左右/上下 4 个方向分支（非对称 padding + 1D 卷积）→ 拼接 → 1×1 融合 + BN + SiLU

- `ultralytics_patch.py`  
  - `apply_pinwheel_conv_patch()`：在创建 `YOLO(...)` 前调用  
  - 将 `ultralytics.nn.modules.Conv` 和 `ultralytics.nn.tasks.Conv` 替换为 `PinwheelConv`  
  - 原理：Ultralytics 的 `parse_model()` 通过 `tasks.py` 的 `globals()` 解析 YAML 中的 `Conv`

### 2) 模型 YAML（含/不含 P2）

- `models/yolov8n-seg-p2.yaml`  
  - **分割模型 + P2**（Segment 输入为 P2,P3,P4,P5）  
  - 用途：作为带 P2 的对照组（你可以用它来验证“删 P2”带来的变化）

- `models/yolov8n-seg-noP2.yaml`  
  - **删除 P2 连接后的分割模型**  
  - 改动点：删除 P2 分支，并将 `Segment` 输入改为 P3,P4,P5（等价于“Detect/Segment 输入修改”）

### 3) 训练脚本

- `train_seg_pinwheel_p2.py`  
  - **PinwheelConv + 带 P2 的 seg 模型**

- `train_seg_pinwheel_noP2.py`  
  - **PinwheelConv + 删除 P2 的 seg 模型**

- `train_seg_endo2end_pinwheel_noP2.py`  
  - **端到端增强头 + PinwheelConv + 删除 P2 的 seg 模型**  
  - 注意：增强头是温和提亮版本（不会过强），用于你的“端到端夜间增强→检测→分割”目标

---

## 改动 1：删除 P2 连接（并修改 Detect/Segment 输入）

### 你要删掉的是什么

在 YOLOv8-P2 结构里，head 会多一条路径把特征上采样到 P2/4，再把 P2 也喂给 Detect/Segment：

- **原（带 P2）**：`Detect/Segment(P2, P3, P4, P5)`  
- **目标（删 P2）**：`Detect/Segment(P3, P4, P5)`

### 在本项目中如何体现

- 带 P2：`models/yolov8n-seg-p2.yaml`

```yaml
- [[18, 21, 24, 27], 1, Segment, [nc, 32, 256]]  # Segment(P2, P3, P4, P5)
```

- 删 P2：`models/yolov8n-seg-noP2.yaml`

```yaml
- [[15, 18, 21], 1, Segment, [nc, 32, 256]]       # Segment(P3, P4, P5)
```

---

## 改动 2：把 Conv 换成 Pinwheel Convolution（风车卷积）

### 为什么采用“运行时补丁”

Ultralytics 解析模型 YAML 时，会在 `ultralytics/nn/tasks.py` 用 `globals()` 找 `Conv`。  
要让 YAML 里的 `Conv` 变成 PinwheelConv，有两条路：

- **A. 改 site-packages 源码**（侵入性强，升级/迁移麻烦）
- **B. 运行时打补丁（本项目采用）**：训练脚本启动后，先把 `tasks.Conv` 替换掉，再创建 `YOLO(...)`

### 如何开启 PinwheelConv

训练脚本里都已包含这两行（并且**必须在 `YOLO(...)` 之前**执行）：

```python
from ultralytics_patch import apply_pinwheel_conv_patch
apply_pinwheel_conv_patch()
```

如果你自己写训练脚本，也照此加上即可。

---

## 训练命令（你最常用的 2 个）

### 1) PinwheelConv + 删除 P2（推荐主版本）

```bash
conda activate tsr
python train_seg_pinwheel_noP2.py
```

输出目录：`runs/detect/train_seg_pinwheel_noP2/`

### 2) PinwheelConv + 带 P2（对照组）

```bash
conda activate tsr
python train_seg_pinwheel_p2.py
```

输出目录：`runs/detect/train_seg_pinwheel_p2/`

---

## 端到端增强 + 检测 + 分割（结合你前面的需求）

如果你要“一次前向就包含夜间增强”的端到端方案（增强头在模型内部），用：

```bash
conda activate tsr
python train_seg_endo2end_pinwheel_noP2.py
```

输出目录：`runs/detect/train_seg_endo2end_pinwheel_noP2/`

---

## 注意事项

1. **分割训练需要分割标签**  
   你的数据原本是检测 bbox 标签，需要先转为 polygon（矩形四点）：

```bash
python convert_bbox_to_seg.py
```

2. **关于“删 P2”对性能的影响**  
   - P2/4 分支主要帮助极小目标。删掉会更快更省，但小目标可能掉点。  
   - 你可以用 `train_seg_pinwheel_p2.py` 和 `train_seg_pinwheel_noP2.py` 做对比实验（mAP、mask AP）。

3. **PinwheelConv 是结构替换，无法直接复用原 Conv 权重**  
   - 如果你以前有 `yolov8n-seg.pt` 的预训练权重，结构不同会导致只能部分加载甚至无法加载。  
   - 建议按当前结构从头训练，或只把可对齐的层做 partial load（进阶优化）。

