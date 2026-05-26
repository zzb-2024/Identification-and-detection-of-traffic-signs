========================================
数据集放置说明
========================================

【方式一】使用 准备数据集.py 自动划分（推荐）
----------------------------------------
1. 将所有原始图像放在一个目录（如 D:\我的数据\images）
2. 将对应 YOLO 格式标签放在另一目录（如 D:\我的数据\labels）
3. 修改 准备数据集.py 中的：
   IMAGE_DIR = 你的图像目录
   LABEL_DIR = 你的标签目录
   TRAIN_RATIO = 0.7
   VAL_RATIO = 0.15
   TEST_RATIO = 0.15
4. 运行：python 准备数据集.py
5. 脚本会自动复制并划分到以下目录

【方式二】手动放置
----------------------------------------
若你已自己划分好，直接放入对应目录：

训练集：
   dataset/images/train/    <- 训练图像
   dataset/labels/train/    <- 训练标签（.txt，与图像同名）

验证集：
   dataset/images/val/      <- 验证图像
   dataset/labels/val/      <- 验证标签

测试集：
   dataset/images/test/     <- 测试图像（最终评估用）
   dataset/labels/test/     <- 测试标签

【目录结构】
----------------------------------------
dataset/
├── data.yaml          <- 配置（准备数据集.py 会生成）
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/

【标签格式】
YOLO 格式，每行：class_id x_center y_center width height
（均归一化到 0~1）
