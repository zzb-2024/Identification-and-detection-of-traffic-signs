"""
YOLO11n-seg 基线（预训练权重）— 与 YOLOv8 改进版对比

用途:
  论文对比实验：证明即使 YOLO11 原版精度更高，
  YOLOv8 改进版在夜间交通标志场景下仍有优势。

配置说明:
  - 加载 yolo11n-seg.pt（COCO 预训练权重，需提前下载）
  - 训练超参数对齐 train_v8_jichu_seg（公平对比）
  - 不做任何自定义改进，纯原版 YOLO11n-seg

下载权重:
  https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-seg.pt
  放到 H:/PythonProject1/yolo11n-seg.pt

YOLO11 vs YOLOv8 架构差异:
  - C2f → C3k2（更高效的特征提取）
  - 新增 C2PSA（跨阶段部分空间注意力）
  - 参数量 2.83M（vs YOLOv8n-seg 3.4M，少 17%）
  - COCO 分割 mask mAP 略高于 v8n-seg
"""
import os

tsr_path = r"D:\Anaconda\envs\tsr"
os.environ["PATH"] = os.pathsep.join([
    tsr_path,
    os.path.join(tsr_path, "Scripts"),
    os.path.join(tsr_path, "Library", "bin"),
    r"D:\Anaconda\condabin",
])
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_YAML  = os.path.join(PROJECT_ROOT, "dataset", "data.yaml")
RUN_DIR    = os.path.join(PROJECT_ROOT, "runs-clean", "v11")
RUN_NAME   = "yolo11n_seg_baseline"
SEG_PT     = os.path.join(PROJECT_ROOT, "yolo11n-seg.pt")

os.makedirs(RUN_DIR, exist_ok=True)


def train():
    # 检查权重文件
    if not os.path.exists(SEG_PT):
        print("=" * 60)
        print("错误: 找不到 yolo11n-seg.pt 权重文件")
        print(f"请下载到: {SEG_PT}")
        print("下载地址: https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-seg.pt")
        print("=" * 60)
        return

    print("=" * 60)
    print("YOLO11n-seg 基线训练（纯原版，无改进）")
    print("用途: 与 YOLOv8 改进版公平对比")
    print(f"模型: {SEG_PT}")
    print(f"输出: {os.path.join(RUN_DIR, RUN_NAME)}")
    print("=" * 60)

    from ultralytics import YOLO
    model = YOLO(SEG_PT)

    # 100% 对齐 train_v8_jichu_seg 的超参数（公平对比）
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
        cos_lr          = False,
        warmup_epochs   = 3.0,
        warmup_momentum = 0.8,
        # --- 优化器 ---
        optimizer       = "auto",
        momentum        = 0.937,
        weight_decay    = 0.0005,
        # --- loss 权重（默认）---
        box             = 7.5,
        cls             = 0.5,
        dfl             = 1.5,
        # --- 数据增强 ---
        hsv_h           = 0.015,
        hsv_s           = 0.7,
        hsv_v           = 0.4,
        mosaic          = 1.0,
        mixup           = 0.0,
        degrees         = 0.0,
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
