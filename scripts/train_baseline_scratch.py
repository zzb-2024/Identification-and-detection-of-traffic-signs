"""
YOLOv8n-seg 基础版（从零训练）— 消融实验对照组

与 v3 相同的训练条件：
  - 无预训练权重（从零开始）
  - 相同超参数、epochs、数据集
  - 仅用标准 YOLOv8n-seg 架构，无任何自定义模块

用途：论文消融实验基准线，与 v2/v3 在公平条件下对比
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
RUN_DIR    = os.path.join(PROJECT_ROOT, "runs-clean", "v8")
RUN_NAME   = "v8_baseline_scratch"

os.makedirs(RUN_DIR, exist_ok=True)

def train():
    print("=" * 60)
    print("YOLOv8n-seg 基础版（从零训练）启动")
    print("用途：与 v2/v3 公平对比的消融基准线")
    print(f"输出: {os.path.join(RUN_DIR, RUN_NAME)}")
    print("=" * 60)

    from ultralytics import YOLO
    # yolov8n-seg.yaml 不加载任何预训练权重，从零开始
    model = YOLO("yolov8n-seg.yaml")

    model.train(
        data            = DATA_YAML,
        epochs          = 120,
        imgsz           = 640,
        batch           = 16,
        device          = 0,
        workers         = 4,
        amp             = True,
        cache           = True,
        lr0             = 0.01,
        lrf             = 0.01,
        cos_lr          = True,
        warmup_epochs   = 5,
        warmup_momentum = 0.5,
        optimizer       = "SGD",
        momentum        = 0.937,
        weight_decay    = 0.0005,
        hsv_h           = 0.015,
        hsv_s           = 0.7,
        hsv_v           = 0.5,
        mosaic          = 1.0,
        mixup           = 0.1,
        degrees         = 5.0,
        translate       = 0.1,
        scale           = 0.5,
        fliplr          = 0.5,
        close_mosaic    = 10,
        patience        = 30,
        project         = RUN_DIR,
        name            = RUN_NAME,
        exist_ok        = True,
        val             = True,
        save            = True,
        plots           = True,
    )

    print("=" * 60)
    print(f"基础版训练完成！结果: {os.path.join(RUN_DIR, RUN_NAME)}")
    print("=" * 60)


if __name__ == "__main__":
    train()
