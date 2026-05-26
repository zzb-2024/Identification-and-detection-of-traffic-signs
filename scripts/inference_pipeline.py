"""
完整推理流程：夜间图像增强 → 目标检测 → 实例分割
- 对夜间图像做 Zero-DCE 增强
- 在增强后的图像上做目标检测 + 实例分割
输出：① 纯增强图  ② 增强图+检测框+分割掩码
"""
import os
import sys

tsr_path = r"D:\Anaconda\envs\tsr"
os.environ["PATH"] = os.pathsep.join([
    tsr_path,
    os.path.join(tsr_path, "Scripts"),
    os.path.join(tsr_path, "Library", "bin"),
    r"D:\Anaconda\condabin"
])
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torchvision import transforms
from PIL import Image
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
ZERO_DCE_DIR = os.path.join(PROJECT_ROOT, "zero_dce")
sys.path.insert(0, ZERO_DCE_DIR)


def load_enhancer():
    """加载 Zero-DCE 增强模型"""
    from model import enhance_net_nopool
    weight_path = os.path.join(ZERO_DCE_DIR, "weights", "Epoch99.pth")
    if not os.path.isfile(weight_path):
        return None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = enhance_net_nopool()
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.to(device)
    model.eval()
    return model, device


def enhance_image(img: Image.Image, enhancer, device):
    """对单张图像做 Zero-DCE 增强"""
    to_tensor = transforms.ToTensor()
    to_pil = transforms.ToPILImage()
    x = to_tensor(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        _, out, _ = enhancer(x)
    return to_pil(torch.clamp(out.squeeze(0).cpu(), 0, 1))


def main():
    from ultralytics import YOLO
    
    # 路径配置
    seg_weights = os.path.join(PROJECT_ROOT, "runs", "detect", "train_seg", "weights", "best.pt")
    if not os.path.isfile(seg_weights):
        seg_weights = os.path.join(PROJECT_ROOT, "runs", "detect", "train_seg", "best.pt")
    if not os.path.isfile(seg_weights):
        print("❌ 未找到训练好的分割模型，请先运行 train_yolo_seg.py")
        return
    
    source = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PROJECT_ROOT, "dataset", "images", "test")
    output_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(PROJECT_ROOT, "runs", "pipeline")
    enhanced_dir = os.path.join(output_dir, "enhanced")  # 纯增强图
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(enhanced_dir, exist_ok=True)
    
    # 加载模型
    enhancer, enh_device = load_enhancer()
    if enhancer is None:
        print("⚠ Zero-DCE 权重未找到，将跳过夜间增强步骤")
    else:
        print("✅ 已加载 Zero-DCE，将对夜间图像进行增强")
    
    seg_model = YOLO(seg_weights)
    
    # 收集待处理图像
    if os.path.isfile(source):
        sources = [source]
    else:
        sources = [
            os.path.join(source, f) for f in sorted(os.listdir(source))
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ]
    
    images = []
    for i, path in enumerate(sources):
        img = Image.open(path).convert("RGB")
        if enhancer is not None:
            img = enhance_image(img, enhancer, enh_device)
            # 保存纯增强图（夜间增强结果）
            base = os.path.splitext(os.path.basename(path))[0]
            img.save(os.path.join(enhanced_dir, f"{base}_enhanced.jpg"))
        images.append(np.array(img))
    
    if not images:
        print("未找到图像")
        return
    
    # 在增强后的图像上做检测 + 分割
    results = seg_model.predict(images, save=True, project=output_dir, name="predict", exist_ok=True)
    
    print(f"\n✅ 处理完成，共 {len(images)} 张")
    print(f"   - 夜间增强图（无框无掩码）: {enhanced_dir}")
    print(f"   - 增强图 + 检测 + 分割:    {output_dir}/predict/")


if __name__ == "__main__":
    main()
