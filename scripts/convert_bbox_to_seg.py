"""
将检测格式标签（bbox）转换为分割格式（polygon）
YOLO 检测: class_id x_center y_center width height
YOLO 分割: class_id x1 y1 x2 y2 x3 y3 x4 y4  （矩形四个角点，归一化 0~1）
"""
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
LABELS_ROOT = os.path.join(PROJECT_ROOT, "dataset", "labels")
BACKUP_ROOT = os.path.join(PROJECT_ROOT, "dataset", "labels_bbox_backup")


def bbox_to_polygon(line: str) -> str:
    """将一行 bbox 转为 polygon 格式"""
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    cls = parts[0]
    xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
    x_min = xc - w / 2
    x_max = xc + w / 2
    y_min = yc - h / 2
    y_max = yc + h / 2
    # 顺时针四个角点
    return f"{cls} {x_min:.6f} {y_min:.6f} {x_max:.6f} {y_min:.6f} {x_max:.6f} {y_max:.6f} {x_min:.6f} {y_max:.6f}"


def convert_dir(src_dir: str, dst_dir: str, backup: bool = True):
    os.makedirs(dst_dir, exist_ok=True)
    if backup:
        os.makedirs(os.path.join(BACKUP_ROOT, os.path.basename(src_dir)), exist_ok=True)
    count = 0
    for f in os.listdir(src_dir):
        if not f.endswith(".txt"):
            continue
        src_path = os.path.join(src_dir, f)
        dst_path = os.path.join(dst_dir, f)
        with open(src_path, "r", encoding="utf-8") as fp:
            lines = fp.readlines()
        new_lines = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            poly = bbox_to_polygon(line)
            if poly:
                new_lines.append(poly)
        if backup:
            shutil.copy2(src_path, os.path.join(BACKUP_ROOT, os.path.basename(src_dir), f))
        with open(dst_path, "w", encoding="utf-8") as fp:
            fp.write("\n".join(new_lines) + "\n")
        count += 1
    return count


import shutil

if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        src = os.path.join(LABELS_ROOT, split)
        if not os.path.isdir(src):
            continue
        n = convert_dir(src, src, backup=True)
        print(f"  {split}: {n} 个标签已转为分割格式")
    if os.path.isdir(BACKUP_ROOT):
        print(f"  原始 bbox 备份: {BACKUP_ROOT}")
    print("✅ 转换完成")
