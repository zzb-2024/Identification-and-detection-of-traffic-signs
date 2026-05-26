from __future__ import annotations

from app.config import GALLERY_DIR


def load_gallery_items() -> list[dict]:
    items = [
        {
            "item_id": "sample_1",
            "title": "样例 1：夜间交通标志",
            "note": "左侧为原图，右侧为模型预测叠加图（框 + mask）。",
            "original_url": "/media/gallery/sample1_original.jpg",
            "overlay_url": "/media/gallery/sample1_overlay.jpg",
            "mask_url": None,
        },
        {
            "item_id": "sample_2",
            "title": "样例 2：复杂背景场景",
            "note": "该样例用于展示遮挡和低照度下的检测分割效果。",
            "original_url": "/media/gallery/sample2_original.jpg",
            "overlay_url": "/media/gallery/sample2_overlay.jpg",
            "mask_url": None,
        },
        {
            "item_id": "sample_3",
            "title": "样例 3：验证集可视化",
            "note": "基于训练结果文件生成的验证样例。",
            "original_url": "/media/gallery/sample3_original.jpg",
            "overlay_url": "/media/gallery/sample3_overlay.jpg",
            "mask_url": None,
        },
    ]
    existing = []
    for item in items:
        original_file = GALLERY_DIR / item["original_url"].split("/")[-1]
        overlay_file = GALLERY_DIR / item["overlay_url"].split("/")[-1]
        if original_file.is_file() and overlay_file.is_file():
            existing.append(item)
    return existing
