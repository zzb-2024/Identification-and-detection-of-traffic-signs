"""
YOLO11n-seg + C3k2_EMA（P4/P5 深层 EMA 注意力）

改进: backbone P4/P5 的 C3k2 → C3k2_EMA
      C3k2_EMA 继承 C3k2，将内部 Bottleneck 替换为 Bottleneck_EMA
      EMA = Efficient Multi-Scale Attention（多尺度空间+通道注意力）

论文依据:
  - SOD-YOLOv8 (arXiv:2408.04786): EMA 44.2% > CA 43.9% > SE 42.9% > CBAM 42.3%
  - 在 v8 实验中 C2f_EMA 综合评分第一 (109.73%)

架构适配:
  - C3k2 继承 C2f，但内部 Bottleneck 选择逻辑不同（c3k/attn 参数）
  - C3k2_EMA: c3k=True 时用 C3k_EMA（内部 Bottleneck 替换为 Bottleneck_EMA）
              c3k=False 时直接用 Bottleneck_EMA
  - 通过 frozenset patch 让 parse_model 正确处理通道和 repeat

基线: train_yolo11_baseline.py
配置: 100% 对齐 jichu 超参数
自定义 yaml: models/yolo11n-seg-ema.yaml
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

import torch
import torch.nn as nn

PROJECT_ROOT = r"H:\PythonProject1"
DATA_YAML  = os.path.join(PROJECT_ROOT, "dataset", "data.yaml")
RUN_DIR    = os.path.join(PROJECT_ROOT, "runs-clean", "v11")
RUN_NAME   = "yolo11_ema"
SEG_PT     = os.path.join(PROJECT_ROOT, "yolo11n-seg.pt")
YAML_PATH  = os.path.join(PROJECT_ROOT, "_archive", "models", "yolo11n-seg-ema.yaml")

os.makedirs(RUN_DIR, exist_ok=True)


# ============================================================
#  EMA 注意力模块
# ============================================================
class EMA(nn.Module):
    """
    Efficient Multi-Scale Attention
    多尺度空间信息 + 通道注意力，参数量小，计算高效
    """

    def __init__(self, channels, reduction=4):
        super().__init__()
        self.channels = channels
        self.reduction = reduction

        self.conv1x1 = nn.Conv2d(channels, channels, 1, bias=False)
        self.conv3x3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)

        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        spatial = self.conv3x3(self.conv1x1(x))
        channel_att = self.fc(x)
        return x * channel_att + spatial


# ============================================================
#  Bottleneck_EMA（标准 Bottleneck + EMA）
# ============================================================
class Bottleneck_EMA(nn.Module):
    """标准 Bottleneck + EMA 注意力"""

    def __init__(self, c1, c2, shortcut=True, g=1, k=((3, 3), (3, 3)), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        k1 = k[0][0] if isinstance(k[0], (tuple, list)) else k[0]
        k2 = k[1][0] if isinstance(k[1], (tuple, list)) else k[1]
        self.cv1 = nn.Conv2d(c1, c_, k1, 1, k1 // 2, bias=False)
        self.bn1 = nn.BatchNorm2d(c_)
        self.cv2 = nn.Conv2d(c_, c2, k2, 1, k2 // 2, groups=g, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)
        self.add = shortcut and c1 == c2
        self.ema = EMA(c2)

    def forward(self, x):
        out = self.act(self.bn2(self.cv2(self.act(self.bn1(self.cv1(x))))))
        out = self.ema(out)
        return x + out if self.add else out


# ============================================================
#  C3k_EMA（C3k 变体，内部用 Bottleneck_EMA）
# ============================================================
class C3k_EMA(nn.Module):
    """C3k 变体：内部 Bottleneck 替换为 Bottleneck_EMA"""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        super().__init__()
        from ultralytics.nn.modules import Conv
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(
            *(Bottleneck_EMA(c_, c_, shortcut, g, k=((k, k), (k, k)), e=1.0) for _ in range(n))
        )

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


# ============================================================
#  C3k2_EMA（继承 C2f，P4/P5 用 C3k_EMA，其他用 Bottleneck_EMA）
# ============================================================
class C3k2_EMA(nn.Module):
    """
    C3k2 + EMA 注意力版本

    与标准 C3k2 完全对齐:
      - c3k=True:  内部用 C3k_EMA（2层深 Bottleneck_EMA）
      - c3k=False: 内部用 Bottleneck_EMA
      - 通道分割、concat、shortcut 逻辑与 C2f 完全一致
    """

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__()
        from ultralytics.nn.modules import Conv
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            C3k_EMA(self.c, self.c, 2, shortcut, g) if c3k
            else Bottleneck_EMA(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0)
            for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


# ============================================================
#  注册自定义模块到 ultralytics
# ============================================================
def register_modules():
    import ultralytics.nn.tasks as tasks_module
    import types

    # 注入模块到 tasks 的全局命名空间
    tasks_module.C3k2_EMA = C3k2_EMA
    tasks_module.EMA = EMA

    original_parse_model = tasks_module.parse_model

    def patched_parse_model(d, ch, verbose=True):
        """patch parse_model: 让 C3k2_EMA 被当作 C3k2/C2f 类处理通道和 repeat"""
        from ultralytics.nn.modules.block import C3k2

        code = original_parse_model.__code__
        new_globals = original_parse_model.__globals__.copy()
        new_globals['C3k2_EMA'] = C3k2_EMA
        new_globals['EMA'] = EMA

        original_frozenset = frozenset

        def patched_frozenset(items):
            items_list = list(items)
            if C3k2 in items_list and C3k2_EMA not in items_list:
                items_list.append(C3k2_EMA)
            return original_frozenset(items_list)

        new_globals['frozenset'] = patched_frozenset

        new_func = types.FunctionType(
            code, new_globals,
            original_parse_model.__name__,
            original_parse_model.__defaults__,
            original_parse_model.__closure__
        )

        result = new_func(d, ch, verbose)
        new_globals['frozenset'] = original_frozenset
        return result

    tasks_module.parse_model = patched_parse_model
    print("✓ 已注册 C3k2_EMA 模块，已 patch parse_model")


# ============================================================
#  训练
# ============================================================
def train():
    print("=" * 60)
    print("YOLO11n-seg + C3k2_EMA（P4/P5 EMA 注意力）")
    print("基线: yolo11n-seg baseline")
    print("改动: backbone P4/P5 C3k2 → C3k2_EMA")
    print(f"YAML: {YAML_PATH}")
    print(f"输出: {os.path.join(RUN_DIR, RUN_NAME)}")
    print("=" * 60)

    register_modules()

    from ultralytics import YOLO
    model = YOLO(YAML_PATH)

    # 通过 hook 在 model.train() 内部构建完模型后注入预训练权重
    from ultralytics.nn.tasks import BaseModel
    _orig_load = BaseModel.load

    def _patched_load(self, weights, verbose=True):
        """先正常初始化，再覆盖匹配的预训练权重"""
        import torch as _torch
        ckpt = _torch.load(SEG_PT, map_location="cpu", weights_only=False)
        pt_sd = ckpt.get("model", ckpt).float().state_dict()
        model_sd = self.state_dict()
        matched = 0
        for k, v in pt_sd.items():
            if k in model_sd and v.shape == model_sd[k].shape:
                model_sd[k] = v
                matched += 1
        self.load_state_dict(model_sd, strict=False)
        print(f"✓ 已加载预训练权重: {matched}/{len(pt_sd)} matched")

    BaseModel.load = _patched_load

    model.train(
        data            = DATA_YAML,
        epochs          = 120,
        imgsz           = 640,
        batch           = 16,
        device          = 0,
        workers         = 4,
        amp             = True,
        cache           = False,
        lr0             = 0.01,
        lrf             = 0.01,
        cos_lr          = False,
        warmup_epochs   = 3.0,
        warmup_momentum = 0.8,
        optimizer       = "auto",
        momentum        = 0.937,
        weight_decay    = 0.0005,
        box             = 7.5,
        cls             = 0.5,
        dfl             = 1.5,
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
