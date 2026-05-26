"""
YOLOv8-NightSeg-v3: v2 + CARAFE 内容感知上采样

在 v2 基础上累加改进：
  继承 v2:
    1. LightAdaptiveEnhance — 端到端低光自适应增强
    2. C2f-EMA             — EMA注意力，仅在P4/P5深层加
    3. Dice + Focal混合损失（修正版：去掉/area，避免小目标loss爆炸）
  新增 v3:
    4. CARAFE              — 内容感知特征重组上采样（ICCV 2019）
                             替换 neck 两处 nn.Upsample(nearest)
                             预期 mask mAP +1~2%

对比实验:
  v2基础版  | LightAdaptiveEnhance + C2f-EMA + 标准BCE+Dice+Focal | v8_nightseg_v2
  v3+CARAFE | v2 + CARAFE内容感知上采样 + 修正版损失              | v8_nightseg_v3

结果保存：H:/PythonProject1/runs-clean/v8/v8_nightseg_v3
"""
import os

# ==================== 环境设置 ====================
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
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_YAML  = os.path.join(PROJECT_ROOT, "dataset", "data.yaml")
MODEL_YAML = os.path.join(PROJECT_ROOT, "models", "yolov8n-nightseg-v3.yaml")
RUN_DIR    = os.path.join(PROJECT_ROOT, "runs-clean", "v8")
RUN_NAME   = "v8_nightseg_v3"

os.makedirs(RUN_DIR, exist_ok=True)


# ============================================================
#  继承 v2: LightAdaptiveEnhance
# ============================================================
class LightAdaptiveEnhance(nn.Module):
    def __init__(self, channels=3, n_iter=4):
        super().__init__()
        self.n_iter = n_iter
        self.estimator = nn.Sequential(
            nn.Conv2d(channels, 16, 3, 1, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, 1, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, channels, 3, 1, 1, bias=True),
            nn.Tanh(),
        )
        self.target_brightness = nn.Parameter(torch.tensor(0.45))
        self.gate_temp         = nn.Parameter(torch.tensor(0.15))

    def forward(self, x):
        lum      = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        mean_lum = lum.mean(dim=(2, 3), keepdim=True)
        gate     = torch.sigmoid((self.target_brightness - mean_lum) / self.gate_temp.clamp(min=0.01))
        alpha    = self.estimator(x) * 0.5
        enhanced = x
        for _ in range(self.n_iter):
            enhanced = enhanced + alpha * (enhanced * (1 - enhanced))
        return (gate * enhanced + (1 - gate) * x).clamp(0, 1)


# ============================================================
#  继承 v2: EMA + C2f_EMA
# ============================================================
class EMA(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.conv1x1 = nn.Conv2d(channels, channels, 1, bias=False)
        self.conv3x3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x) + self.conv3x3(self.conv1x1(x))


class Bottleneck_EMA(nn.Module):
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


class C2f_EMA(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c   = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, 2 * self.c, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(2 * self.c)
        self.cv2 = nn.Conv2d((2 + n) * self.c, c2, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)
        self.m   = nn.ModuleList(
            Bottleneck_EMA(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0)
            for _ in range(n)
        )

    def forward(self, x):
        y = list(self.act(self.bn1(self.cv1(x))).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.act(self.bn2(self.cv2(torch.cat(y, 1))))


# ============================================================
#  新增 v3: CARAFE — 内容感知特征重组上采样
# ============================================================
class CARAFE(nn.Module):
    """
    CARAFE: Content-Aware ReAssembly of FEatures (Wang et al., ICCV 2019)

    替换 neck 中的 nn.Upsample(nearest)，通过预测每个位置的上采样核权重，
    实现内容感知特征重组，减少边缘模糊，直接改善分割 mask 精度。

    参数:
        c     : 输入通道数（nano量级：第一处256，第二处128）
        k_enc : 核预测卷积核大小（默认3×3）
        k_up  : 上采样核大小（默认5×5，更大感受野）
        c_mid : 中间压缩通道数（默认64，平衡精度与显存）
        scale : 上采样倍率（默认2×）
    """
    def __init__(self, c, k_enc=3, k_up=3, c_mid=32, scale=2):
        super().__init__()
        self.scale = scale
        self.k_up  = k_up
        c_mid = min(c_mid, c)

        # 通道压缩 → 内容感知核预测
        self.comp    = nn.Conv2d(c, c_mid, 1, bias=False)
        self.bn      = nn.BatchNorm2d(c_mid)
        self.enc     = nn.Conv2d(c_mid, (scale * k_up) ** 2, k_enc, padding=k_enc // 2)
        self.ps      = nn.PixelShuffle(scale)   # [B,(s*k)²,H,W] → [B,k²,sH,sW]
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        B, C, H, W = x.shape
        k, s = self.k_up, self.scale

        # Step 1: 预测内容感知上采样核 [B, k², sH, sW]
        kernels = self.enc(F.relu(self.bn(self.comp(x))))  # [B, (s*k)², H, W]
        kernels = self.softmax(self.ps(kernels))            # [B, k², sH, sW]

        # Step 2: 粗上采样，提供邻域特征
        x_up = F.interpolate(x, scale_factor=s, mode='nearest')  # [B, C, sH, sW]

        # Step 3: 内容感知重组（加权 k×k 邻域融合）
        x_unfold = F.unfold(x_up, k, padding=k // 2)        # [B, C·k², sH·sW]
        x_unfold = x_unfold.view(B, C, k * k, s * H * s * W)
        kernels  = kernels.view(B, 1,  k * k, s * H * s * W)

        out = (x_unfold * kernels).sum(dim=2)                # [B, C, sH·sW]
        return out.view(B, C, s * H, s * W)


# ============================================================
#  继承 v2 修正版: Dice + Focal 混合损失（去掉 /area）
# ============================================================
def dice_loss(pred_mask, gt_mask, smooth=1.0):
    pred         = pred_mask.sigmoid()
    intersection = (pred * gt_mask).sum(dim=(1, 2))
    union        = pred.sum(dim=(1, 2)) + gt_mask.sum(dim=(1, 2))
    return (1 - (2.0 * intersection + smooth) / (union + smooth)).mean()


def focal_loss(pred_mask, gt_mask, alpha=0.25, gamma=2.0):
    bce     = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction='none')
    prob    = pred_mask.sigmoid()
    p_t     = prob * gt_mask + (1 - prob) * (1 - gt_mask)
    alpha_t = alpha * gt_mask + (1 - alpha) * (1 - gt_mask)
    return (alpha_t * (1 - p_t) ** gamma * bce).mean()


# ============================================================
#  模块注册
# ============================================================
def register_modules():
    import ultralytics.nn.tasks as tasks_module
    import types

    tasks_module.LightAdaptiveEnhance = LightAdaptiveEnhance
    tasks_module.C2f_EMA              = C2f_EMA
    tasks_module.EMA                  = EMA
    tasks_module.CARAFE               = CARAFE   # ← v3 新增

    original_parse_model = tasks_module.parse_model

    def patched_parse_model(d, ch, verbose=True):
        new_globals = original_parse_model.__globals__.copy()
        new_globals['LightAdaptiveEnhance'] = LightAdaptiveEnhance
        new_globals['C2f_EMA']              = C2f_EMA
        new_globals['EMA']                  = EMA
        new_globals['CARAFE']               = CARAFE   # ← v3 新增

        new_func = types.FunctionType(
            original_parse_model.__code__,
            new_globals,
            original_parse_model.__name__,
            original_parse_model.__defaults__,
            original_parse_model.__closure__,
        )

        original_frozenset = frozenset

        def patched_frozenset(items):
            items_list = list(items)
            from ultralytics.nn.modules import C2f
            if C2f in items_list and C2f_EMA not in items_list:
                items_list.append(C2f_EMA)
            return original_frozenset(items_list)

        new_globals['frozenset'] = patched_frozenset
        result = new_func(d, ch, verbose)
        new_globals['frozenset'] = original_frozenset
        return result

    tasks_module.parse_model = patched_parse_model
    print("✓ 已注册模块: LightAdaptiveEnhance, C2f_EMA, EMA, CARAFE")


# ============================================================
#  损失函数 Patch（修正版：去掉 /area，解决小目标 loss 爆炸）
# ============================================================
def patch_segmentation_loss():
    from ultralytics.utils.loss import v8SegmentationLoss
    from ultralytics.utils.ops import crop_mask

    @staticmethod
    def new_single_mask_loss(gt_mask, pred, proto, xyxy, area):
        # matmul 比 einsum 更快
        n, h, w   = proto.shape
        pred_mask = (pred @ proto.view(n, -1)).view(-1, h, w)

        pred_crop = crop_mask(pred_mask, xyxy)
        gt_crop   = crop_mask(gt_mask,   xyxy)

        # BCE：去掉 /area（小目标面积极小导致 loss 爆炸），统一 .sum()
        loss_bce = (
            F.binary_cross_entropy_with_logits(pred_crop, gt_crop, reduction="none")
            .mean(dim=(1, 2))
        ).sum()

        # Dice + Focal：0~1 范围，与 BCE 量级匹配
        loss_dice  = dice_loss(pred_crop,  gt_crop)
        loss_focal = focal_loss(pred_crop, gt_crop)

        return loss_bce + loss_dice + loss_focal

    v8SegmentationLoss.single_mask_loss = new_single_mask_loss
    print("✓ 已启用混合分割损失（修正版）: BCE + Dice + Focal")


# ============================================================
#  训练主函数
# ============================================================
def train():
    print("=" * 60)
    print("YOLOv8-NightSeg-v3 训练启动")
    print("改进点: v2全部改进 + CARAFE内容感知上采样 + 修正版损失")
    print(f"输出: {os.path.join(RUN_DIR, RUN_NAME)}")
    print("=" * 60)

    register_modules()
    patch_segmentation_loss()

    from ultralytics import YOLO
    model = YOLO(MODEL_YAML)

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
    print(f"训练完成！结果: {os.path.join(RUN_DIR, RUN_NAME)}")
    print("=" * 60)


if __name__ == "__main__":
    train()
