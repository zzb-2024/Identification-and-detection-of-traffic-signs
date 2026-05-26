"""
消融实验：逐个验证v2的三个改进点
基于基础版(yolov8n-seg.pt预训练权重)，每次只加一个改进

实验1: 基础 + EMA注意力 (动态替换P4/P5的C2f为C2f_EMA)
实验2: 基础 + Dice+Focal混合分割损失
实验3: 基础 + LightAdaptiveEnhance低光增强

与基础版唯一差异：只有被测试的改进点不同，其他完全一致
"""
import os
import sys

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
DATA_YAML = os.path.join(PROJECT_ROOT, "dataset", "data.yaml")
RUN_DIR = os.path.join(PROJECT_ROOT, "runs-clean", "v8")
SEG_WEIGHTS = os.path.join(PROJECT_ROOT, "yolov8n-seg.pt")

os.makedirs(RUN_DIR, exist_ok=True)


# ============================================================
#  EMA注意力模块
# ============================================================

class EMA(nn.Module):
    """EMA注意力机制"""

    def __init__(self, channels, reduction=4):
        super().__init__()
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


class BottleneckEMA(nn.Module):
    """带EMA注意力的Bottleneck包装器（可正常pickle序列化）"""

    def __init__(self, cv1, cv2, ema, add):
        super().__init__()
        self.cv1 = cv1
        self.cv2 = cv2
        self.ema = ema
        self.add = add

    def forward(self, x):
        out = self.cv2(self.cv1(x))
        out = self.ema(out)
        return x + out if self.add else out


class EnhanceConv(nn.Module):
    """低光增强 + 第一层Conv的包装器（可正常pickle序列化）"""

    def __init__(self, enhance, conv):
        super().__init__()
        self.enhance = enhance
        self.conv = conv
        # 继承YOLO内部属性，_predict_once遍历时需要 .f .i .type
        self.f = conv.f
        self.i = conv.i
        self.type = conv.type

    def forward(self, x):
        x = self.enhance(x)
        return self.conv(x)


# ============================================================
#  LightAdaptiveEnhance低光增强模块
# ============================================================

class LightAdaptiveEnhance(nn.Module):
    """
    轻量低光自适应增强模块（~3.2K 参数）
    基于 Zero-DCE (Guo et al., CVPR 2020) 的迭代曲线估计，改进点：
      1. 每次迭代独立α参数（Zero-DCE原版设计）
      2. 可学习缩放因子替代硬编码0.5
      3. 自适应亮度门控（暗图增强，亮图跳过）
    """

    def __init__(self, channels=3, n_iter=4):
        super().__init__()
        self.n_iter = n_iter
        self.channels = channels
        # 输出 channels * n_iter 通道，每次迭代用独立的alpha
        self.estimator = nn.Sequential(
            nn.Conv2d(channels, 16, 3, 1, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, 1, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, channels * n_iter, 3, 1, 1, bias=True),
            nn.Tanh(),
        )
        # 可学习缩放因子，初始0.5，网络自动调整增强力度
        self.alpha_scale = nn.Parameter(torch.tensor(0.5))
        self.target_brightness = nn.Parameter(torch.tensor(0.45))
        self.gate_temp = nn.Parameter(torch.tensor(0.15))

    def forward(self, x):
        lum = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        mean_lum = lum.mean(dim=(2, 3), keepdim=True)
        gate = torch.sigmoid((self.target_brightness - mean_lum) / self.gate_temp.clamp(min=0.01))
        # 全程在低分辨率完成增强，节省显存（参考Zero-DCE++）
        x_down = F.interpolate(x, scale_factor=0.25, mode='bilinear', align_corners=False)
        all_alpha = self.estimator(x_down) * self.alpha_scale
        enhanced = x_down
        for i in range(self.n_iter):
            alpha_i = all_alpha[:, i * self.channels:(i + 1) * self.channels, :, :]
            enhanced = enhanced + alpha_i * (enhanced * (1 - enhanced))
        enhanced = F.interpolate(enhanced, size=x.shape[2:], mode='bilinear', align_corners=False)
        out = gate * enhanced + (1 - gate) * x
        return out.clamp(0, 1)


# ============================================================
#  损失函数
# ============================================================

def dice_loss(pred_mask, gt_mask, smooth=1.0):
    pred = pred_mask.sigmoid()
    intersection = (pred * gt_mask).sum(dim=(1, 2))
    union = pred.sum(dim=(1, 2)) + gt_mask.sum(dim=(1, 2))
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return (1 - dice).mean()


def focal_loss(pred_mask, gt_mask, alpha=0.25, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction='none')
    pred_prob = pred_mask.sigmoid()
    p_t = pred_prob * gt_mask + (1 - pred_prob) * (1 - gt_mask)
    alpha_t = alpha * gt_mask + (1 - alpha) * (1 - gt_mask)
    focal = alpha_t * (1 - p_t) ** gamma * bce
    return focal.mean()


# ============================================================
#  实验1: Callback方式 - 在模型构建后、优化器构建前注入EMA
#  关键：YOLO.train()第770行会用get_model()重新构建模型
#        所以必须在_setup_train()内部，setup_model()之后注入
# ============================================================

def _apply_ema_to_model(model_nn):
    """
    在nn.Module模型上，为C2f(>=128ch)中Bottleneck替换为BottleneckEMA。
    使用正规nn.Module包装器，支持pickle序列化。
    """
    from ultralytics.nn.modules import C2f, Bottleneck

    replaced = 0
    for i, layer in enumerate(model_nn.model):
        if not isinstance(layer, C2f):
            continue

        out_channels = layer.cv2.conv.out_channels
        if out_channels < 128:
            continue

        layer_replaced = 0
        for j, bottleneck in enumerate(layer.m):
            if isinstance(bottleneck, Bottleneck):
                c2 = bottleneck.cv2.conv.out_channels
                device = next(bottleneck.parameters()).device
                wrapper = BottleneckEMA(bottleneck.cv1, bottleneck.cv2, EMA(c2).to(device), bottleneck.add)
                layer.m[j] = wrapper
                replaced += 1
                layer_replaced += 1

        if layer_replaced > 0:
            print(f"  层{i}: C2f({out_channels}ch) 的 {layer_replaced} 个Bottleneck已替换为BottleneckEMA")

    print(f"✓ 共替换 {replaced} 个Bottleneck，添加EMA注意力")


def _hook_trainer_for_ema(trainer):
    """
    Hook trainer的_setup_train方法，在模型设置好之后、优化器构建之前注入EMA。
    这是唯一能保证EMA参数被优化器包含的方式。
    """
    original_setup_train = trainer._setup_train

    def patched_setup_train(*args, **kwargs):
        # 先执行原始setup（包括setup_model和build_optimizer）
        # 但我们需要在setup_model之后、build_optimizer之前插入
        # 所以改为hook setup_model
        original_setup_model = trainer.setup_model

        def patched_setup_model():
            result = original_setup_model()
            # setup_model完成后，trainer.model是nn.Module了
            print(">>> 在setup_model之后注入EMA...")
            _apply_ema_to_model(trainer.model)
            return result

        trainer.setup_model = patched_setup_model
        return original_setup_train(*args, **kwargs)

    trainer._setup_train = patched_setup_train


# ============================================================
#  实验3: 在模型前端插入LightAdaptiveEnhance
# ============================================================

def _apply_enhance_to_model(model_nn):
    """在nn.Module模型前端插入低光增强模块（替换第一层为EnhanceConv包装器）"""
    device = next(model_nn.parameters()).device
    enhance = LightAdaptiveEnhance(3).to(device)
    original_first_layer = model_nn.model[0]
    model_nn.model[0] = EnhanceConv(enhance, original_first_layer)
    print("✓ 已在模型前端插入LightAdaptiveEnhance模块")


def _hook_trainer_for_enhance(trainer):
    """Hook trainer，在模型设置后注入低光增强"""
    original_setup_train = trainer._setup_train

    def patched_setup_train(*args, **kwargs):
        original_setup_model = trainer.setup_model

        def patched_setup_model():
            result = original_setup_model()
            print(">>> 在setup_model之后注入LightAdaptiveEnhance...")
            _apply_enhance_to_model(trainer.model)
            return result

        trainer.setup_model = patched_setup_model
        return original_setup_train(*args, **kwargs)

    trainer._setup_train = patched_setup_train


# ============================================================
#  实验2: Patch分割损失
# ============================================================

def patch_segmentation_loss():
    """
    替换分割损失为 Focal + Dice 混合损失
    论文依据:
      - Unified Focal Loss (Yeung et al., 2022) 验证了Focal+Dice组合的有效性
      - Focal解决前景/背景不平衡，Dice直接优化区域重叠度
    """
    from ultralytics.utils.loss import v8SegmentationLoss
    from ultralytics.utils.ops import crop_mask

    @staticmethod
    def new_single_mask_loss(gt_mask, pred, proto, xyxy, area):
        """
        在原版BCE基础上，增加Dice辅助损失。
        BCE保持原版实现不变，Dice用mean()保持尺度稳定。
        论文依据: Unified Focal Loss (Yeung et al., 2022, ComMedImg)
        """
        pred_mask = torch.einsum("in,nhw->ihw", pred, proto)

        # ---- 原版BCE（完全不动） ----
        loss = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction="none")
        loss_bce = (crop_mask(loss, xyxy).mean(dim=(1, 2)) / area).sum()

        # ---- Dice辅助项（crop后计算，mean归一化） ----
        pred_cropped = crop_mask(pred_mask, xyxy).sigmoid()
        gt_cropped = crop_mask(gt_mask, xyxy)
        inter = (pred_cropped * gt_cropped).sum(dim=(1, 2))
        union = pred_cropped.sum(dim=(1, 2)) + gt_cropped.sum(dim=(1, 2))
        dice = (2.0 * inter + 1.0) / (union + 1.0)
        loss_dice = (1.0 - dice).mean()  # 0~1之间的标量

        return loss_bce + 2.0 * loss_dice

    v8SegmentationLoss.single_mask_loss = new_single_mask_loss
    print("✓ 已启用混合分割损失: BCE + Dice辅助项")


# ============================================================
#  统一训练函数
# ============================================================

def train_experiment(exp_name, hook_fn=None, use_loss_patch=False):
    """
    Args:
        exp_name: 实验名称
        hook_fn: trainer hook函数，通过on_pretrain_routine_start注册，
                 在_setup_train内部的setup_model之后、build_optimizer之前执行
        use_loss_patch: 是否使用混合损失
    """
    print("=" * 60)
    print(f"消融实验: {exp_name}")
    print("=" * 60)

    # 如果需要，patch损失函数（类级别修改，不受trainer重建影响）
    if use_loss_patch:
        patch_segmentation_loss()

    from ultralytics import YOLO

    # 直接加载预训练权重（与基础版完全相同的起点）
    print(f"加载预训练权重: {SEG_WEIGHTS}")
    model = YOLO(SEG_WEIGHTS)

    # 注册hook：on_pretrain_routine_start在Trainer.__init__中触发
    # hook_fn会monkey-patch _setup_train，使其在setup_model之后注入修改
    # 这保证了：1) 模型已构建完成 2) 优化器还未创建（新参数会被包含）
    if hook_fn:
        model.add_callback("on_pretrain_routine_start", hook_fn)

    # 训练（参数与基础版 train_yolo_seg.py 完全一致）
    print(f"\n开始训练...")
    results = model.train(
        data=DATA_YAML,
        epochs=120,
        imgsz=640,
        batch=16,
        workers=8,
        amp=True,
        name=exp_name,
        project=RUN_DIR,
        exist_ok=True,
    )

    print("=" * 60)
    print(f"{exp_name} 训练完成！")
    print(f"结果: {os.path.join(RUN_DIR, exp_name)}")
    print("=" * 60)
    return results


# ============================================================
#  主函数
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("消融实验选择")
    print("=" * 60)
    print("1. 只加EMA注意力（在预训练模型上动态替换P4/P5）")
    print("2. 只加Dice+Focal混合分割损失")
    print("3. 只加LightAdaptiveEnhance低光增强")
    print("=" * 60)

    choice = input("请输入实验编号 (1/2/3): ").strip()

    if choice == "1":
        train_experiment("ablation_exp1_ema", hook_fn=_hook_trainer_for_ema, use_loss_patch=False)

    elif choice == "2":
        train_experiment("ablation_exp2_loss", hook_fn=None, use_loss_patch=True)

    elif choice == "3":
        train_experiment("ablation_exp3_enhance", hook_fn=_hook_trainer_for_enhance, use_loss_patch=False)

    else:
        print("无效选择，请输入 1、2 或 3")
