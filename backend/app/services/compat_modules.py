"""
PyTorch pickle 反序列化兼容层。

`train_ablation.py` 训练时把 EMA / BottleneckEMA / LightAdaptiveEnhance /
EnhanceConv 几个自定义 nn.Module 类挂在 `__main__` 上，权重 .pt 内的 pickle
引用是 `__main__.EMA` 等。后端 uvicorn 进程的 `__main__` 没有这些类，加载会报
`Can't get attribute 'EMA' on <module '__main__'>`。

本文件复刻这些类的实现（与训练脚本保持签名 + forward 一致），并在 import 时把
它们注入 `sys.modules['__main__']`，让 pickle 能找到。
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


class EMA(nn.Module):
    """EMA 注意力机制（与 train_ablation.py 保持一致）。"""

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
        spatial = self.conv3x3(self.conv1x1(x))
        channel_att = self.fc(x)
        return x * channel_att + spatial


class BottleneckEMA(nn.Module):
    """带 EMA 注意力的 Bottleneck 包装器。"""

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
    """低光增强 + 第一层 Conv 的包装器。"""

    def __init__(self, enhance, conv):
        super().__init__()
        self.enhance = enhance
        self.conv = conv
        self.f = conv.f
        self.i = conv.i
        self.type = conv.type

    def forward(self, x):
        x = self.enhance(x)
        return self.conv(x)


class LightAdaptiveEnhance(nn.Module):
    """轻量低光自适应增强模块（基于 Zero-DCE 的迭代曲线估计）。"""

    def __init__(self, channels=3, n_iter=4):
        super().__init__()
        self.n_iter = n_iter
        self.channels = channels
        self.estimator = nn.Sequential(
            nn.Conv2d(channels, 16, 3, 1, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, 1, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, channels * n_iter, 3, 1, 1, bias=True),
            nn.Tanh(),
        )
        self.alpha_scale = nn.Parameter(torch.tensor(0.5))
        self.target_brightness = nn.Parameter(torch.tensor(0.45))
        self.gate_temp = nn.Parameter(torch.tensor(0.15))

    def forward(self, x):
        lum = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        mean_lum = lum.mean(dim=(2, 3), keepdim=True)
        gate = torch.sigmoid((self.target_brightness - mean_lum) / self.gate_temp.clamp(min=0.01))
        x_down = F.interpolate(x, scale_factor=0.25, mode="bilinear", align_corners=False)
        all_alpha = self.estimator(x_down) * self.alpha_scale
        enhanced = x_down
        for i in range(self.n_iter):
            alpha_i = all_alpha[:, i * self.channels:(i + 1) * self.channels, :, :]
            enhanced = enhanced + alpha_i * (enhanced * (1 - enhanced))
        enhanced = F.interpolate(enhanced, size=x.shape[2:], mode="bilinear", align_corners=False)
        out = gate * enhanced + (1 - gate) * x
        return out.clamp(0, 1)


# 注入到 __main__ —— pickle 反序列化时按 fully-qualified name 查找
_MAIN = sys.modules["__main__"]
for _cls in (EMA, BottleneckEMA, EnhanceConv, LightAdaptiveEnhance):
    if not hasattr(_MAIN, _cls.__name__):
        setattr(_MAIN, _cls.__name__, _cls)


# ---------- 给 ultralytics 的 Bottleneck 补一个 new_forward 别名 ----------
# v8_overall_best (EMA 模型) 训练时用的 ultralytics 版本里，某些 Bottleneck 实例
# 把 forward 改名/别名为 new_forward，pickle 用 getattr(<bottleneck>, 'new_forward')
# 保存了引用。当前装的 8.3.187 没有这个别名，反序列化报
# `'Bottleneck' object has no attribute 'new_forward'`。补一个别名即可。
try:
    from ultralytics.nn.modules import Bottleneck as _UltraBottleneck

    if not hasattr(_UltraBottleneck, "new_forward"):
        _UltraBottleneck.new_forward = _UltraBottleneck.forward
except Exception:  # pragma: no cover  ultralytics 不可用时静默
    pass
