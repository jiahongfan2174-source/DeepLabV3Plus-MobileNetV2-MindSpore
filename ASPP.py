"""
ASPP (Atrous Spatial Pyramid Pooling) 模块
用于 DeepLabV3+ 语义分割网络

论文: Encoder-Decoder with Atrous Separable Convolution for
      Semantic Image Segmentation (Chen et al., ECCV 2018)
"""

import mindspore.nn as nn
import mindspore.ops as ops


class AtrousConvBN(nn.Cell):
    """
    空洞卷积 + BatchNorm + ReLU 的基础单元。

    Args:
        in_channels:  输入通道数
        out_channels: 输出通道数
        kernel_size:  卷积核大小
        dilation:     空洞率（rate），控制感受野大小
                      dilation=1 退化为普通卷积
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
        super(AtrousConvBN, self).__init__()

        # padding = dilation，保证输出尺寸与输入一致
        padding = dilation if kernel_size > 1 else 0

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            pad_mode='pad',
            padding=padding,
            dilation=dilation,
            has_bias=False,       # BN 层会处理偏置，这里关闭
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def construct(self, x):
        return self.relu(self.bn(self.conv(x)))


class GlobalAvgPoolBranch(nn.Cell):
    """
    ASPP 的全局平均池化分支。

    通过对整张特征图做全局平均池化，再上采样回原始尺寸，
    引入全局上下文信息，弥补空洞卷积在超大感受野上的不足。
    """

    def __init__(self, in_channels, out_channels):
        super(GlobalAvgPoolBranch, self).__init__()

        self.gap = nn.AdaptiveAvgPool2d(1)          # 输出 1×1
        self.conv_bn_relu = AtrousConvBN(
            in_channels, out_channels, kernel_size=1, dilation=1
        )
        # 上采样用双线性插值
        self.resize = ops.ResizeBilinearV2(align_corners=False)

    def construct(self, x):
        # x: (B, C, H, W)
        h, w = x.shape[2], x.shape[3]
        out = self.gap(x)                           # (B, C, 1, 1)
        out = self.conv_bn_relu(out)                # (B, 256, 1, 1)
        out = self.resize(out, (h, w))              # (B, 256, H, W)
        return out


class ASPP(nn.Cell):
    """
    Atrous Spatial Pyramid Pooling 模块。

    对同一特征图并行使用 5 个不同感受野的分支，然后拼接融合：
      1. 1×1 卷积            —— 点级上下文
      2. 3×3 空洞卷积 rate=6  —— 中等感受野
      3. 3×3 空洞卷积 rate=12 —— 较大感受野
      4. 3×3 空洞卷积 rate=18 —— 更大感受野
      5. 全局平均池化分支      —— 全图上下文

    Args:
        in_channels:   来自 backbone 的输入通道数（MobileNetV2 为 320）
        out_channels:  每个分支的输出通道数（论文默认 256）
        atrous_rates:  三个空洞卷积的 rate 列表（output_stride=8 用 (12, 24, 36)）
    """

    def __init__(self, in_channels=320, out_channels=256, atrous_rates=(12, 24, 36)):
        super(ASPP, self).__init__()

        # 分支 1：1×1 卷积
        self.branch1 = AtrousConvBN(in_channels, out_channels, kernel_size=1, dilation=1)

        # 分支 2~4：三个不同 rate 的 3×3 空洞卷积
        self.branch2 = AtrousConvBN(in_channels, out_channels, kernel_size=3, dilation=atrous_rates[0])
        self.branch3 = AtrousConvBN(in_channels, out_channels, kernel_size=3, dilation=atrous_rates[1])
        self.branch4 = AtrousConvBN(in_channels, out_channels, kernel_size=3, dilation=atrous_rates[2])

        # 分支 5：全局平均池化
        self.branch5 = GlobalAvgPoolBranch(in_channels, out_channels)

        # 拼接后融合：5 个分支 × out_channels → out_channels
        self.project = AtrousConvBN(
            in_channels=out_channels * 5,
            out_channels=out_channels,
            kernel_size=1,
            dilation=1,
        )

        self.dropout = nn.Dropout(p=0.5)   # 训练时防止过拟合
        self.concat = ops.Concat(axis=1)

    def construct(self, x):
        """
        前向传播。

        Args:
            x: 来自 backbone 的特征图，shape (B, in_channels, H, W)

        Returns:
            融合后的特征图，shape (B, out_channels, H, W)
        """
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        b5 = self.branch5(x)

        # 在通道维度拼接所有分支：(B, 256*5, H, W)
        out = self.concat((b1, b2, b3, b4, b5))

        # 1×1 卷积融合 → (B, 256, H, W)
        out = self.project(out)
        out = self.dropout(out)

        return out


# ─────────────────────────────────────────────
# 快速验证：在 ModelArts / 本地直接 python aspp.py
# ─────────────────────────────────────────────
if __name__ == '__main__':
    import mindspore
    import numpy as np
    from mindspore import Tensor

    mindspore.set_context(mode=mindspore.PYNATIVE_MODE)

    # MobileNetV2 backbone 在 output_stride=8 下对 512×1024 图像的输出
    # H_feat = 512/8 = 64,  W_feat = 1024/8 = 128
    dummy_input = Tensor(np.random.randn(2, 320, 64, 128).astype(np.float32))

    aspp = ASPP(in_channels=320, out_channels=256, atrous_rates=(12, 24, 36))
    aspp.set_train(False)

    output = aspp(dummy_input)
    print(f"输入 shape : {dummy_input.shape}")   # (2, 320, 64, 128)
    print(f"输出 shape : {output.shape}")        # (2, 256, 64, 128)
    print("ASPP 验证通过 ✓")