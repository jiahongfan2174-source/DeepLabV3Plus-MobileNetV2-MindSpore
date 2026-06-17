"""
DeepLabV3+ Decoder 模块

将 ASPP 输出的高级语义特征（H/8）与 backbone 的低级空间特征（H/4）融合，
恢复空间细节信息。
"""

import mindspore.nn as nn
import mindspore.ops as ops


class ConvBNReLU(nn.Cell):
    """Conv2d + BN + ReLU"""

    def __init__(self, in_ch, out_ch, kernel_size=3):
        super(ConvBNReLU, self).__init__()
        self.seq = nn.SequentialCell([
            nn.Conv2d(in_ch, out_ch, kernel_size,
                      pad_mode='same', has_bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        ])

    def construct(self, x):
        return self.seq(x)


class Decoder(nn.Cell):
    """
    DeepLabV3+ Decoder。

    1. low_feat 经 1x1 conv 降维到 48 通道
    2. ASPP 输出上采样 2x 到 H/4
    3. 拼接后经两个 3x3 conv 融合
    """

    def __init__(self, low_channels, aspp_channels=256, decoder_channels=256):
        super(Decoder, self).__init__()

        # 低级特征降维：1x1 conv, 24→48
        self.low_conv = nn.SequentialCell([
            nn.Conv2d(low_channels, 48, kernel_size=1, has_bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
        ])

        # 融合：48 + aspp_channels → decoder_channels
        self.fuse1 = ConvBNReLU(48 + aspp_channels, decoder_channels, kernel_size=3)
        self.fuse2 = ConvBNReLU(decoder_channels, decoder_channels, kernel_size=3)

        self.resize = ops.ResizeBilinearV2(align_corners=False)
        self.concat = ops.Concat(axis=1)

    def construct(self, low_feat, aspp_out):
        # low_feat: (B, low_ch,  H/4, W/4)
        # aspp_out: (B, 256,     H/8, W/8)

        low = self.low_conv(low_feat)                  # (B, 48,  H/4, W/4)
        aspp_up = self.resize(aspp_out,
                              (low.shape[2], low.shape[3]))  # (B, 256, H/4, W/4)

        out = self.concat((aspp_up, low))               # (B, 304, H/4, W/4)
        out = self.fuse1(out)                           # (B, 256, H/4, W/4)
        out = self.fuse2(out)                           # (B, 256, H/4, W/4)
        return out


if __name__ == '__main__':
    import numpy as np
    import mindspore
    from mindspore import Tensor

    mindspore.set_context(mode=mindspore.PYNATIVE_MODE)

    low_feat = Tensor(np.random.randn(2, 24, 128, 256).astype(np.float32))
    aspp_out = Tensor(np.random.randn(2, 256, 64, 128).astype(np.float32))

    decoder = Decoder(low_channels=24, aspp_channels=256)
    decoder.set_train(False)

    output = decoder(low_feat, aspp_out)
    print(f"low_feat : {low_feat.shape}")   # (2, 24,  128, 256)
    print(f"aspp_out : {aspp_out.shape}")   # (2, 256,  64, 128)
    print(f"output   : {output.shape}")     # (2, 256, 128, 256)
    print("Decoder 验证通过 ✓")
