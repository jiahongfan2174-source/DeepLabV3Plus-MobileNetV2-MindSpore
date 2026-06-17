"""
DeepLabV3+ 完整模型
Backbone: MobileNetV2 (output_stride=8)
ASPP + Decoder
"""

import mindspore.nn as nn
import mindspore.ops as ops

from backbone import MobileNetV2, build_backbone
from ASPP import ASPP
from decoder import Decoder


class DeepLabV3Plus(nn.Cell):
    """
    DeepLabV3+ for MobileNetV2 backbone, output_stride=8.

    流程:
      backbone → low_feat(H/4), high_feat(H/8)
      ASPP(high_feat) → aspp_out(H/8, 256)
      Decoder(low_feat, aspp_out) → fused(H/4, 256)
      上采样 4x + 分类器 → logits(H, W, num_classes)
    """

    def __init__(self, num_classes, ckpt_path=None):
        super(DeepLabV3Plus, self).__init__()

        # Backbone
        self.backbone = build_backbone(ckpt_path=ckpt_path)

        # ASPP: MobileNetV2 high_feat = 320 channels, output_stride=8 用 rates (12, 24, 36)
        self.aspp = ASPP(in_channels=320, out_channels=256, atrous_rates=(12, 24, 36))

        # Decoder: low_feat = 24 channels
        self.decoder = Decoder(low_channels=24, aspp_channels=256, decoder_channels=256)

        # 最终上采样 4x (H/4 → H)
        self.resize = ops.ResizeBilinearV2(align_corners=False)

        # 分类器
        self.classifier = nn.Conv2d(256, num_classes, kernel_size=1, has_bias=True)

    def construct(self, x):
        input_h, input_w = x.shape[2], x.shape[3]

        # Backbone
        low_feat, high_feat = self.backbone(x)
        # low_feat:  (B,  24, H/4, W/4)
        # high_feat: (B, 320, H/8, W/8)

        # ASPP
        aspp_out = self.aspp(high_feat)     # (B, 256, H/8, W/8)

        # Decoder
        fused = self.decoder(low_feat, aspp_out)  # (B, 256, H/4, W/4)

        # 上采样到原图分辨率 + 分类
        logits = self.resize(fused, (input_h, input_w))  # (B, 256, H, W)
        logits = self.classifier(logits)                  # (B, num_classes, H, W)

        return logits


if __name__ == '__main__':
    import numpy as np
    import mindspore
    from mindspore import Tensor

    mindspore.set_context(mode=mindspore.PYNATIVE_MODE)

    dummy = Tensor(np.random.randn(2, 3, 512, 1024).astype(np.float32))

    # 不带预训练权重测试
    print("=== 测试网络结构 ===")
    model = DeepLabV3Plus(num_classes=19, ckpt_path=None)
    model.set_train(False)
    logits = model(dummy)
    print(f"输入  : {dummy.shape}")    # (2, 3, 512, 1024)
    print(f"输出  : {logits.shape}")   # (2, 21, 512, 1024)

    # 带预训练 backbone 权重测试
    print("\n=== 加载预训练 backbone ===")
    model2 = DeepLabV3Plus(num_classes=21,
                           ckpt_path="./pretrained/mobilenetv2_ascend.ckpt")
    model2.set_train(False)
    logits2 = model2(dummy)
    print(f"输出  : {logits2.shape}")
    print("DeepLabV3+ 验证通过 ✓")
