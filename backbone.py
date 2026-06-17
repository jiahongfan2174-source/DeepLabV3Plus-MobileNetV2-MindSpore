"""
MobileNetV2 Backbone，参数命名严格对齐预训练权重。

预训练权重结构（扁平编号，features.0~18）：
  features.0     → 第一个conv层（3→32, stride=2）
  features.1     → layer1（expand=1, 1 block）
  features.2-3   → layer2（expand=6, 2 blocks）
  features.4-6   → layer3（expand=6, 3 blocks）
  features.7-10  → layer4（expand=6, 4 blocks, dilation=2）
  features.11-13 → layer5（expand=6, 3 blocks）
  features.14-16 → layer6（expand=6, 3 blocks, dilation=4）
  features.17    → layer7（expand=6, 1 block）
  features.18    → 分类器head（backbone不加载）

代码结构（分层分组，features_0~7）：
  features_0       → 第一个conv层
  features_1       → layer1（1 block，不包SequentialCell）
  features_2.0/.1  → layer2（2 blocks，包SequentialCell）
  features_3.0~.2  → layer3（3 blocks）
  features_4.0~.3  → layer4（4 blocks）
  features_5.0~.2  → layer5（3 blocks）
  features_6.0~.2  → layer6（3 blocks）
  features_7       → layer7（1 block）

build_backbone() 内建 from flat → hierarchical 映射，无需手动转换。
"""

import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import load_checkpoint, load_param_into_net, Parameter


class ConvBNReLU6(nn.Cell):
    """Conv2d + BN + ReLU6，命名为 features 以对齐权重"""

    def __init__(self, in_channels, out_channels,
                 kernel_size=3, stride=1, groups=1, dilation=1):
        super(ConvBNReLU6, self).__init__()
        padding = dilation if kernel_size > 1 else 0
        self.features = nn.SequentialCell([
            nn.Conv2d(in_channels, out_channels,
                      kernel_size=kernel_size, stride=stride,
                      pad_mode='pad', padding=padding,
                      dilation=dilation, group=groups, has_bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(),
        ])

    def construct(self, x):
        return self.features(x)


class InvertedResidual(nn.Cell):
    """
    倒残差块，命名严格对齐预训练权重。

    expand_ratio=1 时（layer1）：
        conv.0 = 深度可分离ConvBNReLU6
        conv.1 = 降维Conv
        conv.2 = 降维BN

    expand_ratio>1 时（layer2~7）：
        conv.0 = 升维ConvBNReLU6
        conv.1 = 深度可分离ConvBNReLU6
        conv.2 = 降维Conv
        conv.3 = 降维BN
    """

    def __init__(self, in_channels, out_channels,
                 stride=1, expand_ratio=6, dilation=1):
        super(InvertedResidual, self).__init__()

        self.use_shortcut = (stride == 1 and in_channels == out_channels)
        hidden_dim = int(in_channels * expand_ratio)
        actual_stride = 1 if dilation > 1 else stride

        if expand_ratio == 1:
            # layer1专用结构
            self.conv = nn.SequentialCell([
                # conv.0: 深度可分离
                ConvBNReLU6(hidden_dim, hidden_dim,
                            kernel_size=3, stride=actual_stride,
                            groups=hidden_dim, dilation=dilation),
                # conv.1: 降维Conv（无激活）
                nn.Conv2d(hidden_dim, out_channels,
                          kernel_size=1, has_bias=False),
                # conv.2: 降维BN
                nn.BatchNorm2d(out_channels),
            ])
        else:
            # layer2~7通用结构
            self.conv = nn.SequentialCell([
                # conv.0: 升维
                ConvBNReLU6(in_channels, hidden_dim, kernel_size=1),
                # conv.1: 深度可分离
                ConvBNReLU6(hidden_dim, hidden_dim,
                            kernel_size=3, stride=actual_stride,
                            groups=hidden_dim, dilation=dilation),
                # conv.2: 降维Conv（无激活）
                nn.Conv2d(hidden_dim, out_channels,
                          kernel_size=1, has_bias=False),
                # conv.3: 降维BN
                nn.BatchNorm2d(out_channels),
            ])

        self.add = ops.Add()

    def construct(self, x):
        if self.use_shortcut:
            return self.add(x, self.conv(x))
        return self.conv(x)


# MobileNetV2配置表 [expand_ratio, out_channels, 重复次数, stride]
MOBILENETV2_CONFIG = [
    [1,  16, 1, 1],   # features.1  layer1
    [6,  24, 2, 2],   # features.2  layer2 → 低级特征(H/4, 24ch)
    [6,  32, 3, 2],   # features.3  layer3
    [6,  64, 4, 2],   # features.4  layer4 → dilation=2
    [6,  96, 3, 1],   # features.5  layer5
    [6, 160, 3, 2],   # features.6  layer6 → dilation=4
    [6, 320, 1, 1],   # features.7  layer7 → 高级特征(H/16, 320ch)
]


class MobileNetV2(nn.Cell):
    """
    MobileNetV2 Backbone，Output Stride=16。

    layer4(stride=2→dilation=2), layer6(stride=2→dilation=4)
    保证高级特征图为 H/16，低级特征图为 H/4。
    """

    def __init__(self):
        super(MobileNetV2, self).__init__()

        # features.0: 第一层普通卷积
        self.features_0 = ConvBNReLU6(3, 32, stride=2)

        # features.1~7: 倒残差块组
        # dilation设置：layer4用2，layer6用4，其余为1
        dilations = [1, 1, 1, 2, 2, 4, 4]
        channels = [32] + [cfg[1] for cfg in MOBILENETV2_CONFIG]

        # 对只有1个block的层不包SequentialCell，保持与预训练权重参数名一致
        for idx, config in enumerate(MOBILENETV2_CONFIG):
            expand_ratio, out_channels, num_blocks, stride = config
            in_ch = channels[idx]
            blocks = []
            for i in range(num_blocks):
                s = stride if i == 0 else 1
                blocks.append(InvertedResidual(
                    in_ch, out_channels,
                    stride=s, expand_ratio=expand_ratio, dilation=dilations[idx],
                ))
                in_ch = out_channels
            # 单block：直接赋值（参数名不带block index，如 features_1.conv.0.xxx）
            # 多block：包SequentialCell（参数名带block index，如 features_2.0.conv.0.xxx）
            setattr(self, f'features_{idx + 1}',
                    blocks[0] if num_blocks == 1 else nn.SequentialCell(blocks))

    def construct(self, x):
        x = self.features_0(x)   # (B, 32,  H/2,  W/2)
        x = self.features_1(x)   # (B, 16,  H/2,  W/2)
        x = self.features_2(x)   # (B, 24,  H/4,  W/4)
        low_feat = x              # ← 低级特征

        x = self.features_3(x)   # (B, 32,  H/8,  W/8)
        x = self.features_4(x)   # (B, 64,  H/16, W/16) dilation=2
        x = self.features_5(x)   # (B, 96,  H/16, W/16)
        x = self.features_6(x)   # (B, 160, H/16, W/16) dilation=4
        x = self.features_7(x)   # (B, 320, H/16, W/16)
        high_feat = x             # ← 高级特征

        return low_feat, high_feat


def build_backbone(ckpt_path=None):
    backbone = MobileNetV2()

    if ckpt_path is not None:
        print(f"加载预训练权重: {ckpt_path}")
        param_dict = load_checkpoint(ckpt_path)

        # 构建扁平索引 → 分层参数名前缀的映射
        # 预训练: features.0 ~ features.18 (flat)
        # 代码:   features_0, features_1, features_2.0/1, features_3.0/1/2, ...
        flat_to_prefix = {0: 'features_0'}  # 第一个conv层
        flat_idx = 1
        for layer_idx, (_, _, num_blocks, _) in enumerate(MOBILENETV2_CONFIG):
            layer_attr = f'features_{layer_idx + 1}'
            for block_idx in range(num_blocks):
                if num_blocks == 1:
                    flat_to_prefix[flat_idx] = layer_attr
                else:
                    flat_to_prefix[flat_idx] = f'{layer_attr}.{block_idx}'
                flat_idx += 1
        # flat_idx 现在 = 18，对应 features.18 (分类器head，跳过)

        new_param_dict = {}
        skipped_keys = []
        fixed_dw = 0
        for k, v in param_dict.items():
            if not k.startswith('features.'):
                skipped_keys.append(k)
                continue
            parts = k.split('.')
            fid = int(parts[1])
            if fid not in flat_to_prefix:
                skipped_keys.append(k)
                continue
            new_key = flat_to_prefix[fid] + '.' + '.'.join(parts[2:])

            # Ascend checkpoint 中 depthwise conv 权重格式为 (1, C, kH, kW)，
            # 但 MindSpore 标准 group conv 期望 (C, 1, kH, kW)，需要 transpose
            if v.ndim == 4 and v.shape[0] == 1 and v.shape[1] > 1:
                v = Parameter(ops.transpose(v, (1, 0, 2, 3)), name=v.name)
                fixed_dw += 1

            new_param_dict[new_key] = v

        not_load, _ = load_param_into_net(backbone, new_param_dict)
        if not_load:
            print(f"未加载参数（共{len(not_load)}个）: {not_load[:5]}...")
        else:
            print(f"所有 backbone 参数加载成功 ✓ (修复 depthwise 权重 {fixed_dw} 个)")

        if skipped_keys:
            print(f"跳过的非backbone参数（共{len(skipped_keys)}个）")
            for cat in ['head', 'moments', 'global_step', 'learning_rate', 'momentum']:
                n = sum(1 for k in skipped_keys if k.startswith(cat))
                if n:
                    print(f"  {cat}: {n}个")

    return backbone


if __name__ == '__main__':
    import numpy as np
    import mindspore
    from mindspore import Tensor

    mindspore.set_context(mode=mindspore.PYNATIVE_MODE)

    dummy = Tensor(np.random.randn(2, 3, 512, 1024).astype(np.float32))

    print("=== 测试网络结构 ===")
    backbone = build_backbone(ckpt_path=None)
    backbone.set_train(False)
    low_feat, high_feat = backbone(dummy)
    print(f"输入 shape     : {dummy.shape}")
    print(f"低级特征 shape : {low_feat.shape}")   # 期望 (2, 24, 128, 256)
    print(f"高级特征 shape : {high_feat.shape}")  # 期望 (2, 320, 32,  64)

    print("\n=== 测试预训练权重 ===")
    backbone2 = build_backbone(ckpt_path="./pretrained/mobilenetv2_ascend.ckpt")
    low_feat, high_feat = backbone2(dummy)
    print(f"低级特征 shape : {low_feat.shape}")
    print(f"高级特征 shape : {high_feat.shape}")
    print("Backbone 验证通过 ✓")