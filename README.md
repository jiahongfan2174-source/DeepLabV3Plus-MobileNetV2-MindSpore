# DeepLabV3+ Cityscapes 语义分割

基于 MindSpore 框架的驾驶场景语义分割，西南交通大学《计算机视觉》课程设计。

**模型**: DeepLabV3+ (MobileNetV2 Backbone) | **数据集**: Cityscapes (19 类) | **平台**: 华为云 ModelArts Ascend 910B

## 项目结构

```
├── backbone.py          # MobileNetV2 骨干网络 + 预训练权重加载
├── ASPP.py              # 空洞空间金字塔池化 (ASPP)
├── decoder.py           # DeepLabV3+ 解码器（高低层特征融合）
├── deeplabv3plus.py     # 完整模型 (backbone + ASPP + decoder)
├── dataset.py           # Cityscapes 数据集加载、标签映射、数据增强
├── train.py             # 首次训练脚本
├── train_resume.py      # 断点续训脚本（推荐使用）
├── eval.py              # 验证集 mIoU 评估
├── visualize.py         # 验证集分割效果可视化
├── train_visualize.py   # 训练集可视化 + 过拟合检测
├── PROJECT_HANDOVER.md  # 项目交付文档
└── README.md
```

## 环境要求

```
MindSpore >= 2.7.1
CANN >= 8.3.rc1
Python >= 3.11
华为云 ModelArts (Ascend 910B)
```

其他依赖均为 Python 标准库 + MindSpore 内置模块，无需额外安装。

## 快速开始

```bash
### 1. 数据集准备
# Cityscapes 目录结构：
#   ~/data/cityscapes/
#   ├── leftImg8bit/{train,val}/{city}/*_leftImg8bit.png
#   └── gtFine/{train,val}/{city}/*_gtFine_labelIds.png

# 验证数据集
python dataset.py

### 2. 下载预训练权重
# MindSpore 官方 MobileNetV2 (OpenImage 预训练, Ascend 格式)
wget -P ./pretrained \
  https://download.mindspore.cn/model_zoo/official/lite/mobilenetv2_openimage_lite/mobilenetv2_ascend.ckpt

### 3. 训练
python train_resume.py              # 自动从断点续训
# 修改 epochs 控制总轮数（编辑 train_resume.py 的 CONFIG['epochs']）

### 4. 评估
python eval.py ./checkpoints/best_model.ckpt

### 5. 可视化
python visualize.py                 # 验证集分割效果图
python train_visualize.py           # 训练集可视化 + 过拟合检测
```

## 模型架构

```
输入 (B, 3, H, W)
  ↓ MobileNetV2 (output_stride=8)
  ├── low_feat  (B, 24,  H/4, W/4)
  └── high_feat (B, 320, H/8, W/8)
        ↓ ASPP (rates=12, 24, 36, + global pooling)
  aspp_out (B, 256, H/8, W/8)
        ↓ Decoder (上采样 + 低层特征融合)
  fused (B, 256, H/4, W/4)
        ↓ 上采样 4× + Conv 1×1
  输出 (B, 19, H, W)
```

## 训练配置

| 参数 | 值 |
|------|-----|
| 优化器 | SGD (momentum=0.9) |
| 初始学习率 | 0.007 (Poly 衰减, power=0.9) |
| Backbone LR | 主 LR × 0.1 |
| Weight Decay | 4e-5 |
| Batch Size | 4 |
| 输入裁剪 | 512×512 |
| 数据增强 | 随机缩放 (0.5~2×) + 水平翻转 + 随机裁剪 |
| 损失函数 | CrossEntropy (ignore_label=255) |

## 训练进度

| Epoch | Val mIoU | Train mIoU | Loss | 备注 |
|-------|----------|------------|------|------|
| 10 | 38.05% | — | ~0.50 | 首次跑通 |
| 35 | 50.0% | 54.0% | — | 继续训练中 |
| 55 (目标) | ~56-58% | — | — | 预算限制 |

## 19 类分割类别

road, sidewalk, building, wall, fence, pole, traffic light, traffic sign,
vegetation, terrain, sky, person, rider, car, truck, bus, train, motorcycle, bicycle

## 参考

- [DeepLabV3+ (Chen et al., ECCV 2018)](https://arxiv.org/abs/1802.02611)
- [MobileNetV2 (Sandler et al., CVPR 2018)](https://arxiv.org/abs/1801.04381)
- [Cityscapes Dataset](https://www.cityscapes-dataset.com/)
- [MindSpore 官方文档](https://www.mindspore.cn/)
