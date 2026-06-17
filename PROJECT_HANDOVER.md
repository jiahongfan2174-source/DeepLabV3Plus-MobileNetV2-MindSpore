# DeepLabV3+ Cityscapes 语义分割项目交付文档
# 西南交通大学《计算机视觉》课程设计 - 题目2

---

## 项目概述

**任务**: 基于 MindSpore 框架的驾驶场景语义分割
**网络**: DeepLabV3+ (MobileNetV2 backbone, output_stride=8)
**数据集**: Cityscapes (19类, 2975训练/500验证)
**平台**: 华为云 ModelArts, Ascend 910B1, MindSpore 2.7.1
**镜像**: 2.7.1-cann8.3.rc1-py3.11-euler2.10.11-aarch64-snt9b

---

## 当前进度（截至 2026-06-17）

### 已完成文件

| 文件 | 状态 | 说明 |
|------|------|------|
| backbone.py | ✅ 已验证 | MobileNetV2, output_stride=8, 预训练权重加载 |
| ASPP.py | ✅ 已验证 | rates=(12,24,36), in_ch=320, Dropout 0.5 |
| decoder.py | ✅ 已验证 | low_feat(H/4,24ch) + aspp(H/8,256ch) 融合 |
| deeplabv3plus.py | ✅ 已验证 | 完整模型, 19类, 输入输出同分辨率 |
| dataset.py | ✅ 已验证 | 34→19类映射, 数据增强, 2975训练/500验证 |
| train.py | ✅ 已验证 | 首次训练跑通 (Epoch 1-10) |
| train_resume.py | ✅ 已验证 | 断点续训, KeyboardInterrupt 安全保存 |
| eval.py | ✅ 已验证 | 混淆矩阵 mIoU, 支持命令行参数 |
| visualize.py | ✅ 已验证 | 三联对比图 + 彩色预测图 + 图例 |
| train_visualize.py | ✅ 已可用 | 训练集 mIoU + 过拟合诊断 + 可视化 |

### 训练进度

| 时间 | 操作 | 结果 |
|------|------|------|
| 2026-06-16 | 首次训练 Epoch 1-10 | Loss: 1.11 → ~0.5, ~27min/epoch |
| 2026-06-16 | Epoch 10 评估 | Val mIoU: 38.05% |
| 2026-06-17 | 续训到 Epoch 35 | Val mIoU: 50.0%, Train mIoU: 54.0% |
| 计划 | 续训到 Epoch 55 | 预计 Val mIoU: 56~58% |

### 过拟合检测 (Epoch 35)

| 指标 | 数值 |
|------|------|
| 训练集 mIoU | 54.0% |
| 验证集 mIoU | 50.0% |
| 差距 | +4.0% |

**结论**: 差距在正常范围 (3%~8%)，无严重过拟合。模型仍在学习上升期。

---

## 网络结构

```
输入 (B, 3, H, W)
  ↓ MobileNetV2 backbone (output_stride=8)
  ├── low_feat  (B, 24,  H/4, W/4)   ← features_2 输出
  └── high_feat (B, 320, H/8, W/8)   ← features_7 输出
        ↓ ASPP (rates=12,24,36, + global pooling)
  aspp_out (B, 256, H/8, W/8)
        ↓ Decoder (上采样 2x + 融合 low_feat)
  fused (B, 256, H/4, W/4)
        ↓ ResizeBilinearV2 上采样 4x + Conv1x1(256→19)
  输出 (B, 19, H, W)
```

数据流验证结果：
```
输入:      (1, 3, 256, 256)
low_feat:  (1, 24, 128, 256)   H/4 ✓
high_feat: (1, 320, 64, 128)   H/8 ✓ (不是 H/16)
aspp_out:  (1, 256, 64, 128)   H/8 ✓
decoder:   (1, 256, 128, 256)  H/4 ✓
输出:      (1, 19, 256, 256)   原图分辨率 ✓
```

---

## 关键配置参数

```python
CONFIG = {
    'data_root':   '~/data/cityscapes',
    'pretrained':  './pretrained/mobilenetv2_ascend.ckpt',
    'num_classes': 19,
    'crop_size':   (512, 512),
    'batch_size':  4,
    'epochs':      55,             # 预算限制下的推荐值
    'lr':          0.007,          # Poly 学习率初始值
    'lr_power':    0.9,            # Poly 衰减指数
    'momentum':    0.9,
    'weight_decay': 4e-5,
    'ignore_label': 255,
    'atrous_rates': (12, 24, 36),  # output_stride=8 对应值
}
```

### 训练预算分析

| 项目 | 数值 |
|------|------|
| 服务器 | 20 元/小时 |
| 每轮耗时 | 23 分钟 ≈ 7.67 元 |
| 余额 | 200 元 |
| 报告预留 | 1 小时 = 20 元 |
| 可用训练预算 | 180 元 ≈ 23 轮 |
| **推荐轮数** | **55 轮** (当前 35, 再跑 20, 花费 ~153 元) |

---

## 数据集

```
Cityscapes 目录结构:
cityscapes/
├── leftImg8bit/
│   ├── train/{city}/*_leftImg8bit.png
│   └── val/{city}/*_leftImg8bit.png
└── gtFine/
    ├── train/{city}/*_gtFine_labelIds.png
    └── val/{city}/*_gtFine_labelIds.png

标签映射: 原始 34 类 → 训练 19 类, 其余 → 255(ignore)
19 类: road, sidewalk, building, wall, fence, pole,
       traffic light, traffic sign, vegetation, terrain,
       sky, person, rider, car, truck, bus, train,
       motorcycle, bicycle
```

### 数据增强策略

训练时 (随机): 缩放 0.5~2.0x → 水平翻转 50% → 512×512 随机裁剪
评估/可视化时: 固定缩放至 1024×512，无增强

---

## 已踩的坑

1. **backbone 输出步长实际是 8 不是 16**
   - layer4 和 layer6 的 stride 被替换为 dilation
   - ASPP rates 需用 (12,24,36) 而非 (6,12,18)
   - backbone.py 中部分注释仍写着 H/16，实际行为是 H/8

2. **预训练权重命名不匹配**
   - 预训练是扁平编号 features.0~18
   - 代码是分层分组 features_0~7 + block 索引
   - build_backbone() 内建 flat→hierarchical 映射表自动处理
   - Ascend checkpoint depthwise conv 权重 (1,C,k,k) → (C,1,k,k)，自动 transpose (17个)

3. **验证时显存不足**
   - 512×1024, batch=2 会 OOM
   - 验证用 batch_size=1
   - 训练 crop_size=(512,512), batch_size=4 正常

4. **ResizeBilinearV2 兼容性**
   - MindSpore 2.7.1 可用
   - 旧版本需替换为 ops.interpolate

5. **ModelArts 非交互式环境 input() 会卡死**
   - train.py 原版有 input() 交互确认
   - train_resume.py 已去除，自动检测断点

6. **Ctrl+C 中断后 TBE 报错**
   - Ascend 编译器子进程清理的正常信息
   - KeyboardInterrupt handler 会自动保存 interrupt.ckpt

7. **train.py 中的 TrainLogger 未使用**
   - 定义了 Callback 类但训练循环是手写的，没用 Model.train()
   - train_resume.py 没有这个冗余代码

---

## 启动命令

```bash
# 1. 验证数据集
python dataset.py

# 2. 断点续训（推荐）
python train_resume.py

# 3. 评估
python eval.py ./checkpoints/best_model.ckpt

# 4. 验证集可视化
python visualize.py

# 5. 训练集可视化 + 过拟合检测
python train_visualize.py                    # 基本用法
python train_visualize.py --full             # 全量训练集 mIoU
python train_visualize.py --skip_eval        # 只看图不算 mIoU
python train_visualize.py --skip_viz --full  # 只算 mIoU 不画图
```

---

## 脚本详解

### train_resume.py — 训练
- 自动检测 `./checkpoints/resume_info.txt` 断点
- 每个 epoch 保存 `latest.ckpt` + `resume_info.txt`
- 每 5 epoch 保存带编号的 `epoch_{N:03d}.ckpt`
- 追踪并保存 `best_model.ckpt`
- Ctrl+C 安全中断，保存 `interrupt.ckpt`

### eval.py — 评估
- 混淆矩阵法统计 TP/FP/FN，计算每类 IoU 和 mIoU
- 忽略 label=255 的像素
- 支持命令行: `python eval.py [ckpt_path]`
- 结果输出到控制台 + `./eval_result.txt`

### visualize.py — 验证集可视化
- 从验证集均匀采样 N 张图像
- 生成 原图 | 真实标签 | 预测结果 三联对比图
- 单独保存预测彩色图、原图、类别图例

### train_visualize.py — 训练集可视化 + 过拟合检测
- 在训练集上推理（无增强，固定缩放）
- 同时计算训练集和验证集 mIoU，自动诊断过拟合/欠拟合
- 生成训练集样本的三联对比图
- 支持 `--full` 全量评估, `--skip_eval`, `--skip_viz` 等参数

---

## Checkpoint 状态

```
checkpoints/
├── latest.ckpt          # 最新断点 (每个 epoch 更新)
├── best_model.ckpt      # 最佳 loss 模型
├── epoch_005.ckpt       # Epoch  5 快照
├── epoch_010.ckpt       # Epoch 10 快照
├── epoch_015.ckpt       # Epoch 15 快照
├── ...
├── epoch_035.ckpt       # Epoch 35 快照
├── resume_info.txt      # 断点信息 (当前 epoch + loss)
└── interrupt.ckpt       # 中断时自动保存 (如果有)
```

每个 checkpoint 约 22MB。

---

## 报告结构建议

1. 封面
2. 目录
3. 背景（语义分割 + 自动驾驶场景 + 轻量化模型意义）
4. 数据集介绍（Cityscapes, 19类, 数据增强策略）
5. 模型方法
   - 5.1 MobileNetV2 Backbone（轻量化设计, 倒残差块, 参数量对比）
   - 5.2 ASPP 模块（多尺度感受野, 空洞卷积原理）
   - 5.3 Decoder（高低级特征融合, 空间细节恢复）
   - 5.4 损失函数（CrossEntropy + ignore_label 处理）
   - 5.5 训练策略（Poly 学习率, SGD, 差分学习率）
6. 实验结果分析
   - 训练 Loss 曲线
   - 各类别 IoU 表格 + mIoU
   - 验证集分割效果可视化（三联对比图）
   - 训练集 vs 验证集 mIoU 对比（过拟合分析）
   - 与论文方法对比表
   - MobileNetV2 vs ResNet 的轻量化优势讨论
7. 结论与展望
8. 参考文献

### 报告素材清单

| 素材 | 生成方式 | 路径 |
|------|---------|------|
| Loss 曲线 | 收集训练日志 → Excel/Matplotlib | 控制台输出 |
| 各类别 IoU 表 | `python eval.py` | 控制台 + eval_result.txt |
| 验证集可视化 | `python visualize.py` | ./vis_results/ |
| 训练集可视化 | `python train_visualize.py` | ./vis_results/train_overfit_check/ |
| 过拟合分析 | `python train_visualize.py` | 训练集 vs 验证集 mIoU 对比 |
| 图例 | visualize.py 自动生成 | legend.png |

---

## 已知局限 & 未来改进方向

1. **训练轮数受限**: 受预算限制只训到 55 轮，论文通常训 100+ 轮
2. **骨干网络**: MobileNetV2 轻量但精度不如 ResNet-101，可在报告中讨论 trade-off
3. **超参调优**: 未系统调参 (lr, weight_decay, crop_size, augmentation strength)
4. **训练日志**: 目前仅控制台输出，未持久化到文件，建议后续加 TensorBoard 或 CSV logging
5. **多尺度推理**: 未实现，可在评估时加多尺度 + 翻转提升 mIoU (~2-3%)
6. **类别不平衡**: Cityscapes 中 road/sky/building 样本远多于 train/motorcycle，可加 class weighting

---

## 截止日期

2026年6月28日（周日）17:00
电子版提交: 2363825855@qq.com
文件命名: CV-课设报告-学号-姓名.pdf / CV-代码-学号-姓名.zip
