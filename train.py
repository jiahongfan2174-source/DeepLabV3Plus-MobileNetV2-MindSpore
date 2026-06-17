"""
DeepLabV3+ 训练脚本
数据集: Cityscapes (19类)
Backbone: MobileNetV2
框架: MindSpore (Ascend)
"""

import os
import time
import numpy as np
import mindspore
import mindspore.nn as nn
from mindspore import Tensor, context
from mindspore.train.callback import Callback

from deeplabv3plus import DeepLabV3Plus
from dataset import build_dataset

# ─────────────────────────────────────────────
# 训练配置
# ─────────────────────────────────────────────
CONFIG = {
    # 路径
    'data_root':   os.path.expanduser('~/data/cityscapes'),
    'ckpt_dir':    './checkpoints',
    'pretrained':  './pretrained/mobilenetv2_ascend.ckpt',

    # 数据
    'num_classes': 19,
    'crop_size':   (512, 512),
    'batch_size':  4,
    'num_workers': 4,

    # 训练
    'epochs':      100,
    'lr':          0.007,          # poly学习率初始值
    'lr_power':    0.9,            # poly衰减指数
    'momentum':    0.9,
    'weight_decay': 4e-5,
    'ignore_label': 255,           # 忽略的标签值
    'log_interval': 20,            # 每多少step打印一次
    'save_interval': 5,            # 每多少epoch保存一次
}


# ─────────────────────────────────────────────
# Poly 学习率调度
# ─────────────────────────────────────────────
def poly_lr(base_lr, current_step, total_steps, power=0.9, min_lr=1e-6):
    """
    Poly学习率衰减策略，语义分割标配。
    lr = base_lr * (1 - current_step/total_steps) ^ power
    """
    factor = (1 - current_step / total_steps) ** power
    return max(base_lr * factor, min_lr)


# ─────────────────────────────────────────────
# 带 ignore_label 的交叉熵损失
# ─────────────────────────────────────────────
class SegCrossEntropyLoss(nn.Cell):
    """
    语义分割交叉熵损失，忽略标签值为255的像素。

    标准CrossEntropyLoss会把255当成一个类别计算，
    这里手动mask掉，只对有效像素计算损失。
    """

    def __init__(self, num_classes=19, ignore_label=255):
        super(SegCrossEntropyLoss, self).__init__()
        self.num_classes = num_classes
        self.ignore_label = ignore_label
        self.softmax = nn.Softmax(axis=1)
        self.log = mindspore.ops.Log()
        self.cast = mindspore.ops.Cast()

    def construct(self, logits, labels):
        """
        Args:
            logits: (B, num_classes, H, W) 模型输出（未经softmax）
            labels: (B, H, W) 真实标签，255为忽略

        Returns:
            loss: 标量，有效像素的平均交叉熵
        """
        # softmax + log
        log_prob = self.log(self.softmax(logits) + 1e-8)  # (B, C, H, W)

        B, C, H, W = logits.shape

        # 展平
        log_prob = log_prob.transpose(0, 2, 3, 1).reshape(-1, C)  # (B*H*W, C)
        labels_flat = labels.reshape(-1)                            # (B*H*W,)

        # 有效像素mask（排除ignore_label=255）
        valid_mask = (labels_flat != self.ignore_label)
        valid_mask = self.cast(valid_mask, mindspore.float32)

        # 把255替换为0，避免index越界（后面会用mask屏蔽）
        labels_clamp = labels_flat.clip(0, C - 1)

        # 取对应类别的log概率
        idx = labels_clamp.reshape(-1, 1)
        log_prob_gt = log_prob.gather_elements(1, idx).reshape(-1)  # (B*H*W,)

        # 只对有效像素求均值
        loss = -(log_prob_gt * valid_mask).sum() / (valid_mask.sum() + 1e-8)
        return loss


# ─────────────────────────────────────────────
# 训练日志回调
# ─────────────────────────────────────────────
class TrainLogger(Callback):
    """每隔log_interval步打印一次loss和耗时"""

    def __init__(self, log_interval=20):
        super(TrainLogger, self).__init__()
        self.log_interval = log_interval
        self.step = 0
        self.epoch_start = time.time()
        self.losses = []

    def on_train_step_end(self, run_context):
        cb_params = run_context.original_args()
        loss = cb_params.net_outputs
        if isinstance(loss, (tuple, list)):
            loss = loss[0]
        self.losses.append(float(loss))
        self.step += 1

        if self.step % self.log_interval == 0:
            avg_loss = np.mean(self.losses[-self.log_interval:])
            elapsed = time.time() - self.epoch_start
            print(f"  Step {self.step:5d} | Loss: {avg_loss:.4f} | "
                  f"耗时: {elapsed:.1f}s")

    def on_train_epoch_begin(self, run_context):
        self.epoch_start = time.time()
        cb_params = run_context.original_args()
        print(f"\n{'='*50}")
        print(f"Epoch {cb_params.cur_epoch_num}/{cb_params.epoch_num} 开始")


# ─────────────────────────────────────────────
# 主训练函数
# ─────────────────────────────────────────────
def train():
    # 1. 环境设置
    context.set_context(
        mode=context.GRAPH_MODE,       # 图模式，Ascend上更快
        device_target='Ascend',
    )
    os.makedirs(CONFIG['ckpt_dir'], exist_ok=True)

    # 2. 数据集
    print("加载数据集...")
    train_ds = build_dataset(
        root=CONFIG['data_root'],
        split='train',
        batch_size=CONFIG['batch_size'],
        crop_size=CONFIG['crop_size'],
        num_workers=CONFIG['num_workers'],
    )
    steps_per_epoch = train_ds.get_dataset_size()
    total_steps = steps_per_epoch * CONFIG['epochs']
    print(f"训练集: {steps_per_epoch} steps/epoch, 共 {total_steps} steps")

    # 3. 模型
    print("构建模型...")
    model = DeepLabV3Plus(
        num_classes=CONFIG['num_classes'],
        ckpt_path=CONFIG['pretrained'],
    )

    # 4. 损失函数
    criterion = SegCrossEntropyLoss(
        num_classes=CONFIG['num_classes'],
        ignore_label=CONFIG['ignore_label'],
    )

    # 5. Poly学习率列表（每step一个lr值）
    lr_list = [
        poly_lr(CONFIG['lr'], step, total_steps, CONFIG['lr_power'])
        for step in range(total_steps)
    ]
    lr_tensor = Tensor(np.array(lr_list, dtype=np.float32))

    # 6. 优化器（backbone用小学习率，其余用正常学习率）
    backbone_params = list(model.backbone.trainable_params())
    other_params = [p for p in model.trainable_params()
                    if p not in backbone_params]

    optimizer = nn.SGD(
        [
            {'params': backbone_params, 'lr': lr_tensor * 0.1},  # backbone lr×0.1
            {'params': other_params,    'lr': lr_tensor},
        ],
        momentum=CONFIG['momentum'],
        weight_decay=CONFIG['weight_decay'],
    )

    # 7. 封装训练网络
    net_with_loss = nn.WithLossCell(model, criterion)
    train_net = nn.TrainOneStepCell(net_with_loss, optimizer)
    train_net.set_train()

    # 8. 训练循环
    print(f"\n开始训练，共 {CONFIG['epochs']} 个epoch...")
    global_step = 0
    best_loss = float('inf')

    for epoch in range(1, CONFIG['epochs'] + 1):
        epoch_start = time.time()
        epoch_losses = []

        for img_batch, lbl_batch in train_ds.create_tuple_iterator():
            loss = train_net(img_batch, lbl_batch)
            loss_val = float(loss.asnumpy())
            epoch_losses.append(loss_val)
            global_step += 1

            if global_step % CONFIG['log_interval'] == 0:
                avg = np.mean(epoch_losses[-CONFIG['log_interval']:])
                print(f"  Epoch {epoch:3d} | Step {global_step:5d} | "
                      f"Loss: {avg:.4f} | "
                      f"LR: {lr_list[global_step-1]:.6f}")

        # epoch 结束统计
        epoch_loss = np.mean(epoch_losses)
        epoch_time = time.time() - epoch_start
        print(f"\nEpoch {epoch:3d} 完成 | "
              f"平均Loss: {epoch_loss:.4f} | "
              f"耗时: {epoch_time:.1f}s")

        # 保存checkpoint
        if epoch % CONFIG['save_interval'] == 0:
            ckpt_path = os.path.join(
                CONFIG['ckpt_dir'], f'deeplabv3plus_epoch{epoch}.ckpt'
            )
            mindspore.save_checkpoint(model, ckpt_path)
            print(f"  已保存: {ckpt_path}")

        # 保存最佳模型
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_path = os.path.join(CONFIG['ckpt_dir'], 'best_model.ckpt')
            mindspore.save_checkpoint(model, best_path)
            print(f"  最佳模型已更新 (loss={best_loss:.4f})")

    print(f"\n训练完成！最终Loss: {epoch_loss:.4f}")
    print(f"最佳模型保存在: {CONFIG['ckpt_dir']}/best_model.ckpt")


if __name__ == '__main__':
    train()
