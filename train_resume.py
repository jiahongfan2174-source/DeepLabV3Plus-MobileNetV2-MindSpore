"""
DeepLabV3+ 训练脚本（支持断点续训）
数据集: Cityscapes (19类)
Backbone: MobileNetV2
框架: MindSpore (Ascend)
"""

import os
import time
import csv
import numpy as np
import mindspore
import mindspore.nn as nn
from mindspore import Tensor, context

from deeplabv3plus import DeepLabV3Plus
from dataset import build_dataset

# ─────────────────────────────────────────────
# 训练配置
# ─────────────────────────────────────────────
CONFIG = {
    'data_root':    os.path.expanduser('~/data/cityscapes'),
    'ckpt_dir':     './checkpoints',
    'log_dir':      './logs',           # 训练日志输出目录
    'pretrained':   './pretrained/mobilenetv2_ascend.ckpt',
    'resume':       None,   # 续训时填checkpoint路径，如 './checkpoints/latest.ckpt'
    'resume_epoch': 0,      # 续训时填上次训练到的epoch数

    'num_classes':  19,
    'crop_size':    (512, 512),
    'batch_size':   4,
    'num_workers':  4,

    'epochs':       30,     # 总训练轮数（改这里控制总epoch）
    'lr':           0.007,
    'lr_power':     0.9,
    'momentum':     0.9,
    'weight_decay': 4e-5,
    'ignore_label': 255,
    'log_interval': 20,
    'save_interval': 5,
}


def poly_lr(base_lr, current_step, total_steps, power=0.9, min_lr=1e-6):
    factor = (1 - current_step / total_steps) ** power
    return max(base_lr * factor, min_lr)


class SegCrossEntropyLoss(nn.Cell):
    def __init__(self, num_classes=19, ignore_label=255):
        super(SegCrossEntropyLoss, self).__init__()
        self.num_classes = num_classes
        self.ignore_label = ignore_label
        self.softmax = nn.Softmax(axis=1)
        self.log = mindspore.ops.Log()
        self.cast = mindspore.ops.Cast()

    def construct(self, logits, labels):
        log_prob = self.log(self.softmax(logits) + 1e-8)
        B, C, H, W = logits.shape
        log_prob = log_prob.transpose(0, 2, 3, 1).reshape(-1, C)
        labels_flat = labels.reshape(-1)
        valid_mask = self.cast(labels_flat != self.ignore_label, mindspore.float32)
        labels_clamp = labels_flat.clip(0, C - 1)
        idx = labels_clamp.reshape(-1, 1)
        log_prob_gt = log_prob.gather_elements(1, idx).reshape(-1)
        loss = -(log_prob_gt * valid_mask).sum() / (valid_mask.sum() + 1e-8)
        return loss


def save_checkpoint_with_info(model, optimizer, epoch, loss, ckpt_dir, filename):
    """保存模型权重，同时记录epoch信息到txt"""
    ckpt_path = os.path.join(ckpt_dir, filename)
    mindspore.save_checkpoint(model, ckpt_path)

    info_path = os.path.join(ckpt_dir, 'resume_info.txt')
    with open(info_path, 'w') as f:
        f.write(f"epoch={epoch}\n")
        f.write(f"loss={loss:.6f}\n")
        f.write(f"ckpt={ckpt_path}\n")
    return ckpt_path


def load_resume_info(ckpt_dir):
    """读取上次训练的断点信息"""
    info_path = os.path.join(ckpt_dir, 'resume_info.txt')
    if not os.path.exists(info_path):
        return None, 0
    info = {}
    with open(info_path) as f:
        for line in f:
            k, v = line.strip().split('=', 1)
            info[k] = v
    return info.get('ckpt'), int(info.get('epoch', 0))


def train():
    context.set_context(mode=context.GRAPH_MODE, device_target='Ascend')
    os.makedirs(CONFIG['ckpt_dir'], exist_ok=True)
    os.makedirs(CONFIG['log_dir'], exist_ok=True)

    # 训练日志 CSV
    log_path = os.path.join(CONFIG['log_dir'], 'training_log.csv')
    log_exists = os.path.exists(log_path)
    log_file = open(log_path, 'a', newline='')
    log_writer = csv.writer(log_file)
    if not log_exists:
        log_writer.writerow(['epoch', 'avg_loss', 'best_loss', 'lr', 'time_sec'])

    # 步骤级日志（每 log_interval 步记录一次）
    step_log_path = os.path.join(CONFIG['log_dir'], 'step_log.csv')
    step_log_exists = os.path.exists(step_log_path)
    step_log_file = open(step_log_path, 'a', newline='')
    step_writer = csv.writer(step_log_file)
    if not step_log_exists:
        step_writer.writerow(['global_step', 'epoch', 'loss', 'lr'])

    # ── 断点续训检测（自动，不阻塞）──
    resume_ckpt = CONFIG['resume']
    start_epoch = CONFIG['resume_epoch']

    if resume_ckpt is None:
        auto_ckpt, auto_epoch = load_resume_info(CONFIG['ckpt_dir'])
        if auto_ckpt and os.path.exists(auto_ckpt):
            print(f"检测到上次训练断点: Epoch {auto_epoch}, {auto_ckpt}")
            resume_ckpt = auto_ckpt
            start_epoch = auto_epoch
            print(f"从 Epoch {start_epoch+1} 继续训练")

    # ── 数据集 ──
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
    print(f"训练集: {steps_per_epoch} steps/epoch")

    # ── 模型 ──
    print("构建模型...")
    if resume_ckpt:
        model = DeepLabV3Plus(num_classes=CONFIG['num_classes'], ckpt_path=None)
        param_dict = mindspore.load_checkpoint(resume_ckpt)
        mindspore.load_param_into_net(model, param_dict)
        print(f"已加载续训权重: {resume_ckpt}")
    else:
        model = DeepLabV3Plus(
            num_classes=CONFIG['num_classes'],
            ckpt_path=CONFIG['pretrained'],
        )

    # ── 损失函数 ──
    criterion = SegCrossEntropyLoss(
        num_classes=CONFIG['num_classes'],
        ignore_label=CONFIG['ignore_label'],
    )

    # ── 学习率（续训时从正确位置开始）──
    lr_list = [
        poly_lr(CONFIG['lr'],
                start_epoch * steps_per_epoch + step,
                total_steps, CONFIG['lr_power'])
        for step in range((CONFIG['epochs'] - start_epoch) * steps_per_epoch)
    ]
    lr_tensor = Tensor(np.array(lr_list, dtype=np.float32))

    # ── 优化器 ──
    backbone_params = [p for p in model.trainable_params()
                       if p.name.startswith('backbone.')]
    other_params = [p for p in model.trainable_params()
                    if not p.name.startswith('backbone.')]
    optimizer = nn.SGD(
        [
            {'params': backbone_params, 'lr': lr_tensor * 0.1},
            {'params': other_params,    'lr': lr_tensor},
        ],
        momentum=CONFIG['momentum'],
        weight_decay=CONFIG['weight_decay'],
    )

    # ── 训练网络封装 ──
    net_with_loss = nn.WithLossCell(model, criterion)
    train_net = nn.TrainOneStepCell(net_with_loss, optimizer)
    train_net.set_train()

    # ── 训练循环 ──
    print(f"\n开始训练: Epoch {start_epoch+1} → {CONFIG['epochs']}")
    global_step = 0
    best_loss = float('inf')

    try:
        for epoch in range(start_epoch + 1, CONFIG['epochs'] + 1):
            epoch_start = time.time()
            epoch_losses = []

            for img_batch, lbl_batch in train_ds.create_tuple_iterator():
                loss = train_net(img_batch, lbl_batch)
                loss_val = float(loss.asnumpy())
                epoch_losses.append(loss_val)
                global_step += 1

                if global_step % CONFIG['log_interval'] == 0:
                    avg = np.mean(epoch_losses[-CONFIG['log_interval']:])
                    current_lr = lr_list[global_step-1]
                    print(f"  Epoch {epoch:3d} | Step {global_step:5d} | "
                          f"Loss: {avg:.4f} | "
                          f"LR: {current_lr:.6f}")
                    step_writer.writerow([global_step, epoch, avg, current_lr])

            epoch_loss = np.mean(epoch_losses)
            epoch_time = time.time() - epoch_start
            current_lr = lr_list[global_step-1]
            print(f"\nEpoch {epoch:3d} 完成 | "
                  f"平均Loss: {epoch_loss:.4f} | "
                  f"耗时: {epoch_time:.1f}s")
            log_writer.writerow([epoch, f'{epoch_loss:.6f}',
                                 f'{best_loss:.6f}', f'{current_lr:.8f}',
                                 f'{epoch_time:.1f}'])
            log_file.flush()

            # 每个epoch都保存latest（用于断点续训）
            save_checkpoint_with_info(
                model, optimizer, epoch, epoch_loss,
                CONFIG['ckpt_dir'], 'latest.ckpt'
            )

            # 每save_interval保存一个带编号的checkpoint
            if epoch % CONFIG['save_interval'] == 0:
                save_checkpoint_with_info(
                    model, optimizer, epoch, epoch_loss,
                    CONFIG['ckpt_dir'], f'epoch_{epoch:03d}.ckpt'
                )
                print(f"  已保存: checkpoints/epoch_{epoch:03d}.ckpt")

            # 保存最佳模型
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                save_checkpoint_with_info(
                    model, optimizer, epoch, epoch_loss,
                    CONFIG['ckpt_dir'], 'best_model.ckpt'
                )
                print(f"  最佳模型更新 (loss={best_loss:.4f})")

    except KeyboardInterrupt:
        print("\n\n训练被中断！正在保存当前状态...")
        try:
            save_checkpoint_with_info(
                model, optimizer, epoch,
                float(np.mean(epoch_losses)) if epoch_losses else 0,
                CONFIG['ckpt_dir'], 'interrupt.ckpt'
            )
            print(f"已保存中断点: checkpoints/interrupt.ckpt")
            print(f"下次运行 python train_resume.py 会自动续训")
        except NameError:
            print("训练未开始，无需保存")
        finally:
            log_file.close()
            step_log_file.close()

    log_file.close()
    step_log_file.close()
    print(f"\n训练结束！最佳Loss: {best_loss:.4f}")
    print(f"训练日志保存在: {CONFIG['log_dir']}/")


if __name__ == '__main__':
    train()
