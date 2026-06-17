"""
DeepLabV3+ 评估脚本
计算 Cityscapes 验证集上的 mIoU
"""

import os
import numpy as np
import mindspore
from mindspore import context, Tensor
from deeplabv3plus import DeepLabV3Plus
from dataset import build_dataset, CLASS_NAMES

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────
CONFIG = {
    'data_root':   os.path.expanduser('~/data/cityscapes'),
    'ckpt_path':   './checkpoints/best_model.ckpt',
    'num_classes': 19,
    'ignore_label': 255,
    'batch_size':  1,      # 验证时batch=1，保持原图比例
    'num_workers': 4,
}


# ─────────────────────────────────────────────
# 混淆矩阵（mIoU核心）
# ─────────────────────────────────────────────
class ConfusionMatrix:
    """
    用混淆矩阵统计各类别TP/FP/FN，计算mIoU。

    mIoU公式：
        IoU_i = TP_i / (TP_i + FP_i + FN_i)
        mIoU  = mean(IoU_i)  for i in 有效类别
    """

    def __init__(self, num_classes, ignore_label=255):
        self.num_classes = num_classes
        self.ignore_label = ignore_label
        self.matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred, label):
        """
        更新混淆矩阵。

        Args:
            pred:  np.ndarray (H, W), 预测类别
            label: np.ndarray (H, W), 真实标签
        """
        # 过滤ignore_label
        valid = (label != self.ignore_label)
        pred  = pred[valid].astype(np.int64)
        label = label[valid].astype(np.int64)

        # 累加到混淆矩阵
        # matrix[i][j] = 真实类别i被预测为类别j的像素数
        indices = self.num_classes * label + pred
        count = np.bincount(indices, minlength=self.num_classes ** 2)
        self.matrix += count.reshape(self.num_classes, self.num_classes)

    def compute_iou(self):
        """
        计算各类别IoU和mIoU。

        Returns:
            iou_per_class: list, 每个类别的IoU
            miou:          float, 平均IoU
        """
        iou_per_class = []
        for i in range(self.num_classes):
            tp = self.matrix[i, i]
            fp = self.matrix[:, i].sum() - tp   # 其他类被预测为i
            fn = self.matrix[i, :].sum() - tp   # i被预测为其他类
            denom = tp + fp + fn
            iou = tp / denom if denom > 0 else float('nan')
            iou_per_class.append(iou)

        # 只对有效类别（非nan）求均值
        valid_iou = [v for v in iou_per_class if not np.isnan(v)]
        miou = np.mean(valid_iou) if valid_iou else 0.0
        return iou_per_class, miou

    def reset(self):
        self.matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)


# ─────────────────────────────────────────────
# 评估主函数
# ─────────────────────────────────────────────
def evaluate(ckpt_path=None):
    # 1. 环境
    context.set_context(mode=context.PYNATIVE_MODE, device_target='Ascend')

    ckpt = ckpt_path or CONFIG['ckpt_path']
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"找不到checkpoint: {ckpt}\n请先训练模型或指定正确路径")

    # 2. 模型加载
    print(f"加载模型: {ckpt}")
    model = DeepLabV3Plus(num_classes=CONFIG['num_classes'])
    param_dict = mindspore.load_checkpoint(ckpt)
    mindspore.load_param_into_net(model, param_dict)
    model.set_train(False)
    print("模型加载完成 ✓")

    # 3. 验证集
    print("加载验证集...")
    val_ds = build_dataset(
        root=CONFIG['data_root'],
        split='val',
        batch_size=CONFIG['batch_size'],
        num_workers=CONFIG['num_workers'],
    )
    total = val_ds.get_dataset_size()
    print(f"验证集共 {total} 张图像")

    # 4. 推理 + 统计混淆矩阵
    conf_mat = ConfusionMatrix(CONFIG['num_classes'], CONFIG['ignore_label'])

    print("\n开始评估...")
    for i, (img_batch, lbl_batch) in enumerate(val_ds.create_tuple_iterator()):
        # 前向推理
        logits = model(img_batch)                          # (1, 19, H, W)
        pred = logits.asnumpy().argmax(axis=1)[0]         # (H, W)
        label = lbl_batch.asnumpy()[0]                    # (H, W)

        # 如果预测图和标签尺寸不一致，resize预测图
        if pred.shape != label.shape:
            from PIL import Image
            pred_img = Image.fromarray(pred.astype(np.uint8))
            pred_img = pred_img.resize(
                (label.shape[1], label.shape[0]), Image.NEAREST
            )
            pred = np.array(pred_img)

        conf_mat.update(pred, label)

        if (i + 1) % 50 == 0:
            print(f"  进度: {i+1}/{total}")

    # 5. 计算结果
    iou_per_class, miou = conf_mat.compute_iou()

    # 6. 打印结果
    print("\n" + "="*60)
    print(f"{'类别':<20} {'IoU':>10}")
    print("-"*60)
    for name, iou in zip(CLASS_NAMES, iou_per_class):
        if np.isnan(iou):
            print(f"  {name:<18} {'N/A':>10}")
        else:
            print(f"  {name:<18} {iou*100:>9.2f}%")
    print("="*60)
    print(f"  {'mIoU':<18} {miou*100:>9.2f}%")
    print("="*60)

    # 7. 保存结果到文件
    result_path = './eval_result.txt'
    with open(result_path, 'w') as f:
        f.write(f"Checkpoint: {ckpt}\n")
        f.write(f"mIoU: {miou*100:.2f}%\n\n")
        f.write(f"{'类别':<20} {'IoU':>10}\n")
        f.write("-"*32 + "\n")
        for name, iou in zip(CLASS_NAMES, iou_per_class):
            val = f"{iou*100:.2f}%" if not np.isnan(iou) else "N/A"
            f.write(f"{name:<20} {val:>10}\n")
    print(f"\n结果已保存到: {result_path}")

    return miou


if __name__ == '__main__':
    import sys
    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    miou = evaluate(ckpt)
    print(f"\n最终 mIoU: {miou*100:.2f}%")
