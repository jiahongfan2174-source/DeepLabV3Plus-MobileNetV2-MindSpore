"""
训练集可视化 + 过拟合检测脚本

功能:
  1. 在训练集上运行推理（无数据增强，固定缩放）
  2. 生成 原图|真实标签|预测结果 三联对比图
  3. 在训练集上计算 mIoU，与验证集 mIoU 对比
  4. 训练集 mIoU >> 验证集 mIoU → 过拟合；两者都低 → 欠拟合

用法:
  python train_visualize.py                          # 默认: best_model.ckpt
  python train_visualize.py --ckpt checkpoints/latest.ckpt
  python train_visualize.py --full                   # 在全量训练集上计算 mIoU
  python train_visualize.py --num_samples 16         # 可视化更多样本
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image, ImageDraw
import mindspore
from mindspore import context

from deeplabv3plus import DeepLabV3Plus
from dataset import (CLASS_NAMES, CLASS_COLORS, convert_label,
                     CityscapesDataset, build_dataset)

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────
CONFIG = {
    'data_root':    os.path.expanduser('~/data/cityscapes'),
    'ckpt_path':    './checkpoints/best_model.ckpt',
    'output_dir':   './vis_results/train_overfit_check',
    'num_classes':  19,
    'ignore_label': 255,
    'num_samples':  8,          # 可视化样本数
    'num_eval':     500,        # mIoU 评估样本数（0=全量）
    'img_size':     (512, 1024),  # (H, W) 可视化输出尺寸
    'batch_size':   1,
}

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ─────────────────────────────────────────────
# 混淆矩阵 (同 eval.py)
# ─────────────────────────────────────────────
class ConfusionMatrix:
    def __init__(self, num_classes, ignore_label=255):
        self.num_classes = num_classes
        self.ignore_label = ignore_label
        self.matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred, label):
        valid = (label != self.ignore_label)
        pred  = pred[valid].astype(np.int64)
        label = label[valid].astype(np.int64)
        indices = self.num_classes * label + pred
        count = np.bincount(indices, minlength=self.num_classes ** 2)
        self.matrix += count.reshape(self.num_classes, self.num_classes)

    def compute_iou(self):
        iou_per_class = []
        for i in range(self.num_classes):
            tp = self.matrix[i, i]
            fp = self.matrix[:, i].sum() - tp
            fn = self.matrix[i, :].sum() - tp
            denom = tp + fp + fn
            iou = tp / denom if denom > 0 else float('nan')
            iou_per_class.append(iou)
        valid_iou = [v for v in iou_per_class if not np.isnan(v)]
        miou = np.mean(valid_iou) if valid_iou else 0.0
        return iou_per_class, miou

    def reset(self):
        self.matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)


# ─────────────────────────────────────────────
# 可视化工具
# ─────────────────────────────────────────────
def label_to_color(label):
    color_img = np.zeros((*label.shape, 3), dtype=np.uint8)
    for cls_id, color in enumerate(CLASS_COLORS):
        color_img[label == cls_id] = color
    return color_img


def make_comparison(orig_img, gt_color, pred_color, save_path, title_text=None):
    """拼接 原图 | 真实标签 | 预测结果 三联图"""
    h, w = gt_color.shape[:2]
    title_h = 36
    canvas = np.ones((h + title_h, w * 3 + 20, 3), dtype=np.uint8) * 255

    canvas[title_h:, 0:w]         = np.array(orig_img)
    canvas[title_h:, w+10:w*2+10] = gt_color
    canvas[title_h:, w*2+20:w*3+20] = pred_color

    result = Image.fromarray(canvas)
    draw = ImageDraw.Draw(result)
    labels_text = ["Original", "Ground Truth", "Prediction"]
    for i, text in enumerate(labels_text):
        x = i * (w + 10) + w // 2 - 30
        draw.text((x, 8), text, fill=(0, 0, 0))

    result.save(save_path)


def draw_legend(save_path):
    """生成19类颜色图例"""
    cell_w, cell_h = 180, 28
    cols = 2
    rows = (len(CLASS_NAMES) + cols - 1) // cols
    canvas = np.ones((rows * cell_h + 20, cols * cell_w + 20, 3),
                     dtype=np.uint8) * 255

    for i, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        row = i // cols
        col = i % cols
        x = col * cell_w + 10
        y = row * cell_h + 10
        canvas[y:y+cell_h-4, x:x+30] = color
        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        draw.text((x + 35, y + 6), f"{i:2d} {name}", fill=(0, 0, 0))
        canvas = np.array(img)

    Image.fromarray(canvas).save(save_path)
    print(f"  图例已保存: {save_path}")


# ─────────────────────────────────────────────
# 加载训练集图像（无增强，固定缩放）
# ─────────────────────────────────────────────
def build_train_vis_dataset(root, batch_size=1, num_workers=4):
    """
    构建训练集可视化 Dataset —— 无随机增强，固定缩放至 (1024, 512)。
    与验证集预处理完全一致，确保对比公平。
    """
    generator = CityscapesDataset(
        root=root, split='train',
        crop_size=(512, 512),   # 不用，但参数必传
        is_train=False,         # 关闭增强
    )
    dataset = mindspore.dataset.GeneratorDataset(
        generator,
        column_names=['image', 'label'],
        num_parallel_workers=num_workers,
        shuffle=False,
    )
    dataset = dataset.batch(batch_size, drop_remainder=False)
    return dataset


def preprocess_single(img_path, img_size):
    """读取并预处理单张图像（不经过 dataset pipeline）"""
    orig_img = Image.open(img_path).convert('RGB')
    resized  = orig_img.resize((img_size[1], img_size[0]), Image.BILINEAR)
    arr = np.array(resized, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = arr.transpose(2, 0, 1)[np.newaxis]
    return mindspore.Tensor(arr), orig_img.resize((img_size[1], img_size[0]))


# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='训练集可视化 + 过拟合检测')
    parser.add_argument('--ckpt', type=str, default=None,
                        help='模型 checkpoint 路径')
    parser.add_argument('--full', action='store_true',
                        help='在全量训练集上计算 mIoU（较慢，约 3000 张）')
    parser.add_argument('--num_samples', type=int, default=None,
                        help='可视化样本数（默认 8）')
    parser.add_argument('--num_eval', type=int, default=None,
                        help='mIoU 评估样本数（默认 500，--full 覆盖此值）')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录')
    parser.add_argument('--data_root', type=str, default=None,
                        help='Cityscapes 数据集根目录')
    parser.add_argument('--skip_eval', action='store_true',
                        help='跳过训练集 mIoU 计算，只做可视化')
    parser.add_argument('--skip_viz', action='store_true',
                        help='跳过可视化，只计算 mIoU')
    args = parser.parse_args()

    # 合并配置
    ckpt_path   = args.ckpt or CONFIG['ckpt_path']
    output_dir  = args.output_dir or CONFIG['output_dir']
    data_root   = args.data_root or CONFIG['data_root']
    num_samples = args.num_samples or CONFIG['num_samples']
    num_eval    = args.num_eval or (0 if args.full else CONFIG['num_eval'])
    if args.full:
        num_eval = 0  # 全量

    if not os.path.exists(ckpt_path):
        print(f"错误: 找不到 checkpoint: {ckpt_path}")
        print("请先训练模型，或用 --ckpt 指定正确路径")
        sys.exit(1)

    data_root = os.path.expanduser(data_root)
    if not os.path.exists(data_root):
        print(f"错误: 找不到数据集: {data_root}")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    # 环境设置
    context.set_context(mode=context.PYNATIVE_MODE, device_target='Ascend')

    # ──────────────────────────
    # 1. 加载模型
    # ──────────────────────────
    print(f"加载模型: {ckpt_path}")
    model = DeepLabV3Plus(num_classes=CONFIG['num_classes'])
    param_dict = mindspore.load_checkpoint(ckpt_path)
    mindspore.load_param_into_net(model, param_dict)
    model.set_train(False)
    print("模型加载完成 ✓\n")

    # ──────────────────────────
    # 2. 训练集 mIoU 计算
    # ──────────────────────────
    train_miou = None
    val_miou = None

    if not args.skip_eval:
        print("=" * 60)
        print("计算 训练集 mIoU（无增强，固定缩放）")
        print("=" * 60)

        train_ds = build_train_vis_dataset(data_root, batch_size=CONFIG['batch_size'])
        total = train_ds.get_dataset_size()
        eval_count = num_eval if num_eval > 0 else total
        print(f"训练集共 {total} 张，评估前 {eval_count} 张\n")

        conf_mat = ConfusionMatrix(CONFIG['num_classes'], CONFIG['ignore_label'])
        count = 0
        for img_batch, lbl_batch in train_ds.create_tuple_iterator():
            logits = model(img_batch)
            pred = logits.asnumpy().argmax(axis=1)[0]
            label = lbl_batch.asnumpy()[0]

            if pred.shape != label.shape:
                pred_img = Image.fromarray(pred.astype(np.uint8))
                pred_img = pred_img.resize(
                    (label.shape[1], label.shape[0]), Image.NEAREST)
                pred = np.array(pred_img)

            conf_mat.update(pred, label)
            count += 1
            if count % 100 == 0:
                print(f"  训练集进度: {count}/{eval_count}")
            if count >= eval_count:
                break

        train_iou, train_miou = conf_mat.compute_iou()
        print(f"\n  >>> 训练集 mIoU: {train_miou*100:.2f}%\n")

        # ──────────────────────────
        # 3. 验证集 mIoU 计算（对比基准）
        # ──────────────────────────
        print("=" * 60)
        print("计算 验证集 mIoU（对比基准）")
        print("=" * 60)

        val_ds = build_dataset(data_root, split='val', batch_size=CONFIG['batch_size'],
                               num_workers=4)
        val_total = val_ds.get_dataset_size()
        print(f"验证集共 {val_total} 张\n")

        conf_mat.reset()
        for i, (img_batch, lbl_batch) in enumerate(val_ds.create_tuple_iterator()):
            logits = model(img_batch)
            pred = logits.asnumpy().argmax(axis=1)[0]
            label = lbl_batch.asnumpy()[0]

            if pred.shape != label.shape:
                pred_img = Image.fromarray(pred.astype(np.uint8))
                pred_img = pred_img.resize(
                    (label.shape[1], label.shape[0]), Image.NEAREST)
                pred = np.array(pred_img)

            conf_mat.update(pred, label)
            if (i + 1) % 100 == 0:
                print(f"  验证集进度: {i+1}/{val_total}")

        val_iou, val_miou = conf_mat.compute_iou()
        print(f"\n  >>> 验证集 mIoU: {val_miou*100:.2f}%\n")

        # ──────────────────────────
        # 4. 过拟合/欠拟合诊断
        # ──────────────────────────
        print("=" * 60)
        print("过拟合诊断")
        print("=" * 60)
        print(f"  训练集 mIoU : {train_miou*100:>6.2f}%")
        print(f"  验证集 mIoU : {val_miou*100:>6.2f}%")
        gap = train_miou - val_miou
        print(f"  差距 (train - val): {gap*100:+.2f}%")
        print()

        if gap > 0.15:
            print("  ⚠ 严重过拟合！训练集远好于验证集，差距 > 15%")
            print("    建议: 增加数据增强强度、添加 Dropout、减少模型容量、或用 weight_decay 正则化")
        elif gap > 0.05:
            print("  ⚡ 存在一定过拟合，差距 5%~15%")
            print("    建议: 适当增加正则化，或延长训练观察趋势")
        elif train_miou < 0.45 and val_miou < 0.45:
            print("  📉 训练集和验证集都偏低 → 欠拟合（模型还没学好）")
            print("    建议: 继续训练更多 epoch，或检查学习率是否合适")
        elif gap < -0.02:
            print("  🤔 验证集反而比训练集好（差距 < -2%）—— 不寻常")
            print("    可能原因: 训练集 mIoU 只用了子集、数据增强太强、或采样偏差")
        else:
            print("  ✓ 训练集与验证集表现接近，没有明显过拟合")

        print()
        print("  判断标准:")
        print("    过拟合 = 训练集表现好但验证集表现差（gap > 5~10%）")
        print("    欠拟合 = 训练集和验证集都差")
        print("    刚好   = 两者接近且都达预期")

    # ──────────────────────────
    # 5. 训练集可视化
    # ──────────────────────────
    if not args.skip_viz:
        print()
        print("=" * 60)
        print("生成训练集可视化")
        print("=" * 60)

        # 收集训练集图像路径（均匀采样）
        img_dir = os.path.join(data_root, 'leftImg8bit', 'train')
        lbl_dir = os.path.join(data_root, 'gtFine', 'train')
        img_paths, lbl_paths = [], []

        for city in sorted(os.listdir(img_dir)):
            city_img = os.path.join(img_dir, city)
            city_lbl = os.path.join(lbl_dir, city)
            if not os.path.isdir(city_img):
                continue
            for fname in sorted(os.listdir(city_img)):
                if not fname.endswith('_leftImg8bit.png'):
                    continue
                lbl_fname = fname.replace('_leftImg8bit.png', '_gtFine_labelIds.png')
                lbl_path = os.path.join(city_lbl, lbl_fname)
                if os.path.exists(lbl_path):
                    img_paths.append(os.path.join(city_img, fname))
                    lbl_paths.append(lbl_path)

        total = len(img_paths)
        indices = np.linspace(0, total - 1, num_samples, dtype=int)
        print(f"训练集共 {total} 张图像，均匀采样 {num_samples} 张\n")

        for i, idx in enumerate(indices):
            img_path = img_paths[idx]
            lbl_path = lbl_paths[idx]
            fname = os.path.basename(img_path).replace('_leftImg8bit.png', '')

            print(f"  [{i+1}/{num_samples}] {fname}")

            # 预处理 + 推理
            tensor, orig_img = preprocess_single(img_path, CONFIG['img_size'])
            logits = model(tensor)
            pred = logits.asnumpy().argmax(axis=1)[0]

            # 读取真实标签
            lbl_raw = np.array(Image.open(lbl_path).resize(
                (CONFIG['img_size'][1], CONFIG['img_size'][0]), Image.NEAREST
            ), dtype=np.int32)
            lbl_19 = convert_label(lbl_raw)

            # 转彩色
            gt_color   = label_to_color(lbl_19)
            pred_color = label_to_color(pred)

            # 保存三联图
            compare_path = os.path.join(output_dir, f'{fname}_compare.png')
            make_comparison(orig_img, gt_color, pred_color, compare_path)

            # 单独保存预测图
            pred_path = os.path.join(output_dir, f'{fname}_pred.png')
            Image.fromarray(pred_color).save(pred_path)

            # 单独保存原图
            orig_path = os.path.join(output_dir, f'{fname}_orig.png')
            orig_img.save(orig_path)

        # 图例
        legend_path = os.path.join(output_dir, 'legend.png')
        draw_legend(legend_path)

    # ──────────────────────────
    # 6. 汇总
    # ──────────────────────────
    print(f"\n{'='*60}")
    print("完成！")
    if not args.skip_eval:
        print(f"  训练集 mIoU : {train_miou*100:.2f}%")
        print(f"  验证集 mIoU : {val_miou*100:.2f}%")
    if not args.skip_viz:
        print(f"  可视化结果  : {output_dir}/")
        print(f"    *_compare.png — 原图|真实标签|预测 三联对比")
        print(f"    *_pred.png    — 单独预测彩色图")
        print(f"    legend.png    — 19类颜色图例")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
