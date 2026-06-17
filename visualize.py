"""
DeepLabV3+ 分割结果可视化脚本
生成用于报告的分割效果图

输出:
  - 原图 / 真实标签 / 预测结果 三联对比图
  - 单张预测彩色分割图
"""

import os
import numpy as np
from PIL import Image
import mindspore
from mindspore import context
from deeplabv3plus import DeepLabV3Plus
from dataset import CLASS_NAMES, CLASS_COLORS, convert_label

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────
CONFIG = {
    'data_root':  os.path.expanduser('~/data/cityscapes'),
    'ckpt_path':  './checkpoints/best_model.ckpt',
    'output_dir': f'./vis_results/ep10',  # 每次改这里区分不同实验
    'num_classes': 19,
    'num_samples': 8,       # 可视化多少张图
    'img_size':   (512, 1024),  # (H, W)
}

# ImageNet均值方差（和dataset.py一致）
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────

def label_to_color(label):
    """
    将19类标签图转换为彩色RGB图，用于可视化。

    Args:
        label: np.ndarray (H, W), 值为0~18或255

    Returns:
        color_img: np.ndarray (H, W, 3), RGB彩色图
    """
    color_img = np.zeros((*label.shape, 3), dtype=np.uint8)
    for cls_id, color in enumerate(CLASS_COLORS):
        color_img[label == cls_id] = color
    # 255(ignore)显示为黑色，默认已经是0不用处理
    return color_img


def preprocess_image(img_path, img_size):
    """
    读取并预处理单张图像，返回模型输入tensor和原始图像。

    Args:
        img_path: 图像路径
        img_size: (H, W)

    Returns:
        tensor:   mindspore.Tensor (1, 3, H, W)
        orig_img: PIL.Image, 原始图像（用于可视化）
    """
    orig_img = Image.open(img_path).convert('RGB')
    resized  = orig_img.resize((img_size[1], img_size[0]), Image.BILINEAR)

    arr = np.array(resized, dtype=np.float32) / 255.0  # (H, W, 3)
    arr = (arr - MEAN) / STD                            # 归一化
    arr = arr.transpose(2, 0, 1)[np.newaxis]            # (1, 3, H, W)

    tensor = mindspore.Tensor(arr)
    return tensor, orig_img.resize((img_size[1], img_size[0]))


def make_comparison(orig_img, gt_color, pred_color, save_path):
    """
    拼接 原图 | 真实标签 | 预测结果 三联图并保存。

    Args:
        orig_img:   PIL.Image, 原始图像
        gt_color:   np.ndarray (H, W, 3), 真实标签彩色图
        pred_color: np.ndarray (H, W, 3), 预测结果彩色图
        save_path:  保存路径
    """
    h, w = gt_color.shape[:2]

    # 添加标题区域
    title_h = 30
    canvas = np.ones((h + title_h, w * 3 + 20, 3), dtype=np.uint8) * 255

    # 填入三张图（间距10px）
    canvas[title_h:, 0:w]           = np.array(orig_img)
    canvas[title_h:, w+10:w*2+10]   = gt_color
    canvas[title_h:, w*2+20:w*3+20] = pred_color

    # 写标题（用简单像素方式，不依赖字体库）
    result = Image.fromarray(canvas)
    result.save(save_path)


def draw_legend(save_path):
    """
    生成19类颜色图例，放在报告里很好看。
    """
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

        # 色块
        canvas[y:y+cell_h-4, x:x+30] = color

        # 类名（用PIL写文字）
        img = Image.fromarray(canvas)
        from PIL import ImageDraw
        draw = ImageDraw.Draw(img)
        draw.text((x + 35, y + 6), f"{i:2d} {name}", fill=(0, 0, 0))
        canvas = np.array(img)

    Image.fromarray(canvas).save(save_path)
    print(f"图例已保存: {save_path}")


# ─────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────

def visualize():
    context.set_context(mode=context.PYNATIVE_MODE, device_target='Ascend')
    os.makedirs(CONFIG['output_dir'], exist_ok=True)

    # 1. 加载模型
    print(f"加载模型: {CONFIG['ckpt_path']}")
    model = DeepLabV3Plus(num_classes=CONFIG['num_classes'])
    param_dict = mindspore.load_checkpoint(CONFIG['ckpt_path'])
    mindspore.load_param_into_net(model, param_dict)
    model.set_train(False)
    print("模型加载完成 ✓")

    # 2. 收集验证集图像路径
    img_dir = os.path.join(CONFIG['data_root'], 'leftImg8bit', 'val')
    lbl_dir = os.path.join(CONFIG['data_root'], 'gtFine', 'val')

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

    # 均匀采样num_samples张
    total = len(img_paths)
    indices = np.linspace(0, total - 1, CONFIG['num_samples'], dtype=int)
    print(f"共{total}张验证图，采样{CONFIG['num_samples']}张可视化")

    # 3. 逐张推理并保存
    for i, idx in enumerate(indices):
        img_path = img_paths[idx]
        lbl_path = lbl_paths[idx]
        fname    = os.path.basename(img_path).replace('_leftImg8bit.png', '')

        print(f"  [{i+1}/{CONFIG['num_samples']}] {fname}")

        # 预处理
        tensor, orig_img = preprocess_image(img_path, CONFIG['img_size'])

        # 推理
        logits = model(tensor)                              # (1, 19, H, W)
        pred   = logits.asnumpy().argmax(axis=1)[0]        # (H, W)

        # 读取真实标签
        lbl_raw = np.array(Image.open(lbl_path).resize(
            (CONFIG['img_size'][1], CONFIG['img_size'][0]), Image.NEAREST
        ), dtype=np.int32)
        lbl_19  = convert_label(lbl_raw)                   # 34类→19类

        # 转彩色
        gt_color   = label_to_color(lbl_19)
        pred_color = label_to_color(pred)

        # 保存三联对比图
        compare_path = os.path.join(CONFIG['output_dir'], f'{fname}_compare.png')
        make_comparison(orig_img, gt_color, pred_color, compare_path)

        # 单独保存预测图（报告用）
        pred_path = os.path.join(CONFIG['output_dir'], f'{fname}_pred.png')
        Image.fromarray(pred_color).save(pred_path)

        # 单独保存原图（报告用）
        orig_path = os.path.join(CONFIG['output_dir'], f'{fname}_orig.png')
        orig_img.save(orig_path)

    # 4. 生成图例
    legend_path = os.path.join(CONFIG['output_dir'], 'legend.png')
    draw_legend(legend_path)

    print(f"\n可视化完成！结果保存在: {CONFIG['output_dir']}/")
    print("文件说明:")
    print("  *_compare.png — 原图|真实标签|预测结果 三联对比图（报告主图）")
    print("  *_pred.png    — 单独预测彩色图")
    print("  *_orig.png    — 原始图像")
    print("  legend.png    — 19类颜色图例")


if __name__ == '__main__':
    visualize()
