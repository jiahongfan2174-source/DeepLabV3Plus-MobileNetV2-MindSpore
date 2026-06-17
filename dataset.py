"""
Cityscapes 数据集加载器
用于 DeepLabV3+ 语义分割训练

数据集目录结构：
    cityscapes/
    ├── leftImg8bit/
    │   ├── train/city_name/xxx_leftImg8bit.png
    │   └── val/city_name/xxx_leftImg8bit.png
    └── gtFine/
        ├── train/city_name/xxx_gtFine_labelIds.png
        └── val/city_name/xxx_gtFine_labelIds.png
"""

import os
import numpy as np
from PIL import Image
import mindspore.dataset as ds
import mindspore.dataset.transforms as transforms
import mindspore.dataset.vision as vision


# ─────────────────────────────────────────────
# Cityscapes 标签映射
# 原始标签有34类，训练只用19类，其余映射为255（忽略）
# ─────────────────────────────────────────────
# (原始labelId → 训练labelId)
LABEL_MAPPING = {
    0: 255, 1: 255, 2: 255, 3: 255, 4: 255,
    5: 255, 6: 255, 7: 0,   8: 1,   9: 255,
    10: 255, 11: 2,  12: 3,  13: 4,  14: 255,
    15: 255, 16: 255, 17: 5,  18: 255, 19: 6,
    20: 7,  21: 8,  22: 9,  23: 10, 24: 11,
    25: 12, 26: 13, 27: 14, 28: 15, 29: 255,
    30: 255, 31: 16, 32: 17, 33: 18, -1: 255,
}

# 19类名称（用于可视化和报告）
CLASS_NAMES = [
    'road', 'sidewalk', 'building', 'wall', 'fence',
    'pole', 'traffic light', 'traffic sign', 'vegetation', 'terrain',
    'sky', 'person', 'rider', 'car', 'truck',
    'bus', 'train', 'motorcycle', 'bicycle',
]

# 19类可视化颜色（RGB）
CLASS_COLORS = np.array([
    [128, 64, 128], [244, 35, 232], [70, 70, 70],   [102, 102, 156],
    [190, 153, 153], [153, 153, 153], [250, 170, 30], [220, 220, 0],
    [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
    [255, 0, 0],   [0, 0, 142],    [0, 0, 70],      [0, 60, 100],
    [0, 80, 100],  [0, 0, 230],    [119, 11, 32],
], dtype=np.uint8)


def convert_label(label_img):
    """
    将原始34类标签图转换为19类训练标签。
    未知类别映射为255，训练时作为ignore_index跳过。

    Args:
        label_img: np.ndarray, shape (H, W), 原始labelId图

    Returns:
        np.ndarray, shape (H, W), 19类训练标签
    """
    output = np.full_like(label_img, 255, dtype=np.int32)
    for src, dst in LABEL_MAPPING.items():
        output[label_img == src] = dst
    return output


class CityscapesDataset:
    """
    Cityscapes 数据集类，供 MindSpore GeneratorDataset 使用。

    Args:
        root:      数据集根目录（包含leftImg8bit和gtFine）
        split:     'train' 或 'val'
        crop_size: 训练时随机裁剪尺寸，(H, W)
        is_train:  True=训练模式（数据增强），False=验证模式
    """

    def __init__(self, root, split='train', crop_size=(512, 512), is_train=True):
        self.root = root
        self.split = split
        self.crop_size = crop_size
        self.is_train = is_train

        self.images = []
        self.labels = []
        self._load_file_list()

    def _load_file_list(self):
        """扫描目录，收集所有图像和标签路径"""
        img_dir = os.path.join(self.root, 'leftImg8bit', self.split)
        lbl_dir = os.path.join(self.root, 'gtFine', self.split)

        if not os.path.exists(img_dir):
            raise FileNotFoundError(f"找不到图像目录: {img_dir}")
        if not os.path.exists(lbl_dir):
            raise FileNotFoundError(f"找不到标签目录: {lbl_dir}")

        # 遍历城市子目录
        for city in sorted(os.listdir(img_dir)):
            city_img_dir = os.path.join(img_dir, city)
            city_lbl_dir = os.path.join(lbl_dir, city)

            if not os.path.isdir(city_img_dir):
                continue

            for fname in sorted(os.listdir(city_img_dir)):
                if not fname.endswith('_leftImg8bit.png'):
                    continue

                img_path = os.path.join(city_img_dir, fname)
                # 对应标签文件名：xxx_leftImg8bit.png → xxx_gtFine_labelIds.png
                lbl_fname = fname.replace('_leftImg8bit.png', '_gtFine_labelIds.png')
                lbl_path = os.path.join(city_lbl_dir, lbl_fname)

                if os.path.exists(lbl_path):
                    self.images.append(img_path)
                    self.labels.append(lbl_path)

        print(f"[{self.split}] 共加载 {len(self.images)} 张图像")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        """
        返回单个样本。

        Returns:
            image: np.ndarray float32 (3, H, W), 归一化到[0,1]后标准化
            label: np.ndarray int32  (H, W),    19类训练标签
        """
        img = Image.open(self.images[idx]).convert('RGB')
        lbl = Image.open(self.labels[idx])

        # 数据增强（仅训练）
        if self.is_train:
            img, lbl = self._train_augment(img, lbl)
        else:
            img, lbl = self._val_transform(img, lbl)

        # 转numpy
        img = np.array(img, dtype=np.float32)   # (H, W, 3)
        lbl = np.array(lbl, dtype=np.int32)     # (H, W)

        # 标签转换：34类 → 19类
        lbl = convert_label(lbl)

        # 图像归一化：ImageNet均值和方差
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img / 255.0 - mean) / std        # (H, W, 3)

        # HWC → CHW（MindSpore约定）
        img = img.transpose(2, 0, 1)            # (3, H, W)

        return img, lbl

    def _train_augment(self, img, lbl):
        """
        训练数据增强：
        1. 随机缩放（0.5~2.0倍）
        2. 随机水平翻转
        3. 随机裁剪到 crop_size
        """
        # 1. 随机缩放
        scale = np.random.uniform(0.5, 2.0)
        new_w = int(img.width * scale)
        new_h = int(img.height * scale)
        img = img.resize((new_w, new_h), Image.BILINEAR)
        lbl = lbl.resize((new_w, new_h), Image.NEAREST)  # 标签用最近邻，避免插值引入新类别

        # 2. 随机水平翻转
        if np.random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            lbl = lbl.transpose(Image.FLIP_LEFT_RIGHT)

        # 3. 随机裁剪
        crop_h, crop_w = self.crop_size
        # 如果缩放后图像小于裁剪尺寸，先padding
        pad_h = max(crop_h - img.height, 0)
        pad_w = max(crop_w - img.width,  0)
        if pad_h > 0 or pad_w > 0:
            img = Image.fromarray(
                np.pad(np.array(img),
                       ((0, pad_h), (0, pad_w), (0, 0)),
                       mode='constant', constant_values=0)
            )
            lbl = Image.fromarray(
                np.pad(np.array(lbl),
                       ((0, pad_h), (0, pad_w)),
                       mode='constant', constant_values=255)  # padding区域忽略
            )

        # 随机裁剪位置
        x = np.random.randint(0, img.width  - crop_w + 1)
        y = np.random.randint(0, img.height - crop_h + 1)
        img = img.crop((x, y, x + crop_w, y + crop_h))
        lbl = lbl.crop((x, y, x + crop_w, y + crop_h))

        return img, lbl

    def _val_transform(self, img, lbl):
        """
        验证集变换：只做固定尺寸缩放，不随机裁剪，保证结果可复现。
        """
        img = img.resize((1024, 512), Image.BILINEAR)
        lbl = lbl.resize((1024, 512), Image.NEAREST)
        return img, lbl


def build_dataset(root, split='train', batch_size=4,
                  crop_size=(512, 512), num_workers=4):
    """
    构建 MindSpore Dataset，供训练/验证使用。

    Args:
        root:        数据集根目录
        split:       'train' 或 'val'
        batch_size:  批大小
        crop_size:   训练裁剪尺寸
        num_workers: 数据加载线程数

    Returns:
        dataset: MindSpore BatchDataset
    """
    is_train = (split == 'train')
    generator = CityscapesDataset(
        root=root, split=split,
        crop_size=crop_size, is_train=is_train,
    )

    dataset = ds.GeneratorDataset(
        generator,
        column_names=['image', 'label'],
        num_parallel_workers=num_workers,
        shuffle=is_train,
    )

    dataset = dataset.batch(
        batch_size,
        drop_remainder=is_train,  # 训练时丢弃不足一个batch的尾部
    )

    return dataset


# ─────────────────────────────────────────────
# 快速验证（数据集到位后运行）
# ─────────────────────────────────────────────
if __name__ == '__main__':
    import sys

    # 修改为你的数据集路径
    DATA_ROOT = os.path.expanduser('~/data/cityscapes')

    if not os.path.exists(DATA_ROOT):
        print(f"数据集目录不存在: {DATA_ROOT}")
        print("请先上传并解压Cityscapes数据集")
        sys.exit(1)

    print("=== 验证训练集 ===")
    train_ds = build_dataset(DATA_ROOT, split='train', batch_size=2)
    for img_batch, lbl_batch in train_ds.create_tuple_iterator():
        print(f"图像 batch shape : {img_batch.shape}")   # (2, 3, 512, 512)
        print(f"标签 batch shape : {lbl_batch.shape}")   # (2, 512, 512)
        print(f"标签唯一值       : {set(lbl_batch.asnumpy().flatten()[:100])}")
        break

    print("\n=== 验证验证集 ===")
    val_ds = build_dataset(DATA_ROOT, split='val', batch_size=1)
    for img_batch, lbl_batch in val_ds.create_tuple_iterator():
        print(f"图像 batch shape : {img_batch.shape}")   # (1, 3, 512, 1024)
        print(f"标签 batch shape : {lbl_batch.shape}")   # (1, 512, 1024)
        break

    print("\ndataset 验证通过 ✓")
