"""
构建陈皮产地分类数据集
正样本：新会陈皮（从现有年份数据集中抽取）
负样本：普通陈皮（从下载的图片中选取）
"""
import os
import shutil
import random
import hashlib
from PIL import Image

random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset_origin")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")

# 新会陈皮源目录（所有年份的图片都是新会的）
XINHUI_DIRS = []
for split in ["train", "test"]:
    for year_dir in os.listdir(os.path.join(BASE_DIR, "dataset", split)):
        full_path = os.path.join(BASE_DIR, "dataset", split, year_dir)
        if os.path.isdir(full_path):
            XINHUI_DIRS.append(full_path)

# 普通陈皮源目录
OTHER_DIR = os.path.join(BASE_DIR, "dataset_origin", "other_origin")


def collect_images(directory):
    """收集目录下所有图片文件"""
    images = []
    for f in os.listdir(directory):
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
            images.append(os.path.join(directory, f))
    return images


def validate_image(path):
    """验证图片是否有效"""
    try:
        img = Image.open(path)
        img.verify()
        img = Image.open(path)
        if img.width < 50 or img.height < 50:
            return False
        return True
    except:
        return False


def main():
    print("=" * 60)
    print("构建陈皮产地分类数据集")
    print("=" * 60)

    # 收集新会陈皮图片
    xinhui_images = []
    for d in XINHUI_DIRS:
        xinhui_images.extend(collect_images(d))
    print(f"新会陈皮源图片总数: {len(xinhui_images)}")

    # 收集普通陈皮图片
    other_images = collect_images(OTHER_DIR)
    print(f"普通陈皮源图片总数: {len(other_images)}")

    # 验证并过滤图片
    print("\n验证图片有效性...")
    xinhui_valid = [p for p in xinhui_images if validate_image(p)]
    other_valid = [p for p in other_images if validate_image(p)]
    print(f"新会陈皮有效图片: {len(xinhui_valid)}")
    print(f"普通陈皮有效图片: {len(other_valid)}")

    # 平衡样本数量（取两者较小值）
    min_count = min(len(xinhui_valid), len(other_valid))
    # 但也设一个上限
    max_per_class = min(min_count, 500)

    random.shuffle(xinhui_valid)
    random.shuffle(other_valid)

    xinhui_selected = xinhui_valid[:max_per_class]
    other_selected = other_valid[:max_per_class]

    print(f"\n每类选择: {max_per_class} 张")
    print(f"新会陈皮: {len(xinhui_selected)} 张")
    print(f"普通陈皮: {len(other_selected)} 张")

    # 创建输出目录
    for split_dir in [TRAIN_DIR, TEST_DIR]:
        for cls in ["xinhui", "other"]:
            os.makedirs(os.path.join(split_dir, cls), exist_ok=True)

    # 划分训练/测试集 (80% / 20%)
    train_ratio = 0.8
    xinhui_train_count = int(len(xinhui_selected) * train_ratio)
    other_train_count = int(len(other_selected) * train_ratio)

    xinhui_train = xinhui_selected[:xinhui_train_count]
    xinhui_test = xinhui_selected[xinhui_train_count:]
    other_train = other_selected[:other_train_count]
    other_test = other_selected[other_train_count:]

    print(f"\n数据集划分:")
    print(f"  训练集 - 新会: {len(xinhui_train)}, 普通: {len(other_train)}")
    print(f"  测试集 - 新会: {len(xinhui_test)}, 普通: {len(other_test)}")

    # 复制文件
    def copy_files(file_list, target_dir, prefix):
        for i, src in enumerate(file_list):
            ext = os.path.splitext(src)[1]
            dst = os.path.join(target_dir, f"{prefix}_{i:04d}{ext}")
            shutil.copy2(src, dst)

    print("\n复制文件...")
    copy_files(xinhui_train, os.path.join(TRAIN_DIR, "xinhui"), "xinhui")
    copy_files(xinhui_test, os.path.join(TEST_DIR, "xinhui"), "xinhui")
    copy_files(other_train, os.path.join(TRAIN_DIR, "other"), "other")
    copy_files(other_test, os.path.join(TEST_DIR, "other"), "other")

    # 统计最终结果
    print("\n" + "=" * 60)
    print("数据集构建完成!")
    print("=" * 60)
    for split in ["train", "test"]:
        for cls in ["xinhui", "other"]:
            dir_path = os.path.join(DATASET_DIR, split, cls)
            count = len(os.listdir(dir_path))
            print(f"  {split}/{cls}: {count} 张")
    print("=" * 60)


if __name__ == "__main__":
    main()
