import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array, array_to_img
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization, Input
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ===================== 配置参数 =====================
TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"
MODEL_SAVE_PATH = "best_chenpi_year_model.h5"
IMG_SIZE = (300, 300)
BATCH_SIZE = 16
EPOCHS_PHASE1 = 25
EPOCHS_PHASE2 = 40

AVAILABLE_YEARS = [1, 2, 3, 4, 6, 8, 9]
IDX_TO_YEAR = {idx: year for idx, year in enumerate(AVAILABLE_YEARS)}
CLASS_NAMES = [f"{year}年陈皮" for year in AVAILABLE_YEARS]
NUM_CLASSES = len(AVAILABLE_YEARS)

print("=" * 60)
print("陈皮年份识别 - 优化版训练脚本 (v2)")
print("=" * 60)
print(f"可用年份: {AVAILABLE_YEARS}")
print(f"类别数: {NUM_CLASSES}")
print(f"图像尺寸: {IMG_SIZE}")
print(f"使用EfficientNetB3 + 正确预处理")


# ===================== 1. 数据预处理与增强 =====================
print("\n" + "=" * 60)
print("1. 数据预处理与增强")
print("=" * 60)

# 使用EfficientNet自带的预处理 + 适度增强
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

# 测试集仅使用EfficientNet预处理
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

# 加载训练集
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="sparse",
    shuffle=True,
    seed=42
)

# 加载测试集
test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="sparse",
    shuffle=False,
    seed=42
)

print(f"\n训练集样本数：{train_generator.samples}")
print(f"测试集样本数：{test_generator.samples}")
print(f"类别数：{len(train_generator.class_indices)}")
print(f"Keras类别映射：{train_generator.class_indices}")
print(f"年份映射：{IDX_TO_YEAR}")

# 计算类别权重（处理类别不平衡）
train_classes = train_generator.classes
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_classes),
    y=train_classes
)
class_weight_dict = {i: w for i, w in enumerate(class_weights)}
print(f"\n类别权重（处理不平衡）：")
for idx, weight in class_weight_dict.items():
    year = IDX_TO_YEAR.get(idx, idx)
    print(f"  {year}年: {weight:.4f}")


# ===================== 2. 构建EfficientNetB3模型 =====================
print("\n" + "=" * 60)
print("2. 构建EfficientNetB3模型（两阶段训练）")
print("=" * 60)


def build_model():
    """构建模型"""
    base_model = EfficientNetB3(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
    )
    base_model.trainable = False

    inputs = Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    outputs = Dense(NUM_CLASSES, activation='softmax')(x)

    model = Model(inputs, outputs)
    return model, base_model


# 阶段1：只训练分类头
print("\n--- 阶段1：冻结Backbone，训练分类头 ---")
model, base_model = build_model()

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
print(f"可训练参数：{model.count_params():,}")


# ===================== 3. 阶段1训练 =====================
print("\n" + "=" * 60)
print("3. 阶段1训练（分类头）")
print("=" * 60)

callbacks_phase1 = [
    ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        mode="min",
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-7,
        verbose=1
    )
]

history_phase1 = model.fit(
    train_generator,
    epochs=EPOCHS_PHASE1,
    validation_data=test_generator,
    callbacks=callbacks_phase1,
    class_weight=class_weight_dict,
    verbose=1
)

print(f"\n阶段1完成！最佳验证准确率：{max(history_phase1.history['val_accuracy']):.4f}")


# ===================== 4. 阶段2：微调 =====================
print("\n" + "=" * 60)
print("4. 阶段2：微调（解冻Backbone顶层）")
print("=" * 60)

# 解冻backbone最后30%的层
base_model.trainable = True
# 冻结底层，只训练顶层
fine_tune_at = int(len(base_model.layers) * 0.7)
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

# 重新编译（较低学习率）
model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print(f"\nBackbone总层数：{len(base_model.layers)}")
print(f"解冻层数：{len(base_model.layers) - fine_tune_at}")
trainable_count = sum([np.prod(w.shape) for w in model.trainable_weights])
print(f"可训练参数：{trainable_count:,}")

callbacks_phase2 = [
    ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True,
        mode="min",
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=5,
        min_lr=1e-8,
        verbose=1
    )
]

history_phase2 = model.fit(
    train_generator,
    epochs=EPOCHS_PHASE2,
    validation_data=test_generator,
    callbacks=callbacks_phase2,
    class_weight=class_weight_dict,
    verbose=1
)

print(f"\n阶段2完成！最佳验证准确率：{max(history_phase2.history['val_accuracy']):.4f}")


# ===================== 5. 合并训练历史并可视化 =====================
print("\n" + "=" * 60)
print("5. 训练结果可视化")
print("=" * 60)


def merge_histories(h1, h2):
    """合并两个阶段的训练历史"""
    merged = {}
    for key in h1.history.keys():
        merged[key] = h1.history[key] + h2.history[key]
    return merged


history = merge_histories(history_phase1, history_phase2)


def plot_training_metrics(history):
    """绘制训练过程中的准确率、损失值曲线"""
    plt.figure(figsize=(14, 6))

    # 标记阶段分界线
    phase1_end = len(history_phase1.history['accuracy'])

    # 准确率曲线
    plt.subplot(1, 2, 1)
    plt.plot(history["accuracy"], label="训练准确率", linewidth=2, color="#FF6B6B")
    plt.plot(history["val_accuracy"], label="验证准确率", linewidth=2, color="#4ECDC4")
    plt.axvline(x=phase1_end - 1, color='gray', linestyle='--', alpha=0.7, label='阶段分界')
    plt.title("模型准确率变化", fontsize=14)
    plt.xlabel("训练轮次 (Epoch)", fontsize=12)
    plt.ylabel("准确率 (Accuracy)", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(fontsize=12)

    # 损失值曲线
    plt.subplot(1, 2, 2)
    plt.plot(history["loss"], label="训练损失", linewidth=2, color="#FF6B6B")
    plt.plot(history["val_loss"], label="验证损失", linewidth=2, color="#4ECDC4")
    plt.axvline(x=phase1_end - 1, color='gray', linestyle='--', alpha=0.7, label='阶段分界')
    plt.title("模型损失值变化", fontsize=14)
    plt.xlabel("训练轮次 (Epoch)", fontsize=12)
    plt.ylabel("损失值 (Loss)", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(fontsize=12)

    plt.tight_layout()
    plt.savefig("training_metrics.png", dpi=150, bbox_inches="tight")
    print("训练指标曲线已保存：training_metrics.png")


plot_training_metrics(history)


# ===================== 6. 模型评估 =====================
print("\n" + "=" * 60)
print("6. 模型评估")
print("=" * 60)

# 加载最优模型
best_model = load_model(MODEL_SAVE_PATH)

# 预测测试集
print("正在预测测试集...")


# TTA (Test Time Augmentation) 预测
def predict_with_tta(model, generator, n_augmentations=5):
    """使用TTA进行预测"""
    all_preds = []

    # 原始预测
    preds = model.predict(generator, verbose=1)
    all_preds.append(preds)

    # 增强预测
    for i in range(n_augmentations - 1):
        aug_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            rotation_range=10,
            width_shift_range=0.05,
            height_shift_range=0.05,
            horizontal_flip=True,
            brightness_range=[0.9, 1.1]
        )
        aug_generator = aug_datagen.flow_from_directory(
            TEST_DIR,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="sparse",
            shuffle=False,
            seed=42 + i
        )
        preds_aug = model.predict(aug_generator, verbose=1)
        all_preds.append(preds_aug)

    avg_preds = np.mean(all_preds, axis=0)
    return avg_preds


# 使用TTA预测
y_pred_prob = predict_with_tta(best_model, test_generator, n_augmentations=5)
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = test_generator.classes

# 计算各类别指标
precision = precision_score(y_true, y_pred, average=None, zero_division=0)
recall = recall_score(y_true, y_pred, average=None, zero_division=0)
f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
accuracy = np.mean(y_pred == y_true)

# 输出整体指标
print(f"\n{'='*60}")
print(f"整体准确率：{accuracy:.4f}")
print(f"平均精确率：{np.mean(precision):.4f}")
print(f"平均召回率：{np.mean(recall):.4f}")
print(f"平均F1分数：{np.mean(f1):.4f}")
print(f"{'='*60}")

# 输出详细分类报告
print("\n详细分类报告：")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))

# 各类别详细指标
print("\n各类别详细指标：")
for i, year in enumerate(AVAILABLE_YEARS):
    print(f"  {year}年陈皮 - 精确率: {precision[i]:.4f}, 召回率: {recall[i]:.4f}, F1: {f1[i]:.4f}")


# ===================== 7. 各类别指标折线图 =====================
print("\n" + "=" * 60)
print("7. 各类别指标折线图")
print("=" * 60)


def plot_class_metrics(precision, recall, f1, class_names):
    """绘制各类别的精确率、召回率、F1分数折线图"""
    plt.figure(figsize=(14, 6))

    years = AVAILABLE_YEARS

    # 绘制折线图
    plt.plot(years, precision, label="精确率 (Precision)", linewidth=2, marker="o", markersize=8, color="#FF6B6B")
    plt.plot(years, recall, label="召回率 (Recall)", linewidth=2, marker="s", markersize=8, color="#4ECDC4")
    plt.plot(years, f1, label="F1分数 (F1-Score)", linewidth=2, marker="^", markersize=8, color="#45B7D1")

    # 图表配置
    plt.title("各年份陈皮分类指标对比", fontsize=14)
    plt.xlabel("陈皮年份", fontsize=12)
    plt.ylabel("指标值", fontsize=12)
    plt.xticks(years, [f"{y}年" for y in years], fontsize=11)
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(fontsize=12)

    # 添加数值标签
    for i, (p, r, f) in enumerate(zip(precision, recall, f1)):
        plt.text(years[i], p + 0.02, f"{p:.3f}", ha="center", fontsize=9, color="#FF6B6B")
        plt.text(years[i], r + 0.02, f"{r:.3f}", ha="center", fontsize=9, color="#4ECDC4")
        plt.text(years[i], f + 0.02, f"{f:.3f}", ha="center", fontsize=9, color="#45B7D1")

    plt.tight_layout()
    plt.savefig("class_metrics.png", dpi=150, bbox_inches="tight")
    print("各类别指标折线图已保存：class_metrics.png")


plot_class_metrics(precision, recall, f1, CLASS_NAMES)


# ===================== 8. 混淆矩阵 =====================
print("\n" + "=" * 60)
print("8. 混淆矩阵")
print("=" * 60)


def plot_confusion_matrix(y_true, y_pred, class_names):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))

    # 归一化混淆矩阵
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # 绘制热力图
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"fontsize": 10, "weight": "bold"},
        cbar_kws={"label": "比例"}
    )

    # 图表配置
    plt.title("陈皮年份分类混淆矩阵（归一化）", fontsize=14)
    plt.xlabel("预测类别", fontsize=12)
    plt.ylabel("真实类别", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(rotation=0, fontsize=10)

    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    print("混淆矩阵已保存：confusion_matrix.png")


plot_confusion_matrix(y_true, y_pred, CLASS_NAMES)


# ===================== 9. 单张图像预测（TTA版） =====================
print("\n" + "=" * 60)
print("9. 单张图像预测功能（支持TTA）")
print("=" * 60)


def predict_single_image(img_path, use_tta=True, n_tta=10):
    """预测单张陈皮图像的年份（支持TTA）"""
    img = load_img(img_path, target_size=IMG_SIZE)
    img_array = img_to_array(img)
    img_preprocessed = preprocess_input(img_array.copy())

    if use_tta:
        aug_preds = []
        aug_preds.append(best_model.predict(np.expand_dims(img_preprocessed, axis=0), verbose=0)[0])

        # 生成增强版本
        for i in range(n_tta - 1):
            aug_img = img_array.copy()
            if np.random.rand() > 0.5:
                aug_img = np.fliplr(aug_img)
            brightness = np.random.uniform(0.9, 1.1)
            aug_img = np.clip(aug_img * brightness, 0, 255)
            contrast = np.random.uniform(0.95, 1.05)
            mean_val = np.mean(aug_img)
            aug_img = np.clip((aug_img - mean_val) * contrast + mean_val, 0, 255)
            aug_img = preprocess_input(aug_img)

            pred = best_model.predict(np.expand_dims(aug_img, axis=0), verbose=0)[0]
            aug_preds.append(pred)

        pred_prob = np.mean(aug_preds, axis=0)
    else:
        pred_prob = best_model.predict(np.expand_dims(img_preprocessed, axis=0), verbose=0)[0]

    pred_class_idx = int(np.argmax(pred_prob))
    pred_year = IDX_TO_YEAR[pred_class_idx]
    confidence = float(pred_prob[pred_class_idx])

    # 输出结果
    print(f"\n图像路径：{img_path}")
    print(f"预测年份：{pred_year}年陈皮")
    print(f"置信度：{confidence:.4f}")

    # 输出Top3概率
    print("\nTop3概率分布：")
    top3_idx = np.argsort(pred_prob)[-3:][::-1]
    for idx in top3_idx:
        year = IDX_TO_YEAR[idx]
        print(f"  {year}年陈皮：{pred_prob[idx]:.4f}")

    return {
        "predicted_year": pred_year,
        "confidence": confidence,
        "probabilities": {IDX_TO_YEAR[i]: float(pred_prob[i]) for i in range(NUM_CLASSES)}
    }


# ===================== 10. 保存类别映射 =====================
print("\n" + "=" * 60)
print("10. 保存类别映射")
print("=" * 60)

import json
mapping = {
    "available_years": AVAILABLE_YEARS,
    "idx_to_year": {str(k): v for k, v in IDX_TO_YEAR.items()},
    "num_classes": NUM_CLASSES,
    "img_size": list(IMG_SIZE),
    "model_path": MODEL_SAVE_PATH
}
with open("model_config.json", "w", encoding="utf-8") as f:
    json.dump(mapping, f, ensure_ascii=False, indent=2)
print("类别映射已保存：model_config.json")


# ===================== 完成 =====================
print("\n" + "=" * 60)
print("模型训练与评估完成！")
print(f"最优模型已保存：{MODEL_SAVE_PATH}")
print(f"训练指标曲线：training_metrics.png")
print(f"各类别指标折线图：class_metrics.png")
print(f"混淆矩阵：confusion_matrix.png")
print(f"模型配置：model_config.json")
print("=" * 60)
