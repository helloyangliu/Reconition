"""
陈皮产地识别模型训练脚本
用于识别陈皮产地是否为新会

类别：0=xinhui（新会），1=other（普通陈皮）
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization, Input
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ===================== 配置参数 =====================
TRAIN_DIR = "dataset_origin/train"
TEST_DIR = "dataset_origin/test"
MODEL_SAVE_PATH = "best_chenpi_origin_model.h5"
IMG_SIZE = (300, 300)
BATCH_SIZE = 16
EPOCHS_PHASE1 = 20
EPOCHS_PHASE2 = 35
NUM_CLASSES = 2  # 二分类：新会 vs 普通
CLASS_NAMES = ["新会陈皮", "普通陈皮"]

print("=" * 60)
print("陈皮产地识别 - 训练脚本")
print("=" * 60)
print(f"类别: {CLASS_NAMES}")
print(f"图像尺寸: {IMG_SIZE}")
print(f"使用EfficientNetB3")


# ===================== 1. 数据预处理与增强 =====================
print("\n" + "=" * 60)
print("1. 数据预处理与增强")
print("=" * 60)

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.1,
    zoom_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=True,
    seed=42
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False,
    seed=42
)

print(f"\n训练集样本数：{train_generator.samples}")
print(f"测试集样本数：{test_generator.samples}")
print(f"类别数：{len(train_generator.class_indices)}")
print(f"类别映射：{train_generator.class_indices}")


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
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='sigmoid')(x)  # 二分类用sigmoid

    model = Model(inputs, outputs)
    return model, base_model


print("\n--- 阶段1：冻结Backbone，训练分类头 ---")
model, base_model = build_model()

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='binary_crossentropy',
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
        patience=8,
        restore_best_weights=True,
        mode="min",
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
]

history_phase1 = model.fit(
    train_generator,
    epochs=EPOCHS_PHASE1,
    validation_data=test_generator,
    callbacks=callbacks_phase1,
    verbose=1
)

print(f"\n阶段1完成！最佳验证准确率：{max(history_phase1.history['val_accuracy']):.4f}")


# ===================== 4. 阶段2：微调 =====================
print("\n" + "=" * 60)
print("4. 阶段2：微调（解冻Backbone顶层）")
print("=" * 60)

base_model.trainable = True
fine_tune_at = int(len(base_model.layers) * 0.7)
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print(f"\nBackbone总层数：{len(base_model.layers)}")
print(f"解冻层数：{len(base_model.layers) - fine_tune_at}")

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
        patience=12,
        restore_best_weights=True,
        mode="min",
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=4,
        min_lr=1e-8,
        verbose=1
    )
]

history_phase2 = model.fit(
    train_generator,
    epochs=EPOCHS_PHASE2,
    validation_data=test_generator,
    callbacks=callbacks_phase2,
    verbose=1
)

print(f"\n阶段2完成！最佳验证准确率：{max(history_phase2.history['val_accuracy']):.4f}")


# ===================== 5. 合并训练历史并可视化 =====================
print("\n" + "=" * 60)
print("5. 训练结果可视化")
print("=" * 60)


def merge_histories(h1, h2):
    merged = {}
    for key in h1.history.keys():
        merged[key] = h1.history[key] + h2.history[key]
    return merged


history = merge_histories(history_phase1, history_phase2)

plt.figure(figsize=(14, 6))
phase1_end = len(history_phase1.history['accuracy'])

plt.subplot(1, 2, 1)
plt.plot(history["accuracy"], label="训练准确率", linewidth=2, color="#FF6B6B")
plt.plot(history["val_accuracy"], label="验证准确率", linewidth=2, color="#4ECDC4")
plt.axvline(x=phase1_end - 1, color='gray', linestyle='--', alpha=0.7, label='阶段分界')
plt.title("产地识别模型准确率变化", fontsize=14)
plt.xlabel("训练轮次 (Epoch)", fontsize=12)
plt.ylabel("准确率 (Accuracy)", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.7)
plt.legend(fontsize=12)

plt.subplot(1, 2, 2)
plt.plot(history["loss"], label="训练损失", linewidth=2, color="#FF6B6B")
plt.plot(history["val_loss"], label="验证损失", linewidth=2, color="#4ECDC4")
plt.axvline(x=phase1_end - 1, color='gray', linestyle='--', alpha=0.7, label='阶段分界')
plt.title("产地识别模型损失值变化", fontsize=14)
plt.xlabel("训练轮次 (Epoch)", fontsize=12)
plt.ylabel("损失值 (Loss)", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.7)
plt.legend(fontsize=12)

plt.tight_layout()
plt.savefig("origin_training_metrics.png", dpi=150, bbox_inches="tight")
print("训练指标曲线已保存：origin_training_metrics.png")


# ===================== 6. 模型评估 =====================
print("\n" + "=" * 60)
print("6. 模型评估")
print("=" * 60)

best_model = load_model(MODEL_SAVE_PATH)
print("正在预测测试集...")

y_pred_prob = best_model.predict(test_generator, verbose=1)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()
y_true = test_generator.classes

precision = precision_score(y_true, y_pred, average=None, zero_division=0)
recall = recall_score(y_true, y_pred, average=None, zero_division=0)
f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
accuracy = np.mean(y_pred == y_true)

print(f"\n{'='*60}")
print(f"整体准确率：{accuracy:.4f}")
print(f"平均精确率：{np.mean(precision):.4f}")
print(f"平均召回率：{np.mean(recall):.4f}")
print(f"平均F1分数：{np.mean(f1):.4f}")
print(f"{'='*60}")

print("\n详细分类报告：")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))

# 混淆矩阵
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title("陈皮产地分类混淆矩阵", fontsize=14)
plt.xlabel("预测类别", fontsize=12)
plt.ylabel("真实类别", fontsize=12)
plt.tight_layout()
plt.savefig("origin_confusion_matrix.png", dpi=150, bbox_inches="tight")
print("\n混淆矩阵已保存：origin_confusion_matrix.png")


# ===================== 7. 保存配置 =====================
print("\n" + "=" * 60)
print("7. 保存配置")
print("=" * 60)

config = {
    "num_classes": NUM_CLASSES,
    "img_size": list(IMG_SIZE),
    "model_path": MODEL_SAVE_PATH,
    "class_names": CLASS_NAMES,
    "class_indices": {"xinhui": 0, "other": 1}
}
with open("origin_model_config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)
print("配置已保存：origin_model_config.json")


# ===================== 完成 =====================
print("\n" + "=" * 60)
print("陈皮产地识别模型训练完成！")
print(f"最优模型已保存：{MODEL_SAVE_PATH}")
print("=" * 60)