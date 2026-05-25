import os
import io
import json
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image

app = Flask(__name__)
CORS(app)

# 配置参数
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'best_chenpi_year_model.h5')
CONFIG_PATH = os.path.join(BASE_DIR, 'model_config.json')
IMG_SIZE = (300, 300)

# 全局变量
model = None
idx_to_year = {}
year_to_idx = {}
num_classes = 7
available_years = []

# 产地识别模型
origin_model = None
origin_model_path = os.path.join(BASE_DIR, 'best_chenpi_origin_model.h5')
ORIGIN_CLASS_NAMES = ["新会陈皮", "普通陈皮"]


def load_config():
    """加载模型配置"""
    global idx_to_year, year_to_idx, num_classes, available_years, IMG_SIZE

    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
                config = json.load(f)
            idx_to_year = {int(k): v for k, v in config.get('idx_to_year', {}).items()}
            year_to_idx = {int(k): v for k, v in config.get('year_to_idx', {}).items()}
            num_classes = config.get('num_classes', 7)
            available_years = config.get('available_years', [1, 2, 3, 4, 6, 8, 9])
            img_size_cfg = config.get('img_size', [300, 300])
            IMG_SIZE = tuple(img_size_cfg) if isinstance(img_size_cfg, list) else (300, 300)
            print(f"配置加载成功：{num_classes}个类别，年份{available_years}")
        except Exception as e:
            print(f"配置加载失败，使用默认值: {e}")
            _set_defaults()
    else:
        print("未找到配置文件，使用默认值")
        _set_defaults()


def _set_defaults():
    """设置默认值"""
    global idx_to_year, year_to_idx, num_classes, available_years
    available_years = [1, 2, 3, 4, 6, 8, 9]
    year_to_idx = {year: idx for idx, year in enumerate(available_years)}
    idx_to_year = {idx: year for idx, year in enumerate(available_years)}
    num_classes = len(available_years)


def load_model_global():
    """全局加载模型，避免重复加载"""
    global model
    if model is None:
        print("正在加载模型...")
        try:
            model = load_model(MODEL_PATH)
            print(f"模型加载完成！输入尺寸: {IMG_SIZE}")
        except Exception as e:
            print(f"模型加载失败: {e}")
            raise


def load_origin_model():
    """加载产地识别模型"""
    global origin_model
    if origin_model is None:
        print("正在加载产地识别模型...")
        try:
            origin_model = load_model(origin_model_path)
            print("产地识别模型加载完成！")
        except Exception as e:
            print(f"产地识别模型加载失败: {e}")
            raise


def preprocess_image(image_bytes):
    """预处理图像"""
    img = Image.open(io.BytesIO(image_bytes))

    if img.mode != 'RGB':
        img = img.convert('RGB')

    img = img.resize(IMG_SIZE, Image.Resampling.LANCZOS)

    img_array = img_to_array(img)

    img_preprocessed = preprocess_input(img_array)

    return img_preprocessed


def predict_with_tta(img_array, n_augmentations=10):
    """使用TTA进行预测"""
    if model is None:
        raise RuntimeError("模型未加载")

    all_preds = []

    pred = model.predict(np.expand_dims(img_array, axis=0), verbose=0)[0]
    all_preds.append(pred)

    np.random.seed(42)
    for i in range(n_augmentations - 1):
        aug_img = img_array.copy()

        if np.random.rand() > 0.5:
            aug_img = np.fliplr(aug_img)

        brightness = np.random.uniform(0.9, 1.1)
        aug_img = np.clip(aug_img * brightness, 0, 255)

        contrast = np.random.uniform(0.95, 1.05)
        mean = np.mean(aug_img)
        aug_img = np.clip((aug_img - mean) * contrast + mean, 0, 255)

        pred_aug = model.predict(np.expand_dims(aug_img, axis=0), verbose=0)[0]
        all_preds.append(pred_aug)

    avg_pred = np.mean(all_preds, axis=0)
    return avg_pred


def predict_image(image_bytes, use_tta=True):
    """预测陈皮年份"""
    # 预处理图像
    img_array = preprocess_image(image_bytes)

    # 预测
    if use_tta:
        pred_prob = predict_with_tta(img_array, n_augmentations=10)
    else:
        pred_prob = model.predict(np.expand_dims(img_array, axis=0), verbose=0)[0]

    pred_class_idx = int(np.argmax(pred_prob))
    pred_year = idx_to_year.get(pred_class_idx, pred_class_idx + 1)
    confidence = float(pred_prob[pred_class_idx])

    # 获取Top3预测结果
    top3_idx = np.argsort(pred_prob)[-3:][::-1]
    top3_predictions = []
    for idx in top3_idx:
        year = idx_to_year.get(idx, idx + 1)
        top3_predictions.append({
            "year": year,
            "probability": float(pred_prob[idx])
        })

    # 计算预测不确定性（熵）
    entropy = -np.sum(pred_prob * np.log(pred_prob + 1e-10))
    max_entropy = np.log(num_classes)
    uncertainty = float(entropy / max_entropy)

    return {
        "predicted_year": pred_year,
        "confidence": confidence,
        "uncertainty": uncertainty,
        "top3_predictions": top3_predictions,
        "all_probabilities": {str(idx_to_year.get(i, i + 1)): float(pred_prob[i]) for i in range(num_classes)}
    }


def predict_origin(image_bytes, use_tta=True):
    """预测陈皮产地是否为新会"""
    if origin_model is None:
        raise RuntimeError("产地识别模型未加载")

    img = Image.open(io.BytesIO(image_bytes))
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize(IMG_SIZE, Image.Resampling.LANCZOS)
    img_array = img_to_array(img)
    img_preprocessed = preprocess_input(img_array)

    if use_tta:
        all_preds = []
        all_preds.append(origin_model.predict(np.expand_dims(img_preprocessed, axis=0), verbose=0)[0])

        np.random.seed(42)
        for _ in range(9):
            aug_img = img_array.copy()
            if np.random.rand() > 0.5:
                aug_img = np.fliplr(aug_img)
            brightness = np.random.uniform(0.9, 1.1)
            aug_img = np.clip(aug_img * brightness, 0, 255)
            contrast = np.random.uniform(0.95, 1.05)
            mean_val = np.mean(aug_img)
            aug_img = np.clip((aug_img - mean_val) * contrast + mean_val, 0, 255)
            aug_img = preprocess_input(aug_img)
            pred = origin_model.predict(np.expand_dims(aug_img, axis=0), verbose=0)[0]
            all_preds.append(pred)

        pred_prob = np.mean(all_preds, axis=0)
    else:
        pred_prob = origin_model.predict(np.expand_dims(img_preprocessed, axis=0), verbose=0)[0]

    # sigmoid输出，>0.5表示新会
    is_xinhui_prob = float(pred_prob[0])
    is_xinhui = is_xinhui_prob > 0.5
    confidence = is_xinhui_prob if is_xinhui else (1.0 - is_xinhui_prob)

    return {
        "is_xinhui": is_xinhui,
        "origin_label": "新会陈皮" if is_xinhui else "普通陈皮",
        "confidence": round(confidence, 4),
        "xinhui_probability": round(is_xinhui_prob, 4),
        "other_probability": round(1.0 - is_xinhui_prob, 4)
    }


@app.route('/')
def index():
    """根路径"""
    return jsonify({
        "message": "陈皮年份预测API（优化版）",
        "version": "2.0.0",
        "available_years": available_years,
        "endpoints": {
            "/predict": "POST - 上传图片进行年份预测（支持TTA）",
            "/predict_fast": "POST - 上传图片快速年份预测（无TTA）",
            "/predict_origin": "POST - 上传图片进行产地识别（新会/普通）",
            "/predict_origin_fast": "POST - 上传图片快速产地识别（无TTA）",
            "/health": "GET - 健康检查"
        }
    })


@app.route('/health', methods=['GET'])
def health():
    """健康检查"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "origin_model_loaded": origin_model is not None,
        "available_years": available_years,
        "num_classes": num_classes
    })


@app.route('/predict', methods=['POST'])
def predict():
    """预测接口（使用TTA）"""
    return _do_predict(use_tta=True)


@app.route('/predict_fast', methods=['POST'])
def predict_fast():
    """快速预测接口（不使用TTA）"""
    return _do_predict(use_tta=False)


@app.route('/predict_origin', methods=['POST'])
def predict_origin_route():
    """产地识别接口（使用TTA）"""
    return _do_predict_origin(use_tta=True)


@app.route('/predict_origin_fast', methods=['POST'])
def predict_origin_fast_route():
    """快速产地识别接口（不使用TTA）"""
    return _do_predict_origin(use_tta=False)


def _do_predict_origin(use_tta=True):
    """执行产地预测"""
    try:
        if 'image' not in request.files:
            return jsonify({
                "error": "未找到图片文件",
                "code": 400
            }), 400

        file = request.files['image']

        if file.filename == '':
            return jsonify({
                "error": "未选择文件",
                "code": 400
            }), 400

        allowed_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in allowed_extensions:
            return jsonify({
                "error": f"不支持的文件类型，请上传 {', '.join(allowed_extensions)} 格式的图片",
                "code": 400
            }), 400

        image_bytes = file.read()

        if len(image_bytes) > 20 * 1024 * 1024:
            return jsonify({
                "error": "图片文件过大，请上传小于20MB的图片",
                "code": 400
            }), 400

        result = predict_origin(image_bytes, use_tta=use_tta)

        return jsonify({
            "code": 200,
            "message": "产地识别成功",
            "data": result
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            "error": f"产地识别失败: {str(e)}",
            "code": 500
        }), 500


def _do_predict(use_tta=True):
    """执行预测"""
    try:
        # 检查是否有文件上传
        if 'image' not in request.files:
            return jsonify({
                "error": "未找到图片文件",
                "code": 400
            }), 400

        file = request.files['image']

        # 检查文件名
        if file.filename == '':
            return jsonify({
                "error": "未选择文件",
                "code": 400
            }), 400

        # 检查文件类型
        allowed_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in allowed_extensions:
            return jsonify({
                "error": f"不支持的文件类型，请上传 {', '.join(allowed_extensions)} 格式的图片",
                "code": 400
            }), 400

        # 读取图片字节流
        image_bytes = file.read()

        # 检查文件大小
        if len(image_bytes) > 20 * 1024 * 1024:  # 20MB
            return jsonify({
                "error": "图片文件过大，请上传小于20MB的图片",
                "code": 400
            }), 400

        # 预测
        result = predict_image(image_bytes, use_tta=use_tta)

        # 返回结果
        return jsonify({
            "code": 200,
            "message": "预测成功",
            "data": result
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            "error": f"预测失败: {str(e)}",
            "code": 500
        }), 500


@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "error": "接口不存在",
        "code": 404
    }), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        "error": "服务器内部错误",
        "code": 500
    }), 500


if __name__ == '__main__':
    # 启动时加载配置和模型
    load_config()
    load_model_global()
    load_origin_model()

    # 启动服务器
    print("=" * 60)
    print("陈皮年份预测服务器启动中...")
    print(f"模型路径: {MODEL_PATH}")
    print(f"产地识别模型路径: {origin_model_path}")
    print(f"可用年份: {available_years}")
    print("=" * 60)

    # 支持本地和外部访问
    app.run(host='0.0.0.0', port=5000, debug=False)
