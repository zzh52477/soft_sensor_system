from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import io
import traceback
import threading
import time
from core.preprocessor import DataEngine
from core.model_engine import ModelEngine

app = Flask(__name__)
CORS(app)

# 初始化引擎
data_engine = DataEngine()
model_engine = ModelEngine()

# 状态追踪
training_status = {
    "status": "idle", # 正在进行 (training), 完成 (finished), 错误 (error)
    "progress": 0,
    "current_step": "",
    "result": None,
    "error": None
}

UPLOAD_FOLDER = 'uploads'
MODEL_FOLDER = 'models'
for folder in [UPLOAD_FOLDER, MODEL_FOLDER]:
    if not os.path.exists(folder):
        os.makedirs(folder)


# ==================== 数据预处理相关API ====================

@app.route('/upload', methods=['POST'])
def upload():
    """上传数据文件"""
    file = request.files.get('file')
    if not file:
        return jsonify({"error": "未接收到文件"}), 400

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    try:
        data_engine.__init__()
        model_engine.__init__()  # 重置模型引擎
        data_engine.load_file(file_path)
        return jsonify({
            "columns": data_engine.get_column_names(),
            "total": len(data_engine.df_raw)
        })
    except Exception as e:
        return jsonify({"error": f"读取失败: {str(e)}"}), 500


@app.route('/process', methods=['POST'])
def process():
    """执行数据预处理"""
    params = request.json
    target_col = params.get('target')
    cfg = params.get('config')

    try:
        if cfg.get('feature_extraction'):
            data_engine.extract_features()

        df_result = data_engine.execute_preprocess(target_column=target_col, config=cfg)

        # 限制返回的数据量，避免前端卡顿
        plot_processed = df_result.select_dtypes(include=['number']).head(10000).to_dict(orient='records')

        return jsonify({
            "status": "success",
            "total": len(df_result),
            "columns": df_result.columns.tolist(),
            "plotData": plot_processed
        })
    except Exception as e:
        error_msg = traceback.format_exc()
        print(error_msg)
        return jsonify({"error": str(e), "detail": error_msg}), 500


@app.route('/get_page', methods=['GET'])
def get_page():
    """分页获取数据"""
    page = int(request.args.get('page', 1))
    size = int(request.args.get('size', 100))

    df = data_engine.df_processed if data_engine.df_processed is not None else data_engine.df_raw
    if df is None:
        return jsonify({"data": [], "total": 0})

    start = (page - 1) * size
    return jsonify({
        "data": df.iloc[start: start + size].to_dict(orient='records'),
        "total": len(df)
    })


@app.route('/download', methods=['GET'])
def download():
    """下载预处理后的数据"""
    if data_engine.df_processed is not None:
        output = io.BytesIO()
        data_engine.df_processed.to_csv(output, index=False, encoding='utf-8-sig')
        output.seek(0)
        return send_file(output, mimetype="text/csv", as_attachment=True,
                         download_name="processed_data.csv")
    return jsonify({"error": "无处理数据"}), 400


# ==================== 模型训练与预测API ====================

@app.route('/models/available', methods=['GET'])
def get_available_models():
    """获取可用的模型列表"""
    return jsonify({
        "models": model_engine.get_available_models()
    })


@app.route('/models/params/<model_type>', methods=['GET'])
def get_model_params(model_type):
    """获取模型的默认参数和参数范围"""
    return jsonify({
        "default_params": model_engine.get_model_default_params(model_type),
        "param_grid": model_engine.get_param_grid(model_type)
    })


@app.route('/models/prepare', methods=['POST'])
def prepare_training_data():
    """准备训练数据"""
    try:
        params = request.json
        target_column = params.get('target')
        test_size = params.get('test_size', 0.2)
        random_state = params.get('random_state', 42)

        if data_engine.df_processed is None:
            return jsonify({"error": "请先进行数据预处理"}), 400

        info = model_engine.prepare_data(
            data_engine.df_processed,
            target_column,
            test_size,
            random_state
        )

        return jsonify({
            "status": "success",
            "info": info
        })
    except Exception as e:
        error_msg = traceback.format_exc()
        print(error_msg)
        return jsonify({"error": str(e), "detail": error_msg}), 500


@app.route('/models/train', methods=['POST'])
def train_model():
    """训练模型，异步执行"""
    global training_status
    if training_status["status"] == "training":
        return jsonify({"error": "已有训练任务在进行中"}), 400

    params = request.json
    model_name = params.get('model_name')
    model_type = params.get('model_type')
    model_params = params.get('params', None)
    auto_tune = params.get('auto_tune', False)
    cv_folds = params.get('cv_folds', 5)
    use_gpu = params.get('use_gpu', False)

    # 重置状态
    training_status = {
        "status": "training",
        "progress": 0,
        "current_step": "正在启动训练...",
        "result": None,
        "error": None
    }

    def train_task():
        try:
            def on_progress(p, s):
                training_status["progress"] = p
                training_status["current_step"] = s

            res = model_engine.train_model(
                model_name,
                model_type,
                model_params,
                auto_tune,
                cv_folds,
                use_gpu,
                progress_callback=on_progress
            )
            training_status["status"] = "finished"
            training_status["progress"] = 100
            training_status["current_step"] = "训练完成"
            training_status["result"] = res
        except Exception as e:
            training_status["status"] = "error"
            training_status["error"] = str(e)
            training_status["current_step"] = "训练出错"
            traceback.print_exc()

    thread = threading.Thread(target=train_task)
    thread.start()

    return jsonify({"status": "started", "message": "训练已开始"})


@app.route('/models/training_status', methods=['GET'])
def get_training_status():
    """获取训练状态进度"""
    return jsonify(training_status)


@app.route('/models/predict', methods=['POST'])
def predict():
    """使用模型进行预测"""
    try:
        params = request.json
        model_name = params.get('model_name')

        # 使用测试集进行预测演示
        if model_engine.X_test is None:
            return jsonify({"error": "请先准备训练数据"}), 400

        predictions = model_engine.predict(model_name, model_engine.X_test)

        return jsonify({
            "status": "success",
            "predictions": predictions.tolist(),
            "true_values": model_engine.y_test.tolist()
        })
    except Exception as e:
        error_msg = traceback.format_exc()
        print(error_msg)
        return jsonify({"error": str(e), "detail": error_msg}), 500


@app.route('/models/compare', methods=['GET'])
def compare_models():
    """对比所有训练的模型"""
    try:
        comparison = model_engine.compare_models()
        return jsonify({
            "status": "success",
            "comparison": comparison
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/models/plot/<model_name>', methods=['GET'])
def get_prediction_plot(model_name):
    """获取模型预测对比图数据"""
    try:
        plot_data = model_engine.get_prediction_plot_data(model_name)
        if plot_data is None:
            return jsonify({"error": f"模型 {model_name} 不存在"}), 404

        return jsonify({
            "status": "success",
            "data": plot_data
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/models/importance/<model_name>', methods=['GET'])
def get_feature_importance(model_name):
    """获取特征重要性"""
    try:
        if model_name not in model_engine.feature_importance:
            return jsonify({"error": f"模型 {model_name} 无特征重要性信息"}), 404

        return jsonify({
            "status": "success",
            "importance": model_engine.feature_importance[model_name]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/models/save/<model_name>', methods=['GET'])
def save_model(model_name):
    """保存模型"""
    try:
        filepath = os.path.join(MODEL_FOLDER, f"{model_name}.pkl")
        model_engine.save_model(model_name, filepath)

        return jsonify({
            "status": "success",
            "message": f"模型已保存到 {filepath}"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/models/list', methods=['GET'])
def list_trained_models():
    """列出所有已训练的模型"""
    try:
        models_info = []
        for name, config in model_engine.model_configs.items():
            models_info.append({
                'name': name,
                'type': config['type'],
                'test_r2': config['metrics']['test']['r2'],
                'test_rmse': config['metrics']['test']['rmse']
            })

        return jsonify({
            "status": "success",
            "models": models_info
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)














