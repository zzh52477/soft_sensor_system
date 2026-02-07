import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
import warnings

warnings.filterwarnings('ignore')

# GPU支持检测
try:
    import xgboost as xgb

    HAS_XGB = True
    print("✅ XGBoost已安装，支持GPU加速")
except:
    HAS_XGB = False
    print("❌ XGBoost未安装，无法使用GPU加速")


class ModelEngine:
    """模型训练引擎 - 支持GPU加速"""

    def __init__(self):
        self.models = {}
        self.model_configs = {}
        self.train_history = {}
        self.feature_importance = {}
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None

    def get_available_models(self):
        """获取可用模型列表"""
        models = {
            'linear': '线性回归',
            'ridge': '岭回归',
            'lasso': 'Lasso回归',
            'elasticnet': '弹性网络',
            'decision_tree': '决策树',
            'random_forest': '随机森林',
            'gbdt': '梯度提升树',
            'svr': '支持向量回归',
            'knn': 'K近邻回归',
            'mlp': '神经网络'
        }
        if HAS_XGB:
            models['xgboost'] = 'XGBoost (GPU加速)'
        return models

    def get_model_default_params(self, model_type):
        """获取默认参数"""
        params = {
            'linear': {},
            'ridge': {'alpha': 1.0},
            'lasso': {'alpha': 1.0},
            'elasticnet': {'alpha': 1.0, 'l1_ratio': 0.5},
            'decision_tree': {'max_depth': 10, 'min_samples_split': 5},
            'random_forest': {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 5,
                'random_state': 42,
                'n_jobs': -1
            },
            'gbdt': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 5,
                'random_state': 42
            },
            'xgboost': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 5,
                'random_state': 42,
                'tree_method': 'hist',
                'n_jobs': -1
            },
            'svr': {'C': 1.0, 'kernel': 'rbf'},
            'knn': {'n_neighbors': 5, 'n_jobs': -1},
            'mlp': {
                'hidden_layer_sizes': (100, 50),
                'max_iter': 500,
                'random_state': 42
            }
        }
        return params.get(model_type, {})

    def get_param_grid(self, model_type):
        """网格搜索参数"""
        grids = {
            'ridge': {'alpha': [0.1, 1.0, 10.0]},
            'lasso': {'alpha': [0.1, 1.0, 10.0]},
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15]
            },
            'gbdt': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            },
            'xgboost': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
        }
        return grids.get(model_type, {})

    def prepare_data(self, df, target_column, test_size=0.2, random_state=42):
        """准备训练数据"""
        feature_cols = [c for c in df.columns if c not in [target_column, 'Batch_ID']]
        X = df[feature_cols].values
        y = df[target_column].values

        self.feature_names = feature_cols
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        return {
            'train_size': len(self.X_train),
            'test_size': len(self.X_test),
            'n_features': len(feature_cols)
        }

    def create_model(self, model_type, params=None, use_gpu=False):
        """创建模型 - 支持GPU"""
        if params is None:
            params = self.get_model_default_params(model_type)
        else:
            params = params.copy()

        # GPU加速配置
        if use_gpu and model_type == 'xgboost' and HAS_XGB:
            params['tree_method'] = 'gpu_hist'
            params['gpu_id'] = 0
            print("✅ XGBoost启用GPU加速")

        models_map = {
            'linear': LinearRegression,
            'ridge': Ridge,
            'lasso': Lasso,
            'elasticnet': ElasticNet,
            'decision_tree': DecisionTreeRegressor,
            'random_forest': RandomForestRegressor,
            'gbdt': GradientBoostingRegressor,
            'svr': SVR,
            'knn': KNeighborsRegressor,
            'mlp': MLPRegressor
        }

        if HAS_XGB:
            models_map['xgboost'] = xgb.XGBRegressor

        model_class = models_map.get(model_type)
        if not model_class:
            raise ValueError(f"不支持的模型: {model_type}")

        return model_class(**params)

    def train_model(self, model_name, model_type, params=None, auto_tune=False, cv_folds=5, use_gpu=False, progress_callback=None):
        """训练模型"""
        def report_progress(progress, step):
            if progress_callback:
                progress_callback(progress, step)

        if self.X_train is None:
            raise ValueError("请先准备训练数据")

        report_progress(5, "初始化训练配置...")
        print(f"开始训练: {model_name} ({model_type})")
        if use_gpu:
            print("🚀 尝试启用GPU...")

        # 创建并训练模型
        if auto_tune and self.get_param_grid(model_type):
            report_progress(10, f"开始自动调参 (GridSearch CV={cv_folds})...")
            base_model = self.create_model(model_type, {}, use_gpu)
            param_grid = self.get_param_grid(model_type)

            grid_search = GridSearchCV(
                base_model, param_grid,
                cv=cv_folds,
                scoring='neg_mean_squared_error',
                n_jobs=-1
            )
            grid_search.fit(self.X_train, self.y_train)

            model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            report_progress(60, f"调参完成，最佳参数: {best_params}")
        else:
            report_progress(20, "拟合模型中...")
            model = self.create_model(model_type, params, use_gpu)
            model.fit(self.X_train, self.y_train)
            best_params = params or self.get_model_default_params(model_type)
            report_progress(70, "模型拟合完成")

        # 预测
        report_progress(75, "执行预测评估...")
        y_train_pred = model.predict(self.X_train)
        y_test_pred = model.predict(self.X_test)

        # 评估指标
        report_progress(80, "计算性能指标...")
        metrics = {
            'train': {
                'mse': float(mean_squared_error(self.y_train, y_train_pred)),
                'rmse': float(np.sqrt(mean_squared_error(self.y_train, y_train_pred))),
                'mae': float(mean_absolute_error(self.y_train, y_train_pred)),
                'r2': float(r2_score(self.y_train, y_train_pred))
            },
            'test': {
                'mse': float(mean_squared_error(self.y_test, y_test_pred)),
                'rmse': float(np.sqrt(mean_squared_error(self.y_test, y_test_pred))),
                'mae': float(mean_absolute_error(self.y_test, y_test_pred)),
                'r2': float(r2_score(self.y_test, y_test_pred))
            }
        }

        # 交叉验证
        report_progress(85, f"执行交叉验证 (CV={cv_folds})...")
        cv_scores = cross_val_score(
            model, self.X_train, self.y_train,
            cv=cv_folds,
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )
        metrics['cv'] = {
            'mean_mse': float(-cv_scores.mean()),
            'std_mse': float(cv_scores.std())
        }

        # 保存
        report_progress(95, "保存训练历史...")
        self.models[model_name] = model
        self.model_configs[model_name] = {
            'type': model_type,
            'params': best_params,
            'metrics': metrics
        }

        # 特征重要性
        importance = self._extract_feature_importance(model, model_type)
        if importance:
            self.feature_importance[model_name] = importance

        # 训练历史
        self.train_history[model_name] = {
            'y_train_true': self.y_train.tolist(),
            'y_train_pred': y_train_pred.tolist(),
            'y_test_true': self.y_test.tolist(),
            'y_test_pred': y_test_pred.tolist()
        }

        print(f"✅ 训练完成！R²={metrics['test']['r2']:.4f}")

        return {
            'model_name': model_name,
            'model_type': model_type,
            'params': best_params,
            'metrics': metrics,
            'feature_importance': importance
        }

    def _extract_feature_importance(self, model, model_type):
        """提取特征重要性"""
        try:
            if model_type in ['random_forest', 'gbdt', 'decision_tree', 'xgboost']:
                importance = model.feature_importances_
                return [
                    {'feature': name, 'importance': float(imp)}
                    for name, imp in zip(self.feature_names, importance)
                ]
            elif model_type in ['linear', 'ridge', 'lasso', 'elasticnet']:
                coefficients = model.coef_
                return [
                    {'feature': name, 'coefficient': float(coef)}
                    for name, coef in zip(self.feature_names, coefficients)
                ]
        except:
            return None

    def predict(self, model_name, X):
        """预测"""
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 不存在")
        return self.models[model_name].predict(X)

    def compare_models(self):
        """对比模型"""
        comparison = []
        for name, config in self.model_configs.items():
            comparison.append({
                'model_name': name,
                'model_type': config['type'],
                'train_r2': config['metrics']['train']['r2'],
                'test_r2': config['metrics']['test']['r2'],
                'train_rmse': config['metrics']['train']['rmse'],
                'test_rmse': config['metrics']['test']['rmse'],
                'cv_mse': config['metrics']['cv']['mean_mse']
            })
        comparison.sort(key=lambda x: x['test_r2'], reverse=True)
        return comparison

    def get_prediction_plot_data(self, model_name):
        """获取预测图数据"""
        if model_name not in self.train_history:
            return None
        history = self.train_history[model_name]
        return {
            'train': {
                'true': history['y_train_true'],
                'pred': history['y_train_pred']
            },
            'test': {
                'true': history['y_test_true'],
                'pred': history['y_test_pred']
            }
        }

    def save_model(self, model_name, filepath):
        """保存模型"""
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 不存在")
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.models[model_name],
                'config': self.model_configs[model_name],
                'feature_names': self.feature_names
            }, f)

    def load_model(self, model_name, filepath):
        """加载模型"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.models[model_name] = data['model']
        self.model_configs[model_name] = data['config']
        self.feature_names = data['feature_names']














