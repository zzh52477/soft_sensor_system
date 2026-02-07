import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler
from sklearn.ensemble import IsolationForest


class DataEngine:
    def __init__(self):
        self.df_raw = None  # 存储上传的原始表
        self.df_processed = None  # 存储预处理完的表
        self.target_col = None  # 目标列名
        self.scaler = None  # 存储 Sklearn 归一化模型
        self.detected_separator = None  # 自动检测到的分隔符

    def load_file(self, filepath):
        if filepath.endswith('.csv'):
            self.df_raw = pd.read_csv(filepath)
        else:
            self.df_raw = pd.read_excel(filepath)
        self.df_raw.columns = self.df_raw.columns.str.strip()
        return self.df_raw

    def get_column_names(self):
        return list(self.df_raw.columns) if self.df_raw is not None else []

    def _detect_separator(self, sample_str):
        """
        自动检测时序数据的分隔符
        支持: 冒号(:), 分号(;), 逗号(,), 竖线(|), 制表符(\t), 空格
        """
        sample_str = str(sample_str).strip()

        # 定义候选分隔符及其优先级
        separators = [':', ';', ',', '|', '\t', ' ']

        for sep in separators:
            if sep in sample_str:
                # 尝试分割并验证是否能解析为数字
                parts = sample_str.split(sep)
                # 过滤空字符串
                parts = [p.strip() for p in parts if p.strip()]

                # 至少要有2个元素，且大部分能转换为数字
                if len(parts) >= 2:
                    numeric_count = sum(1 for p in parts if self._is_float(p))
                    # 如果超过80%的元素是数字，认为这是有效的分隔符
                    if numeric_count / len(parts) >= 0.8:
                        return sep

        return None

    def extract_features(self):
        if self.df_raw is None: return
        df = self.df_raw.copy()
        for col in df.columns:
            if df[col].dtype == 'object':
                sample = str(df[col].iloc[0])
                # 检测是否包含分隔符
                sep = self._detect_separator(sample)
                if sep is None and re.search(r'\d+', sample):
                    # 如果没有分隔符但包含数字，提取数字
                    df[col] = df[col].apply(
                        lambda x: re.search(r'\d+', str(x)).group() if re.search(r'\d+', str(x)) else 0)
                    df[col] = pd.to_numeric(df[col], errors='coerce')

        if 'Batch' in df.columns or 'ID' in df.columns:
            df = df.rename(columns={'Batch': 'Batch_ID', 'ID': 'Batch_ID'})
        self.df_raw = df
        return df

    def execute_preprocess(self, target_column, config):
        self.target_col = target_column
        df = self.df_raw.copy()
        impute_method = config.get('impute', 'none')
        outlier_method = config.get('outlier', 'none')
        scale_method = config.get('scale', 'none')

        has_label = self.target_col is not None and self.target_col in df.columns

        # 自动检测分隔符并展开时序数据
        test_cols = [c for c in df.columns if c != self.target_col and c != 'Batch_ID']

        # 检测第一列的分隔符
        separator = None
        if len(test_cols) > 0:
            sample = str(df[test_cols[0]].iloc[0])
            separator = self._detect_separator(sample)
            if separator:
                self.detected_separator = separator
                print(f"检测到时序数据分隔符: '{separator}'")

        if separator:
            # 时序数据展开逻辑
            all_series = []
            for index, row in df.iterrows():
                expanded = {}
                for col in df.columns:
                    if col == 'Batch_ID' or col == self.target_col:
                        continue

                    # 使用检测到的分隔符进行分割
                    vals = [float(v) for v in str(row[col]).split(separator) if v.strip() and self._is_float(v)]
                    expanded[col] = vals

                temp_df = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in expanded.items()]))

                # 缺失值填充
                if impute_method == 'mean':
                    temp_df = temp_df.fillna(temp_df.mean())
                elif impute_method == 'median':
                    temp_df = temp_df.fillna(temp_df.median())
                elif impute_method == 'interpolate':
                    temp_df = temp_df.interpolate().ffill().bfill()
                elif impute_method == 'spline':
                    temp_df = temp_df.interpolate(method='spline', order=3).ffill().bfill()

                if has_label:
                    temp_df[self.target_col] = row[self.target_col]
                temp_df['Batch_ID'] = index
                all_series.append(temp_df)
            df = pd.concat(all_series, ignore_index=True)
        else:
            # 非时序数据处理
            num_cols = df.select_dtypes(include=[np.number]).columns
            feats = [c for c in num_cols if c != self.target_col and c != 'Batch_ID']
            if impute_method == 'mean':
                df[feats] = df[feats].fillna(df[feats].mean())
            elif impute_method == 'median':
                df[feats] = df[feats].fillna(df[feats].median())
            elif impute_method == 'interpolate':
                df[feats] = df[feats].interpolate().ffill().bfill()

        # 异常值处理（替换而非删除，保持时序数据完整性）
        outlier_method = config.get('outlier_method', 'none')
        outlier_replace = config.get('outlier_replace', 'median')  # 替换策略：median/mean/interpolate
        features = [c for c in df.select_dtypes(include=[np.number]).columns if c not in [self.target_col, 'Batch_ID']]

        if features and outlier_method != 'none':
            if outlier_method == 'iso_forest':
                # 使用孤立森林检测异常值
                iso = IsolationForest(contamination=0.05, random_state=42)
                mask = df[features].notnull().all(axis=1)
                if mask.any():
                    preds = iso.fit_predict(df.loc[mask, features])
                    outlier_indices = df.loc[mask][preds == -1].index

                    # 替换异常值而非删除
                    for col in features:
                        if outlier_replace == 'median':
                            replace_value = df[col].median()
                        elif outlier_replace == 'mean':
                            replace_value = df[col].mean()
                        elif outlier_replace == 'interpolate':
                            # 使用插值替换
                            df.loc[outlier_indices, col] = np.nan
                            df[col] = df[col].interpolate(method='linear').ffill().bfill()
                            continue

                        df.loc[outlier_indices, col] = replace_value

            elif outlier_method == 'sigma':
                # 3σ准则检测异常值
                for col in features:
                    mean = df[col].mean()
                    std = df[col].std()
                    if std > 0:
                        # 标记异常值
                        outlier_mask = (df[col] < mean - 3 * std) | (df[col] > mean + 3 * std)

                        # 替换异常值
                        if outlier_replace == 'median':
                            df.loc[outlier_mask, col] = df[col].median()
                        elif outlier_replace == 'mean':
                            df.loc[outlier_mask, col] = mean
                        elif outlier_replace == 'interpolate':
                            df.loc[outlier_mask, col] = np.nan
                            df[col] = df[col].interpolate(method='linear').ffill().bfill()

            elif outlier_method == 'box':
                # 箱线图法检测异常值
                for col in features:
                    q1 = df[col].quantile(0.25)
                    q3 = df[col].quantile(0.75)
                    iqr = q3 - q1
                    lower_bound = q1 - 1.5 * iqr
                    upper_bound = q3 + 1.5 * iqr

                    # 标记异常值
                    outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)

                    # 替换异常值
                    if outlier_replace == 'median':
                        df.loc[outlier_mask, col] = df[col].median()
                    elif outlier_replace == 'mean':
                        df.loc[outlier_mask, col] = df[col].mean()
                    elif outlier_replace == 'interpolate':
                        df.loc[outlier_mask, col] = np.nan
                        df[col] = df[col].interpolate(method='linear').ffill().bfill()

        # 数据归一化
        if features and scale_method != 'none':
            if scale_method == 'z-score':
                self.scaler = StandardScaler()
            elif scale_method == 'min-max':
                self.scaler = MinMaxScaler()
            elif scale_method == 'robust':
                self.scaler = RobustScaler()
            elif scale_method == 'max-abs':
                self.scaler = MaxAbsScaler()
            df[features] = self.scaler.fit_transform(df[features])

        self.df_processed = df
        return df

    def _is_float(self, val):
        """检查字符串是否可以转换为浮点数"""
        try:
            float(val)
            return True
        except:
            return False














