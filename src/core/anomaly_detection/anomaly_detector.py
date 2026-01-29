"""
异常检测与趋势分析模块
实现多种异常检测算法和趋势分析功能
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from scipy import stats
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')


class AnomalyDetector:
    """异常检测器"""
    
    def __init__(self, contamination: float = 0.1):
        """
        初始化异常检测器
        
        Args:
            contamination: 异常样本比例
        """
        self.contamination = contamination
        self.isolation_forest = IsolationForest(contamination=contamination, random_state=42)
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def fit(self, data: pd.DataFrame):
        """
        训练异常检测模型
        
        Args:
            data: 训练数据
        """
        # 选择数值列
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) == 0:
            raise ValueError("没有找到数值列")
        
        # 标准化数据
        scaled_data = self.scaler.fit_transform(data[numeric_columns])
        
        # 训练隔离森林模型
        self.isolation_forest.fit(scaled_data)
        self.is_fitted = True
        
    def detect_anomalies(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        检测异常数据
        
        使用训练好的隔离森林模型检测输入数据中的异常样本。
        返回包含异常分数、异常标记和异常概率的结果DataFrame。
        
        Args:
            data: 待检测的数据DataFrame
            
        Returns:
            pd.DataFrame: 包含原始数据和异常检测结果的DataFrame
            - anomaly_score: 异常分数（decision function的输出）
            - is_anomaly: 布尔值，True表示异常
            - anomaly_probability: 异常概率（0-1范围，1表示最异常）
            
        Raises:
            ValueError: 当模型未训练时抛出异常
        """
        # 检查模型是否已训练
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        # 数据预处理：选择数值类型的列进行检测
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        # 数据标准化：使用训练时的标准化参数对数据进行标准化
        scaled_data = self.scaler.transform(data[numeric_columns])
        
        # 异常检测：使用隔离森林模型进行异常检测
        anomaly_scores = self.isolation_forest.decision_function(scaled_data)  # 计算异常分数
        anomaly_labels = self.isolation_forest.predict(scaled_data)  # 预测异常标签（1或-1）
        
        # 创建结果DataFrame：保留原始数据并添加异常检测结果
        result = data.copy()
        result['anomaly_score'] = anomaly_scores  # 异常分数
        result['is_anomaly'] = (anomaly_labels == -1)  # 布尔值异常标记
        # 异常概率计算：将异常分数归一化为0-1的概率值
        result['anomaly_probability'] = 1 - (anomaly_scores - anomaly_scores.min()) / (anomaly_scores.max() - anomaly_scores.min())
        
        return result
    
    def detect_statistical_anomalies(self, data: pd.Series, method: str = 'zscore', threshold: float = 3.0) -> pd.Series:
        """
        使用统计方法检测异常
        
        基于统计学的异常检测方法，适用于一维时序数据。支持三种检测方法：
        Z-score方法、IQR方法和修正Z-score方法。这些方法基于数据的统计分布特性
        来识别偏离正常范围的异常值。
        
        Args:
            data: 输入的时序数据Series
            method: 检测方法，可选值：
                - 'zscore': 标准分数方法，基于均值和标准差
                - 'iqr': 四分位距方法，基于四分位数
                - 'modified_zscore': 修正标准分数方法，基于中位数和中位数绝对偏差
            threshold: 异常检测阈值，默认3.0
            
        Returns:
            pd.Series: 异常标记序列，True表示异常，False表示正常
            
        Raises:
            ValueError: 当检测方法不支持时抛出异常
        """
        if method == 'zscore':
            # Z-score方法：计算标准分数，超过阈值的为异常
            # Z-score = (x - μ) / σ，其中μ为均值，σ为标准差
            z_scores = np.abs(stats.zscore(data.dropna()))  # 计算绝对Z-score
            anomalies = z_scores > threshold  # 超过阈值的为异常
            
        elif method == 'iqr':
            # IQR方法：基于四分位距的异常检测
            # 异常定义为：x < Q1 - 1.5*IQR 或 x > Q3 + 1.5*IQR
            Q1 = data.quantile(0.25)  # 第一四分位数
            Q3 = data.quantile(0.75)  # 第三四分位数
            IQR = Q3 - Q1  # 四分位距
            lower_bound = Q1 - 1.5 * IQR  # 下异常边界
            upper_bound = Q3 + 1.5 * IQR  # 上异常边界
            anomalies = (data < lower_bound) | (data > upper_bound)  # 超出边界的为异常
            
        elif method == 'modified_zscore':
            # 修正Z-score方法：使用中位数和中位数绝对偏差(MAD)
            # 对异常值更加鲁棒，适合有异常值的数据
            median = data.median()  # 中位数
            mad = np.median(np.abs(data - median))  # 中位数绝对偏差
            # 修正Z-score = 0.6745 * (x - median) / MAD
            modified_z_scores = 0.6745 * (data - median) / mad
            anomalies = np.abs(modified_z_scores) > threshold  # 超过阈值的为异常
            
        else:
            raise ValueError(f"不支持的检测方法: {method}")
        
        # 结果处理：确保返回pandas Series并处理NaN值
        if hasattr(anomalies, 'fillna'):
            # 如果已经是pandas Series，直接填充NaN为False
            return anomalies.fillna(False)
        else:
            # 如果是numpy数组，转换为pandas Series并填充NaN
            return pd.Series(anomalies, index=data.index).fillna(False)
    
    def detect_clustering_anomalies(self, data: pd.DataFrame, eps: float = 0.5, min_samples: int = 5) -> pd.DataFrame:
        """
        使用聚类方法检测异常
        
        Args:
            data: 数据
            eps: DBSCAN的eps参数
            min_samples: DBSCAN的min_samples参数
            
        Returns:
            包含聚类标签和异常标记的数据
        """
        # 标准化数据
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        scaled_data = StandardScaler().fit_transform(data[numeric_columns])
        
        # DBSCAN聚类
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        cluster_labels = dbscan.fit_predict(scaled_data)
        
        # 创建结果
        result = data.copy()
        result['cluster_label'] = cluster_labels
        result['is_anomaly'] = (cluster_labels == -1)  # -1表示噪声点（异常）
        
        return result


class TrendAnalyzer:
    """趋势分析器"""
    
    def __init__(self):
        self.trend_models = {}
        
    def analyze_trend(self, data: pd.Series, window_size: int = 30) -> Dict[str, Any]:
        """
        分析时序数据的趋势
        
        Args:
            data: 时序数据
            window_size: 滑动窗口大小
            
        Returns:
            趋势分析结果
        """
        if len(data) < window_size:
            window_size = len(data) // 2
            if window_size < 2:
                return {'trend': 'insufficient_data', 'strength': 0.0}
        
        # 线性趋势分析
        x = np.arange(len(data))
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, data.values)
        
        # 趋势强度计算
        trend_strength = abs(r_value)
        
        # 趋势方向
        if abs(slope) < std_err:
            trend_direction = 'stable'
        elif slope > 0:
            trend_direction = 'increasing'
        else:
            trend_direction = 'decreasing'
        
        # 移动平均趋势
        moving_avg = data.rolling(window=window_size, min_periods=1).mean()
        ma_trend = self._analyze_moving_average_trend(moving_avg)
        
        # 季节性检测
        seasonal_pattern = self._detect_seasonality(data, window_size)
        
        return {
            'trend_direction': trend_direction,
            'trend_strength': trend_strength,
            'slope': slope,
            'r_squared': r_value ** 2,
            'p_value': p_value,
            'moving_average_trend': ma_trend,
            'seasonal_pattern': seasonal_pattern,
            'confidence_level': 1 - p_value if p_value < 1 else 0
        }
    
    def _analyze_moving_average_trend(self, moving_avg: pd.Series) -> Dict[str, Any]:
        """分析移动平均趋势"""
        if len(moving_avg) < 2:
            return {'direction': 'insufficient_data', 'volatility': 0.0}
        
        # 计算移动平均的变化率
        diff = moving_avg.diff().dropna()
        
        # 趋势方向
        if diff.mean() > diff.std():
            direction = 'increasing'
        elif diff.mean() < -diff.std():
            direction = 'decreasing'
        else:
            direction = 'stable'
        
        # 波动性
        volatility = diff.std()
        
        return {
            'direction': direction,
            'volatility': volatility,
            'mean_change': diff.mean(),
            'change_std': diff.std()
        }
    
    def _detect_seasonality(self, data: pd.Series, window_size: int) -> Dict[str, Any]:
        """检测季节性模式"""
        if len(data) < window_size * 2:
            return {'has_seasonality': False, 'period': None, 'strength': 0.0}
        
        # 简化的季节性检测
        # 计算不同周期的自相关
        periods = [window_size // 4, window_size // 2, window_size, window_size * 2]
        periods = [p for p in periods if p >= 2 and p < len(data) // 2]
        
        max_autocorr = 0
        best_period = None
        
        for period in periods:
            autocorr = data.autocorr(lag=period)
            if not pd.isna(autocorr) and abs(autocorr) > max_autocorr:
                max_autocorr = abs(autocorr)
                best_period = period
        
        return {
            'has_seasonality': max_autocorr > 0.3,
            'period': best_period,
            'strength': max_autocorr
        }
    
    def predict_future_trend(self, data: pd.Series, steps: int = 10) -> Dict[str, Any]:
        """
        预测未来趋势
        
        Args:
            data: 历史数据
            steps: 预测步数
            
        Returns:
            预测结果
        """
        if len(data) < 10:
            return {'predictions': [], 'confidence': 0.0, 'method': 'insufficient_data'}
        
        # 线性趋势预测
        x = np.arange(len(data))
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, data.values)
        
        # 生成未来预测
        future_x = np.arange(len(data), len(data) + steps)
        linear_predictions = slope * future_x + intercept
        
        # 考虑不确定性
        prediction_std = std_err * np.sqrt(1 + 1/len(data) + (future_x - x.mean())**2 / np.sum((x - x.mean())**2))
        
        # 置信区间
        confidence_interval = 1.96 * prediction_std  # 95%置信区间
        
        return {
            'predictions': linear_predictions.tolist(),
            'confidence_interval': confidence_interval.tolist(),
            'confidence': r_value ** 2,
            'trend_slope': slope,
            'method': 'linear_regression'
        }


class EquipmentHealthAnalyzer:
    """设备健康度分析器"""
    
    def __init__(self):
        self.health_thresholds = {}
        self.degradation_models = {}
        
    def calculate_health_score(self, features: Dict[str, float], device_type: str = 'general') -> Dict[str, Any]:
        """
        计算设备健康度分数
        
        Args:
            features: 设备特征
            device_type: 设备类型
            
        Returns:
            健康度分析结果
        """
        # 定义健康度权重
        weights = {
            'temperature': 0.25,
            'vibration': 0.20,
            'current': 0.20,
            'pressure': 0.15,
            'efficiency': 0.10,
            'noise': 0.10
        }
        
        # 计算各项健康度分数
        health_scores = {}
        overall_score = 0.0
        
        for metric, weight in weights.items():
            if metric in features:
                score = self._calculate_metric_health_score(features[metric], metric)
                health_scores[metric] = score
                overall_score += score * weight
            else:
                # 使用替代特征
                alternative_metrics = self._get_alternative_metrics(metric, features)
                if alternative_metrics:
                    score = np.mean([self._calculate_metric_health_score(val, metric) for val in alternative_metrics])
                    health_scores[metric] = score
                    overall_score += score * weight
        
        # 健康度等级
        if overall_score >= 0.9:
            health_level = 'excellent'
        elif overall_score >= 0.8:
            health_level = 'good'
        elif overall_score >= 0.6:
            health_level = 'fair'
        elif overall_score >= 0.4:
            health_level = 'poor'
        else:
            health_level = 'critical'
        
        return {
            'overall_score': overall_score,
            'health_level': health_level,
            'metric_scores': health_scores,
            'recommendations': self._generate_health_recommendations(overall_score, health_scores)
        }
    
    def _calculate_metric_health_score(self, value: float, metric: str) -> float:
        """计算单个指标的健康度分数"""
        # 定义各指标的正常范围（这里使用示例值）
        normal_ranges = {
            'temperature': (20, 80),  # 摄氏度
            'vibration': (0, 5),      # mm/s
            'current': (0, 100),      # A
            'pressure': (0, 10),      # bar
            'efficiency': (70, 100),  # %
            'noise': (40, 80)         # dB
        }
        
        if metric not in normal_ranges:
            # 使用统计方法计算
            return min(1.0, max(0.0, 1 - abs(value - 50) / 50))
        
        min_val, max_val = normal_ranges[metric]
        
        # 计算健康度分数
        if min_val <= value <= max_val:
            # 在正常范围内，计算相对健康度
            center = (min_val + max_val) / 2
            deviation = abs(value - center) / (max_val - center)
            return max(0.5, 1 - deviation * 0.5)
        else:
            # 超出正常范围
            if value < min_val:
                deviation = (min_val - value) / min_val
            else:
                deviation = (value - max_val) / max_val
            
            return max(0.0, 0.5 - deviation)
    
    def _get_alternative_metrics(self, metric: str, features: Dict[str, float]) -> List[float]:
        """获取替代指标"""
        alternatives = {
            'temperature': ['mean', 'max'],
            'vibration': ['std', 'rms'],
            'current': ['mean', 'energy'],
            'pressure': ['mean', 'range'],
            'efficiency': ['rms', 'energy'],
            'noise': ['std', 'spectral_centroid']
        }
        
        if metric in alternatives:
            return [features.get(alt, 0) for alt in alternatives[metric] if alt in features]
        return []
    
    def _generate_health_recommendations(self, overall_score: float, metric_scores: Dict[str, float]) -> List[str]:
        """生成健康度建议"""
        recommendations = []
        
        if overall_score < 0.4:
            recommendations.append("设备状态严重，建议立即停机检修")
        elif overall_score < 0.6:
            recommendations.append("设备状态较差，建议尽快安排维护")
        elif overall_score < 0.8:
            recommendations.append("设备状态一般，建议增加监控频率")
        
        # 基于具体指标的建议
        for metric, score in metric_scores.items():
            if score < 0.3:
                recommendations.append(f"{metric}指标异常，需要重点关注")
        
        return recommendations
    
    def predict_remaining_useful_life(self, historical_data: pd.DataFrame, current_features: Dict[str, float]) -> Dict[str, Any]:
        """
        预测剩余使用寿命
        
        Args:
            historical_data: 历史数据
            current_features: 当前特征
            
        Returns:
            RUL预测结果
        """
        if len(historical_data) < 10:
            return {'rul_days': None, 'confidence': 0.0, 'method': 'insufficient_data'}
        
        # 简化的RUL预测方法
        # 基于趋势分析和健康度评分
        
        # 计算历史健康度趋势
        health_scores = []
        for idx, row in historical_data.iterrows():
            features = row.to_dict()
            health_result = self.calculate_health_score(features)
            health_scores.append(health_result['overall_score'])
        
        health_series = pd.Series(health_scores)
        
        # 趋势分析
        x = np.arange(len(health_series))
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, health_series.values)
        
        # 预测RUL
        current_health = self.calculate_health_score(current_features)['overall_score']
        critical_threshold = 0.3  # 临界健康度阈值
        
        if slope >= 0:
            # 健康度在改善或稳定
            rul_days = 365  # 假设1年
            confidence = 0.7
        else:
            # 健康度在下降
            if current_health <= critical_threshold:
                rul_days = 7  # 1周内需要维护
                confidence = 0.9
            else:
                # 计算到达临界阈值的时间
                days_to_critical = (current_health - critical_threshold) / abs(slope) * len(health_series) / 30  # 假设30天数据
                rul_days = max(7, min(365, days_to_critical))
                confidence = min(0.8, r_value ** 2)
        
        return {
            'rul_days': int(rul_days),
            'confidence': confidence,
            'method': 'trend_based',
            'current_health': current_health,
            'trend_slope': slope,
            'critical_threshold': critical_threshold
        }
