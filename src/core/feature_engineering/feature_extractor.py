"""
时序数据特征工程模块
实现多维特征提取和模式识别功能
"""

# 导入必要的数值计算和数据处理库
import numpy as np  # 数值计算基础库
import pandas as pd  # 数据处理和分析库
from scipy import stats  # 统计函数库
from scipy.fft import fft, fftfreq  # 快速傅里叶变换
from sklearn.preprocessing import StandardScaler  # 数据标准化
from typing import Dict, List, Tuple, Optional  # 类型提示
import warnings  # 警告控制
warnings.filterwarnings('ignore')  # 忽略警告信息

# 尝试导入进度条库，如果不存在则禁用进度显示
try:
    from tqdm import tqdm  # 进度条显示库
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False  # 如果tqdm不存在，则禁用进度条功能


class TimeSeriesFeatureExtractor:
    """
    时序数据特征提取器
    
    该类负责从时序数据中提取多维度的特征，包括统计特征、时域特征、频域特征和模式特征。
    支持滑动窗口特征提取和批量处理功能。
    """
    
    def __init__(self, window_size: int = 60):
        """
        初始化特征提取器
        
        Args:
            window_size: 滑动窗口大小（秒），用于滚动特征提取，默认60秒
        """
        self.window_size = window_size  # 存储滑动窗口大小
        self.scaler = StandardScaler()  # 初始化数据标准化器
        
    def extract_statistical_features(self, data: pd.Series) -> Dict[str, float]:
        """
        提取基础统计特征
        
        从时序数据中提取12个核心统计指标，用于描述数据的基本分布特性和集中趋势。
        这些特征能够快速反映数据的基本统计特性，是后续分析的基础。
        
        Args:
            data: 输入的时序数据Series
            
        Returns:
            Dict[str, float]: 包含12个统计特征的字典
        """
        features = {
            # 中心趋势指标
            'mean': data.mean(),  # 算术平均值
            'median': data.median(),  # 中位数，对异常值不敏感
            
            # 离散程度指标
            'std': data.std(),  # 标准差，衡量数据波动性
            'var': data.var(),  # 方差，标准差的平方
            'range': data.max() - data.min(),  # 极差，最大值与最小值的差
            'iqr': data.quantile(0.75) - data.quantile(0.25),  # 四分位距，衡量中间50%数据的离散程度
            
            # 分布形状指标
            'skewness': stats.skew(data.dropna()),  # 偏度，衡量分布的对称性
            'kurtosis': stats.kurtosis(data.dropna()),  # 峰度，衡量分布的尖锐程度
            
            # 极值指标
            'min': data.min(),  # 最小值
            'max': data.max(),  # 最大值
            
            # 分位数指标
            'q25': data.quantile(0.25),  # 第一四分位数（25%分位数）
            'q75': data.quantile(0.75),  # 第三四分位数（75%分位数）
            
            # 相对变异指标
            'cv': data.std() / data.mean() if data.mean() != 0 else 0,  # 变异系数，相对标准差
        }
        return features
    
    def extract_time_domain_features(self, data: pd.Series) -> Dict[str, float]:
        """
        提取时域特征
        
        从时序数据中提取时域上的动态变化特征，包括信号的能量特性、变化率特性
        和趋势特性。这些特征能够反映信号在时间维度上的动态行为。
        
        Args:
            data: 输入的时序数据Series
            
        Returns:
            Dict[str, float]: 包含时域特征的字典
        """
        # 计算一阶差分，用于分析数据的变化率
        diff1 = data.diff().dropna()  # 计算相邻数据点的差值
        
        features = {
            # 信号特性指标
            'zero_crossing_rate': self._zero_crossing_rate(data),  # 过零率，反映信号变化频率
            'peak_count': len(self._find_peaks(data)),  # 峰值数量，反映信号的振荡特性
            'rms': np.sqrt(np.mean(data**2)),  # 均方根值，反映信号的有效值
            'energy': np.sum(data**2),  # 总能量，反映信号的总强度
            
            # 变化率特性指标
            'mean_abs_diff': np.mean(np.abs(diff1)),  # 平均绝对变化率
            'std_abs_diff': np.std(np.abs(diff1)),  # 变化率的标准差，反映变化的一致性
        }
        
        # 添加趋势特征（需要至少2个数据点）
        if len(data) > 1:
            # 使用一阶多项式拟合计算趋势斜率
            features['trend_slope'] = np.polyfit(range(len(data)), data, 1)[0]
            # 计算趋势的相关系数平方（R²），反映线性趋势的强度
            features['trend_r2'] = np.corrcoef(range(len(data)), data)[0, 1]**2
        
        return features
    
    def extract_frequency_domain_features(self, data: pd.Series, fs: float = 1.0) -> Dict[str, float]:
        """
        提取频域特征
        
        通过快速傅里叶变换(FFT)将时域信号转换到频域，提取频谱特征。
        这些特征能够发现数据中隐藏的周期性成分和频率特性。
        
        Args:
            data: 输入的时序数据Series
            fs: 采样频率（Hz），默认1.0Hz
            
        Returns:
            Dict[str, float]: 包含频域特征的字典
        """
        # 数据预处理：移除NaN值
        clean_data = data.dropna()
        if len(clean_data) < 4:  # 至少需要4个数据点进行FFT
            return {}
        
        # 执行快速傅里叶变换
        fft_data = fft(clean_data.values)  # 复数形式的频域数据
        freqs = fftfreq(len(clean_data), 1/fs)  # 对应的频率数组
        
        # 只取正频率部分（FFT结果关于零频率对称）
        positive_freqs = freqs[:len(freqs)//2]  # 正频率数组
        positive_fft = np.abs(fft_data[:len(fft_data)//2])  # 正频率的幅度谱
        
        if len(positive_fft) == 0:  # 检查是否有有效的频谱数据
            return {}
        
        features = {
            # 主导频率：能量最大的频率成分
            'dominant_frequency': positive_freqs[np.argmax(positive_fft)],
            
            # 频谱质心：频谱的"重心"，反映频谱的能量分布中心
            'spectral_centroid': np.sum(positive_freqs * positive_fft) / np.sum(positive_fft),
            
            # 频谱滚降点：累积能量达到85%的频率点
            'spectral_rolloff': self._spectral_rolloff(positive_freqs, positive_fft),
            
            # 频谱带宽：频谱能量的分散程度
            'spectral_bandwidth': self._spectral_bandwidth(positive_freqs, positive_fft),
            
            # 频谱对比度：不同频段间能量的对比程度
            'spectral_contrast': self._spectral_contrast(positive_fft),
        }
        
        return features
    
    def extract_pattern_features(self, data: pd.Series) -> Dict[str, float]:
        """提取模式特征"""
        features = {}
        
        # 周期性检测
        features.update(self._detect_periodicity(data))
        
        # 突变点检测
        features.update(self._detect_change_points(data))
        
        # 季节性特征
        features.update(self._extract_seasonality(data))
        
        return features
    
    def _zero_crossing_rate(self, data: pd.Series) -> float:
        """计算过零率"""
        diff = np.diff(np.signbit(data))
        return np.sum(diff) / len(data)
    
    def _find_peaks(self, data: pd.Series, threshold: float = None) -> List[int]:
        """寻找峰值点"""
        if threshold is None:
            threshold = data.std()
        
        peaks = []
        for i in range(1, len(data) - 1):
            if data.iloc[i] > data.iloc[i-1] and data.iloc[i] > data.iloc[i+1]:
                if data.iloc[i] > data.mean() + threshold:
                    peaks.append(i)
        return peaks
    
    def _spectral_rolloff(self, freqs: np.ndarray, fft_data: np.ndarray, rolloff_threshold: float = 0.85) -> float:
        """计算频谱滚降点"""
        cumsum = np.cumsum(fft_data)
        total_energy = cumsum[-1]
        rolloff_energy = rolloff_threshold * total_energy
        
        rolloff_idx = np.where(cumsum >= rolloff_energy)[0]
        return freqs[rolloff_idx[0]] if len(rolloff_idx) > 0 else freqs[-1]
    
    def _spectral_bandwidth(self, freqs: np.ndarray, fft_data: np.ndarray) -> float:
        """计算频谱带宽"""
        spectral_centroid = np.sum(freqs * fft_data) / np.sum(fft_data)
        bandwidth = np.sqrt(np.sum(((freqs - spectral_centroid) ** 2) * fft_data) / np.sum(fft_data))
        return bandwidth
    
    def _spectral_contrast(self, fft_data: np.ndarray) -> float:
        """计算频谱对比度"""
        if len(fft_data) < 2:
            return 0.0
        
        # 将频谱分成几个子带
        n_bands = min(6, len(fft_data) // 2)
        band_size = len(fft_data) // n_bands
        
        contrasts = []
        for i in range(n_bands):
            start = i * band_size
            end = start + band_size
            band_energy = np.mean(fft_data[start:end])
            
            # 计算该子带与相邻子带的对比度
            if i > 0:
                prev_band_energy = np.mean(fft_data[(i-1)*band_size:i*band_size])
                contrast = abs(band_energy - prev_band_energy) / (band_energy + prev_band_energy + 1e-8)
                contrasts.append(contrast)
        
        return np.mean(contrasts) if contrasts else 0.0
    
    def _detect_periodicity(self, data: pd.Series) -> Dict[str, float]:
        """检测周期性"""
        features = {}
        
        if len(data) < 10:
            return {'periodicity_score': 0.0, 'dominant_period': 0.0}
        
        # 自相关分析
        autocorr = data.autocorr(lag=1)
        features['autocorr_lag1'] = autocorr if not pd.isna(autocorr) else 0.0
        
        # 寻找多个滞后期的自相关
        max_lag = min(len(data) // 4, 50)
        autocorrs = []
        for lag in range(1, max_lag):
            corr = data.autocorr(lag=lag)
            if not pd.isna(corr):
                autocorrs.append(abs(corr))
        
        if autocorrs:
            features['max_autocorr'] = max(autocorrs)
            features['periodicity_score'] = max(autocorrs)
        else:
            features['max_autocorr'] = 0.0
            features['periodicity_score'] = 0.0
        
        return features
    
    def _detect_change_points(self, data: pd.Series) -> Dict[str, float]:
        """检测突变点"""
        features = {}
        
        if len(data) < 10:
            return {'change_points': 0, 'change_intensity': 0.0}
        
        # 使用滑动窗口检测均值变化
        window_size = min(20, len(data) // 3)
        if window_size < 5:
            return {'change_points': 0, 'change_intensity': 0.0}
        
        change_points = []
        for i in range(window_size, len(data) - window_size):
            window1 = data.iloc[i-window_size:i]
            window2 = data.iloc[i:i+window_size]
            
            # t检验检测均值差异
            try:
                t_stat, p_value = stats.ttest_ind(window1, window2)
                if p_value < 0.05 and abs(t_stat) > 2:
                    change_points.append(i)
            except:
                continue
        
        features['change_points'] = len(change_points)
        features['change_intensity'] = len(change_points) / len(data)
        
        return features
    
    def _extract_seasonality(self, data: pd.Series) -> Dict[str, float]:
        """提取季节性特征"""
        features = {}
        
        if len(data) < 24:  # 至少需要24个数据点
            return {'seasonality_score': 0.0, 'seasonal_strength': 0.0}
        
        # 简单的季节性检测 - 寻找周期性模式
        # 这里使用简化的方法，实际应用中可以使用更复杂的季节性分解
        
        # 计算不同周期的方差
        periods = [4, 8, 12, 24]  # 假设的周期长度
        seasonal_variances = []
        
        for period in periods:
            if len(data) >= period * 2:
                # 将数据按周期分组
                grouped_data = []
                for i in range(0, len(data) - period + 1, period):
                    group = data.iloc[i:i+period]
                    if len(group) == period:
                        grouped_data.append(group)
                
                if len(grouped_data) >= 2:
                    # 计算组间方差
                    group_means = [group.mean() for group in grouped_data]
                    seasonal_var = np.var(group_means)
                    seasonal_variances.append(seasonal_var)
        
        if seasonal_variances:
            features['seasonality_score'] = max(seasonal_variances)
            features['seasonal_strength'] = np.mean(seasonal_variances)
        else:
            features['seasonality_score'] = 0.0
            features['seasonal_strength'] = 0.0
        
        return features
    
    def extract_all_features(self, data: pd.Series, fs: float = 1.0, simplified: bool = True) -> Dict[str, float]:
        """提取所有特征"""
        features = {}
        
        print(f"  提取统计特征...")
        # 统计特征（快速）
        features.update(self.extract_statistical_features(data))
        
        print(f"  提取时域特征...")
        # 时域特征（快速）
        features.update(self.extract_time_domain_features(data))
        
        if not simplified:
            print(f"  提取频域特征...")
            # 频域特征（计算密集）
            features.update(self.extract_frequency_domain_features(data, fs))
            
            print(f"  提取模式特征...")
            # 模式特征（计算密集）
            features.update(self.extract_pattern_features(data))
        else:
            print(f"  跳过计算密集的特征（简化模式）")
            # 添加简化的模式特征
            features.update(self._extract_simplified_pattern_features(data))
        
        return features
    
    def _extract_simplified_pattern_features(self, data: pd.Series) -> Dict[str, float]:
        """提取简化的模式特征"""
        features = {}
        
        # 简单的趋势检测
        if len(data) > 1:
            x = np.arange(len(data))
            slope, _ = np.polyfit(x, data.values, 1)
            features['simple_trend'] = slope
            features['trend_direction'] = 1 if slope > 0 else (-1 if slope < 0 else 0)
        
        # 简单的变异性
        features['variability'] = data.std() / data.mean() if data.mean() != 0 else 0
        
        return features
    
    def extract_rolling_features(self, data: pd.Series, window_size: int = None, simplified: bool = True) -> pd.DataFrame:
        """提取滑动窗口特征"""
        if window_size is None:
            window_size = self.window_size
        
        features_list = []
        total_windows = len(data) - window_size
        
        # 使用进度条
        if HAS_TQDM:
            iterator = tqdm(range(window_size, len(data)), desc="提取滑动窗口特征", total=total_windows)
        else:
            iterator = range(window_size, len(data))
        
        for i in iterator:
            window_data = data.iloc[i-window_size:i]
            features = self.extract_all_features(window_data, simplified=simplified)
            features['timestamp'] = data.index[i]
            features_list.append(features)
        
        return pd.DataFrame(features_list).set_index('timestamp')


class PatternRecognizer:
    """模式识别器"""
    
    def __init__(self):
        self.patterns = {}
        self.thresholds = {}
    
    def identify_operating_patterns(self, features_df: pd.DataFrame) -> Dict[str, List[str]]:
        """识别设备运行模式"""
        patterns = {
            'normal': [],
            'abnormal': [],
            'maintenance_needed': [],
            'critical': []
        }
        
        # 基于特征阈值进行模式识别
        for idx, row in features_df.iterrows():
            device_id = getattr(idx, 'device_id', 'unknown')
            
            # 正常模式判断
            if (row.get('std', 0) < 0.5 and 
                row.get('skewness', 0) < 2.0 and 
                row.get('kurtosis', 0) < 5.0):
                patterns['normal'].append(device_id)
            
            # 异常模式判断
            elif (row.get('std', 0) > 2.0 or 
                  abs(row.get('skewness', 0)) > 3.0 or 
                  row.get('change_points', 0) > 3):
                patterns['abnormal'].append(device_id)
            
            # 需要维护模式判断
            elif (row.get('trend_slope', 0) < -0.1 or 
                  row.get('seasonality_score', 0) > 1.0):
                patterns['maintenance_needed'].append(device_id)
            
            # 关键模式判断
            elif (row.get('max', 0) > 10.0 or 
                  row.get('change_intensity', 0) > 0.3):
                patterns['critical'].append(device_id)
        
        return patterns
    
    def update_pattern_thresholds(self, historical_data: pd.DataFrame):
        """基于历史数据更新模式阈值"""
        for column in historical_data.columns:
            if column not in ['timestamp', 'device_id']:
                self.thresholds[column] = {
                    'mean': historical_data[column].mean(),
                    'std': historical_data[column].std(),
                    'q95': historical_data[column].quantile(0.95),
                    'q05': historical_data[column].quantile(0.05)
                }
