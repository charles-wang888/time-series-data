"""
多模态时序数据融合模块

该模块实现了传感器数据、图像数据、音频数据等多模态数据的智能融合分析功能。
通过特征提取、权重融合和智能分析，将不同模态的信息进行有效整合，
提供更全面、更准确的设备状态评估和异常检测能力。
"""

# 导入数值计算和数据处理库
import numpy as np  # 数值计算基础库
import pandas as pd  # 数据处理和分析库
from typing import Dict, List, Tuple, Optional, Any, Union  # 类型提示
import warnings  # 警告控制
warnings.filterwarnings('ignore')  # 忽略警告信息

# 可选依赖导入
try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False
    print("警告: OpenCV未安装，图像处理功能将不可用")

try:
    import librosa
    HAS_LIBROSA = True
except ImportError as e:
    HAS_LIBROSA = False
    print(f"警告: librosa未安装，音频处理功能将不可用: {e}")

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    print("警告: Pillow未安装，图像处理功能将不可用")


class ImageProcessor:
    """
    图像处理器
    
    该类负责处理设备状态图像，提取视觉特征，检测设备磨损和异常。
    支持多种图像处理算法，包括颜色分析、纹理分析、形状检测等。
    """
    
    def __init__(self):
        """
        初始化图像处理器
        
        设置特征提取器缓存以提高处理效率，避免重复计算相同图像的特征。
        """
        self.feature_extractors = {}  # 特征提取器缓存字典
        
    def extract_visual_features(self, image_path: str) -> Dict[str, float]:
        """
        提取图像视觉特征
        
        Args:
            image_path: 图像路径
            
        Returns:
            视觉特征字典
        """
        try:
            # 读取图像
            image = cv2.imread(image_path)
            if image is None:
                return {}
            
            # 转换为RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            features = {}
            
            # 基础统计特征
            features.update(self._extract_basic_features(image_rgb))
            
            # 纹理特征
            features.update(self._extract_texture_features(gray))
            
            # 边缘特征
            features.update(self._extract_edge_features(gray))
            
            # 颜色特征
            features.update(self._extract_color_features(image_rgb))
            
            return features
            
        except Exception as e:
            print(f"图像处理错误: {e}")
            return {}
    
    def _extract_basic_features(self, image: np.ndarray) -> Dict[str, float]:
        """提取基础统计特征"""
        features = {
            'brightness_mean': np.mean(image),
            'brightness_std': np.std(image),
            'brightness_min': np.min(image),
            'brightness_max': np.max(image),
            'brightness_range': np.max(image) - np.min(image),
            'brightness_median': np.median(image),
        }
        
        # 计算图像清晰度（拉普拉斯方差）
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        features['sharpness'] = laplacian_var
        
        return features
    
    def _extract_texture_features(self, gray_image: np.ndarray) -> Dict[str, float]:
        """提取纹理特征"""
        features = {}
        
        # 计算LBP特征（简化版）
        try:
            from skimage.feature import local_binary_pattern
            
            # 计算LBP
            radius = 1
            n_points = 8 * radius
            lbp = local_binary_pattern(gray_image, n_points, radius, method='uniform')
            
            # LBP统计特征
            features['lbp_mean'] = np.mean(lbp)
            features['lbp_std'] = np.std(lbp)
            features['lbp_energy'] = np.sum(lbp**2)
            
        except ImportError:
            # 如果没有skimage，使用简单的纹理特征
            features['texture_variance'] = np.var(gray_image)
            features['texture_entropy'] = self._calculate_entropy(gray_image)
        
        return features
    
    def _extract_edge_features(self, gray_image: np.ndarray) -> Dict[str, float]:
        """提取边缘特征"""
        features = {}
        
        # Canny边缘检测
        edges = cv2.Canny(gray_image, 50, 150)
        
        # 边缘统计特征
        features['edge_density'] = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        features['edge_count'] = np.sum(edges > 0)
        
        # Sobel边缘检测
        sobelx = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
        sobel_magnitude = np.sqrt(sobelx**2 + sobely**2)
        
        features['sobel_mean'] = np.mean(sobel_magnitude)
        features['sobel_std'] = np.std(sobel_magnitude)
        
        return features
    
    def _extract_color_features(self, image: np.ndarray) -> Dict[str, float]:
        """提取颜色特征"""
        features = {}
        
        # 分别计算RGB通道的统计特征
        for i, channel in enumerate(['r', 'g', 'b']):
            channel_data = image[:, :, i]
            features[f'{channel}_mean'] = np.mean(channel_data)
            features[f'{channel}_std'] = np.std(channel_data)
            features[f'{channel}_median'] = np.median(channel_data)
        
        # 计算颜色分布特征
        features['color_variance'] = np.var(image, axis=(0, 1)).mean()
        
        return features
    
    def _calculate_entropy(self, image: np.ndarray) -> float:
        """计算图像熵"""
        hist, _ = np.histogram(image.ravel(), bins=256, range=(0, 256))
        hist = hist / hist.sum()
        hist = hist[hist > 0]  # 移除零值
        entropy = -np.sum(hist * np.log2(hist))
        return entropy
    
    def detect_equipment_wear(self, image_path: str) -> Dict[str, Any]:
        """
        检测设备磨损情况
        
        Args:
            image_path: 设备图像路径
            
        Returns:
            磨损检测结果
        """
        features = self.extract_visual_features(image_path)
        
        # 基于特征判断磨损程度
        wear_score = 0.0
        wear_indicators = []
        
        # 清晰度指标
        if features.get('sharpness', 0) < 100:
            wear_score += 0.3
            wear_indicators.append("图像模糊，可能存在磨损")
        
        # 亮度指标
        brightness = features.get('brightness_mean', 128)
        if brightness < 100:
            wear_score += 0.2
            wear_indicators.append("设备表面较暗，可能存在锈蚀")
        
        # 边缘密度指标
        edge_density = features.get('edge_density', 0)
        if edge_density > 0.1:
            wear_score += 0.2
            wear_indicators.append("边缘特征明显，可能存在裂纹")
        
        # 纹理指标
        texture_variance = features.get('texture_variance', 0)
        if texture_variance > 1000:
            wear_score += 0.3
            wear_indicators.append("纹理变化较大，可能存在磨损")
        
        # 确定磨损等级
        if wear_score < 0.2:
            wear_level = '轻微'
        elif wear_score < 0.5:
            wear_level = '中等'
        elif wear_score < 0.8:
            wear_level = '严重'
        else:
            wear_level = '极严重'
        
        return {
            'wear_score': min(1.0, wear_score),
            'wear_level': wear_level,
            'indicators': wear_indicators,
            'features': features
        }


class AudioProcessor:
    """
    音频处理器
    
    该类负责处理设备运行时的音频信号，提取音频特征，检测异常声音。
    支持时域特征、频域特征、MFCC特征等多种音频分析技术。
    """
    
    def __init__(self, sample_rate: int = 22050):
        """
        初始化音频处理器
        
        Args:
            sample_rate: 音频采样率，默认22050Hz，符合CD音质标准
        """
        self.sample_rate = sample_rate  # 存储音频采样率参数
        
    def extract_audio_features(self, audio_path: str) -> Dict[str, float]:
        """
        提取音频特征
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            音频特征字典
        """
        if not HAS_LIBROSA:
            return {}
            
        try:
            # 加载音频文件
            y, sr = librosa.load(audio_path, sr=self.sample_rate)
            
            features = {}
            
            # 时域特征
            features.update(self._extract_time_domain_features(y))
            
            # 频域特征
            features.update(self._extract_frequency_domain_features(y, sr))
            
            # MFCC特征
            features.update(self._extract_mfcc_features(y, sr))
            
            # 频谱特征
            features.update(self._extract_spectral_features(y, sr))
            
            return features
            
        except Exception as e:
            print(f"音频处理错误: {e}")
            return {}
    
    def _extract_time_domain_features(self, y: np.ndarray) -> Dict[str, float]:
        """提取时域特征"""
        features = {
            'audio_mean': np.mean(y),
            'audio_std': np.std(y),
            'audio_max': np.max(y),
            'audio_min': np.min(y),
            'audio_rms': np.sqrt(np.mean(y**2)),
            'audio_energy': np.sum(y**2),
            'zero_crossing_rate': np.mean(librosa.feature.zero_crossing_rate(y)[0]),
        }
        
        # 计算峰值特征
        peaks, _ = librosa.find_peaks(y)
        features['peak_count'] = len(peaks)
        features['peak_density'] = len(peaks) / len(y)
        
        return features
    
    def _extract_frequency_domain_features(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        """提取频域特征"""
        # 计算频谱
        fft = np.fft.fft(y)
        magnitude = np.abs(fft[:len(fft)//2])
        freqs = np.linspace(0, sr/2, len(magnitude))
        
        features = {
            'spectral_centroid': np.sum(freqs * magnitude) / np.sum(magnitude),
            'spectral_bandwidth': np.sqrt(np.sum(((freqs - features['spectral_centroid'])**2) * magnitude) / np.sum(magnitude)),
            'spectral_rolloff': freqs[np.where(np.cumsum(magnitude) >= 0.85 * np.sum(magnitude))[0][0]],
            'spectral_contrast': np.std(magnitude),
        }
        
        return features
    
    def _extract_mfcc_features(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        """提取MFCC特征"""
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        
        features = {}
        for i in range(13):
            features[f'mfcc_{i}_mean'] = np.mean(mfccs[i])
            features[f'mfcc_{i}_std'] = np.std(mfccs[i])
        
        return features
    
    def _extract_spectral_features(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        """提取频谱特征"""
        features = {}
        
        # 频谱质心
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features['spectral_centroid_mean'] = np.mean(spectral_centroids)
        features['spectral_centroid_std'] = np.std(spectral_centroids)
        
        # 频谱带宽
        spectral_bandwidths = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidths)
        features['spectral_bandwidth_std'] = np.std(spectral_bandwidths)
        
        # 频谱滚降点
        spectral_rolloffs = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloffs)
        features['spectral_rolloff_std'] = np.std(spectral_rolloffs)
        
        return features
    
    def detect_audio_anomalies(self, audio_path: str) -> Dict[str, Any]:
        """
        检测音频异常
        
        Args:
            audio_path: 音频文件路径
            
        Returns:
            异常检测结果
        """
        if not HAS_LIBROSA:
            return {
                'anomaly_score': 0.0,
                'anomaly_level': '无法检测',
                'indicators': ['音频处理库未安装'],
                'features': {}
            }
            
        features = self.extract_audio_features(audio_path)
        
        if not features:
            return {
                'anomaly_score': 0.0,
                'anomaly_level': '无法检测',
                'indicators': ['音频特征提取失败'],
                'features': {}
            }
        
        anomaly_score = 0.0
        anomaly_indicators = []
        
        # 基于特征判断异常
        # 高频成分异常
        if features.get('spectral_centroid_mean', 0) > 4000:
            anomaly_score += 0.3
            anomaly_indicators.append("高频成分异常，可能存在机械故障")
        
        # 能量异常
        energy = features.get('audio_energy', 0)
        if energy > 1.0:
            anomaly_score += 0.2
            anomaly_indicators.append("音频能量过高，可能存在异常振动")
        
        # 零交叉率异常
        zcr = features.get('zero_crossing_rate', 0)
        if zcr > 0.1:
            anomaly_score += 0.2
            anomaly_indicators.append("零交叉率异常，可能存在噪音干扰")
        
        # 峰值密度异常
        peak_density = features.get('peak_density', 0)
        if peak_density > 0.01:
            anomaly_score += 0.3
            anomaly_indicators.append("峰值密度过高，可能存在冲击或故障")
        
        # 确定异常等级
        if anomaly_score < 0.2:
            anomaly_level = '正常'
        elif anomaly_score < 0.5:
            anomaly_level = '轻微异常'
        elif anomaly_score < 0.8:
            anomaly_level = '明显异常'
        else:
            anomaly_level = '严重异常'
        
        return {
            'anomaly_score': min(1.0, anomaly_score),
            'anomaly_level': anomaly_level,
            'indicators': anomaly_indicators,
            'features': features
        }


class MultimodalDataFusion:
    """
    多模态数据融合器
    
    该类实现了传感器数据、图像数据和音频数据的智能融合分析。
    通过特征级融合和决策级融合，将不同模态的信息进行有效整合，
    提供更全面、更准确的设备状态评估。
    """
    
    def __init__(self):
        """
        初始化多模态数据融合器
        
        创建图像处理器和音频处理器实例，设置各模态数据的融合权重。
        """
        self.image_processor = ImageProcessor()  # 初始化图像处理器
        self.audio_processor = AudioProcessor()  # 初始化音频处理器
        # 设置多模态数据的融合权重，可根据实际应用场景调整
        self.fusion_weights = {
            'sensor': 0.4,  # 传感器数据权重（40%）
            'image': 0.3,   # 图像数据权重（30%）
            'audio': 0.3    # 音频数据权重（30%）
        }
        
    def fuse_multimodal_data(self, 
                           sensor_data: pd.DataFrame,
                           image_paths: Optional[Dict[str, str]] = None,
                           audio_paths: Optional[Dict[str, str]] = None,
                           timestamp: Optional[str] = None) -> Dict[str, Any]:
        """
        融合多模态数据
        
        Args:
            sensor_data: 传感器数据
            image_paths: 图像路径字典 {device_id: image_path}
            audio_paths: 音频路径字典 {device_id: audio_path}
            timestamp: 时间戳
            
        Returns:
            融合后的数据
        """
        fusion_result = {
            'timestamp': timestamp or pd.Timestamp.now().isoformat(),
            'sensor_data': sensor_data.to_dict('records') if not sensor_data.empty else [],
            'image_analysis': {},
            'audio_analysis': {},
            'fused_features': {},
            'overall_assessment': {}
        }
        
        # 处理图像数据
        if image_paths:
            for device_id, image_path in image_paths.items():
                visual_features = self.image_processor.extract_visual_features(image_path)
                wear_analysis = self.image_processor.detect_equipment_wear(image_path)
                
                fusion_result['image_analysis'][device_id] = {
                    'features': visual_features,
                    'wear_analysis': wear_analysis
                }
        
        # 处理音频数据
        if audio_paths:
            for device_id, audio_path in audio_paths.items():
                audio_features = self.audio_processor.extract_audio_features(audio_path)
                anomaly_analysis = self.audio_processor.detect_audio_anomalies(audio_path)
                
                fusion_result['audio_analysis'][device_id] = {
                    'features': audio_features,
                    'anomaly_analysis': anomaly_analysis
                }
        
        # 融合特征
        fusion_result['fused_features'] = self._create_fused_features(
            sensor_data, fusion_result['image_analysis'], fusion_result['audio_analysis']
        )
        
        # 综合评估
        fusion_result['overall_assessment'] = self._generate_overall_assessment(fusion_result)
        
        return fusion_result
    
    def _create_fused_features(self, 
                             sensor_data: pd.DataFrame,
                             image_analysis: Dict[str, Any],
                             audio_analysis: Dict[str, Any]) -> Dict[str, float]:
        """创建融合特征"""
        fused_features = {}
        
        # 传感器特征
        if not sensor_data.empty:
            sensor_features = sensor_data.select_dtypes(include=[np.number]).mean().to_dict()
            for key, value in sensor_features.items():
                fused_features[f'sensor_{key}'] = value
        
        # 图像特征
        for device_id, analysis in image_analysis.items():
            features = analysis['features']
            for key, value in features.items():
                fused_features[f'image_{device_id}_{key}'] = value
            
            # 磨损分数
            fused_features[f'image_{device_id}_wear_score'] = analysis['wear_analysis']['wear_score']
        
        # 音频特征
        for device_id, analysis in audio_analysis.items():
            features = analysis['features']
            for key, value in features.items():
                fused_features[f'audio_{device_id}_{key}'] = value
            
            # 异常分数
            fused_features[f'audio_{device_id}_anomaly_score'] = analysis['anomaly_analysis']['anomaly_score']
        
        return fused_features
    
    def _generate_overall_assessment(self, fusion_result: Dict[str, Any]) -> Dict[str, Any]:
        """生成综合评估"""
        assessment = {
            'overall_health_score': 0.0,
            'risk_level': 'low',
            'recommendations': [],
            'confidence': 0.0
        }
        
        scores = []
        
        # 传感器数据评分
        sensor_data = fusion_result.get('sensor_data', [])
        if sensor_data:
            # 简化的传感器评分逻辑
            sensor_score = 0.8  # 假设传感器数据正常
            scores.append(sensor_score * self.fusion_weights['sensor'])
        
        # 图像数据评分
        image_analysis = fusion_result.get('image_analysis', {})
        for device_id, analysis in image_analysis.items():
            wear_score = analysis['wear_analysis']['wear_score']
            image_score = 1.0 - wear_score  # 磨损分数越低，健康度越高
            scores.append(image_score * self.fusion_weights['image'])
        
        # 音频数据评分
        audio_analysis = fusion_result.get('audio_analysis', {})
        for device_id, analysis in audio_analysis.items():
            anomaly_score = analysis['anomaly_analysis']['anomaly_score']
            audio_score = 1.0 - anomaly_score  # 异常分数越低，健康度越高
            scores.append(audio_score * self.fusion_weights['audio'])
        
        # 计算综合评分
        if scores:
            overall_score = np.mean(scores)
            assessment['overall_health_score'] = overall_score
            
            # 确定风险等级
            if overall_score >= 0.8:
                assessment['risk_level'] = 'low'
            elif overall_score >= 0.6:
                assessment['risk_level'] = 'medium'
            elif overall_score >= 0.4:
                assessment['risk_level'] = 'high'
            else:
                assessment['risk_level'] = 'critical'
            
            # 生成建议
            assessment['recommendations'] = self._generate_recommendations(fusion_result, overall_score)
            
            # 计算置信度
            assessment['confidence'] = min(0.9, len(scores) * 0.2)
        
        return assessment
    
    def _generate_recommendations(self, fusion_result: Dict[str, Any], overall_score: float) -> List[str]:
        """生成建议"""
        recommendations = []
        
        # 基于综合评分
        if overall_score < 0.4:
            recommendations.append("设备状态严重，建议立即停机检修")
        elif overall_score < 0.6:
            recommendations.append("设备状态较差，建议尽快安排维护")
        
        # 基于图像分析
        image_analysis = fusion_result.get('image_analysis', {})
        for device_id, analysis in image_analysis.items():
            wear_level = analysis['wear_analysis']['wear_level']
            if wear_level in ['严重', '极严重']:
                recommendations.append(f"设备{device_id}磨损严重，需要更换部件")
        
        # 基于音频分析
        audio_analysis = fusion_result.get('audio_analysis', {})
        for device_id, analysis in audio_analysis.items():
            anomaly_level = analysis['anomaly_analysis']['anomaly_level']
            if anomaly_level in ['明显异常', '严重异常']:
                recommendations.append(f"设备{device_id}音频异常，需要检查机械部件")
        
        return recommendations
    
    def update_fusion_weights(self, weights: Dict[str, float]):
        """更新融合权重"""
        if sum(weights.values()) == 1.0:
            self.fusion_weights = weights
        else:
            # 归一化权重
            total = sum(weights.values())
            self.fusion_weights = {k: v/total for k, v in weights.items()}
