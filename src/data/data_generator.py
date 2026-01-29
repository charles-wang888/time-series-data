"""
演示数据生成器
生成用于测试的模拟工厂设备数据
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
from typing import Dict, List, Optional, Any
import os


class EquipmentDataGenerator:
    """设备数据生成器"""
    
    def __init__(self, random_seed: int = 42):
        """
        初始化数据生成器
        
        Args:
            random_seed: 随机种子
        """
        np.random.seed(random_seed)
        random.seed(random_seed)
        
        # 设备配置
        self.equipment_configs = {
            'motor_001': {
                'type': 'motor',
                'base_temperature': 45.0,
                'base_vibration': 2.0,
                'base_current': 50.0,
                'base_pressure': 5.0,
                'normal_ranges': {
                    'temperature': (30, 70),
                    'vibration': (0.5, 5.0),
                    'current': (30, 80),
                    'pressure': (3, 8)
                }
            },
            'pump_001': {
                'type': 'pump',
                'base_flow_rate': 500.0,
                'base_pressure': 6.0,
                'base_temperature': 40.0,
                'base_vibration': 1.5,
                'normal_ranges': {
                    'flow_rate': (200, 800),
                    'pressure': (4, 10),
                    'temperature': (25, 60),
                    'vibration': (0.3, 4.0)
                }
            },
            'compressor_001': {
                'type': 'compressor',
                'base_pressure': 8.0,
                'base_temperature': 55.0,
                'base_vibration': 3.0,
                'base_current': 60.0,
                'normal_ranges': {
                    'pressure': (6, 12),
                    'temperature': (40, 80),
                    'vibration': (1.0, 6.0),
                    'current': (40, 100)
                }
            }
        }
    
    def generate_time_series_data(self, 
                                device_id: str, 
                                start_time: datetime, 
                                duration_hours: int = 24,
                                sampling_rate: float = 1.0,
                                add_anomalies: bool = False,
                                add_trend: bool = False) -> pd.DataFrame:
        """
        生成时序数据
        
        Args:
            device_id: 设备ID
            start_time: 开始时间
            duration_hours: 持续时间（小时）
            sampling_rate: 采样率（Hz）
            add_anomalies: 是否添加异常
            add_trend: 是否添加趋势
            
        Returns:
            时序数据DataFrame
        """
        if device_id not in self.equipment_configs:
            raise ValueError(f"设备 {device_id} 不存在")
        
        config = self.equipment_configs[device_id]
        device_type = config['type']
        
        # 生成时间序列
        total_samples = int(duration_hours * 3600 * sampling_rate)
        timestamps = pd.date_range(start=start_time, periods=total_samples, freq=f'{1/sampling_rate}S')
        
        # 生成数据
        data = {}
        
        if device_type == 'motor':
            data = self._generate_motor_data(config, total_samples, add_anomalies, add_trend)
        elif device_type == 'pump':
            data = self._generate_pump_data(config, total_samples, add_anomalies, add_trend)
        elif device_type == 'compressor':
            data = self._generate_compressor_data(config, total_samples, add_anomalies, add_trend)
        
        # 创建DataFrame
        df = pd.DataFrame(data, index=timestamps)
        df['device_id'] = device_id
        df['device_type'] = device_type
        
        return df
    
    def _generate_motor_data(self, config: Dict, n_samples: int, add_anomalies: bool, add_trend: bool) -> Dict:
        """生成电机数据"""
        data = {}
        
        # 基础参数
        base_temp = config['base_temperature']
        base_vib = config['base_vibration']
        base_current = config['base_current']
        base_pressure = config['base_pressure']
        
        # 温度数据
        temp_trend = np.linspace(0, 5 if add_trend else 0, n_samples) if add_trend else 0
        temp_noise = np.random.normal(0, 2, n_samples)
        temp_seasonal = 3 * np.sin(2 * np.pi * np.arange(n_samples) / (24 * 3600))  # 日周期
        data['temperature'] = base_temp + temp_trend + temp_noise + temp_seasonal
        
        # 振动数据
        vib_trend = np.linspace(0, 1 if add_trend else 0, n_samples) if add_trend else 0
        vib_noise = np.random.normal(0, 0.5, n_samples)
        vib_seasonal = 0.5 * np.sin(2 * np.pi * np.arange(n_samples) / (3600))  # 小时周期
        data['vibration'] = base_vib + vib_trend + vib_noise + vib_seasonal
        
        # 电流数据
        current_trend = np.linspace(0, -2 if add_trend else 0, n_samples) if add_trend else 0
        current_noise = np.random.normal(0, 3, n_samples)
        data['current'] = base_current + current_trend + current_noise
        
        # 压力数据
        pressure_trend = np.linspace(0, 0.5 if add_trend else 0, n_samples) if add_trend else 0
        pressure_noise = np.random.normal(0, 0.3, n_samples)
        data['pressure'] = base_pressure + pressure_trend + pressure_noise
        
        # 效率计算
        data['efficiency'] = 85 + 10 * np.random.random(n_samples)
        
        # 添加异常
        if add_anomalies:
            self._add_anomalies(data, config, n_samples)
        
        return data
    
    def _generate_pump_data(self, config: Dict, n_samples: int, add_anomalies: bool, add_trend: bool) -> Dict:
        """生成泵数据"""
        data = {}
        
        # 基础参数
        base_flow = config['base_flow_rate']
        base_pressure = config['base_pressure']
        base_temp = config['base_temperature']
        base_vib = config['base_vibration']
        
        # 流量数据
        flow_trend = np.linspace(0, -20 if add_trend else 0, n_samples) if add_trend else 0
        flow_noise = np.random.normal(0, 30, n_samples)
        data['flow_rate'] = base_flow + flow_trend + flow_noise
        
        # 压力数据
        pressure_trend = np.linspace(0, -0.5 if add_trend else 0, n_samples) if add_trend else 0
        pressure_noise = np.random.normal(0, 0.5, n_samples)
        data['pressure'] = base_pressure + pressure_trend + pressure_noise
        
        # 温度数据
        temp_trend = np.linspace(0, 3 if add_trend else 0, n_samples) if add_trend else 0
        temp_noise = np.random.normal(0, 2, n_samples)
        data['temperature'] = base_temp + temp_trend + temp_noise
        
        # 振动数据
        vib_trend = np.linspace(0, 0.8 if add_trend else 0, n_samples) if add_trend else 0
        vib_noise = np.random.normal(0, 0.3, n_samples)
        data['vibration'] = base_vib + vib_trend + vib_noise
        
        # 效率计算
        data['efficiency'] = 80 + 15 * np.random.random(n_samples)
        
        # 添加异常
        if add_anomalies:
            self._add_anomalies(data, config, n_samples)
        
        return data
    
    def _generate_compressor_data(self, config: Dict, n_samples: int, add_anomalies: bool, add_trend: bool) -> Dict:
        """生成压缩机数据"""
        data = {}
        
        # 基础参数
        base_pressure = config['base_pressure']
        base_temp = config['base_temperature']
        base_vib = config['base_vibration']
        base_current = config['base_current']
        
        # 压力数据
        pressure_trend = np.linspace(0, 1 if add_trend else 0, n_samples) if add_trend else 0
        pressure_noise = np.random.normal(0, 0.4, n_samples)
        data['pressure'] = base_pressure + pressure_trend + pressure_noise
        
        # 温度数据
        temp_trend = np.linspace(0, 8 if add_trend else 0, n_samples) if add_trend else 0
        temp_noise = np.random.normal(0, 3, n_samples)
        temp_seasonal = 2 * np.sin(2 * np.pi * np.arange(n_samples) / (12 * 3600))  # 半日周期
        data['temperature'] = base_temp + temp_trend + temp_noise + temp_seasonal
        
        # 振动数据
        vib_trend = np.linspace(0, 1.5 if add_trend else 0, n_samples) if add_trend else 0
        vib_noise = np.random.normal(0, 0.6, n_samples)
        data['vibration'] = base_vib + vib_trend + vib_noise
        
        # 电流数据
        current_trend = np.linspace(0, 5 if add_trend else 0, n_samples) if add_trend else 0
        current_noise = np.random.normal(0, 4, n_samples)
        data['current'] = base_current + current_trend + current_noise
        
        # 效率计算
        data['efficiency'] = 75 + 20 * np.random.random(n_samples)
        
        # 添加异常
        if add_anomalies:
            self._add_anomalies(data, config, n_samples)
        
        return data
    
    def _add_anomalies(self, data: Dict, config: Dict, n_samples: int):
        """添加异常数据"""
        anomaly_count = random.randint(5, 15)  # 异常点数量
        
        for _ in range(anomaly_count):
            # 随机选择异常类型
            anomaly_type = random.choice(['spike', 'drop', 'drift'])
            
            # 随机选择指标
            metrics = list(data.keys())
            metric = random.choice(metrics)
            
            # 随机选择时间点
            time_idx = random.randint(0, n_samples - 1)
            
            # 生成异常值
            if anomaly_type == 'spike':
                # 尖峰异常
                spike_magnitude = random.uniform(2, 5)
                data[metric][time_idx] *= spike_magnitude
                
            elif anomaly_type == 'drop':
                # 跌落异常
                drop_magnitude = random.uniform(0.1, 0.5)
                data[metric][time_idx] *= drop_magnitude
                
            elif anomaly_type == 'drift':
                # 漂移异常
                drift_length = random.randint(50, 200)
                drift_end = min(time_idx + drift_length, n_samples)
                drift_magnitude = random.uniform(0.5, 2)
                
                for i in range(time_idx, drift_end):
                    data[metric][i] *= (1 + (i - time_idx) / drift_length * (drift_magnitude - 1))
    
    def generate_maintenance_history(self, device_id: str, start_date: datetime, months: int = 12) -> List[Dict]:
        """生成维护历史数据"""
        maintenance_records = []
        
        # 维护类型
        maintenance_types = [
            'routine_inspection',
            'preventive_maintenance',
            'corrective_maintenance',
            'emergency_repair',
            'component_replacement'
        ]
        
        # 维护描述模板
        descriptions = {
            'routine_inspection': '常规检查',
            'preventive_maintenance': '预防性维护',
            'corrective_maintenance': '纠正性维护',
            'emergency_repair': '紧急维修',
            'component_replacement': '部件更换'
        }
        
        # 生成维护记录
        for _ in range(random.randint(8, 15)):  # 8-15次维护
            maintenance_date = start_date + timedelta(
                days=random.randint(0, months * 30),
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59)
            )
            
            maintenance_type = random.choice(maintenance_types)
            
            record = {
                'timestamp': maintenance_date.isoformat(),
                'maintenance_type': maintenance_type,
                'description': descriptions[maintenance_type],
                'duration_hours': random.uniform(0.5, 8.0),
                'cost': random.uniform(100, 5000),
                'technician': f"技师_{random.randint(1, 10)}",
                'parts_replaced': random.choice([None, f"部件_{random.randint(1, 20)}"]),
                'notes': f"维护备注_{random.randint(1, 100)}"
            }
            
            maintenance_records.append(record)
        
        # 按时间排序
        maintenance_records.sort(key=lambda x: x['timestamp'])
        
        return maintenance_records
    
    def generate_demo_images(self, output_dir: str = "data/demo/images"):
        """生成演示图像数据"""
        import cv2
        from PIL import Image, ImageDraw, ImageFont
        import os
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成设备图像
        for device_id in self.equipment_configs.keys():
            # 创建基础图像
            img = Image.new('RGB', (400, 300), color='lightgray')
            draw = ImageDraw.Draw(img)
            
            # 添加设备信息
            try:
                font = ImageFont.truetype("arial.ttf", 20)
            except:
                font = ImageFont.load_default()
            
            draw.text((50, 50), f"设备: {device_id}", fill='black', font=font)
            draw.text((50, 80), f"类型: {self.equipment_configs[device_id]['type']}", fill='black', font=font)
            draw.text((50, 110), f"状态: 正常运行", fill='green', font=font)
            
            # 添加一些简单的设备图形
            if 'motor' in device_id:
                # 绘制电机
                draw.ellipse([150, 150, 250, 200], outline='black', width=2)
                draw.text((180, 170), 'MOTOR', fill='black')
            elif 'pump' in device_id:
                # 绘制泵
                draw.rectangle([150, 150, 250, 200], outline='black', width=2)
                draw.text((180, 170), 'PUMP', fill='black')
            elif 'compressor' in device_id:
                # 绘制压缩机
                draw.polygon([(150, 200), (200, 150), (250, 200)], outline='black', width=2)
                draw.text((180, 170), 'COMP', fill='black')
            
            # 保存图像
            img_path = os.path.join(output_dir, f"{device_id}.png")
            img.save(img_path)
            
            print(f"生成图像: {img_path}")
    
    def generate_demo_audio(self, output_dir: str = "data/demo/audio"):
        """生成演示音频数据"""
        import numpy as np
        import scipy.io.wavfile as wav
        import os
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 音频参数
        sample_rate = 22050
        duration = 10  # 秒
        
        for device_id in self.equipment_configs.keys():
            # 生成基础音频信号
            t = np.linspace(0, duration, int(sample_rate * duration))
            
            # 根据设备类型生成不同的音频特征
            device_type = self.equipment_configs[device_id]['type']
            
            if device_type == 'motor':
                # 电机音频：基础频率 + 谐波
                base_freq = 60  # Hz
                signal = np.sin(2 * np.pi * base_freq * t) + 0.3 * np.sin(2 * np.pi * base_freq * 2 * t)
            elif device_type == 'pump':
                # 泵音频：较低频率
                base_freq = 30  # Hz
                signal = np.sin(2 * np.pi * base_freq * t) + 0.2 * np.sin(2 * np.pi * base_freq * 3 * t)
            elif device_type == 'compressor':
                # 压缩机音频：高频成分
                base_freq = 120  # Hz
                signal = np.sin(2 * np.pi * base_freq * t) + 0.4 * np.sin(2 * np.pi * base_freq * 1.5 * t)
            
            # 添加噪声
            noise = np.random.normal(0, 0.1, len(signal))
            signal = signal + noise
            
            # 归一化
            signal = signal / np.max(np.abs(signal))
            
            # 转换为16位整数
            signal_int16 = (signal * 32767).astype(np.int16)
            
            # 保存音频文件
            audio_path = os.path.join(output_dir, f"{device_id}.wav")
            wav.write(audio_path, sample_rate, signal_int16)
            
            print(f"生成音频: {audio_path}")
    
    def save_demo_data(self, output_dir: str = "data/demo"):
        """保存所有演示数据"""
        import os
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成时序数据
        print("生成时序数据...")
        start_time = datetime.now() - timedelta(days=30)
        
        for device_id in self.equipment_configs.keys():
            # 正常数据 - 减少到2天，每分钟一个数据点
            normal_data = self.generate_time_series_data(
                device_id=device_id,
                start_time=start_time,
                duration_hours=24*2,  # 2天数据
                sampling_rate=1/60,   # 每分钟一个数据点
                add_anomalies=False,
                add_trend=False
            )
            
            # 异常数据 - 减少到1天
            anomaly_data = self.generate_time_series_data(
                device_id=device_id,
                start_time=start_time + timedelta(days=2),
                duration_hours=24,    # 1天异常数据
                sampling_rate=1/60,   # 每分钟一个数据点
                add_anomalies=True,
                add_trend=True
            )
            
            # 合并数据
            combined_data = pd.concat([normal_data, anomaly_data])
            
            # 保存CSV
            csv_path = os.path.join(output_dir, f"{device_id}_data.csv")
            combined_data.to_csv(csv_path)
            print(f"保存时序数据: {csv_path}")
            
            # 生成维护历史
            maintenance_history = self.generate_maintenance_history(
                device_id=device_id,
                start_date=start_time - timedelta(days=365),
                months=12
            )
            
            # 保存维护历史
            import json
            maintenance_path = os.path.join(output_dir, f"{device_id}_maintenance.json")
            with open(maintenance_path, 'w', encoding='utf-8') as f:
                json.dump(maintenance_history, f, ensure_ascii=False, indent=2)
            print(f"保存维护历史: {maintenance_path}")
        
        # 生成图像和音频数据
        self.generate_demo_images(os.path.join(output_dir, "images"))
        self.generate_demo_audio(os.path.join(output_dir, "audio"))
        
        print("演示数据生成完成！")


def main():
    """主函数"""
    generator = EquipmentDataGenerator()
    
    # 生成演示数据
    generator.save_demo_data()
    
    print("演示数据已生成到 data/demo 目录")


if __name__ == "__main__":
    main()
