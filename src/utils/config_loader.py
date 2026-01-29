"""
配置加载器
"""

import yaml
import os
from typing import Dict, Any
from pathlib import Path


class ConfigLoader:
    """配置加载器"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        初始化配置加载器
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.config = {}
        self.load_config()
    
    def load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        try:
            # 获取项目根目录
            project_root = Path(__file__).parent.parent.parent
            
            # 构建配置文件完整路径
            full_config_path = project_root / self.config_path
            
            if full_config_path.exists():
                with open(full_config_path, 'r', encoding='utf-8') as f:
                    self.config = yaml.safe_load(f)
                print(f"配置文件加载成功: {full_config_path}")
            else:
                print(f"配置文件不存在: {full_config_path}")
                self.config = self._get_default_config()
                
        except Exception as e:
            print(f"配置文件加载失败: {e}")
            self.config = self._get_default_config()
        
        return self.config
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值
        
        Args:
            key: 配置键，支持点号分隔的嵌套键
            default: 默认值
            
        Returns:
            配置值
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def get_section(self, section: str) -> Dict[str, Any]:
        """
        获取配置节
        
        Args:
            section: 节名称
            
        Returns:
            配置节字典
        """
        return self.get(section, {})
    
    def _get_default_config(self) -> Dict[str, Any]:
        """获取默认配置"""
        return {
            'system': {
                'name': '智能工厂设备监控与预测系统',
                'version': '1.0.0',
                'debug': False,
                'log_level': 'INFO'
            },
            'llm': {
                'ollama': {
                    'base_url': 'http://localhost:11434',
                    'model_name': 'qwen3:4b',
                    'timeout': 30
                }
            },
            'realtime_monitoring': {
                'update_interval': 1.0,
                'buffer_size': 1000,
                'alert_cooldown': 300
            },
            'feature_engineering': {
                'window_size': 60,
                'sampling_rate': 1.0
            },
            'anomaly_detection': {
                'methods': ['isolation_forest', 'statistical'],
                'isolation_forest': {
                    'contamination': 0.1
                },
                'statistical': {
                    'zscore_threshold': 3.0
                }
            },
            'multimodal_fusion': {
                'weights': {
                    'sensor': 0.4,
                    'image': 0.3,
                    'audio': 0.3
                }
            }
        }
    
    def save_config(self, config: Dict[str, Any] = None):
        """保存配置到文件"""
        if config:
            self.config = config
        
        try:
            # 获取项目根目录
            project_root = Path(__file__).parent.parent.parent
            full_config_path = project_root / self.config_path
            
            # 确保目录存在
            full_config_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(full_config_path, 'w', encoding='utf-8') as f:
                yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)
            
            print(f"配置文件保存成功: {full_config_path}")
            
        except Exception as e:
            print(f"配置文件保存失败: {e}")
    
    def update_config(self, key: str, value: Any):
        """
        更新配置值
        
        Args:
            key: 配置键
            value: 新值
        """
        keys = key.split('.')
        config = self.config
        
        # 导航到最后一个键的父级
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        # 设置值
        config[keys[-1]] = value
    
    def reload_config(self):
        """重新加载配置"""
        self.load_config()


# 全局配置实例
config = ConfigLoader()
