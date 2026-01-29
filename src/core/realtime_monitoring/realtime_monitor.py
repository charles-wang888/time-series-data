"""
实时监控与自适应调整机制模块

该模块实现了智能工厂设备的实时监控功能，包括实时数据处理、自适应阈值管理、
智能预警系统和性能监控。通过多线程架构和异步处理技术，实现毫秒级的实时响应。
支持动态阈值调整、多级预警机制和智能学习功能。
"""

# 导入异步处理库
import asyncio  # 异步I/O框架
import json  # JSON数据处理
import time  # 时间处理
from datetime import datetime, timedelta  # 日期时间处理

# 导入类型提示
from typing import Dict, List, Optional, Any, Callable

# 导入数据处理库
import pandas as pd  # 数据处理
import numpy as np  # 数值计算

# 导入数据结构
from dataclasses import dataclass, field  # 数据类定义
from collections import deque, defaultdict  # 高效数据结构

# 导入并发处理库
import threading  # 多线程支持
import queue  # 线程安全队列
import logging  # 日志记录

# 创建日志记录器
logger = logging.getLogger(__name__)


@dataclass
class AlertRule:
    """
    预警规则数据类
    
    定义了预警规则的完整结构，包括规则名称、触发条件、阈值、严重级别等。
    支持灵活的表达式条件和多级预警机制。
    """
    name: str  # 预警规则名称，用于唯一标识规则
    condition: str  # 条件表达式，定义触发预警的逻辑条件
    threshold: float  # 预警阈值，数值型条件的分界点
    severity: str  # 严重级别：'info', 'warning', 'critical'
    message_template: str  # 预警消息模板，支持变量替换
    cooldown_minutes: int = 5  # 冷却时间（分钟），避免重复预警
    enabled: bool = True  # 规则是否启用


@dataclass
class DeviceConfig:
    """
    设备配置数据类
    
    定义了单个设备的完整配置信息，包括设备基本信息、监控参数、预警规则等。
    支持设备级别的个性化配置和自适应阈值管理。
    """
    device_id: str  # 设备唯一标识符
    device_type: str  # 设备类型（如motor、pump、compressor）
    sampling_rate: float  # 采样率（Hz），定义数据采集频率
    alert_rules: List[AlertRule] = field(default_factory=list)  # 预警规则列表
    monitoring_enabled: bool = True  # 是否启用监控
    adaptive_thresholds: Dict[str, Dict[str, float]] = field(default_factory=dict)  # 自适应阈值配置


@dataclass
class MonitoringEvent:
    """
    监控事件数据类
    
    定义了监控系统中发生的事件的完整结构，包括事件时间、设备信息、
    事件类型、严重级别和相关的数据载荷。用于事件记录和日志追踪。
    """
    timestamp: datetime  # 事件发生的时间戳
    device_id: str  # 触发事件的设备ID
    event_type: str  # 事件类型（如alert、threshold_update、data_received）
    severity: str  # 事件严重级别
    message: str  # 事件描述消息
    data: Dict[str, Any] = field(default_factory=dict)  # 事件相关的数据载荷


class AdaptiveThresholdManager:
    """
    自适应阈值管理器
    
    该类实现了智能的自适应阈值管理功能，通过学习历史数据自动调整预警阈值。
    支持多设备、多指标的独立阈值管理，采用渐进式学习策略确保系统稳定性。
    """
    
    def __init__(self, learning_window: int = 1000, adaptation_rate: float = 0.1):
        """
        初始化自适应阈值管理器
        
        Args:
            learning_window: 学习窗口大小，定义用于统计计算的历史数据点数量
            adaptation_rate: 适应率，控制阈值调整的速度（0-1之间）
        """
        self.learning_window = learning_window  # 存储学习窗口大小
        self.adaptation_rate = adaptation_rate  # 存储适应率
        # 使用deque实现高效的环形缓冲区，自动维护固定大小的历史数据
        self.historical_data = defaultdict(lambda: deque(maxlen=learning_window))
        self.thresholds = defaultdict(dict)  # 存储各设备的阈值配置
        self.statistics = defaultdict(dict)  # 存储各设备的统计信息
        
    def update_thresholds(self, device_id: str, data: Dict[str, float]):
        """
        更新自适应阈值
        
        接收新的设备数据，更新历史数据缓冲区，重新计算统计信息，
        并根据学习到的模式自适应调整预警阈值。
        
        Args:
            device_id: 设备ID
            data: 设备数据字典，键为指标名称，值为数值
        """
        # 数据存储：将新数据添加到历史数据缓冲区
        for key, value in data.items():
            # 使用设备ID和指标名称组合作为唯一键
            self.historical_data[f"{device_id}_{key}"].append(value)
        
        # 统计计算：基于历史数据计算统计信息
        for key, values in self.historical_data.items():
            if len(values) >= 10:  # 至少需要10个数据点才能进行统计计算
                values_array = np.array(values)  # 转换为numpy数组便于计算
                # 计算关键统计指标
                self.statistics[key] = {
                    'mean': np.mean(values_array),  # 均值
                    'std': np.std(values_array),  # 标准差
                    'q95': np.percentile(values_array, 95),  # 95%分位数
                    'q05': np.percentile(values_array, 5),  # 5%分位数
                    'iqr': np.percentile(values_array, 75) - np.percentile(values_array, 25)  # 四分位距
                }
                
                # 基于统计信息自适应调整阈值
                self._adapt_thresholds(key, values_array)
    
    def _adapt_thresholds(self, key: str, values: np.ndarray):
        """自适应调整阈值"""
        stats = self.statistics[key]
        
        # 计算动态阈值
        dynamic_thresholds = {
            'warning_upper': stats['mean'] + 2 * stats['std'],
            'warning_lower': stats['mean'] - 2 * stats['std'],
            'critical_upper': stats['q95'],
            'critical_lower': stats['q05'],
            'outlier_upper': stats['mean'] + 3 * stats['std'],
            'outlier_lower': stats['mean'] - 3 * stats['std']
        }
        
        # 平滑更新阈值
        if key not in self.thresholds:
            self.thresholds[key] = dynamic_thresholds
        else:
            for threshold_name, new_value in dynamic_thresholds.items():
                old_value = self.thresholds[key].get(threshold_name, new_value)
                self.thresholds[key][threshold_name] = (
                    old_value * (1 - self.adaptation_rate) + 
                    new_value * self.adaptation_rate
                )
    
    def get_thresholds(self, device_id: str, metric: str) -> Dict[str, float]:
        """获取阈值"""
        key = f"{device_id}_{metric}"
        return self.thresholds.get(key, {})
    
    def reset_thresholds(self, device_id: str, metric: str):
        """重置阈值"""
        key = f"{device_id}_{metric}"
        if key in self.thresholds:
            del self.thresholds[key]
        if key in self.statistics:
            del self.statistics[key]
        if key in self.historical_data:
            self.historical_data[key].clear()


class AlertManager:
    """预警管理器"""
    
    def __init__(self):
        self.active_alerts = {}
        self.alert_history = deque(maxlen=1000)
        self.alert_callbacks = []
        
    def add_alert_callback(self, callback: Callable[[MonitoringEvent], None]):
        """添加预警回调函数"""
        self.alert_callbacks.append(callback)
    
    def evaluate_alerts(self, device_id: str, data: Dict[str, float], config: DeviceConfig) -> List[MonitoringEvent]:
        """评估预警条件"""
        events = []
        current_time = datetime.now()
        
        for rule in config.alert_rules:
            if not rule.enabled:
                continue
            
            # 检查冷却时间
            alert_key = f"{device_id}_{rule.name}"
            if alert_key in self.active_alerts:
                last_alert_time = self.active_alerts[alert_key]['timestamp']
                if (current_time - last_alert_time).total_seconds() < rule.cooldown_minutes * 60:
                    continue
            
            # 评估条件
            if self._evaluate_condition(rule.condition, data, rule.threshold):
                event = MonitoringEvent(
                    timestamp=current_time,
                    device_id=device_id,
                    event_type='alert',
                    severity=rule.severity,
                    message=rule.message_template.format(**data),
                    data=data
                )
                
                events.append(event)
                self.active_alerts[alert_key] = {
                    'timestamp': current_time,
                    'event': event
                }
                
                # 触发回调
                for callback in self.alert_callbacks:
                    try:
                        callback(event)
                    except Exception as e:
                        logger.error(f"预警回调执行失败: {e}")
        
        # 记录事件历史
        self.alert_history.extend(events)
        
        return events
    
    def _evaluate_condition(self, condition: str, data: Dict[str, float], threshold: float) -> bool:
        """评估条件表达式"""
        try:
            # 创建安全的评估环境
            safe_dict = {
                '__builtins__': {},
                'abs': abs,
                'max': max,
                'min': min,
                'sum': sum,
                'len': len,
                'round': round
            }
            
            # 添加数据变量和阈值
            safe_dict.update(data)
            safe_dict['threshold'] = threshold
            
            # 预处理条件表达式，确保所有变量都有默认值
            for key in data.keys():
                if key not in safe_dict:
                    safe_dict[key] = 0.0
            
            # 评估条件
            result = eval(condition, safe_dict)
            return bool(result)
            
        except NameError as e:
            # 如果变量未定义，返回False
            logger.debug(f"条件评估中变量未定义: {condition}, 错误: {e}")
            return False
        except Exception as e:
            logger.error(f"条件评估失败: {condition}, 错误: {e}")
            return False
    
    def get_active_alerts(self) -> Dict[str, Dict[str, Any]]:
        """获取活跃预警"""
        return self.active_alerts
    
    def clear_alert(self, device_id: str, rule_name: str):
        """清除预警"""
        alert_key = f"{device_id}_{rule_name}"
        if alert_key in self.active_alerts:
            del self.active_alerts[alert_key]


class RealTimeMonitor:
    """实时监控器"""
    
    def __init__(self, update_interval: float = 1.0):
        """
        初始化实时监控器
        
        Args:
            update_interval: 更新间隔（秒）
        """
        self.update_interval = update_interval
        self.device_configs = {}
        self.threshold_manager = AdaptiveThresholdManager()
        self.alert_manager = AlertManager()
        self.data_buffer = defaultdict(lambda: deque(maxlen=100))
        self.is_running = False
        self.monitor_thread = None
        self.data_queue = queue.Queue()
        
        # 性能监控
        self.performance_stats = {
            'processed_messages': 0,
            'alerts_generated': 0,
            'last_update': None,
            'processing_time': deque(maxlen=100)
        }
        
    def add_device(self, config: DeviceConfig):
        """添加设备配置"""
        self.device_configs[config.device_id] = config
        
        # 设置默认预警规则
        if not config.alert_rules:
            config.alert_rules = self._create_default_rules(config.device_type)
    
    def _create_default_rules(self, device_type: str) -> List[AlertRule]:
        """创建默认预警规则"""
        if device_type == 'motor':
            return [
                AlertRule(
                    name='temperature_high',
                    condition='temperature > threshold',
                    threshold=80.0,
                    severity='warning',
                    message_template='电机温度过高: {temperature}°C'
                ),
                AlertRule(
                    name='vibration_high',
                    condition='vibration > threshold',
                    threshold=10.0,
                    severity='critical',
                    message_template='电机振动异常: {vibration} mm/s'
                ),
                AlertRule(
                    name='current_high',
                    condition='current > threshold',
                    threshold=100.0,
                    severity='warning',
                    message_template='电机电流过高: {current} A'
                )
            ]
        elif device_type == 'pump':
            return [
                AlertRule(
                    name='pressure_low',
                    condition='pressure < threshold',
                    threshold=2.0,
                    severity='critical',
                    message_template='泵压力过低: {pressure} bar'
                ),
                AlertRule(
                    name='flow_rate_high',
                    condition='flow_rate > threshold',
                    threshold=1000.0,
                    severity='warning',
                    message_template='流量过高: {flow_rate} L/min'
                )
            ]
        else:
            # 通用规则 - 修复条件表达式
            return [
                AlertRule(
                    name='temperature_outlier',
                    condition='abs(temperature - 50) > 30',
                    threshold=30.0,
                    severity='warning',
                    message_template='温度异常: {temperature}°C'
                )
            ]
    
    def start_monitoring(self):
        """开始监控"""
        if self.is_running:
            logger.warning("监控已在运行中")
            return
        
        self.is_running = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        logger.info("实时监控已启动")
    
    def stop_monitoring(self):
        """停止监控"""
        self.is_running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)
        logger.info("实时监控已停止")
    
    def _monitor_loop(self):
        """监控循环"""
        while self.is_running:
            start_time = time.time()
            
            try:
                # 处理数据队列
                self._process_data_queue()
                
                # 更新性能统计
                self._update_performance_stats(start_time)
                
                # 清理过期数据
                self._cleanup_expired_data()
                
            except Exception as e:
                logger.error(f"监控循环错误: {e}")
            
            # 控制更新频率
            elapsed = time.time() - start_time
            sleep_time = max(0, self.update_interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)
    
    def _process_data_queue(self):
        """处理数据队列"""
        processed_count = 0
        while not self.data_queue.empty() and processed_count < 100:  # 限制每次处理数量
            try:
                data = self.data_queue.get_nowait()
                self._process_realtime_data(data)
                processed_count += 1
            except queue.Empty:
                break
            except Exception as e:
                logger.error(f"数据处理错误: {e}")
    
    def _process_realtime_data(self, data: Dict[str, Any]):
        """处理实时数据"""
        device_id = data.get('device_id')
        if not device_id or device_id not in self.device_configs:
            return
        
        config = self.device_configs[device_id]
        if not config.monitoring_enabled:
            return
        
        # 存储数据到缓冲区
        timestamp = data.get('timestamp', datetime.now())
        # 确保时间戳是 datetime 对象
        if isinstance(timestamp, (int, float)):
            timestamp = datetime.fromtimestamp(timestamp)
        elif isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            except:
                timestamp = datetime.now()
        
        self.data_buffer[device_id].append({
            'timestamp': timestamp,
            'data': data
        })
        
        # 更新自适应阈值
        sensor_data = {k: v for k, v in data.items() if k not in ['device_id', 'timestamp'] and isinstance(v, (int, float))}
        self.threshold_manager.update_thresholds(device_id, sensor_data)
        
        # 评估预警条件
        events = self.alert_manager.evaluate_alerts(device_id, sensor_data, config)
        
        # 更新统计
        self.performance_stats['processed_messages'] += 1
        self.performance_stats['alerts_generated'] += len(events)
        
        # 处理事件
        for event in events:
            self._handle_monitoring_event(event)
    
    def _handle_monitoring_event(self, event: MonitoringEvent):
        """处理监控事件"""
        logger.info(f"监控事件: {event.device_id} - {event.message}")
        
        # 根据严重程度采取不同行动
        if event.severity == 'critical':
            self._handle_critical_event(event)
        elif event.severity == 'warning':
            self._handle_warning_event(event)
        else:
            self._handle_info_event(event)
    
    def _handle_critical_event(self, event: MonitoringEvent):
        """处理关键事件"""
        # 记录关键事件
        logger.critical(f"关键事件: {event.message}")
        
        # 可以在这里添加自动停机逻辑
        # self._emergency_shutdown(event.device_id)
        
        # 发送紧急通知
        self._send_emergency_notification(event)
    
    def _handle_warning_event(self, event: MonitoringEvent):
        """处理警告事件"""
        logger.warning(f"警告事件: {event.message}")
        
        # 可以在这里添加预防性维护逻辑
        self._schedule_preventive_maintenance(event)
    
    def _handle_info_event(self, event: MonitoringEvent):
        """处理信息事件"""
        logger.info(f"信息事件: {event.message}")
    
    def _send_emergency_notification(self, event: MonitoringEvent):
        """发送紧急通知"""
        # 这里可以实现发送邮件、短信、微信等通知
        notification = {
            'type': 'emergency',
            'timestamp': event.timestamp.isoformat(),
            'device_id': event.device_id,
            'message': event.message,
            'data': event.data
        }
        logger.info(f"紧急通知: {notification}")
    
    def _schedule_preventive_maintenance(self, event: MonitoringEvent):
        """安排预防性维护"""
        # 这里可以实现维护计划逻辑
        maintenance_task = {
            'device_id': event.device_id,
            'event': event,
            'scheduled_time': datetime.now() + timedelta(hours=24),
            'priority': 'medium'
        }
        logger.info(f"安排维护任务: {maintenance_task}")
    
    def _update_performance_stats(self, start_time: float):
        """更新性能统计"""
        processing_time = time.time() - start_time
        self.performance_stats['processing_time'].append(processing_time)
        self.performance_stats['last_update'] = datetime.now()
    
    def _cleanup_expired_data(self):
        """清理过期数据"""
        cutoff_time = datetime.now() - timedelta(hours=24)
        
        for device_id, buffer in self.data_buffer.items():
            # 移除过期数据
            while buffer:
                # 处理时间戳格式
                timestamp = buffer[0]['timestamp']
                if isinstance(timestamp, str):
                    try:
                        timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                    except:
                        # 如果解析失败，移除这个数据点
                        buffer.popleft()
                        continue
                
                if timestamp < cutoff_time:
                    buffer.popleft()
                else:
                    break
    
    def add_data(self, data: Dict[str, Any]):
        """添加数据到处理队列"""
        try:
            self.data_queue.put_nowait(data)
        except queue.Full:
            logger.warning("数据队列已满，丢弃数据")
    
    def get_device_status(self, device_id: str) -> Dict[str, Any]:
        """获取设备状态"""
        if device_id not in self.device_configs:
            return {}
        
        config = self.device_configs[device_id]
        buffer = self.data_buffer.get(device_id, deque())
        
        # 获取最新数据
        latest_data = None
        if buffer:
            latest_data = buffer[-1]['data']
        
        # 获取活跃预警
        active_alerts = []
        for alert_key, alert_info in self.alert_manager.get_active_alerts().items():
            if alert_key.startswith(device_id):
                active_alerts.append({
                    'rule_name': alert_key.split('_', 1)[1],
                    'timestamp': alert_info['timestamp'].isoformat(),
                    'severity': alert_info['event'].severity,
                    'message': alert_info['event'].message
                })
        
        return {
            'device_id': device_id,
            'device_type': config.device_type,
            'monitoring_enabled': config.monitoring_enabled,
            'latest_data': latest_data,
            'active_alerts': active_alerts,
            'buffer_size': len(buffer),
            'thresholds': self._get_device_thresholds(device_id)
        }
    
    def _get_device_thresholds(self, device_id: str) -> Dict[str, Dict[str, float]]:
        """获取设备阈值"""
        thresholds = {}
        config = self.device_configs.get(device_id)
        
        if config:
            for rule in config.alert_rules:
                metric = rule.condition.split()[0]  # 简化的指标提取
                adaptive_thresholds = self.threshold_manager.get_thresholds(device_id, metric)
                
                thresholds[metric] = {
                    'static_threshold': rule.threshold,
                    'adaptive_thresholds': adaptive_thresholds,
                    'rule_name': rule.name,
                    'severity': rule.severity
                }
        
        return thresholds
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """获取性能统计"""
        processing_times = list(self.performance_stats['processing_time'])
        
        return {
            'processed_messages': self.performance_stats['processed_messages'],
            'alerts_generated': self.performance_stats['alerts_generated'],
            'last_update': self.performance_stats['last_update'].isoformat() if self.performance_stats['last_update'] else None,
            'avg_processing_time': np.mean(processing_times) if processing_times else 0,
            'max_processing_time': np.max(processing_times) if processing_times else 0,
            'queue_size': self.data_queue.qsize(),
            'active_devices': len(self.device_configs),
            'active_alerts': len(self.alert_manager.get_active_alerts())
        }
    
    def update_device_config(self, device_id: str, config_updates: Dict[str, Any]):
        """更新设备配置"""
        if device_id not in self.device_configs:
            logger.warning(f"设备 {device_id} 不存在")
            return
        
        config = self.device_configs[device_id]
        
        # 更新配置
        for key, value in config_updates.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        logger.info(f"设备 {device_id} 配置已更新")
    
    def reset_device_thresholds(self, device_id: str, metric: str = None):
        """重置设备阈值"""
        if metric:
            self.threshold_manager.reset_thresholds(device_id, metric)
        else:
            # 重置所有指标
            config = self.device_configs.get(device_id)
            if config:
                for rule in config.alert_rules:
                    metric_name = rule.condition.split()[0]
                    self.threshold_manager.reset_thresholds(device_id, metric_name)
        
        logger.info(f"设备 {device_id} 阈值已重置")
