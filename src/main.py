"""
智能工厂设备监控与预测系统 - 主程序
集成所有功能模块，提供完整的监控和预测服务
统一主入口，支持多种运行模式
"""

import asyncio
import logging
import os
import sys
import argparse
import uvicorn
from datetime import datetime
from typing import Dict, List, Optional, Any

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.feature_engineering.feature_extractor import TimeSeriesFeatureExtractor, PatternRecognizer
from src.core.llm_integration.ollama_client import OllamaClient, TimeSeriesLLMAnalyzer
from src.core.anomaly_detection.anomaly_detector import AnomalyDetector, TrendAnalyzer, EquipmentHealthAnalyzer
from src.core.multimodal_fusion.data_fusion import MultimodalDataFusion
from src.core.realtime_monitoring.realtime_monitor import RealTimeMonitor, DeviceConfig
from src.data.data_generator import EquipmentDataGenerator

# 配置日志
def setup_logging():
    """
    设置系统日志配置
    
    配置系统的日志记录功能，包括日志级别、格式和输出目标。
    支持同时输出到文件和控制台，便于调试和监控。
    
    Returns:
        logging.Logger: 配置好的日志记录器
    """
    os.makedirs('logs', exist_ok=True)  # 创建日志目录
    logging.basicConfig(
        level=logging.INFO,  # 设置日志级别为INFO
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',  # 日志格式
        handlers=[
            logging.FileHandler('logs/system.log', encoding='utf-8'),  # 文件输出处理器
            logging.StreamHandler()  # 控制台输出处理器
        ]
    )
    return logging.getLogger(__name__)  # 返回当前模块的日志记录器

logger = setup_logging()


class SmartFactoryMonitor:
    """
    智能工厂监控系统主类
    
    该类是整个智能工厂设备监控与预测系统的核心控制器，负责协调各个功能模块，
    管理系统的生命周期，提供统一的操作接口。集成了特征工程、异常检测、
    LLM分析、多模态融合和实时监控等所有核心功能。
    """
    
    def __init__(self):
        """
        初始化智能工厂监控系统
        
        创建所有核心功能模块的实例，初始化系统状态。
        """
        # 初始化核心功能模块
        self.feature_extractor = TimeSeriesFeatureExtractor()  # 时序特征提取器
        self.pattern_recognizer = PatternRecognizer()  # 模式识别器
        self.anomaly_detector = AnomalyDetector()  # 异常检测器
        self.trend_analyzer = TrendAnalyzer()  # 趋势分析器
        self.health_analyzer = EquipmentHealthAnalyzer()  # 设备健康分析器
        self.data_fusion = MultimodalDataFusion()  # 多模态数据融合器
        self.realtime_monitor = RealTimeMonitor()  # 实时监控器
        
        # 初始化LLM组件
        self.ollama_client = OllamaClient()  # Ollama客户端
        self.llm_analyzer = TimeSeriesLLMAnalyzer(self.ollama_client)  # LLM分析器
        
        # 初始化数据生成器
        self.data_generator = EquipmentDataGenerator()  # 设备数据生成器
        
        # 系统状态管理
        self.is_running = False  # 系统运行状态标志
        self.devices = {}  # 设备配置字典
        
        # 创建日志目录
        os.makedirs('logs', exist_ok=True)
        os.makedirs('data', exist_ok=True)
        os.makedirs('data/demo', exist_ok=True)
        
    async def initialize(self):
        """
        异步初始化系统
        
        执行系统的完整初始化流程，包括服务检查、设备配置、实时监控启动等。
        这是一个异步方法，支持非阻塞的系统启动过程。
        """
        logger.info("正在初始化智能工厂监控系统...")
        
        # 检查LLM服务可用性
        if not self.ollama_client.check_model_availability():
            logger.warning("Ollama服务不可用或模型未安装，部分LLM功能将不可用")
            logger.info("请运行: ollama serve && ollama pull qwen3:4b")
        
        # 初始化设备配置
        await self._setup_devices()
        
        # 启动实时监控服务
        self.realtime_monitor.start_monitoring()
        
        logger.info("系统初始化完成")
    
    async def _setup_devices(self):
        """
        设置设备配置
        
        创建默认的设备配置，包括电机、泵和压缩机等典型工业设备。
        为每个设备配置采样率和监控参数。
        """
        # 创建默认设备配置列表
        devices = [
            DeviceConfig(
                device_id="motor_001",  # 电机设备ID
                device_type="motor",  # 设备类型
                sampling_rate=1.0  # 采样率（Hz）
            ),
            DeviceConfig(
                device_id="pump_001",  # 泵设备ID
                device_type="pump",  # 设备类型
                sampling_rate=1.0  # 采样率（Hz）
            ),
            DeviceConfig(
                device_id="compressor_001",  # 压缩机设备ID
                device_type="compressor",  # 设备类型
                sampling_rate=1.0  # 采样率（Hz）
            )
        ]
        
        # 将设备配置添加到监控器和设备字典中
        for device in devices:
            self.realtime_monitor.add_device(device)  # 添加到实时监控器
            self.devices[device.device_id] = device  # 添加到设备字典
        
        logger.info(f"已配置 {len(devices)} 台设备")
    
    async def run_demo_analysis(self, simplified: bool = True):
        """运行演示分析"""
        print("\n🚀 开始运行演示分析...")
        
        # 生成演示数据
        print("📁 生成演示数据...")
        self.data_generator.save_demo_data()
        print("✅ 演示数据生成完成")
        
        # 分析每台设备
        device_count = len(self.devices)
        print(f"\n🔍 开始分析 {device_count} 台设备...")
        
        for i, device_id in enumerate(self.devices.keys(), 1):
            print(f"\n📋 设备 {i}/{device_count}")
            await self._analyze_device(device_id, simplified=simplified)
        
        print(f"\n🎉 演示分析完成！共分析了 {device_count} 台设备")
    
    async def _analyze_device(self, device_id: str, simplified: bool = True):
        """分析单个设备"""
        print(f"\n🔍 正在分析设备: {device_id}")
        
        try:
            # 读取数据
            data_path = f"data/demo/{device_id}_data.csv"
            if not os.path.exists(data_path):
                print(f"⚠️  数据文件不存在: {data_path}")
                return
            
            # 加载数据
            import pandas as pd
            data = pd.read_csv(data_path, index_col=0, parse_dates=True)
            
            # 选择数值列进行分析
            numeric_data = data.select_dtypes(include=['number'])
            
            if numeric_data.empty:
                print(f"⚠️  设备 {device_id} 没有数值数据")
                return
            
            print(f"📊 数据量: {len(data)} 个数据点")
            
            # 1. 特征工程（使用简化模式）
            print(f"🔧 提取 {device_id} 特征...")
            features = self.feature_extractor.extract_all_features(numeric_data.iloc[:, 0], simplified=simplified)
            print(f"✅ 特征提取完成，共提取 {len(features)} 个特征")
            
            # 2. 异常检测
            print(f"🚨 检测 {device_id} 异常...")
            anomaly_result = self.anomaly_detector.detect_statistical_anomalies(
                numeric_data.iloc[:, 0], method='zscore', threshold=3.0
            )
            anomaly_count = anomaly_result.sum() if hasattr(anomaly_result, 'sum') else 0
            print(f"✅ 异常检测完成，发现 {anomaly_count} 个异常点")
            
            # 3. 趋势分析
            print(f"📈 分析 {device_id} 趋势...")
            trend_result = self.trend_analyzer.analyze_trend(numeric_data.iloc[:, 0])
            print(f"✅ 趋势分析完成，趋势方向: {trend_result.get('trend_direction', '未知')}")
            
            # 4. 健康度分析
            print(f"💊 评估 {device_id} 健康度...")
            health_result = self.health_analyzer.calculate_health_score(features, device_id)
            print(f"✅ 健康度评估完成，健康等级: {health_result.get('health_level', '未知')}")
            
            # 5. LLM分析（如果可用）
            if self.ollama_client.check_model_availability():
                print(f"🤖 使用LLM分析 {device_id}...")
                try:
                    llm_analysis = self.llm_analyzer.analyze_device_health(features)
                    health_status = llm_analysis.get('health_status', '未知')
                    print(f"✅ LLM健康分析完成，健康状态: {health_status}")
                except Exception as e:
                    print(f"❌ LLM分析失败: {e}")
            else:
                print(f"⚠️  LLM服务不可用，跳过LLM分析")
            
            # 6. 预测故障风险
            if self.ollama_client.check_model_availability():
                print(f"🔮 预测 {device_id} 故障风险...")
                try:
                    maintenance_path = f"data/demo/{device_id}_maintenance.json"
                    maintenance_history = []
                    if os.path.exists(maintenance_path):
                        import json
                        with open(maintenance_path, 'r', encoding='utf-8') as f:
                            maintenance_history = json.load(f)
                    
                    prediction = self.llm_analyzer.predict_failure_risk(features, maintenance_history)
                    risk_level = prediction.get('risk_level', '未知')
                    print(f"✅ 故障风险预测完成，风险等级: {risk_level}")
                except Exception as e:
                    print(f"❌ 故障预测失败: {e}")
            
            # 7. RUL预测
            print(f"⏰ 预测 {device_id} 剩余使用寿命...")
            rul_result = self.health_analyzer.predict_remaining_useful_life(numeric_data, features)
            rul_days = rul_result.get('rul_days', '未知')
            print(f"✅ RUL预测完成，剩余使用寿命: {rul_days} 天")
            
            # 保存分析结果
            await self._save_analysis_results(device_id, {
                'features': features,
                'anomaly_result': anomaly_result.sum() if hasattr(anomaly_result, 'sum') else 0,
                'trend_result': trend_result,
                'health_result': health_result,
                'rul_result': rul_result,
                'timestamp': datetime.now().isoformat()
            })
            
            print(f"🎉 设备 {device_id} 分析完成！")
            
        except Exception as e:
            print(f"❌ 分析设备 {device_id} 时出错: {e}")
            logger.error(f"分析设备 {device_id} 时出错: {e}")
    
    async def _save_analysis_results(self, device_id: str, results: Dict[str, Any]):
        """保存分析结果"""
        import json
        
        os.makedirs('data/results', exist_ok=True)
        results_path = f"data/results/{device_id}_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        # 转换numpy类型为Python原生类型
        def convert_types(obj):
            if isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_types(item) for item in obj]
            elif hasattr(obj, 'item'):  # numpy scalar
                return obj.item()
            elif hasattr(obj, 'tolist'):  # numpy array
                return obj.tolist()
            else:
                return obj
        
        converted_results = convert_types(results)
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(converted_results, f, ensure_ascii=False, indent=2)
        
        logger.info(f"分析结果已保存: {results_path}")
    
    async def run_realtime_demo(self):
        """运行实时监控演示"""
        print("\n📡 开始实时监控演示...")
        print("模拟实时数据流，演示监控功能...")
        
        # 模拟实时数据流（减少数据量）
        for i in range(20):  # 模拟20个数据点
            print(f"\n📊 第 {i+1}/20 轮数据")
            
            for device_id in self.devices.keys():
                # 生成模拟实时数据
                mock_data = self._generate_mock_realtime_data(device_id, i)
                
                # 添加到实时监控
                self.realtime_monitor.add_data(mock_data)
                
                # 每5个数据点显示一次状态
                if i % 5 == 0:
                    status = self.realtime_monitor.get_device_status(device_id)
                    latest_data = status.get('latest_data', {})
                    if latest_data:
                        print(f"  📋 {device_id}: 温度={latest_data.get('temperature', 0):.1f}°C")
            
            # 等待0.5秒
            await asyncio.sleep(0.5)
        
        # 显示性能统计
        stats = self.realtime_monitor.get_performance_stats()
        print(f"\n📈 实时监控性能统计:")
        print(f"  处理消息数: {stats.get('processed_messages', 0)}")
        print(f"  生成预警数: {stats.get('alerts_generated', 0)}")
        print(f"  平均处理时间: {stats.get('avg_processing_time', 0):.3f}秒")
        
        print("✅ 实时监控演示完成")
    
    def _generate_mock_realtime_data(self, device_id: str, iteration: int) -> Dict[str, Any]:
        """生成模拟实时数据"""
        import random
        
        device_type = self.devices[device_id].device_type
        
        if device_type == 'motor':
            # 模拟电机数据，逐渐恶化
            base_temp = 45 + iteration * 0.1 + random.uniform(-2, 2)
            base_vib = 2 + iteration * 0.05 + random.uniform(-0.5, 0.5)
            base_current = 50 + iteration * 0.2 + random.uniform(-3, 3)
            
            return {
                'device_id': device_id,
                'timestamp': datetime.now().isoformat(),
                'temperature': base_temp,
                'vibration': base_vib,
                'current': base_current,
                'pressure': 5.0 + random.uniform(-0.5, 0.5)
            }
        
        elif device_type == 'pump':
            # 模拟泵数据
            base_flow = 500 - iteration * 0.5 + random.uniform(-30, 30)
            base_pressure = 6.0 - iteration * 0.01 + random.uniform(-0.3, 0.3)
            
            return {
                'device_id': device_id,
                'timestamp': datetime.now().isoformat(),
                'flow_rate': base_flow,
                'pressure': base_pressure,
                'temperature': 40 + random.uniform(-2, 2),
                'vibration': 1.5 + random.uniform(-0.3, 0.3)
            }
        
        else:  # compressor
            # 模拟压缩机数据
            base_pressure = 8.0 + iteration * 0.02 + random.uniform(-0.4, 0.4)
            base_temp = 55 + iteration * 0.15 + random.uniform(-3, 3)
            
            return {
                'device_id': device_id,
                'timestamp': datetime.now().isoformat(),
                'pressure': base_pressure,
                'temperature': base_temp,
                'vibration': 3.0 + random.uniform(-0.6, 0.6),
                'current': 60 + random.uniform(-4, 4)
            }
    
    async def run_multimodal_demo(self):
        """运行多模态数据融合演示"""
        print("\n🔗 开始多模态数据融合演示...")
        
        # 检查依赖是否可用
        if not self._check_multimodal_dependencies():
            print("⚠️  多模态功能依赖包不可用，跳过演示")
            print("💡 提示：安装完整依赖包可启用多模态功能")
            return {}
        
        try:
            # 生成模拟数据
            import pandas as pd
            
            # 传感器数据
            sensor_data = pd.DataFrame({
                'temperature': [45, 46, 47, 48, 49],
                'vibration': [2.1, 2.2, 2.3, 2.4, 2.5],
                'current': [51, 52, 53, 54, 55]
            })
            
            print("📊 准备传感器数据...")
            
            # 图像和音频路径（使用演示数据）
            image_paths = {}
            audio_paths = {}
            
            # 检查文件是否存在
            for device_id in self.devices.keys():
                image_path = f'data/demo/images/{device_id}.png'
                audio_path = f'data/demo/audio/{device_id}.wav'
                
                if os.path.exists(image_path):
                    image_paths[device_id] = image_path
                
                if os.path.exists(audio_path):
                    audio_paths[device_id] = audio_path
            
            print(f"📷 图像文件: {len(image_paths)} 个")
            print(f"🎵 音频文件: {len(audio_paths)} 个")
            
            # 执行多模态融合
            fusion_result = self.data_fusion.fuse_multimodal_data(
                sensor_data=sensor_data,
                image_paths=image_paths if image_paths else None,
                audio_paths=audio_paths if audio_paths else None
            )
            
            assessment = fusion_result.get('overall_assessment', {})
            print(f"✅ 多模态融合完成")
            print(f"  健康度评分: {assessment.get('overall_health_score', 0):.2f}")
            print(f"  风险等级: {assessment.get('risk_level', '未知')}")
            
            return fusion_result
            
        except Exception as e:
            print(f"❌ 多模态演示失败: {e}")
            return {}
    
    def _check_multimodal_dependencies(self):
        """检查多模态功能依赖"""
        try:
            # 检查OpenCV
            import cv2
            # 检查PIL
            from PIL import Image
            # 检查librosa
            import librosa
            return True
        except ImportError:
            return False
    
    async def shutdown(self):
        """关闭系统"""
        logger.info("正在关闭系统...")
        
        # 停止实时监控
        self.realtime_monitor.stop_monitoring()
        
        self.is_running = False
        logger.info("系统已关闭")


def check_ollama_service():
    """检查Ollama服务状态"""
    print("=" * 60)
    print("检查Ollama服务状态")
    print("=" * 60)
    
    try:
        client = OllamaClient()
        
        if client.check_model_availability():
            print("✅ Ollama服务运行正常")
            print("✅ Qwen3:4b模型已安装")
            return True
        else:
            print("❌ Ollama服务不可用或模型未安装")
            print("\n请执行以下命令:")
            print("1. ollama serve")
            print("2. ollama pull qwen3:4b")
            return False
    except Exception as e:
        print(f"❌ 检查失败: {e}")
        return False


def generate_demo_data():
    """生成演示数据"""
    print("=" * 60)
    print("智能工厂设备监控与预测系统 - 数据生成")
    print("=" * 60)
    
    generator = EquipmentDataGenerator()
    generator.save_demo_data()
    
    print("\n演示数据生成完成！")
    print("数据位置: data/demo/")
    print("- 时序数据: *.csv")
    print("- 维护历史: *.json") 
    print("- 图像数据: images/")
    print("- 音频数据: audio/")


async def run_full_demo():
    """运行完整演示"""
    print("=" * 60)
    print("智能工厂设备监控与预测系统 - 完整功能演示")
    print("=" * 60)
    
    print("正在运行完整的系统演示...")
    print("包括:")
    print("- 时序数据特征工程与模式识别")
    print("- LLM在时序预测中的应用")
    print("- 异常检测与趋势分析")
    print("- 多模态时序数据融合")
    print("- 实时监控与自适应调整机制")
    print()
    
    monitor = SmartFactoryMonitor()
    
    try:
        # 初始化系统
        await monitor.initialize()
        
        # 运行演示分析
        await monitor.run_demo_analysis()
        
        # 运行多模态演示
        await monitor.run_multimodal_demo()
        
        # 运行实时监控演示
        await monitor.run_realtime_demo()
        
    except KeyboardInterrupt:
        logger.info("接收到中断信号，正在关闭系统...")
    except Exception as e:
        logger.error(f"系统运行错误: {e}")
    finally:
        await monitor.shutdown()


def run_api_server():
    """运行API服务器"""
    print("=" * 60)
    print("智能工厂设备监控与预测系统 - API服务器")
    print("=" * 60)
    
    print("正在启动API服务器...")
    print("API文档: http://localhost:8000/docs")
    print("健康检查: http://localhost:8000/health")
    print("按 Ctrl+C 停止服务器")
    print()
    
    # 导入并启动FastAPI应用
    from src.api.fastapi_app import app
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False
    )


def run_gui():
    """运行Streamlit Web界面"""
    print("=" * 60)
    print("智能工厂设备监控与预测系统 - Web界面")
    print("=" * 60)
    
    print("正在启动Web界面...")
    print("界面地址: http://localhost:8501")
    print("按 Ctrl+C 停止服务")
    print()
    
    try:
        import streamlit.web.cli as stcli
        import sys
        
        # 获取Streamlit应用路径
        app_path = os.path.join(os.path.dirname(__file__), "gui", "streamlit_app.py")
        
        if not os.path.exists(app_path):
            print(f"❌ Streamlit应用文件不存在: {app_path}")
            return
        
        # 启动Streamlit应用
        sys.argv = [
            "streamlit", 
            "run", 
            app_path,
            "--server.port", "8501",
            "--server.address", "localhost"
        ]
        
        stcli.main()
        
    except ImportError:
        print("❌ Streamlit未安装，请运行: pip install streamlit")
    except Exception as e:
        print(f"❌ 启动Web界面失败: {e}")
        print("💡 提示：可以尝试手动运行: streamlit run src/gui/streamlit_app.py")


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="智能工厂设备监控与预测系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python src/main.py                    # 运行完整演示（默认）
  python src/main.py --mode demo        # 运行完整演示
  python src/main.py --mode gui         # 启动Web界面
  python src/main.py --mode data        # 生成演示数据
  python src/main.py --mode check       # 检查Ollama服务
  python src/main.py --mode api         # 启动API服务器
  python src/main.py --mode all         # 运行所有功能
        """
    )
    
    parser.add_argument(
        '--mode',
        choices=['demo', 'gui', 'data', 'check', 'api', 'all'],
        default='demo',
        help='运行模式 (默认: demo)'
    )
    
    return parser.parse_args()


async def main():
    """主函数"""
    args = parse_arguments()
    
    # 创建必要的目录
    os.makedirs('logs', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    os.makedirs('data/demo', exist_ok=True)
    os.makedirs('data/results', exist_ok=True)
    
    if args.mode == 'check':
        # 检查Ollama服务
        check_ollama_service()
        
    elif args.mode == 'data':
        # 生成演示数据
        generate_demo_data()
        
    elif args.mode == 'api':
        # 启动API服务器
        run_api_server()
        
    elif args.mode == 'gui':
        # 启动Web界面
        run_gui()
        
    elif args.mode == 'demo':
        # 运行完整演示
        await run_full_demo()
        
    elif args.mode == 'all':
        # 运行所有功能
        print("运行完整演示流程...\n")
        
        # 1. 检查Ollama服务
        if not check_ollama_service():
            print("\n⚠️  Ollama服务不可用，部分LLM功能将不可用")
        print()
        
        # 2. 生成演示数据
        generate_demo_data()
        print()
        
        # 3. 运行完整演示
        await run_full_demo()


def main_sync():
    """同步主函数，用于非异步模式"""
    args = parse_arguments()
    
    # 创建必要的目录
    os.makedirs('logs', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    os.makedirs('data/demo', exist_ok=True)
    os.makedirs('data/results', exist_ok=True)
    
    if args.mode == 'check':
        # 检查Ollama服务
        check_ollama_service()
        
    elif args.mode == 'data':
        # 生成演示数据
        generate_demo_data()
        
    elif args.mode == 'api':
        # 启动API服务器
        run_api_server()
        
    elif args.mode == 'gui':
        # 启动Web界面
        run_gui()


if __name__ == "__main__":
    # 运行主程序
    try:
        # 检查是否需要异步运行
        args = parse_arguments()
        
        # 对于同步模式，直接调用同步函数
        if args.mode in ['check', 'data', 'api', 'gui']:
            main_sync()
        else:
            # 对于异步模式，使用 asyncio.run()
            asyncio.run(main())
            
    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"\n程序运行错误: {e}")
        logger.error(f"主程序运行错误: {e}", exc_info=True)
