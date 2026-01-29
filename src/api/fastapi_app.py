"""
FastAPI应用接口
提供RESTful API服务
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional, Any
import asyncio
import logging
from datetime import datetime

# 导入核心模块
from src.core.feature_engineering.feature_extractor import TimeSeriesFeatureExtractor
from src.core.llm_integration.ollama_client import OllamaClient, TimeSeriesLLMAnalyzer
from src.core.anomaly_detection.anomaly_detector import AnomalyDetector, TrendAnalyzer
from src.core.multimodal_fusion.data_fusion import MultimodalDataFusion
from src.core.realtime_monitoring.realtime_monitor import RealTimeMonitor, DeviceConfig
from src.utils.config_loader import config

logger = logging.getLogger(__name__)

# 创建FastAPI应用
app = FastAPI(
    title="智能工厂设备监控与预测系统",
    description="基于大模型的智能工厂设备监控与预测API",
    version="1.0.0"
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局变量
monitor = None
llm_analyzer = None
data_fusion = None


@app.on_event("startup")
async def startup_event():
    """应用启动事件"""
    global monitor, llm_analyzer, data_fusion
    
    logger.info("正在启动API服务...")
    
    # 初始化组件
    monitor = RealTimeMonitor(
        update_interval=config.get('realtime_monitoring.update_interval', 1.0)
    )
    
    # 初始化LLM分析器
    ollama_client = OllamaClient(
        base_url=config.get('llm.ollama.base_url', 'http://localhost:11434'),
        model_name=config.get('llm.ollama.model_name', 'qwen3:4b')
    )
    llm_analyzer = TimeSeriesLLMAnalyzer(ollama_client)
    
    # 初始化数据融合器
    data_fusion = MultimodalDataFusion()
    
    # 启动监控
    monitor.start_monitoring()
    
    logger.info("API服务启动完成")


@app.on_event("shutdown")
async def shutdown_event():
    """应用关闭事件"""
    global monitor
    
    if monitor:
        monitor.stop_monitoring()
    
    logger.info("API服务已关闭")


# 数据模型
class DeviceData(BaseModel):
    """设备数据模型"""
    device_id: str
    timestamp: Optional[str] = None
    data: Dict[str, float]


class AnalysisRequest(BaseModel):
    """分析请求模型"""
    device_id: str
    data: List[Dict[str, float]]
    include_llm_analysis: bool = True


class MultimodalRequest(BaseModel):
    """多模态数据请求模型"""
    sensor_data: List[Dict[str, float]]
    image_paths: Optional[Dict[str, str]] = None
    audio_paths: Optional[Dict[str, str]] = None


class DeviceConfigRequest(BaseModel):
    """设备配置请求模型"""
    device_id: str
    device_type: str
    sampling_rate: float = 1.0
    alert_rules: Optional[List[Dict[str, Any]]] = None


# API端点
@app.get("/")
async def root():
    """根路径"""
    return {
        "message": "智能工厂设备监控与预测系统API",
        "version": "1.0.0",
        "status": "running",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    global monitor
    
    status = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "components": {
            "realtime_monitor": "running" if monitor and monitor.is_running else "stopped",
            "llm_service": "available" if llm_analyzer and llm_analyzer.client.check_model_availability() else "unavailable"
        }
    }
    
    if monitor:
        stats = monitor.get_performance_stats()
        status["performance"] = stats
    
    return status


@app.post("/devices")
async def add_device(config_request: DeviceConfigRequest):
    """添加设备"""
    global monitor
    
    if not monitor:
        raise HTTPException(status_code=500, detail="监控服务未启动")
    
    device_config = DeviceConfig(
        device_id=config_request.device_id,
        device_type=config_request.device_type,
        sampling_rate=config_request.sampling_rate
    )
    
    monitor.add_device(device_config)
    
    return {
        "message": f"设备 {config_request.device_id} 添加成功",
        "device_id": config_request.device_id,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/devices")
async def get_devices():
    """获取所有设备"""
    global monitor
    
    if not monitor:
        raise HTTPException(status_code=500, detail="监控服务未启动")
    
    devices = {}
    for device_id in monitor.device_configs.keys():
        status = monitor.get_device_status(device_id)
        devices[device_id] = status
    
    return {
        "devices": devices,
        "count": len(devices),
        "timestamp": datetime.now().isoformat()
    }


@app.get("/devices/{device_id}")
async def get_device_status(device_id: str):
    """获取设备状态"""
    global monitor
    
    if not monitor:
        raise HTTPException(status_code=500, detail="监控服务未启动")
    
    if device_id not in monitor.device_configs:
        raise HTTPException(status_code=404, detail=f"设备 {device_id} 不存在")
    
    status = monitor.get_device_status(device_id)
    return status


@app.post("/devices/{device_id}/data")
async def add_device_data(device_id: str, device_data: DeviceData):
    """添加设备数据"""
    global monitor
    
    if not monitor:
        raise HTTPException(status_code=500, detail="监控服务未启动")
    
    if device_id not in monitor.device_configs:
        raise HTTPException(status_code=404, detail=f"设备 {device_id} 不存在")
    
    # 添加时间戳
    data = device_data.data.copy()
    data['device_id'] = device_id
    data['timestamp'] = device_data.timestamp or datetime.now().isoformat()
    
    # 添加到监控队列
    monitor.add_data(data)
    
    return {
        "message": f"设备 {device_id} 数据添加成功",
        "timestamp": datetime.now().isoformat()
    }


@app.post("/analysis/features")
async def analyze_features(request: AnalysisRequest):
    """特征分析"""
    try:
        import pandas as pd
        
        # 转换为DataFrame
        df = pd.DataFrame(request.data)
        if df.empty:
            raise HTTPException(status_code=400, detail="数据为空")
        
        # 特征提取
        feature_extractor = TimeSeriesFeatureExtractor()
        
        # 对每个数值列提取特征
        features = {}
        for column in df.select_dtypes(include=['number']).columns:
            features[column] = feature_extractor.extract_all_features(df[column])
        
        result = {
            "device_id": request.device_id,
            "features": features,
            "timestamp": datetime.now().isoformat()
        }
        
        # LLM分析
        if request.include_llm_analysis and llm_analyzer:
            try:
                # 使用第一个数值列进行分析
                first_column = list(features.keys())[0]
                llm_analysis = llm_analyzer.analyze_device_health(features[first_column])
                result["llm_analysis"] = llm_analysis
            except Exception as e:
                logger.error(f"LLM分析失败: {e}")
                result["llm_analysis"] = {"error": str(e)}
        
        return result
        
    except Exception as e:
        logger.error(f"特征分析失败: {e}")
        raise HTTPException(status_code=500, detail=f"分析失败: {str(e)}")


@app.post("/analysis/anomaly")
async def detect_anomalies(request: AnalysisRequest):
    """异常检测"""
    try:
        import pandas as pd
        
        # 转换为DataFrame
        df = pd.DataFrame(request.data)
        if df.empty:
            raise HTTPException(status_code=400, detail="数据为空")
        
        # 异常检测
        anomaly_detector = AnomalyDetector()
        
        # 训练模型
        numeric_df = df.select_dtypes(include=['number'])
        anomaly_detector.fit(numeric_df)
        
        # 检测异常
        result_df = anomaly_detector.detect_anomalies(numeric_df)
        
        # 统计异常
        anomaly_count = result_df['is_anomaly'].sum()
        anomaly_indices = result_df[result_df['is_anomaly']].index.tolist()
        
        return {
            "device_id": request.device_id,
            "anomaly_count": int(anomaly_count),
            "anomaly_indices": anomaly_indices,
            "anomaly_rate": float(anomaly_count / len(result_df)),
            "anomaly_data": result_df.to_dict('records'),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"异常检测失败: {e}")
        raise HTTPException(status_code=500, detail=f"异常检测失败: {str(e)}")


@app.post("/analysis/trend")
async def analyze_trends(request: AnalysisRequest):
    """趋势分析"""
    try:
        import pandas as pd
        
        # 转换为DataFrame
        df = pd.DataFrame(request.data)
        if df.empty:
            raise HTTPException(status_code=400, detail="数据为空")
        
        # 趋势分析
        trend_analyzer = TrendAnalyzer()
        
        trends = {}
        for column in df.select_dtypes(include=['number']).columns:
            trends[column] = trend_analyzer.analyze_trend(df[column])
        
        return {
            "device_id": request.device_id,
            "trends": trends,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"趋势分析失败: {e}")
        raise HTTPException(status_code=500, detail=f"趋势分析失败: {str(e)}")


@app.post("/analysis/multimodal")
async def analyze_multimodal(request: MultimodalRequest):
    """多模态数据分析"""
    try:
        global data_fusion
        
        if not data_fusion:
            raise HTTPException(status_code=500, detail="数据融合服务未启动")
        
        import pandas as pd
        
        # 转换传感器数据
        sensor_df = pd.DataFrame(request.sensor_data)
        
        # 执行多模态融合
        fusion_result = data_fusion.fuse_multimodal_data(
            sensor_data=sensor_df,
            image_paths=request.image_paths,
            audio_paths=request.audio_paths
        )
        
        return fusion_result
        
    except Exception as e:
        logger.error(f"多模态分析失败: {e}")
        raise HTTPException(status_code=500, detail=f"多模态分析失败: {str(e)}")


@app.get("/alerts")
async def get_alerts():
    """获取活跃预警"""
    global monitor
    
    if not monitor:
        raise HTTPException(status_code=500, detail="监控服务未启动")
    
    alerts = monitor.alert_manager.get_active_alerts()
    
    return {
        "alerts": alerts,
        "count": len(alerts),
        "timestamp": datetime.now().isoformat()
    }


@app.delete("/alerts/{device_id}/{rule_name}")
async def clear_alert(device_id: str, rule_name: str):
    """清除预警"""
    global monitor
    
    if not monitor:
        raise HTTPException(status_code=500, detail="监控服务未启动")
    
    monitor.alert_manager.clear_alert(device_id, rule_name)
    
    return {
        "message": f"设备 {device_id} 的预警 {rule_name} 已清除",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/performance")
async def get_performance_stats():
    """获取性能统计"""
    global monitor
    
    if not monitor:
        raise HTTPException(status_code=500, detail="监控服务未启动")
    
    stats = monitor.get_performance_stats()
    return stats


@app.post("/llm/analyze")
async def llm_analysis(request: AnalysisRequest):
    """LLM分析"""
    global llm_analyzer
    
    if not llm_analyzer:
        raise HTTPException(status_code=500, detail="LLM服务未启动")
    
    if not llm_analyzer.client.check_model_availability():
        raise HTTPException(status_code=503, detail="LLM模型不可用")
    
    try:
        import pandas as pd
        
        # 转换为DataFrame
        df = pd.DataFrame(request.data)
        if df.empty:
            raise HTTPException(status_code=400, detail="数据为空")
        
        # 提取特征
        feature_extractor = TimeSeriesFeatureExtractor()
        features = feature_extractor.extract_all_features(df.iloc[:, 0])
        
        # LLM分析
        analysis_result = llm_analyzer.analyze_device_health(features)
        
        return {
            "device_id": request.device_id,
            "analysis": analysis_result,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"LLM分析失败: {e}")
        raise HTTPException(status_code=500, detail=f"LLM分析失败: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    
    # 从配置获取API设置
    host = config.get('api.host', '0.0.0.0')
    port = config.get('api.port', 8000)
    workers = config.get('api.workers', 1)
    
    # 启动服务
    uvicorn.run(
        "src.api.fastapi_app:app",
        host=host,
        port=port,
        workers=workers,
        reload=config.get('system.debug', False)
    )
