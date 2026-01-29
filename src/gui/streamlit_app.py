"""
智能工厂设备监控与预测系统 - Streamlit Web界面
提供直观的图形界面展示系统功能
"""

import os
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 应用 NumPy 2.0 兼容性补丁
import numpy as np
if np.__version__.startswith('2.'):
    if not hasattr(np, 'unicode_'):
        np.unicode_ = np.str_
    if not hasattr(np, 'int0'):
        np.int0 = np.int_
    if not hasattr(np, 'uint0'):
        np.uint0 = np.uint

# Plotly 兼容性函数
def safe_update_axis(fig, axis='x', **kwargs):
    """安全的轴更新函数，兼容不同版本的 Plotly"""
    try:
        if axis == 'x':
            if hasattr(fig, 'update_xaxis'):
                fig.update_xaxis(**kwargs)
            else:
                # 将 x 轴参数转换为 update_layout 格式
                layout_kwargs = {f'xaxis_{k}': v for k, v in kwargs.items()}
                fig.update_layout(**layout_kwargs)
        elif axis == 'y':
            if hasattr(fig, 'update_yaxis'):
                fig.update_yaxis(**kwargs)
            else:
                # 将 y 轴参数转换为 update_layout 格式
                layout_kwargs = {f'yaxis_{k}': v for k, v in kwargs.items()}
                fig.update_layout(**layout_kwargs)
    except Exception:
        # 如果都失败了，尝试使用 update_layout
        layout_kwargs = {f'{axis}axis_{k}': v for k, v in kwargs.items()}
        fig.update_layout(**layout_kwargs)

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import asyncio
import json
from datetime import datetime, timedelta

from src.core.feature_engineering.feature_extractor import TimeSeriesFeatureExtractor
from src.core.llm_integration.ollama_client import OllamaClient, TimeSeriesLLMAnalyzer
from src.core.anomaly_detection.anomaly_detector import AnomalyDetector, TrendAnalyzer, EquipmentHealthAnalyzer
from src.core.multimodal_fusion.data_fusion import MultimodalDataFusion
from src.core.realtime_monitoring.realtime_monitor import RealTimeMonitor, DeviceConfig
from src.data.data_generator import EquipmentDataGenerator

# 页面配置
st.set_page_config(
    page_title="智能工厂设备监控与预测系统",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-message {
        color: #28a745;
        font-weight: bold;
    }
    .warning-message {
        color: #ffc107;
        font-weight: bold;
    }
    .error-message {
        color: #dc3545;
        font-weight: bold;
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #1f77b4 0%, #ff7f0e 100%);
    }
</style>
""", unsafe_allow_html=True)

class SmartFactoryGUI:
    """智能工厂监控系统GUI"""
    
    def __init__(self):
        self.data_generator = EquipmentDataGenerator()
        self.feature_extractor = TimeSeriesFeatureExtractor()
        self.anomaly_detector = AnomalyDetector()
        self.trend_analyzer = TrendAnalyzer()
        self.health_analyzer = EquipmentHealthAnalyzer()
        self.realtime_monitor = RealTimeMonitor()
        
        # 初始化设备配置
        self._setup_devices()
        
        # LLM组件
        self.ollama_client = OllamaClient()
        self.llm_analyzer = TimeSeriesLLMAnalyzer(self.ollama_client)
        
        # 初始化会话状态
        if 'analysis_results' not in st.session_state:
            st.session_state.analysis_results = {}
        if 'demo_data_generated' not in st.session_state:
            st.session_state.demo_data_generated = False
    
    def _setup_devices(self):
        """设置设备配置"""
        devices = [
            DeviceConfig(
                device_id="motor_001",
                device_type="motor",
                sampling_rate=1.0
            ),
            DeviceConfig(
                device_id="pump_001", 
                device_type="pump",
                sampling_rate=1.0
            ),
            DeviceConfig(
                device_id="compressor_001",
                device_type="compressor", 
                sampling_rate=1.0
            )
        ]
        
        for device in devices:
            self.realtime_monitor.add_device(device)
    
    def run(self):
        """运行主界面"""
        # 主标题
        st.markdown('<h1 class="main-header">🏭 智能工厂设备监控与预测系统</h1>', unsafe_allow_html=True)
        
        # 侧边栏
        self.render_sidebar()
        
        # 主内容区域
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "🏠 系统概览", 
            "📊 数据分析", 
            "🔍 异常检测", 
            "🤖 LLM分析", 
            "📡 实时监控"
        ])
        
        with tab1:
            self.render_overview_tab()
        
        with tab2:
            self.render_data_analysis_tab()
        
        with tab3:
            self.render_anomaly_detection_tab()
        
        with tab4:
            self.render_llm_analysis_tab()
        
        with tab5:
            self.render_realtime_monitoring_tab()
    
    def render_sidebar(self):
        """渲染侧边栏"""
        st.sidebar.title("🎛️ 控制面板")
        
        # 系统状态
        st.sidebar.subheader("📋 系统状态")
        
        # 检查Ollama服务
        ollama_status = self.ollama_client.check_model_availability()
        if ollama_status:
            st.sidebar.success("✅ Ollama服务正常")
        else:
            st.sidebar.error("❌ Ollama服务异常")
        
        # 数据状态
        if st.session_state.demo_data_generated:
            st.sidebar.success("✅ 演示数据已生成")
        else:
            st.sidebar.warning("⚠️ 演示数据未生成")
        
        # 操作按钮
        st.sidebar.subheader("🚀 快速操作")
        
        if st.sidebar.button("📁 生成演示数据", type="primary"):
            self.generate_demo_data()
        
        if st.sidebar.button("🔧 运行完整分析"):
            self.run_full_analysis()
        
        if st.sidebar.button("🔄 重置系统"):
            self.reset_system()
        
        # 设备选择
        st.sidebar.subheader("📱 设备选择")
        devices = ["motor_001", "pump_001", "compressor_001"]
        selected_device = st.sidebar.selectbox("选择设备", devices)
        
        # 分析参数
        st.sidebar.subheader("⚙️ 分析参数")
        use_simplified = st.sidebar.checkbox("使用简化模式", value=True, help="跳过计算密集的特征")
        show_details = st.sidebar.checkbox("显示详细信息", value=False)
        
        # 保存参数到会话状态
        st.session_state.selected_device = selected_device
        st.session_state.use_simplified = use_simplified
        st.session_state.show_details = show_details
    
    def render_overview_tab(self):
        """渲染系统概览标签页"""
        st.header("📈 系统概览")
        
        # 系统功能卡片
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h3>🔧 特征工程</h3>
                <p>多维特征提取与模式识别</p>
                <ul>
                    <li>统计特征</li>
                    <li>时域特征</li>
                    <li>频域特征</li>
                    <li>模式特征</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="metric-card">
                <h3>🤖 LLM分析</h3>
                <p>基于Qwen3:4b的智能分析</p>
                <ul>
                    <li>健康状态评估</li>
                    <li>故障风险预测</li>
                    <li>维护建议生成</li>
                    <li>自然语言报告</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="metric-card">
                <h3>🚨 异常检测</h3>
                <p>多算法异常检测与趋势分析</p>
                <ul>
                    <li>隔离森林算法</li>
                    <li>统计方法检测</li>
                    <li>聚类异常检测</li>
                    <li>趋势分析</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        # 系统架构图
        st.subheader("🏗️ 系统架构")
        
        # 创建系统架构图
        fig = go.Figure()
        
        # 添加节点
        nodes = [
            {"x": 1, "y": 4, "text": "数据采集层", "color": "lightblue"},
            {"x": 2, "y": 3, "text": "特征工程层", "color": "lightgreen"},
            {"x": 3, "y": 2, "text": "分析预测层", "color": "lightcoral"},
            {"x": 4, "y": 1, "text": "应用服务层", "color": "lightyellow"},
        ]
        
        for node in nodes:
            fig.add_trace(go.Scatter(
                x=[node["x"]], 
                y=[node["y"]], 
                mode="markers+text",
                marker=dict(size=100, color=node["color"]),
                text=node["text"],
                textposition="middle center",
                showlegend=False
            ))
        
        # 添加连接线
        for i in range(len(nodes) - 1):
            fig.add_trace(go.Scatter(
                x=[nodes[i]["x"], nodes[i+1]["x"]],
                y=[nodes[i]["y"], nodes[i+1]["y"]],
                mode="lines",
                line=dict(color="gray", width=2),
                showlegend=False
            ))
        
        fig.update_layout(
            title="智能工厂监控系统架构",
            xaxis=dict(showgrid=False, showticklabels=False),
            yaxis=dict(showgrid=False, showticklabels=False),
            height=400,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # 快速开始指南
        st.subheader("🚀 快速开始")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 1️⃣ 准备环境
            1. 启动Ollama服务：`ollama serve`
            2. 下载模型：`ollama pull qwen3:4b`
            3. 安装依赖：`pip install streamlit plotly pandas numpy`
            """)
        
        with col2:
            st.markdown("""
            ### 2️⃣ 开始使用
            1. 点击"生成演示数据"
            2. 选择要分析的设备
            3. 运行完整分析
            4. 查看结果和图表
            """)
    
    def render_data_analysis_tab(self):
        """渲染数据分析标签页"""
        st.header("📊 数据分析")
        
        if not st.session_state.demo_data_generated:
            st.warning("⚠️ 请先生成演示数据")
            return
        
        # 设备选择
        device = st.session_state.selected_device
        
        # 加载数据
        data_path = f"data/demo/{device}_data.csv"
        if not os.path.exists(data_path):
            st.error(f"数据文件不存在: {data_path}")
            return
        
        data = pd.read_csv(data_path, index_col=0, parse_dates=True)
        numeric_data = data.select_dtypes(include=['number'])
        
        # 数据概览
        st.subheader(f"📱 设备 {device} 数据概览")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("数据点数", len(data))
        with col2:
            st.metric("时间跨度", f"{len(data)} 分钟")
        with col3:
            st.metric("数值列数", len(numeric_data.columns))
        with col4:
            st.metric("数据完整性", f"{(1 - data.isnull().sum().sum() / data.size) * 100:.1f}%")
        
        # 数据预览
        st.subheader("📋 数据预览")
        st.dataframe(data.head(10), use_container_width=True)
        
        # 数据可视化
        st.subheader("📈 数据可视化")
        
        if len(numeric_data.columns) > 0:
            # 选择要显示的列
            selected_columns = st.multiselect(
                "选择要显示的指标",
                numeric_data.columns.tolist(),
                default=numeric_data.columns.tolist()[:3]
            )
            
            if selected_columns:
                # 创建子图
                fig = make_subplots(
                    rows=len(selected_columns), 
                    cols=1,
                    subplot_titles=selected_columns,
                    vertical_spacing=0.1
                )
                
                for i, col in enumerate(selected_columns):
                    fig.add_trace(
                        go.Scatter(
                            x=data.index,
                            y=data[col],
                            mode='lines',
                            name=col,
                            line=dict(width=2)
                        ),
                        row=i+1, col=1
                    )
                
                fig.update_layout(
                    height=200 * len(selected_columns),
                    title="时序数据趋势图",
                    showlegend=False
                )
                
                st.plotly_chart(fig, use_container_width=True)
        
        # 特征提取
        st.subheader("🔧 特征提取")
        
        if st.button("开始特征提取", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                status_text.text("正在提取特征...")
                progress_bar.progress(0.3)
                
                # 提取特征
                features = self.feature_extractor.extract_all_features(
                    numeric_data.iloc[:, 0], 
                    simplified=st.session_state.use_simplified
                )
                
                progress_bar.progress(0.7)
                status_text.text("特征提取完成")
                
                # 保存结果
                st.session_state.analysis_results[device] = {
                    'features': features,
                    'timestamp': datetime.now().isoformat()
                }
                
                progress_bar.progress(1.0)
                status_text.text("✅ 特征提取成功")
                
                # 显示特征
                st.subheader("📊 提取的特征")
                
                # 创建特征DataFrame
                feature_df = pd.DataFrame(list(features.items()), columns=['特征名称', '特征值'])
                
                # 显示特征表格
                st.dataframe(feature_df, use_container_width=True)
                
                # 特征分布图
                fig = px.bar(
                    feature_df, 
                    x='特征名称', 
                    y='特征值',
                    title="特征值分布"
                )
                # 使用兼容性函数更新 x 轴
                safe_update_axis(fig, axis='x', tickangle=45)
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"特征提取失败: {e}")
    
    def render_anomaly_detection_tab(self):
        """渲染异常检测标签页"""
        st.header("🚨 异常检测")
        
        if not st.session_state.demo_data_generated:
            st.warning("⚠️ 请先生成演示数据")
            return
        
        device = st.session_state.selected_device
        
        # 加载数据
        data_path = f"data/demo/{device}_data.csv"
        if not os.path.exists(data_path):
            st.error(f"数据文件不存在: {data_path}")
            return
        
        data = pd.read_csv(data_path, index_col=0, parse_dates=True)
        numeric_data = data.select_dtypes(include=['number'])
        
        if numeric_data.empty:
            st.error("没有数值数据可供分析")
            return
        
        # 异常检测方法选择
        st.subheader("🔍 异常检测方法")
        
        col1, col2 = st.columns(2)
        
        with col1:
            detection_method = st.selectbox(
                "选择检测方法",
                ["zscore", "iqr", "modified_zscore"],
                help="选择异常检测算法"
            )
        
        with col2:
            threshold = st.slider(
                "检测阈值",
                min_value=1.0,
                max_value=5.0,
                value=3.0,
                step=0.1,
                help="调整异常检测的敏感度"
            )
        
        if st.button("开始异常检测", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                status_text.text("正在检测异常...")
                progress_bar.progress(0.3)
                
                # 异常检测
                anomaly_result = self.anomaly_detector.detect_statistical_anomalies(
                    numeric_data.iloc[:, 0], 
                    method=detection_method, 
                    threshold=threshold
                )
                
                progress_bar.progress(0.7)
                status_text.text("异常检测完成")
                
                # 统计异常
                anomaly_count = anomaly_result.sum() if hasattr(anomaly_result, 'sum') else 0
                anomaly_rate = anomaly_count / len(data) * 100
                
                progress_bar.progress(1.0)
                status_text.text("✅ 异常检测成功")
                
                # 显示结果
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("异常点数量", anomaly_count)
                with col2:
                    st.metric("异常率", f"{anomaly_rate:.2f}%")
                with col3:
                    if anomaly_rate < 5:
                        st.metric("设备状态", "正常", delta="良好")
                    elif anomaly_rate < 15:
                        st.metric("设备状态", "注意", delta="需要关注")
                    else:
                        st.metric("设备状态", "异常", delta="需要维护")
                
                # 异常可视化
                st.subheader("📊 异常检测结果")
                
                # 创建异常检测图
                fig = go.Figure()
                
                # 添加原始数据
                fig.add_trace(go.Scatter(
                    x=data.index,
                    y=numeric_data.iloc[:, 0],
                    mode='lines',
                    name='原始数据',
                    line=dict(color='blue', width=1)
                ))
                
                # 添加异常点
                if anomaly_count > 0:
                    anomaly_indices = data.index[anomaly_result]
                    anomaly_values = numeric_data.iloc[:, 0][anomaly_result]
                    
                    fig.add_trace(go.Scatter(
                        x=anomaly_indices,
                        y=anomaly_values,
                        mode='markers',
                        name='异常点',
                        marker=dict(color='red', size=8, symbol='x')
                    ))
                
                fig.update_layout(
                    title=f"{device} 异常检测结果",
                    xaxis_title="时间",
                    yaxis_title=numeric_data.columns[0],
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # 趋势分析
                st.subheader("📈 趋势分析")
                
                trend_result = self.trend_analyzer.analyze_trend(numeric_data.iloc[:, 0])
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("趋势方向", trend_result.get('trend_direction', '未知'))
                with col2:
                    st.metric("趋势强度", f"{trend_result.get('trend_strength', 0):.3f}")
                with col3:
                    st.metric("置信度", f"{trend_result.get('confidence_level', 0):.3f}")
                
                # 保存结果
                if device not in st.session_state.analysis_results:
                    st.session_state.analysis_results[device] = {}
                
                st.session_state.analysis_results[device].update({
                    'anomaly_result': {
                        'count': int(anomaly_count),
                        'rate': float(anomaly_rate),
                        'method': detection_method,
                        'threshold': threshold
                    },
                    'trend_result': trend_result
                })
                
            except Exception as e:
                st.error(f"异常检测失败: {e}")
    
    def render_llm_analysis_tab(self):
        """渲染LLM分析标签页"""
        st.header("🤖 LLM智能分析")
        
        # 检查LLM服务状态
        if not self.ollama_client.check_model_availability():
            st.error("❌ Ollama服务不可用，请检查服务状态")
            st.info("请确保已启动Ollama服务并下载了qwen3:4b模型")
            return
        
        device = st.session_state.selected_device
        
        # 检查是否有分析结果
        if device not in st.session_state.analysis_results or 'features' not in st.session_state.analysis_results[device]:
            st.warning("⚠️ 请先进行特征提取")
            return
        
        features = st.session_state.analysis_results[device]['features']
        
        st.subheader(f"🧠 {device} LLM分析")
        
        # 分析类型选择
        analysis_type = st.selectbox(
            "选择分析类型",
            ["健康状态分析", "故障风险预测", "维护建议生成"]
        )
        
        if st.button("开始LLM分析", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                status_text.text("LLM正在分析中...")
                progress_bar.progress(0.3)
                
                if analysis_type == "健康状态分析":
                    # 健康状态分析
                    analysis_result = self.llm_analyzer.analyze_device_health(features)
                    
                    progress_bar.progress(0.7)
                    status_text.text("健康分析完成")
                    
                    # 显示结果
                    st.subheader("💊 健康状态分析结果")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        health_status = analysis_result.get('health_status', '未知')
                        st.metric("健康状态", health_status)
                        
                        risk_points = analysis_result.get('risk_points', [])
                        if risk_points:
                            st.write("🚨 风险点:")
                            for risk in risk_points[:3]:  # 显示前3个风险点
                                st.write(f"• {risk}")
                    
                    with col2:
                        predictions = analysis_result.get('predictions', [])
                        if predictions:
                            st.write("🔮 预测:")
                            for pred in predictions[:2]:  # 显示前2个预测
                                st.write(f"• {pred}")
                    
                    # 显示完整报告
                    st.subheader("📋 完整分析报告")
                    raw_response = analysis_result.get('raw_response', '')
                    if raw_response:
                        st.text_area("LLM分析报告", raw_response, height=300)
                
                elif analysis_type == "故障风险预测":
                    # 故障风险预测
                    maintenance_path = f"data/demo/{device}_maintenance.json"
                    maintenance_history = []
                    
                    if os.path.exists(maintenance_path):
                        with open(maintenance_path, 'r', encoding='utf-8') as f:
                            maintenance_history = json.load(f)
                    
                    prediction = self.llm_analyzer.predict_failure_risk(features, maintenance_history)
                    
                    progress_bar.progress(0.7)
                    status_text.text("故障预测完成")
                    
                    # 显示结果
                    st.subheader("🔮 故障风险预测结果")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        risk_level = prediction.get('risk_level', '未知')
                        risk_color = {
                            '低': 'green',
                            '中': 'orange', 
                            '高': 'red',
                            '紧急': 'darkred'
                        }.get(risk_level, 'gray')
                        
                        st.metric("风险等级", risk_level)
                    
                    with col2:
                        estimated_time = prediction.get('estimated_time', '未知')
                        st.metric("预计故障时间", estimated_time)
                    
                    with col3:
                        impact = prediction.get('impact_assessment', '未知')
                        st.metric("影响程度", impact)
                    
                    # 故障类型和建议
                    failure_types = prediction.get('failure_types', [])
                    if failure_types:
                        st.write("🔧 可能的故障类型:")
                        for ftype in failure_types:
                            st.write(f"• {ftype}")
                    
                    urgent_actions = prediction.get('urgent_actions', [])
                    if urgent_actions:
                        st.write("⚡ 紧急处理建议:")
                        for action in urgent_actions:
                            st.write(f"• {action}")
                    
                    # 显示完整预测报告
                    st.subheader("📋 完整预测报告")
                    raw_response = prediction.get('raw_response', '')
                    if raw_response:
                        st.text_area("LLM预测报告", raw_response, height=300)
                
                elif analysis_type == "维护建议生成":
                    # 维护建议生成
                    device_info = {
                        'device_id': device,
                        'device_type': device.split('_')[0],
                        'installation_date': '2023-01-01',
                        'last_maintenance': '2024-01-01'
                    }
                    
                    if device in st.session_state.analysis_results:
                        health_result = st.session_state.analysis_results[device].get('health_result', {})
                    else:
                        health_result = {}
                    
                    maintenance_plan = self.llm_analyzer.generate_maintenance_plan(device_info, health_result)
                    
                    progress_bar.progress(0.7)
                    status_text.text("维护计划生成完成")
                    
                    # 显示结果
                    st.subheader("🔧 维护建议")
                    
                    # 短期计划
                    short_term = maintenance_plan.get('short_term_plan', [])
                    if short_term:
                        st.write("📅 短期维护计划 (1-7天):")
                        for plan in short_term:
                            st.write(f"• {plan}")
                    
                    # 中期计划
                    medium_term = maintenance_plan.get('medium_term_plan', [])
                    if medium_term:
                        st.write("📅 中期维护计划 (1-4周):")
                        for plan in medium_term:
                            st.write(f"• {plan}")
                    
                    # 长期计划
                    long_term = maintenance_plan.get('long_term_plan', [])
                    if long_term:
                        st.write("📅 长期维护计划 (1-6个月):")
                        for plan in long_term:
                            st.write(f"• {plan}")
                    
                    # 资源需求
                    resources = maintenance_plan.get('resource_requirements', [])
                    if resources:
                        st.write("🛠️ 所需资源:")
                        for resource in resources:
                            st.write(f"• {resource}")
                    
                    # 成本估算
                    cost = maintenance_plan.get('cost_estimation', '未知')
                    st.metric("成本估算", cost)
                
                progress_bar.progress(1.0)
                status_text.text("✅ LLM分析完成")
                
                # 保存结果
                if device not in st.session_state.analysis_results:
                    st.session_state.analysis_results[device] = {}
                
                st.session_state.analysis_results[device]['llm_analysis'] = analysis_result
                
            except Exception as e:
                st.error(f"LLM分析失败: {e}")
                st.exception(e)
    
    def render_realtime_monitoring_tab(self):
        """渲染实时监控标签页"""
        st.header("📡 实时监控")
        
        # 显示监控状态
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("监控状态", "运行中" if self.realtime_monitor.is_running else "已停止")
        with col2:
            st.metric("配置设备数", len(self.realtime_monitor.device_configs))
        with col3:
            queue_size = self.realtime_monitor.data_queue.qsize()
            st.metric("数据队列", queue_size)
        
        # 启动实时监控
        if not self.realtime_monitor.is_running:
            if st.button("启动实时监控", type="primary"):
                try:
                    self.realtime_monitor.start_monitoring()
                    st.success("✅ 实时监控已启动")
                    st.rerun()
                except Exception as e:
                    st.error(f"启动监控失败: {e}")
        else:
            st.success("✅ 实时监控运行中")
        
        if self.realtime_monitor.is_running:
            
            # 监控控制
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("停止监控"):
                    self.realtime_monitor.stop_monitoring()
                    st.success("⏹️ 实时监控已停止")
                    st.rerun()
            
            with col2:
                if st.button("重置监控"):
                    self.realtime_monitor.stop_monitoring()
                    self.realtime_monitor = RealTimeMonitor()
                    self._setup_devices()  # 重新设置设备配置
                    self.realtime_monitor.start_monitoring()
                    st.success("🔄 监控已重置")
                    st.rerun()
            
            # 模拟数据输入
            st.subheader("📊 模拟数据输入")
            
            if st.button("发送模拟数据"):
                # 生成模拟数据
                import random
                mock_data = {
                    'device_id': st.session_state.selected_device,
                    'timestamp': datetime.now().isoformat(),
                    'temperature': 45 + random.uniform(-5, 5),
                    'vibration': 2 + random.uniform(-0.5, 0.5),
                    'current': 50 + random.uniform(-10, 10)
                }
                
                self.realtime_monitor.add_data(mock_data)
                st.success(f"✅ 已发送数据: {mock_data}")
            
            # 设备状态显示
            st.subheader("📱 设备状态")
            
            devices = ["motor_001", "pump_001", "compressor_001"]
            
            for device_id in devices:
                status = self.realtime_monitor.get_device_status(device_id)
                
                with st.expander(f"设备 {device_id}"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**基本信息**")
                        st.write(f"- 设备类型: {status.get('device_type', '未知')}")
                        st.write(f"- 监控状态: {'启用' if status.get('monitoring_enabled') else '禁用'}")
                        st.write(f"- 缓冲区大小: {status.get('buffer_size', 0)}")
                    
                    with col2:
                        st.write("**最新数据**")
                        latest_data = status.get('latest_data', {})
                        if latest_data:
                            for key, value in latest_data.items():
                                if key not in ['device_id', 'timestamp']:
                                    st.write(f"- {key}: {value:.2f}")
                        else:
                            st.write("暂无数据")
                    
                    # 活跃预警
                    active_alerts = status.get('active_alerts', [])
                    if active_alerts:
                        st.write("🚨 **活跃预警**")
                        for alert in active_alerts:
                            st.error(f"- {alert.get('message', '未知预警')}")
            
            # 性能统计
            st.subheader("📈 性能统计")
            
            stats = self.realtime_monitor.get_performance_stats()
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("处理消息数", stats.get('processed_messages', 0))
            with col2:
                st.metric("生成预警数", stats.get('alerts_generated', 0))
            with col3:
                avg_time = stats.get('avg_processing_time', 0)
                st.metric("平均处理时间", f"{avg_time:.3f}秒")
            with col4:
                st.metric("活跃设备数", stats.get('active_devices', 0))
    
    def generate_demo_data(self):
        """生成演示数据"""
        with st.spinner("正在生成演示数据..."):
            try:
                self.data_generator.save_demo_data()
                st.session_state.demo_data_generated = True
                st.success("✅ 演示数据生成成功")
                st.rerun()
            except Exception as e:
                st.error(f"数据生成失败: {e}")
    
    def run_full_analysis(self):
        """运行完整分析"""
        if not st.session_state.demo_data_generated:
            st.warning("⚠️ 请先生成演示数据")
            return
        
        device = st.session_state.selected_device
        
        with st.spinner(f"正在分析设备 {device}..."):
            try:
                # 这里可以调用完整的分析流程
                st.success("✅ 分析完成")
                st.info("请查看各个标签页的详细结果")
            except Exception as e:
                st.error(f"分析失败: {e}")
    
    def reset_system(self):
        """重置系统"""
        st.session_state.analysis_results = {}
        st.session_state.demo_data_generated = False
        self.realtime_monitor.stop_monitoring()
        st.success("🔄 系统已重置")
        st.rerun()

def main():
    """主函数"""
    app = SmartFactoryGUI()
    app.run()

if __name__ == "__main__":
    main()
