"""
Ollama客户端集成模块

该模块实现了与Ollama本地LLM服务的集成，使用Qwen3:4b大语言模型进行时序数据的智能分析。
提供了设备健康分析、故障风险预测、维护建议生成和趋势模式分析等智能功能。
通过自然语言处理能力，将复杂的数值分析结果转化为易懂的专业分析报告。
"""

# 导入必要的库
import json  # JSON数据处理
import requests  # HTTP请求库，用于与Ollama API通信
from typing import Dict, List, Optional, Any  # 类型提示
import pandas as pd  # 数据处理库
import numpy as np  # 数值计算库
from datetime import datetime, timedelta  # 时间处理
import logging  # 日志记录

# 创建日志记录器
logger = logging.getLogger(__name__)


class OllamaClient:
    """
    Ollama客户端
    
    该类负责与Ollama本地LLM服务进行通信，提供模型可用性检查、
    响应生成等基础功能。支持流式和非流式两种响应模式。
    """
    
    def __init__(self, base_url: str = "http://localhost:11434", model_name: str = "qwen3:4b"):
        """
        初始化Ollama客户端
        
        Args:
            base_url: Ollama服务的基础URL地址，默认本地11434端口
            model_name: 要使用的模型名称，默认使用qwen3:4b模型
        """
        self.base_url = base_url  # 存储Ollama服务地址
        self.model_name = model_name  # 存储模型名称
        self.api_url = f"{base_url}/api/generate"  # 构建API请求URL
        
    def check_model_availability(self) -> bool:
        """
        检查指定模型是否可用
        
        通过调用Ollama的tags API来检查指定模型是否已安装并可用。
        这是一个重要的健康检查功能，确保LLM服务正常运行。
        
        Returns:
            bool: True表示模型可用，False表示模型不可用或服务异常
        """
        try:
            # 发送GET请求到Ollama的tags端点，获取可用模型列表
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:  # 请求成功
                models = response.json().get('models', [])  # 解析JSON响应
                available_models = [model['name'] for model in models]  # 提取模型名称列表
                return self.model_name in available_models  # 检查目标模型是否在列表中
        except Exception as e:
            # 记录错误日志，但不抛出异常，允许系统继续运行
            logger.error(f"检查模型可用性失败: {e}")
        return False  # 默认返回False，表示模型不可用
    
    def generate_response(self, prompt: str, stream: bool = False) -> str:
        """
        生成LLM响应
        
        向Ollama服务发送提示词，获取大语言模型的响应。支持流式和非流式两种模式。
        流式模式适合长文本生成，非流式模式适合短文本生成。
        
        Args:
            prompt: 输入的提示词文本
            stream: 是否使用流式输出，默认False
            
        Returns:
            str: LLM生成的响应文本，如果失败则返回空字符串
        """
        try:
            # 构建请求载荷
            payload = {
                "model": self.model_name,  # 指定使用的模型
                "prompt": prompt,  # 输入提示词
                "stream": stream  # 是否流式输出
            }
            
            # 发送POST请求到Ollama API
            response = requests.post(
                self.api_url,
                json=payload,
                timeout=30  # 设置30秒超时
            )
            
            if response.status_code == 200:  # 请求成功
                if stream:
                    # 处理流式响应：逐行读取JSON数据
                    full_response = ""
                    for line in response.iter_lines():
                        if line:
                            try:
                                # 解析每行的JSON数据
                                data = json.loads(line.decode('utf-8'))
                                if 'response' in data:
                                    full_response += data['response']  # 累积响应文本
                                if data.get('done', False):  # 检查是否完成
                                    break
                            except json.JSONDecodeError:
                                # 跳过无法解析的行
                                continue
                    return full_response
                else:
                    # 处理非流式响应：直接解析JSON
                    return response.json().get('response', '')
            else:
                # 记录HTTP错误
                logger.error(f"API请求失败: {response.status_code}")
                return ""
                
        except Exception as e:
            # 记录异常错误
            logger.error(f"生成响应失败: {e}")
            return ""


class TimeSeriesLLMAnalyzer:
    """
    基于LLM的时序数据分析器
    
    该类实现了基于大语言模型的时序数据智能分析功能。通过精心设计的提示词工程，
    让LLM扮演不同领域的专家角色，提供专业的设备健康分析、故障预测、维护建议等。
    将复杂的数值分析结果转化为自然语言的专业报告。
    """
    
    def __init__(self, ollama_client: OllamaClient):
        """
        初始化LLM分析器
        
        Args:
            ollama_client: Ollama客户端实例，用于与LLM服务通信
        """
        self.client = ollama_client  # 存储Ollama客户端引用
        
    def format_data_for_llm(self, data: pd.DataFrame, device_info: Dict[str, Any] = None) -> str:
        """
        将时序数据格式化为LLM可理解的文本
        
        将复杂的数值型时序数据转换为自然语言描述，为LLM提供充分的数据上下文。
        包括设备基本信息、数据统计摘要、趋势分析和最近数据点等关键信息。
        
        Args:
            data: 输入的时序数据DataFrame
            device_info: 设备信息字典，包含设备ID、类型等元数据
            
        Returns:
            str: 格式化后的文本描述，用于LLM分析
        """
        # 数据有效性检查
        if data.empty:
            return "无数据可用"
        
        # 获取数据的统计摘要
        summary = data.describe()
        
        # 构建基础信息文本
        formatted_text = f"""
设备数据摘要:
设备ID: {device_info.get('device_id', 'Unknown') if device_info else 'Unknown'}
设备类型: {device_info.get('device_type', 'Unknown') if device_info else 'Unknown'}
数据时间范围: {data.index.min()} 到 {data.index.max()}
数据点数: {len(data)}

数值统计:
"""
        
        # 为每个数值列添加详细统计信息
        for column in data.select_dtypes(include=[np.number]).columns:
            col_data = data[column]  # 获取当前列的数据
            formatted_text += f"\n{column}:\n"
            # 添加关键统计指标
            formatted_text += f"  平均值: {col_data.mean():.3f}\n"  # 均值
            formatted_text += f"  标准差: {col_data.std():.3f}\n"  # 标准差
            formatted_text += f"  最小值: {col_data.min():.3f}\n"  # 最小值
            formatted_text += f"  最大值: {col_data.max():.3f}\n"  # 最大值
            # 简单的趋势判断：比较首尾值
            formatted_text += f"  趋势: {'上升' if col_data.iloc[-1] > col_data.iloc[0] else '下降'}\n"
        
        # 添加最近的数据点，提供更详细的时间序列信息
        recent_data = data.tail(10)  # 获取最近10个数据点
        formatted_text += f"\n最近10个数据点:\n"
        for idx, row in recent_data.iterrows():
            formatted_text += f"{idx}: {dict(row)}\n"  # 时间戳和对应的数值
        
        return formatted_text
    
    def analyze_device_health(self, features: Dict[str, float], historical_data: pd.DataFrame = None) -> Dict[str, Any]:
        """
        分析设备健康状况
        
        使用LLM扮演工业设备健康分析专家的角色，对设备特征数据进行深度分析，
        提供专业的健康状态评估、风险识别、预测分析和维护建议。
        
        Args:
            features: 从时序数据中提取的特征字典
            historical_data: 历史数据DataFrame，可选参数
            
        Returns:
            Dict[str, Any]: 包含以下键的分析结果字典：
            - health_status: 健康状态等级
            - risk_points: 风险点列表
            - predictions: 预测信息列表
            - maintenance_suggestions: 维护建议列表
            - optimization_suggestions: 优化建议列表
            - raw_response: LLM的原始响应文本
            - timestamp: 分析时间戳
        """
        # 构建专业的分析提示词
        prompt = f"""
作为一个工业设备健康分析专家，请分析以下设备特征数据并给出专业的评估和建议：

设备特征数据:
{json.dumps(features, indent=2, ensure_ascii=False)}

请从以下几个方面进行分析：
1. 设备当前健康状态评估（优秀/良好/一般/较差/危险）
2. 潜在问题和风险点
3. 预测未来可能出现的问题
4. 具体的维护建议
5. 优化建议

请用中文回答，并给出具体的数值参考和理由。
"""
        
        # 调用LLM生成分析响应
        response = self.client.generate_response(prompt)
        
        # 解析LLM响应，提取结构化信息
        analysis_result = {
            'health_status': self._extract_health_status(response),  # 提取健康状态
            'risk_points': self._extract_risk_points(response),  # 提取风险点
            'predictions': self._extract_predictions(response),  # 提取预测信息
            'maintenance_suggestions': self._extract_maintenance_suggestions(response),  # 提取维护建议
            'optimization_suggestions': self._extract_optimization_suggestions(response),  # 提取优化建议
            'raw_response': response,  # 保存原始响应
            'timestamp': datetime.now().isoformat()  # 记录分析时间
        }
        
        return analysis_result
    
    def predict_failure_risk(self, features: Dict[str, float], maintenance_history: List[Dict] = None) -> Dict[str, Any]:
        """
        预测设备故障风险
        
        Args:
            features: 设备特征
            maintenance_history: 维护历史
            
        Returns:
            故障风险预测结果
        """
        # 构建预测提示
        maintenance_info = ""
        if maintenance_history:
            maintenance_info = f"\n维护历史:\n{json.dumps(maintenance_history, indent=2, ensure_ascii=False)}"
        
        prompt = f"""
作为一个设备故障预测专家，请基于以下数据预测设备故障风险：

设备特征:
{json.dumps(features, indent=2, ensure_ascii=False)}
{maintenance_info}

请分析：
1. 故障风险等级（低/中/高/紧急）
2. 可能的故障类型
3. 预计故障时间范围
4. 影响程度评估
5. 紧急处理建议

请用中文回答，并提供具体的风险评估依据。
"""
        
        response = self.client.generate_response(prompt)
        
        # 解析响应
        prediction_result = {
            'risk_level': self._extract_risk_level(response),
            'failure_types': self._extract_failure_types(response),
            'estimated_time': self._extract_estimated_time(response),
            'impact_assessment': self._extract_impact_assessment(response),
            'urgent_actions': self._extract_urgent_actions(response),
            'raw_response': response,
            'timestamp': datetime.now().isoformat()
        }
        
        return prediction_result
    
    def generate_maintenance_plan(self, device_info: Dict[str, Any], analysis_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成维护计划
        
        Args:
            device_info: 设备信息
            analysis_results: 分析结果
            
        Returns:
            维护计划
        """
        prompt = f"""
作为设备维护规划专家，请基于以下信息制定详细的维护计划：

设备信息:
{json.dumps(device_info, indent=2, ensure_ascii=False)}

分析结果:
{json.dumps(analysis_results, indent=2, ensure_ascii=False)}

请制定：
1. 短期维护计划（1-7天）
2. 中期维护计划（1-4周）
3. 长期维护计划（1-6个月）
4. 所需资源清单
5. 维护成本估算
6. 风险缓解措施

请用中文回答，并提供具体的执行步骤和时间安排。
"""
        
        response = self.client.generate_response(prompt)
        
        maintenance_plan = {
            'short_term_plan': self._extract_short_term_plan(response),
            'medium_term_plan': self._extract_medium_term_plan(response),
            'long_term_plan': self._extract_long_term_plan(response),
            'resource_requirements': self._extract_resource_requirements(response),
            'cost_estimation': self._extract_cost_estimation(response),
            'risk_mitigation': self._extract_risk_mitigation(response),
            'raw_response': response,
            'timestamp': datetime.now().isoformat()
        }
        
        return maintenance_plan
    
    def analyze_trend_patterns(self, time_series_data: pd.DataFrame) -> Dict[str, Any]:
        """
        分析趋势模式
        
        Args:
            time_series_data: 时序数据
            
        Returns:
            趋势分析结果
        """
        # 格式化数据
        data_summary = self.format_data_for_llm(time_series_data)
        
        prompt = f"""
作为时序数据分析专家，请分析以下数据的趋势模式：

{data_summary}

请分析：
1. 数据趋势特征（上升/下降/平稳/周期性）
2. 异常波动点
3. 季节性模式
4. 预测未来趋势
5. 数据质量评估

请用中文回答，并提供具体的分析依据。
"""
        
        response = self.client.generate_response(prompt)
        
        trend_analysis = {
            'trend_characteristics': self._extract_trend_characteristics(response),
            'anomaly_points': self._extract_anomaly_points(response),
            'seasonal_patterns': self._extract_seasonal_patterns(response),
            'future_trends': self._extract_future_trends(response),
            'data_quality': self._extract_data_quality(response),
            'raw_response': response,
            'timestamp': datetime.now().isoformat()
        }
        
        return trend_analysis
    
    # 辅助方法：从LLM响应中提取结构化信息
    def _extract_health_status(self, response: str) -> str:
        """提取健康状态"""
        keywords = ['优秀', '良好', '一般', '较差', '危险']
        for keyword in keywords:
            if keyword in response:
                return keyword
        return '未知'
    
    def _extract_risk_points(self, response: str) -> List[str]:
        """提取风险点"""
        # 简化的风险点提取逻辑
        risk_points = []
        lines = response.split('\n')
        for line in lines:
            if '风险' in line or '问题' in line or '异常' in line:
                risk_points.append(line.strip())
        return risk_points[:5]  # 最多返回5个风险点
    
    def _extract_predictions(self, response: str) -> List[str]:
        """提取预测信息"""
        predictions = []
        lines = response.split('\n')
        for line in lines:
            if '预测' in line or '可能' in line or '预计' in line:
                predictions.append(line.strip())
        return predictions[:3]  # 最多返回3个预测
    
    def _extract_maintenance_suggestions(self, response: str) -> List[str]:
        """提取维护建议"""
        suggestions = []
        lines = response.split('\n')
        for line in lines:
            if '维护' in line or '建议' in line or '检查' in line:
                suggestions.append(line.strip())
        return suggestions[:5]  # 最多返回5个建议
    
    def _extract_optimization_suggestions(self, response: str) -> List[str]:
        """提取优化建议"""
        suggestions = []
        lines = response.split('\n')
        for line in lines:
            if '优化' in line or '改进' in line or '提升' in line:
                suggestions.append(line.strip())
        return suggestions[:3]  # 最多返回3个建议
    
    def _extract_risk_level(self, response: str) -> str:
        """提取风险等级"""
        levels = ['低', '中', '高', '紧急']
        for level in levels:
            if level in response:
                return level
        return '未知'
    
    def _extract_failure_types(self, response: str) -> List[str]:
        """提取故障类型"""
        failure_types = []
        lines = response.split('\n')
        for line in lines:
            if '故障' in line or '损坏' in line or '失效' in line:
                failure_types.append(line.strip())
        return failure_types[:3]
    
    def _extract_estimated_time(self, response: str) -> str:
        """提取预计时间"""
        import re
        time_patterns = [
            r'(\d+)\s*天',
            r'(\d+)\s*周',
            r'(\d+)\s*月',
            r'(\d+)\s*小时'
        ]
        
        for pattern in time_patterns:
            match = re.search(pattern, response)
            if match:
                return match.group(0)
        return '未知'
    
    def _extract_impact_assessment(self, response: str) -> str:
        """提取影响评估"""
        impacts = ['轻微', '中等', '严重', '灾难性']
        for impact in impacts:
            if impact in response:
                return impact
        return '未知'
    
    def _extract_urgent_actions(self, response: str) -> List[str]:
        """提取紧急行动建议"""
        actions = []
        lines = response.split('\n')
        for line in lines:
            if '紧急' in line or '立即' in line or '马上' in line:
                actions.append(line.strip())
        return actions[:3]
    
    def _extract_short_term_plan(self, response: str) -> List[str]:
        """提取短期计划"""
        plans = []
        lines = response.split('\n')
        for line in lines:
            if '短期' in line or '1-7天' in line or '一周' in line:
                plans.append(line.strip())
        return plans[:3]
    
    def _extract_medium_term_plan(self, response: str) -> List[str]:
        """提取中期计划"""
        plans = []
        lines = response.split('\n')
        for line in lines:
            if '中期' in line or '1-4周' in line or '月' in line:
                plans.append(line.strip())
        return plans[:3]
    
    def _extract_long_term_plan(self, response: str) -> List[str]:
        """提取长期计划"""
        plans = []
        lines = response.split('\n')
        for line in lines:
            if '长期' in line or '1-6个月' in line or '季度' in line:
                plans.append(line.strip())
        return plans[:3]
    
    def _extract_resource_requirements(self, response: str) -> List[str]:
        """提取资源需求"""
        resources = []
        lines = response.split('\n')
        for line in lines:
            if '资源' in line or '人员' in line or '设备' in line or '材料' in line:
                resources.append(line.strip())
        return resources[:5]
    
    def _extract_cost_estimation(self, response: str) -> str:
        """提取成本估算"""
        import re
        cost_patterns = [
            r'(\d+)\s*元',
            r'(\d+)\s*万',
            r'(\d+)\s*千'
        ]
        
        for pattern in cost_patterns:
            match = re.search(pattern, response)
            if match:
                return match.group(0)
        return '未知'
    
    def _extract_risk_mitigation(self, response: str) -> List[str]:
        """提取风险缓解措施"""
        measures = []
        lines = response.split('\n')
        for line in lines:
            if '缓解' in line or '预防' in line or '避免' in line:
                measures.append(line.strip())
        return measures[:3]
    
    def _extract_trend_characteristics(self, response: str) -> List[str]:
        """提取趋势特征"""
        characteristics = []
        keywords = ['上升', '下降', '平稳', '周期性', '波动']
        for keyword in keywords:
            if keyword in response:
                characteristics.append(keyword)
        return characteristics
    
    def _extract_anomaly_points(self, response: str) -> List[str]:
        """提取异常点"""
        anomalies = []
        lines = response.split('\n')
        for line in lines:
            if '异常' in line or '波动' in line or '突跳' in line:
                anomalies.append(line.strip())
        return anomalies[:3]
    
    def _extract_seasonal_patterns(self, response: str) -> List[str]:
        """提取季节性模式"""
        patterns = []
        lines = response.split('\n')
        for line in lines:
            if '季节性' in line or '周期' in line or '规律' in line:
                patterns.append(line.strip())
        return patterns[:3]
    
    def _extract_future_trends(self, response: str) -> List[str]:
        """提取未来趋势"""
        trends = []
        lines = response.split('\n')
        for line in lines:
            if '未来' in line or '预测' in line or '趋势' in line:
                trends.append(line.strip())
        return trends[:3]
    
    def _extract_data_quality(self, response: str) -> str:
        """提取数据质量评估"""
        qualities = ['优秀', '良好', '一般', '较差', '很差']
        for quality in qualities:
            if quality in response:
                return quality
        return '未知'
