# 智能工厂设备监控与预测系统

## 使用方法

```bash
# 运行完整演示（默认）
python src/main.py

# 启动 Web 界面
python src/main.py --mode gui

# 生成演示数据
python src/main.py --mode data

# 检查 Ollama 服务状态
python src/main.py --mode check

# 启动 API 服务器
python src/main.py --mode api

# 运行所有功能
python src/main.py --mode all
```

## 依赖安装

```bash
# 基础依赖
pip install pandas numpy scikit-learn plotly fastapi uvicorn requests pyyaml

# GUI 界面依赖
pip install streamlit

# 可选依赖（用于多模态功能）
pip install opencv-python pillow librosa soundfile
```

## 功能说明

- **demo**: 运行完整的设备监控和预测演示
- **gui**: 启动 Streamlit Web 界面（推荐）
- **data**: 生成演示数据
- **check**: 检查 Ollama 服务状态
- **api**: 启动 FastAPI 服务器
- **all**: 运行完整流程（检查服务 → 生成数据 → 运行演示）

## Web 界面功能

启动 GUI 模式后，可在浏览器中访问 http://localhost:8501，包含：

- 🏠 **系统概览** - 系统架构和功能介绍
- 📊 **数据分析** - 时序数据可视化与特征提取
- 🔍 **异常检测** - 多种异常检测算法
- 🤖 **LLM分析** - 基于 Qwen3:4b 的智能分析
- 📡 **实时监控** - 实时数据监控和预警
