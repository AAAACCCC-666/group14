# Stock-Prediction-Models 项目总结报告

## 一、项目概述

**Stock-Prediction-Models** 是一个股票预测模型合集项目，汇集了多种机器学习和深度学习模型用于股票价格预测，以及多种交易智能体（Agent）用于模拟股票买卖决策。

### 核心功能模块

| 模块 | 数量 | 功能 |
|------|------|------|
| 深度学习预测模型 | 18 个 | 根据历史价格数据预测未来股价走势 |
| 交易智能体 | 23 个 | 模拟实际买卖操作，评估交易策略盈亏 |
| 数据分析 | 4 个 | 异常值检测、超买超卖分析、选股策略 |
| Monte Carlo 模拟 | 5 个 | 价格概率分布模拟、投资组合优化 |

### 数据来源

项目使用 `dataset/` 目录下的历史股价 CSV 数据，包括 GOOG、TSLA、FB、AMD 等多只股票。

### 工作流程

1. 读取股票历史数据（开盘/收盘/最高/最低价等）
2. 数据预处理（MinMaxScaler 归一化、滑动窗口切片）
3. 训练模型预测未来价格或涨跌信号
4. 用最后 30 天数据做测试，重复实验 10 次取平均
5. Agent 类模型模拟实际交易，输出总收益

---

## 二、环境要求

- **Python**: 3.12+
- **TensorFlow**: 2.16+（已适配 TF 2.21）
- **其他依赖**: numpy, pandas, matplotlib, seaborn, scikit-learn, tqdm

### 安装

```bash
pip install -r requirements.txt
```

### 运行

```bash
cd Stock-Prediction-Models
jupyter notebook
```

在浏览器中进入对应目录，选择 notebook 打开后点击 **Cell -> Run All** 即可运行。

---

## 三、全部模型测试结果

### 测试总览

共测试 41 个 notebook，**全部可正常运行**。

| 类别 | 总数 | 通过 |
|------|------|------|
| 深度学习预测模型 | 18 | 18 |
| 交易智能体 | 23 | 23 |
| **合计** | **41** | **41** |

---

## 四、深度学习预测模型对比

### 准确率排名

| 排名 | 模型 | 准确率 | 每 epoch 耗时 | 架构类型 |
|------|------|--------|-------------|---------|
| 1 | 18. Dilated-CNN-Seq2seq | **95.86%** | 14s | CNN |
| 2 | 1. LSTM | **95.69%** | 69s | RNN |
| 3 | 12. LSTM Seq2seq VAE | **95.42%** | 108s | RNN+VAE |
| 4 | 10. LSTM Seq2seq | **94.98%** | 96s | RNN |
| 5 | 4. GRU | **94.63%** | 130s | RNN |
| 6 | 3. LSTM 2-Path | **94.63%** | 99s | RNN |
| 7 | 11. Bidirectional LSTM Seq2seq | **94.52%** | 150s | RNN |
| 8 | 16. Attention (Transformer) | **94.25%** | 101s | Attention |
| 9 | 2. Bidirectional LSTM | **93.80%** | 100s | RNN |
| 10 | 6. GRU 2-Path | **93.21%** | 99s | RNN |
| 11 | 5. Bidirectional GRU | **92.57%** | 100s | RNN |
| 12 | 9. Vanilla 2-Path | **91.54%** | 68s | RNN |
| 13 | 7. Vanilla RNN | **91.47%** | 52s | RNN |
| 14 | 13. GRU Seq2seq | **90.89%** | 94s | RNN |
| 15 | 17. CNN-Seq2seq | **90.74%** | 43s | CNN |
| 16 | 15. GRU Seq2seq VAE | **89.13%** | 108s | RNN+VAE |
| 17 | 8. Bidirectional Vanilla | **89.00%** | 66s | RNN |
| 18 | 14. Bidirectional GRU Seq2seq | **67.99%** | 150s | RNN |

### 模型分析

**第一梯队（准确率 > 95%）：**
- **Dilated-CNN-Seq2seq**：准确率最高（95.86%），同时训练速度也是最快的（14s/epoch），利用空洞卷积捕获长距离依赖，性价比极高。
- **LSTM**：经典循环神经网络模型（95.69%），门控机制有效解决长期依赖问题，是时序预测的标杆方案。

**第二梯队（准确率 93%-95%）：**
- **LSTM Seq2seq / VAE**：编码器-解码器架构，适合多步预测场景。
- **GRU**：LSTM 的轻量替代，参数更少但性能接近，训练更快。
- **Attention (Transformer)**：自注意力机制，能并行处理序列，但在短序列上优势不明显。

**第三梯队（准确率 < 93%）：**
- **Vanilla RNN 系列**：最简单的 RNN 结构，表达能力有限，容易梯度消失。
- **Bidirectional GRU Seq2seq**：准确率仅 67.99%，双向 + Seq2Seq 组合在该数据集上表现不佳。

---

## 五、交易智能体对比

### Agent 分类及特点

#### 基础策略 Agent（无需训练，秒级完成）

| Agent | 策略原理 | 优点 | 缺点 |
|-------|---------|------|------|
| 1. Turtle Trading | 突破通道上下轨买卖 | 经典趋势跟踪，简单稳定 | 震荡市表现差 |
| 2. Moving Average | 均线交叉产生信号 | 直观易理解 | 滞后性强 |
| 3. Signal Rolling | 滚动窗口统计信号 | 计算快速 | 参数敏感 |
| 23. ABCD Strategy | 几何形态识别 | 技术分析经典 | 形态识别困难 |

#### 强化学习 Agent（需训练，效果好）

| Agent | 算法 | 训练时间 | 特点 |
|-------|------|---------|------|
| 5. Q-Learning | DQN | ~80s | RL 入门经典，查表学习 Q 值 |
| 7. Double Q-Learning | DDQN | ~80s | 解决 Q 值过估计问题 |
| 10. Duel Q-Learning | Dueling DQN | ~80s | 分离状态价值和优势函数 |
| 11. Double Duel Q-Learning | DDDQN | ~95s | Q-Learning 系列最强变体 |
| 4. Policy Gradient | PG | ~100s | 直接学习策略分布 |
| 14. Actor-Critic | A2C | ~140s | 策略网络 + 价值网络双网络 |
| 15. Actor-Critic Duel | A2C+Duel | ~140s | 加强版 Actor-Critic |

#### 进化算法 Agent（无需梯度）

| Agent | 算法 | 训练时间 | 特点 |
|-------|------|---------|------|
| 6. Evolution Strategy | ES | ~30s | 参数空间随机搜索 |
| 21. Neuro-Evolution | NE | ~40s | 神经网络权重进化 |
| 22. NE Novelty Search | NE+NS | ~220s | 新颖性搜索避免局部最优 |

#### 高级 Agent（带好奇心/记忆机制）

| Agent | 算法 | 训练时间 | 特点 |
|-------|------|---------|------|
| 18. Curiosity Q-Learning | ICM+DQN | ~46s | 内在好奇心驱动探索 |
| 20. Duel Curiosity Q-Learning | ICM+Duel | ~52s | 好奇心 + Duel 网络 |
| 8-9/12-13/16-17 Recurrent 系列 | RNN+RL | >5min | 利用 RNN 记忆历史状态 |

---

## 六、推荐总结

### 按使用场景推荐

| 使用场景 | 推荐模型/Agent | 理由 |
|---------|---------------|------|
| **快速预测股价走势** | Dilated-CNN-Seq2seq | 准确率最高(95.86%)，速度最快(14s/epoch) |
| **深度学习基线模型** | LSTM 或 GRU | 经典可靠，社区资源丰富 |
| **简单交易策略** | Turtle Trading / Moving Average | 无需训练，秒级出结果 |
| **最强 RL 交易策略** | Double Duel Q-Learning | 综合 Double + Dueling 两项改进 |
| **学习强化学习** | Q-Learning -> Policy Gradient -> Actor-Critic | 由浅入深的学习路径 |
| **探索性研究** | Curiosity Q-Learning / NE Novelty Search | 新颖的探索机制 |

### 不推荐使用的模型

| 模型/Agent | 原因 |
|-----------|------|
| Bidirectional GRU Seq2seq | 准确率仅 67.99%，远低于其他模型 |
| Vanilla RNN 系列 | 表达能力弱，已被 LSTM/GRU 取代 |
| Recurrent RL Agent 系列 | 计算量极大(>5min)，但效果提升不显著 |

---

## 七、技术迁移说明

本项目已从 TensorFlow 1.x 迁移至 TensorFlow 2.21，适配 Python 3.12。

### 迁移方案

- **7 个核心模型**完全重写为现代 Keras API（GradientTape + keras.layers）
- **34 个模型**使用 `tf.compat.v1` 兼容模式运行
- 所有 compat 模式 notebook 已内置 `TF_USE_LEGACY_KERAS=1` 环境变量

### 重写为 Keras 的核心模型

1. `deep-learning/1.lstm.ipynb` - LSTM
2. `deep-learning/4.gru.ipynb` - GRU
3. `deep-learning/10.lstm-seq2seq.ipynb` - LSTM Seq2Seq
4. `deep-learning/16.attention-is-all-you-need.ipynb` - Transformer
5. `deep-learning/17.cnn-seq2seq.ipynb` - CNN-Seq2Seq
6. `agent/4.policy-gradient-agent.ipynb` - Policy Gradient
7. `agent/5.q-learning-agent.ipynb` - Q-Learning
