# 深度高斯过程天气预测

这是一个使用深度高斯过程（Deep Gaussian Process）进行天气预测的完整实现。

## 项目结构

```
.
├── deep_gp_model.py      # 深度GP模型实现
├── data_loader.py        # 数据加载和预处理
├── train.py              # 训练脚本和评估函数
├── predict.py            # 预测函数
├── main.py               # 主程序入口
├── requirements.txt      # 依赖包列表
└── README.md            # 项目说明文档
```

## 功能特点

- **深度高斯过程模型**：实现了多层GP堆叠的深度模型
- **两种模型类型**：
  - Exact GP：适合小到中等规模数据集
  - Variational GP：适合大规模数据集，使用变分推断
- **完整的数据处理流程**：数据标准化、训练/验证/测试集划分
- **模型评估**：提供MSE、RMSE、MAE、R²等评估指标
- **可视化**：训练曲线和预测结果可视化

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 使用默认设置（合成数据）

```bash
python main.py
```

### 2. 自定义参数

```bash
python main.py \
    --n_samples 2000 \
    --n_features 5 \
    --hidden_dims 64 32 16 \
    --num_epochs 150 \
    --lr 0.005 \
    --model_type exact
```

### 3. 使用自己的数据

准备CSV文件，包含特征列和目标列，然后运行：

```bash
python main.py --data_path your_data.csv
```

（注意：需要修改`data_loader.py`中的`load_from_csv`函数调用，指定正确的列名）

### 4. 使用变分GP（适合大数据集）

```bash
python main.py \
    --model_type variational \
    --num_inducing 100 \
    --n_samples 5000
```

## 参数说明

- `--data_path`: 天气数据CSV文件路径（可选，默认使用合成数据）
- `--n_samples`: 合成数据的样本数量（默认1000）
- `--n_features`: 输入特征数量（默认5）
- `--hidden_dims`: 隐藏层维度列表，例如 `[32, 16]`（默认[32, 16]）
- `--num_epochs`: 训练轮数（默认100）
- `--lr`: 学习率（默认0.01）
- `--test_size`: 测试集比例（默认0.2）
- `--val_size`: 验证集比例（默认0.1）
- `--model_type`: 模型类型，`exact` 或 `variational`（默认exact）
- `--num_inducing`: 变分GP的诱导点数量（默认50）
- `--save_model`: 模型保存路径（默认deep_gp_model.pth）
- `--seed`: 随机种子（默认42）

## 模型架构

深度GP模型通过堆叠多个高斯过程层来构建：

1. **输入层** → **第一隐藏层**：使用RBF核的GP
2. **隐藏层之间**：每层都是独立的GP，前一层输出作为下一层输入
3. **最后一层** → **输出层**：生成最终预测

每一层都包含：
- 均值函数（ConstantMean）
- 协方差函数（ScaleKernel + RBFKernel）

## 输出文件

训练完成后会生成：

- `deep_gp_model.pth`: 训练好的模型
- `training_curves.png`: 训练和验证损失曲线
- `predictions.png`: 预测结果可视化

## 评估指标

模型会输出以下评估指标：

- **MSE** (Mean Squared Error): 均方误差
- **RMSE** (Root Mean Squared Error): 均方根误差
- **MAE** (Mean Absolute Error): 平均绝对误差
- **R²** (R-squared): 决定系数

## 代码示例

### 训练模型

```python
from deep_gp_model import DeepGPModel
from data_loader import WeatherDataLoader
from train import train_deep_gp, evaluate_model

# 加载数据
data_loader = WeatherDataLoader(normalize=True)
X, y = data_loader.generate_synthetic_data(n_samples=1000, n_features=5)
data = data_loader.prepare_data(X, y)

# 创建模型
likelihood = DeepGPLikelihood()
model = DeepGPModel(data['train'][0], data['train'][1], likelihood)

# 训练
train_losses, val_losses = train_deep_gp(
    model, likelihood, 
    data['train'][0], data['train'][1],
    data['val'][0], data['val'][1],
    num_epochs=100
)

# 评估
predictions, std, metrics = evaluate_model(
    model, likelihood, 
    data['test'][0], data['test'][1], 
    data_loader
)
```

### 使用训练好的模型预测

```python
from predict import predict
import torch

# 加载模型
checkpoint = torch.load('deep_gp_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])

# 预测
X_new = torch.FloatTensor([[20.5, 65.0, 1015.0, 3.2, 45.0]])
predictions, std = predict(model, likelihood, X_new, data_loader)
print(f"预测值: {predictions[0]:.2f} ± {std[0]:.2f}")
```

## 优化版本

针对深度GP层数增加时预测误差增大的问题，我们提供了优化版本：

### 优化特性

- ✅ **残差连接**：缓解梯度消失，允许训练更深的模型
- ✅ **层归一化**：稳定训练过程，加速收敛
- ✅ **稳定的协方差核**：提高数值稳定性
- ✅ **改进的权重初始化**：更好的训练起点
- ✅ **梯度裁剪**：防止梯度爆炸
- ✅ **学习率调度**：自适应调整学习率
- ✅ **权重衰减**：L2正则化防止过拟合
- ✅ **早停机制**：防止过拟合，节省训练时间

### 使用优化版本

```bash
# 使用优化的模型
python main_optimized.py \
    --hidden_dims 64 32 16 \
    --use_residual \
    --use_layer_norm \
    --residual_alpha 0.3

# 运行对比实验
python compare_models.py
```

详细优化方案说明请参考 [OPTIMIZATION.md](OPTIMIZATION.md)

## 注意事项

1. **数据标准化**：模型默认会对数据进行标准化，预测时需要确保使用相同的标准化参数
2. **内存使用**：Exact GP的内存复杂度为O(n²)，适合中小规模数据；大规模数据建议使用Variational GP
3. **训练时间**：深度GP的训练时间较长，建议使用GPU加速
4. **超参数调优**：可以调整隐藏层维度、学习率、核函数参数等来优化性能
5. **深层模型**：对于3层以上的深层模型，强烈建议使用优化版本（`deep_gp_optimized.py`）

## 依赖包

- torch >= 2.0.0
- gpytorch >= 1.11.0
- numpy >= 1.24.0
- pandas >= 2.0.0
- scikit-learn >= 1.3.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- tqdm >= 4.65.0

## 参考文献

- Damianou, A., & Lawrence, N. (2013). Deep Gaussian Processes. AISTATS.
- Salimbeni, H., & Deisenroth, M. (2017). Doubly Stochastic Variational Inference for Deep Gaussian Processes. NeurIPS.

## 许可证

MIT License
