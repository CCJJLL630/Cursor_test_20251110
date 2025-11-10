"""
简单的使用示例
"""
import torch
import numpy as np
from deep_gp_model import DeepGPModel
from data_loader import WeatherDataLoader
from train import DeepGPLikelihood, train_deep_gp, evaluate_model, plot_predictions
from predict import predict

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

print("=" * 60)
print("深度高斯过程天气预测 - 简单示例")
print("=" * 60)

# 1. 加载数据
print("\n1. 加载数据...")
data_loader = WeatherDataLoader(normalize=True)
X, y = data_loader.generate_synthetic_data(n_samples=500, n_features=5)
print(f"   数据形状: X={X.shape}, y={y.shape}")

# 2. 准备数据
print("\n2. 准备数据...")
data = data_loader.prepare_data(X, y, test_size=0.2, val_size=0.1)
train_x, train_y = data['train']
val_x, val_y = data['val']
test_x, test_y = data['test']
print(f"   训练集: {len(train_x)} 样本")
print(f"   验证集: {len(val_x)} 样本")
print(f"   测试集: {len(test_x)} 样本")

# 3. 创建模型
print("\n3. 创建模型...")
likelihood = DeepGPLikelihood()
model = DeepGPModel(train_x, train_y, likelihood, hidden_dims=[32, 16])
print("   模型创建完成")

# 4. 训练模型
print("\n4. 训练模型...")
train_losses, val_losses = train_deep_gp(
    model, likelihood, train_x, train_y, val_x, val_y,
    num_epochs=50, lr=0.01, verbose=True
)
print("   训练完成")

# 5. 评估模型
print("\n5. 评估模型...")
predictions, std, metrics = evaluate_model(
    model, likelihood, test_x, test_y, data_loader
)
print("\n   评估结果:")
for metric_name, metric_value in metrics.items():
    print(f"     {metric_name}: {metric_value:.4f}")

# 6. 示例预测
print("\n6. 示例预测...")
sample_x = test_x[:5]  # 预测前5个样本
pred, pred_std = predict(model, likelihood, sample_x, data_loader)

print("\n   预测结果:")
for i in range(5):
    true_val = test_y[i].item()
    if data_loader.normalize:
        true_val = data_loader.inverse_transform_target(
            np.array([[true_val]])
        )[0, 0]
    
    print(f"    样本 {i+1}:")
    print(f"      真实值: {true_val:.2f}")
    print(f"      预测值: {pred[i]:.2f} ± {pred_std[i]:.2f}")
    print(f"      误差: {abs(true_val - pred[i]):.2f}")

print("\n" + "=" * 60)
print("示例完成！")
print("=" * 60)
