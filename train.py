"""
深度高斯过程模型训练脚本
"""
import torch
import gpytorch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from deep_gp_model import DeepGPModel, VariationalDeepGP
from data_loader import WeatherDataLoader


class DeepGPLikelihood(gpytorch.likelihoods.GaussianLikelihood):
    """
    GPyTorch的似然函数
    """
    def __init__(self):
        super().__init__()


def train_deep_gp(model, likelihood, train_x, train_y, val_x, val_y, 
                  num_epochs=100, lr=0.01, verbose=True):
    """
    训练深度GP模型
    
    Args:
        model: DeepGP模型
        likelihood: 似然函数
        train_x: 训练特征
        train_y: 训练目标
        val_x: 验证特征
        val_y: 验证目标
        num_epochs: 训练轮数
        lr: 学习率
        verbose: 是否显示进度
    """
    model.train()
    likelihood.train()
    
    # 使用Adam优化器
    optimizer = torch.optim.Adam([
        {'params': model.parameters()},
        {'params': likelihood.parameters()}
    ], lr=lr)
    
    # 使用边际似然作为损失函数
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    
    train_losses = []
    val_losses = []
    
    if verbose:
        pbar = tqdm(range(num_epochs), desc="Training")
    else:
        pbar = range(num_epochs)
    
    for epoch in pbar:
        optimizer.zero_grad()
        
        # 前向传播
        output = model(train_x)
        loss = -mll(output, train_y)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        train_losses.append(loss.item())
        
        # 验证
        model.eval()
        likelihood.eval()
        with torch.no_grad():
            val_output = model(val_x)
            val_loss = -mll(val_output, val_y)
            val_losses.append(val_loss.item())
        
        model.train()
        likelihood.train()
        
        if verbose and epoch % 10 == 0:
            pbar.set_postfix({
                'train_loss': f'{loss.item():.4f}',
                'val_loss': f'{val_loss.item():.4f}'
            })
    
    return train_losses, val_losses


def train_variational_deep_gp(model, likelihood, train_x, train_y, val_x, val_y,
                              num_epochs=100, lr=0.01, verbose=True):
    """
    训练变分深度GP模型（适合大规模数据）
    """
    model.train()
    likelihood.train()
    
    optimizer = torch.optim.Adam([
        {'params': model.parameters()},
        {'params': likelihood.parameters()}
    ], lr=lr)
    
    # 变分ELBO
    mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=train_y.size(0))
    
    train_losses = []
    val_losses = []
    
    if verbose:
        pbar = tqdm(range(num_epochs), desc="Training")
    else:
        pbar = range(num_epochs)
    
    for epoch in pbar:
        optimizer.zero_grad()
        
        output = model(train_x)
        loss = -mll(output, train_y)
        
        loss.backward()
        optimizer.step()
        
        train_losses.append(loss.item())
        
        # 验证
        model.eval()
        likelihood.eval()
        with torch.no_grad():
            val_output = model(val_x)
            val_loss = -mll(val_output, val_y)
            val_losses.append(val_loss.item())
        
        model.train()
        likelihood.train()
        
        if verbose and epoch % 10 == 0:
            pbar.set_postfix({
                'train_loss': f'{loss.item():.4f}',
                'val_loss': f'{val_loss.item():.4f}'
            })
    
    return train_losses, val_losses


def plot_training_curves(train_losses, val_losses, save_path=None):
    """
    绘制训练曲线
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', alpha=0.7)
    plt.plot(val_losses, label='Validation Loss', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Negative Log Likelihood')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def evaluate_model(model, likelihood, test_x, test_y, data_loader=None):
    """
    评估模型性能
    
    Returns:
        predictions: 预测值
        std: 预测标准差
        metrics: 评估指标字典
    """
    model.eval()
    likelihood.eval()
    
    with torch.no_grad():
        output = model(test_x)
        predictions = likelihood(output).mean
        std = likelihood(output).stddev
    
    # 转换为numpy
    predictions_np = predictions.numpy()
    std_np = std.numpy()
    test_y_np = test_y.numpy()
    
    # 如果使用了标准化，需要反标准化
    if data_loader and data_loader.normalize:
        predictions_np = data_loader.inverse_transform_target(predictions_np.reshape(-1, 1)).flatten()
        test_y_np = data_loader.inverse_transform_target(test_y_np.reshape(-1, 1)).flatten()
    
    # 计算评估指标
    mse = np.mean((predictions_np - test_y_np) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predictions_np - test_y_np))
    
    # R²分数
    ss_res = np.sum((test_y_np - predictions_np) ** 2)
    ss_tot = np.sum((test_y_np - np.mean(test_y_np)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    
    metrics = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2
    }
    
    return predictions_np, std_np, metrics


def plot_predictions(test_y, predictions, std, save_path=None):
    """
    绘制预测结果
    """
    plt.figure(figsize=(12, 6))
    
    # 排序以便更好地可视化
    sort_idx = np.argsort(test_y)
    test_y_sorted = test_y[sort_idx]
    pred_sorted = predictions[sort_idx]
    std_sorted = std[sort_idx]
    
    plt.plot(test_y_sorted, label='True Values', alpha=0.7, linewidth=2)
    plt.plot(pred_sorted, label='Predictions', alpha=0.7, linewidth=2)
    plt.fill_between(
        range(len(pred_sorted)),
        pred_sorted - 2 * std_sorted,
        pred_sorted + 2 * std_sorted,
        alpha=0.2,
        label='95% Confidence Interval'
    )
    plt.xlabel('Sample Index (Sorted)')
    plt.ylabel('Target Value')
    plt.title('Model Predictions vs True Values')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 加载数据
    print("Loading data...")
    data_loader = WeatherDataLoader(normalize=True)
    X, y = data_loader.generate_synthetic_data(n_samples=500, n_features=5)
    data = data_loader.prepare_data(X, y, test_size=0.2, val_size=0.1)
    
    train_x, train_y = data['train']
    val_x, val_y = data['val']
    test_x, test_y = data['test']
    
    print(f"Training samples: {len(train_x)}")
    print(f"Validation samples: {len(val_x)}")
    print(f"Test samples: {len(test_x)}")
    
    # 创建模型和似然函数
    print("\nCreating model...")
    likelihood = DeepGPLikelihood()
    model = DeepGPModel(train_x, train_y, likelihood, hidden_dims=[32, 16])
    
    # 训练模型
    print("\nTraining model...")
    train_losses, val_losses = train_deep_gp(
        model, likelihood, train_x, train_y, val_x, val_y,
        num_epochs=100, lr=0.01, verbose=True
    )
    
    # 绘制训练曲线
    plot_training_curves(train_losses, val_losses, save_path='training_curves.png')
    print("\nTraining curves saved to training_curves.png")
    
    # 评估模型
    print("\nEvaluating model...")
    predictions, std, metrics = evaluate_model(
        model, likelihood, test_x, test_y, data_loader
    )
    
    print("\nEvaluation Metrics:")
    for metric_name, metric_value in metrics.items():
        print(f"  {metric_name}: {metric_value:.4f}")
    
    # 绘制预测结果
    plot_predictions(test_y.numpy(), predictions, std, save_path='predictions.png')
    print("\nPredictions plot saved to predictions.png")
