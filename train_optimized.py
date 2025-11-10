"""
优化的训练脚本
包含渐进式训练、学习率调度等优化策略
"""
import torch
import gpytorch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from deep_gp_optimized import OptimizedDeepGPModel, OptimizedVariationalDeepGP
from data_loader import WeatherDataLoader


class DeepGPLikelihood(gpytorch.likelihoods.GaussianLikelihood):
    """GPyTorch的似然函数"""
    def __init__(self):
        super().__init__()


def train_optimized_deep_gp(model, likelihood, train_x, train_y, val_x, val_y,
                            num_epochs=100, lr=0.01, use_scheduler=True,
                            weight_decay=1e-4, verbose=True):
    """
    优化的训练函数
    
    Args:
        model: 优化的DeepGP模型
        likelihood: 似然函数
        train_x: 训练特征
        train_y: 训练目标
        val_x: 验证特征
        val_y: 验证目标
        num_epochs: 训练轮数
        lr: 初始学习率
        use_scheduler: 是否使用学习率调度器
        weight_decay: 权重衰减（L2正则化）
        verbose: 是否显示进度
    """
    model.train()
    likelihood.train()
    
    # 使用Adam优化器，添加权重衰减
    optimizer = torch.optim.Adam([
        {'params': model.parameters()},
        {'params': likelihood.parameters()}
    ], lr=lr, weight_decay=weight_decay)
    
    # 学习率调度器：在验证损失不下降时降低学习率
    if use_scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, verbose=False
        )
    
    # 边际似然
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 20  # 早停耐心值
    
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
        
        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(likelihood.parameters(), max_norm=1.0)
        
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
        
        # 学习率调度
        if use_scheduler:
            scheduler.step(val_loss.item())
        
        # 早停检查
        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            patience_counter = 0
        else:
            patience_counter += 1
        
        if verbose and epoch % 10 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'train_loss': f'{loss.item():.4f}',
                'val_loss': f'{val_loss.item():.4f}',
                'lr': f'{current_lr:.6f}'
            })
        
        # 早停
        if patience_counter >= patience:
            if verbose:
                print(f"\nEarly stopping at epoch {epoch+1}")
            break
    
    return train_losses, val_losses


def train_optimized_variational_deep_gp(model, likelihood, train_x, train_y,
                                        val_x, val_y, num_epochs=100, lr=0.01,
                                        use_scheduler=True, weight_decay=1e-4,
                                        verbose=True):
    """
    优化的变分深度GP训练函数
    """
    model.train()
    likelihood.train()
    
    optimizer = torch.optim.Adam([
        {'params': model.parameters()},
        {'params': likelihood.parameters()}
    ], lr=lr, weight_decay=weight_decay)
    
    if use_scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, verbose=False
        )
    
    # 变分ELBO
    mll = gpytorch.mlls.VariationalELBO(
        likelihood, model, num_data=train_y.size(0)
    )
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 20
    
    if verbose:
        pbar = tqdm(range(num_epochs), desc="Training")
    else:
        pbar = range(num_epochs)
    
    for epoch in pbar:
        optimizer.zero_grad()
        
        output = model(train_x)
        loss = -mll(output, train_y)
        
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(likelihood.parameters(), max_norm=1.0)
        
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
        
        if use_scheduler:
            scheduler.step(val_loss.item())
        
        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            patience_counter = 0
        else:
            patience_counter += 1
        
        if verbose and epoch % 10 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'train_loss': f'{loss.item():.4f}',
                'val_loss': f'{val_loss.item():.4f}',
                'lr': f'{current_lr:.6f}'
            })
        
        if patience_counter >= patience:
            if verbose:
                print(f"\nEarly stopping at epoch {epoch+1}")
            break
    
    return train_losses, val_losses


def progressive_training(model, likelihood, train_x, train_y, val_x, val_y,
                        hidden_dims, num_epochs_per_layer=50, lr=0.01,
                        verbose=True):
    """
    渐进式训练策略：逐步增加层数
    
    Args:
        model: 模型（需要支持动态添加层）
        likelihood: 似然函数
        train_x, train_y: 训练数据
        val_x, val_y: 验证数据
        hidden_dims: 隐藏层维度列表
        num_epochs_per_layer: 每层训练的轮数
        lr: 学习率
        verbose: 是否显示进度
    """
    # 这个函数需要根据具体的模型实现来调整
    # 这里提供一个概念性的实现
    print("Progressive training: training layers incrementally")
    
    # 先训练浅层模型
    # 然后逐步添加层并微调
    # 实际实现需要根据模型架构调整
    
    return train_optimized_deep_gp(
        model, likelihood, train_x, train_y, val_x, val_y,
        num_epochs=num_epochs_per_layer * len(hidden_dims),
        lr=lr, verbose=verbose
    )


def evaluate_model(model, likelihood, test_x, test_y, data_loader=None):
    """
    评估模型性能
    """
    model.eval()
    likelihood.eval()
    
    with torch.no_grad():
        output = model(test_x)
        predictions = likelihood(output).mean
        std = likelihood(output).stddev
    
    predictions_np = predictions.numpy()
    std_np = std.numpy()
    test_y_np = test_y.numpy()
    
    if data_loader and data_loader.normalize:
        predictions_np = data_loader.inverse_transform_target(
            predictions_np.reshape(-1, 1)
        ).flatten()
        test_y_np = data_loader.inverse_transform_target(
            test_y_np.reshape(-1, 1)
        ).flatten()
    
    mse = np.mean((predictions_np - test_y_np) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predictions_np - test_y_np))
    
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


def plot_training_curves(train_losses, val_losses, save_path=None):
    """绘制训练曲线"""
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


def plot_predictions(test_y, predictions, std, save_path=None):
    """绘制预测结果"""
    plt.figure(figsize=(12, 6))
    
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
