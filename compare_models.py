"""
对比实验：比较原始模型和优化模型在不同层数下的性能
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from deep_gp_model import DeepGPModel
from deep_gp_optimized import OptimizedDeepGPModel
from data_loader import WeatherDataLoader
from train import train_deep_gp, evaluate_model as eval_original, DeepGPLikelihood as OrigDeepGPLikelihood
from train_optimized import train_optimized_deep_gp, evaluate_model as eval_optimized, DeepGPLikelihood as OptDeepGPLikelihood


def compare_models_across_depths(n_samples=1000, n_features=5, 
                                 max_layers=5, epochs_per_test=50):
    """
    比较不同层数下原始模型和优化模型的性能
    
    Args:
        n_samples: 样本数量
        n_features: 特征数量
        max_layers: 最大层数
        epochs_per_test: 每次测试的训练轮数
    """
    print("=" * 80)
    print("深度高斯过程层数对比实验")
    print("=" * 80)
    
    # 加载数据
    print("\n加载数据...")
    data_loader = WeatherDataLoader(normalize=True)
    X, y = data_loader.generate_synthetic_data(n_samples=n_samples, n_features=n_features)
    data = data_loader.prepare_data(X, y, test_size=0.2, val_size=0.1)
    
    train_x, train_y = data['train']
    val_x, val_y = data['val']
    test_x, test_y = data['test']
    
    # 存储结果
    results = {
        'depths': [],
        'original_rmse': [],
        'optimized_rmse': [],
        'original_r2': [],
        'optimized_r2': []
    }
    
    # 测试不同层数
    for num_layers in range(1, max_layers + 1):
        print(f"\n{'='*80}")
        print(f"测试 {num_layers} 层模型")
        print(f"{'='*80}")
        
        # 生成隐藏层维度（每层维度递减）
        base_dim = 32
        hidden_dims = [max(8, base_dim // (2**i)) for i in range(num_layers)]
        print(f"隐藏层维度: {hidden_dims}")
        
        # 原始模型
        print("\n训练原始模型...")
        try:
            likelihood_orig = OrigDeepGPLikelihood()
            model_orig = DeepGPModel(train_x, train_y, likelihood_orig, hidden_dims=hidden_dims)
            
            train_losses_orig, val_losses_orig = train_deep_gp(
                model_orig, likelihood_orig, train_x, train_y, val_x, val_y,
                num_epochs=epochs_per_test, lr=0.01, verbose=False
            )
            
            pred_orig, std_orig, metrics_orig = eval_original(
                model_orig, likelihood_orig, test_x, test_y, data_loader
            )
            
            print(f"原始模型 - RMSE: {metrics_orig['RMSE']:.4f}, R²: {metrics_orig['R²']:.4f}")
            
            orig_rmse = metrics_orig['RMSE']
            orig_r2 = metrics_orig['R²']
        except Exception as e:
            print(f"原始模型训练失败: {e}")
            orig_rmse = float('inf')
            orig_r2 = -float('inf')
        
        # 优化模型
        print("\n训练优化模型...")
        try:
            likelihood_opt = OptDeepGPLikelihood()
            model_opt = OptimizedDeepGPModel(
                train_x, train_y, likelihood_opt,
                hidden_dims=hidden_dims,
                use_residual=True,
                use_layer_norm=True,
                residual_alpha=0.3
            )
            
            train_losses_opt, val_losses_opt = train_optimized_deep_gp(
                model_opt, likelihood_opt, train_x, train_y, val_x, val_y,
                num_epochs=epochs_per_test, lr=0.01, verbose=False
            )
            
            pred_opt, std_opt, metrics_opt = eval_optimized(
                model_opt, likelihood_opt, test_x, test_y, data_loader
            )
            
            print(f"优化模型 - RMSE: {metrics_opt['RMSE']:.4f}, R²: {metrics_opt['R²']:.4f}")
            
            opt_rmse = metrics_opt['RMSE']
            opt_r2 = metrics_opt['R²']
        except Exception as e:
            print(f"优化模型训练失败: {e}")
            opt_rmse = float('inf')
            opt_r2 = -float('inf')
        
        # 保存结果
        results['depths'].append(num_layers)
        results['original_rmse'].append(orig_rmse)
        results['optimized_rmse'].append(opt_rmse)
        results['original_r2'].append(orig_r2)
        results['optimized_r2'].append(opt_r2)
        
        # 计算改进
        if orig_rmse != float('inf') and opt_rmse != float('inf'):
            improvement = ((orig_rmse - opt_rmse) / orig_rmse) * 100
            print(f"\n改进: RMSE降低了 {improvement:.2f}%")
    
    # 绘制对比图
    print("\n" + "=" * 80)
    print("生成对比图表...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # RMSE对比
    ax1.plot(results['depths'], results['original_rmse'], 
             'o-', label='原始模型', linewidth=2, markersize=8)
    ax1.plot(results['depths'], results['optimized_rmse'], 
             's-', label='优化模型', linewidth=2, markersize=8)
    ax1.set_xlabel('层数', fontsize=12)
    ax1.set_ylabel('RMSE', fontsize=12)
    ax1.set_title('不同层数下的RMSE对比', fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(results['depths'])
    
    # R²对比
    ax2.plot(results['depths'], results['original_r2'], 
             'o-', label='原始模型', linewidth=2, markersize=8)
    ax2.plot(results['depths'], results['optimized_r2'], 
             's-', label='优化模型', linewidth=2, markersize=8)
    ax2.set_xlabel('层数', fontsize=12)
    ax2.set_ylabel('R²', fontsize=12)
    ax2.set_title('不同层数下的R²对比', fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(results['depths'])
    
    plt.tight_layout()
    plt.savefig('depth_comparison.png', dpi=300, bbox_inches='tight')
    print("对比图已保存到 depth_comparison.png")
    
    # 打印总结
    print("\n" + "=" * 80)
    print("实验结果总结")
    print("=" * 80)
    print(f"{'层数':<8} {'原始RMSE':<15} {'优化RMSE':<15} {'改进(%)':<12} {'原始R²':<12} {'优化R²':<12}")
    print("-" * 80)
    
    for i, depth in enumerate(results['depths']):
        orig_rmse = results['original_rmse'][i]
        opt_rmse = results['optimized_rmse'][i]
        orig_r2 = results['original_r2'][i]
        opt_r2 = results['optimized_r2'][i]
        
        if orig_rmse != float('inf') and opt_rmse != float('inf'):
            improvement = ((orig_rmse - opt_rmse) / orig_rmse) * 100
        else:
            improvement = 0.0
        
        print(f"{depth:<8} {orig_rmse:<15.4f} {opt_rmse:<15.4f} "
              f"{improvement:<12.2f} {orig_r2:<12.4f} {opt_r2:<12.4f}")
    
    return results


if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 运行对比实验
    results = compare_models_across_depths(
        n_samples=800,
        n_features=5,
        max_layers=4,
        epochs_per_test=50
    )
