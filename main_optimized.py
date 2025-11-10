"""
优化的深度高斯过程天气预测主程序
"""
import torch
import numpy as np
import argparse
import os
from deep_gp_optimized import OptimizedDeepGPModel, OptimizedVariationalDeepGP
from data_loader import WeatherDataLoader
from train_optimized import (
    train_optimized_deep_gp, train_optimized_variational_deep_gp,
    evaluate_model, plot_training_curves, plot_predictions
)
from predict import predict


def main():
    parser = argparse.ArgumentParser(
        description='Optimized Deep Gaussian Process for Weather Prediction'
    )
    parser.add_argument('--data_path', type=str, default=None,
                       help='Path to weather data CSV file')
    parser.add_argument('--n_samples', type=int, default=1000,
                       help='Number of samples for synthetic data')
    parser.add_argument('--n_features', type=int, default=5,
                       help='Number of input features')
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[32, 16],
                       help='Hidden layer dimensions')
    parser.add_argument('--num_epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.01,
                       help='Learning rate')
    parser.add_argument('--test_size', type=float, default=0.2,
                       help='Test set size ratio')
    parser.add_argument('--val_size', type=float, default=0.1,
                       help='Validation set size ratio')
    parser.add_argument('--model_type', type=str, default='exact',
                       choices=['exact', 'variational'],
                       help='Model type: exact GP or variational GP')
    parser.add_argument('--num_inducing', type=int, default=50,
                       help='Number of inducing points for variational GP')
    parser.add_argument('--use_residual', action='store_true', default=True,
                       help='Use residual connections')
    parser.add_argument('--no_residual', dest='use_residual', action='store_false',
                       help='Disable residual connections')
    parser.add_argument('--use_layer_norm', action='store_true', default=True,
                       help='Use layer normalization')
    parser.add_argument('--no_layer_norm', dest='use_layer_norm', action='store_false',
                       help='Disable layer normalization')
    parser.add_argument('--residual_alpha', type=float, default=0.3,
                       help='Residual connection weight (0-1)')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay (L2 regularization)')
    parser.add_argument('--save_model', type=str, default='optimized_deep_gp_model.pth',
                       help='Path to save the trained model')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    print("=" * 80)
    print("优化的深度高斯过程天气预测")
    print("=" * 80)
    print(f"优化选项:")
    print(f"  - 残差连接: {args.use_residual}")
    print(f"  - 层归一化: {args.use_layer_norm}")
    print(f"  - 残差权重: {args.residual_alpha}")
    print(f"  - 权重衰减: {args.weight_decay}")
    print("=" * 80)
    
    # 加载数据
    print("\n[1/5] 加载数据...")
    data_loader = WeatherDataLoader(normalize=True)
    
    if args.data_path and os.path.exists(args.data_path):
        print(f"从 {args.data_path} 加载数据")
        X, y = data_loader.load_from_csv(
            args.data_path,
            feature_cols=None,
            target_col=None
        )
    else:
        print(f"生成合成天气数据 ({args.n_samples} 样本)...")
        X, y = data_loader.generate_synthetic_data(
            n_samples=args.n_samples,
            n_features=args.n_features
        )
    
    print(f"数据形状: X={X.shape}, y={y.shape}")
    
    # 准备数据
    print("\n[2/5] 准备数据...")
    data = data_loader.prepare_data(
        X, y,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.seed
    )
    
    train_x, train_y = data['train']
    val_x, val_y = data['val']
    test_x, test_y = data['test']
    
    print(f"训练样本: {len(train_x)}")
    print(f"验证样本: {len(val_x)}")
    print(f"测试样本: {len(test_x)}")
    
    # 创建模型
    print("\n[3/5] 创建优化模型...")
    from train_optimized import DeepGPLikelihood
    likelihood = DeepGPLikelihood()
    
    if args.model_type == 'exact':
        print(f"使用优化的Exact GP模型")
        print(f"隐藏层维度: {args.hidden_dims}")
        model = OptimizedDeepGPModel(
            train_x, train_y, likelihood,
            hidden_dims=args.hidden_dims,
            use_residual=args.use_residual,
            use_layer_norm=args.use_layer_norm,
            residual_alpha=args.residual_alpha
        )
    else:
        print(f"使用优化的Variational GP模型")
        print(f"诱导点数量: {args.num_inducing}")
        model = OptimizedVariationalDeepGP(
            input_dim=train_x.size(-1),
            hidden_dims=args.hidden_dims,
            num_inducing=args.num_inducing,
            use_residual=args.use_residual,
            use_layer_norm=args.use_layer_norm,
            residual_alpha=args.residual_alpha
        )
    
    # 训练模型
    print("\n[4/5] 训练模型...")
    print(f"训练 {args.num_epochs} 轮，学习率 {args.lr}")
    
    if args.model_type == 'exact':
        train_losses, val_losses = train_optimized_deep_gp(
            model, likelihood, train_x, train_y, val_x, val_y,
            num_epochs=args.num_epochs, lr=args.lr,
            weight_decay=args.weight_decay, verbose=True
        )
    else:
        train_losses, val_losses = train_optimized_variational_deep_gp(
            model, likelihood, train_x, train_y, val_x, val_y,
            num_epochs=args.num_epochs, lr=args.lr,
            weight_decay=args.weight_decay, verbose=True
        )
    
    # 保存模型
    print(f"\n保存模型到 {args.save_model}...")
    torch.save({
        'model_state_dict': model.state_dict(),
        'likelihood_state_dict': likelihood.state_dict(),
        'hidden_dims': args.hidden_dims,
        'model_type': args.model_type,
        'input_dim': train_x.size(-1),
        'num_inducing': args.num_inducing if args.model_type == 'variational' else None,
        'use_residual': args.use_residual,
        'use_layer_norm': args.use_layer_norm,
        'residual_alpha': args.residual_alpha,
    }, args.save_model)
    
    # 评估模型
    print("\n[5/5] 评估模型...")
    predictions, std, metrics = evaluate_model(
        model, likelihood, test_x, test_y, data_loader
    )
    
    print("\n" + "=" * 80)
    print("评估结果:")
    print("=" * 80)
    for metric_name, metric_value in metrics.items():
        print(f"  {metric_name}: {metric_value:.4f}")
    print("=" * 80)
    
    # 绘制结果
    print("\n生成图表...")
    plot_training_curves(train_losses, val_losses, 
                         save_path='optimized_training_curves.png')
    print("  - 训练曲线已保存到 optimized_training_curves.png")
    
    plot_predictions(test_y.numpy(), predictions, std, 
                    save_path='optimized_predictions.png')
    print("  - 预测结果图已保存到 optimized_predictions.png")
    
    # 示例预测
    print("\n示例预测:")
    sample_idx = 0
    sample_x = test_x[sample_idx:sample_idx+1]
    pred, pred_std = predict(model, likelihood, sample_x, data_loader)
    true_val = test_y[sample_idx].item()
    if data_loader.normalize:
        true_val = data_loader.inverse_transform_target(
            np.array([[true_val]])
        )[0, 0]
    
    print(f"  输入特征: {sample_x[0].numpy()}")
    print(f"  真实值: {true_val:.2f}")
    print(f"  预测值: {pred[0]:.2f} ± {pred_std[0]:.2f}")
    
    print("\n训练完成！")


if __name__ == "__main__":
    main()
