"""
深度高斯过程天气预测主程序
"""
import torch
import numpy as np
import argparse
import os
from deep_gp_model import DeepGPModel, VariationalDeepGP
from data_loader import WeatherDataLoader
from train import (
    train_deep_gp, train_variational_deep_gp,
    evaluate_model, plot_training_curves, plot_predictions
)
from predict import predict
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description='Deep Gaussian Process for Weather Prediction')
    parser.add_argument('--data_path', type=str, default=None,
                       help='Path to weather data CSV file (if None, synthetic data will be used)')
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
    parser.add_argument('--save_model', type=str, default='deep_gp_model.pth',
                       help='Path to save the trained model')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    print("=" * 60)
    print("Deep Gaussian Process for Weather Prediction")
    print("=" * 60)
    
    # 加载数据
    print("\n[1/5] Loading data...")
    data_loader = WeatherDataLoader(normalize=True)
    
    if args.data_path and os.path.exists(args.data_path):
        print(f"Loading data from {args.data_path}")
        # 这里需要根据实际CSV文件调整列名
        X, y = data_loader.load_from_csv(
            args.data_path,
            feature_cols=None,  # 需要根据实际文件指定
            target_col=None     # 需要根据实际文件指定
        )
    else:
        print(f"Generating synthetic weather data ({args.n_samples} samples)...")
        X, y = data_loader.generate_synthetic_data(
            n_samples=args.n_samples,
            n_features=args.n_features
        )
    
    print(f"Data shape: X={X.shape}, y={y.shape}")
    
    # 准备数据
    print("\n[2/5] Preparing data...")
    data = data_loader.prepare_data(
        X, y,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.seed
    )
    
    train_x, train_y = data['train']
    val_x, val_y = data['val']
    test_x, test_y = data['test']
    
    print(f"Training samples: {len(train_x)}")
    print(f"Validation samples: {len(val_x)}")
    print(f"Test samples: {len(test_x)}")
    
    # 创建模型
    print("\n[3/5] Creating model...")
    from train import DeepGPLikelihood
    likelihood = DeepGPLikelihood()
    
    if args.model_type == 'exact':
        print(f"Using Exact GP model with hidden dimensions: {args.hidden_dims}")
        model = DeepGPModel(train_x, train_y, likelihood, hidden_dims=args.hidden_dims)
    else:
        print(f"Using Variational GP model with {args.num_inducing} inducing points")
        model = VariationalDeepGP(
            input_dim=train_x.size(-1),
            hidden_dims=args.hidden_dims,
            num_inducing=args.num_inducing
        )
    
    # 训练模型
    print("\n[4/5] Training model...")
    print(f"Training for {args.num_epochs} epochs with learning rate {args.lr}")
    
    if args.model_type == 'exact':
        train_losses, val_losses = train_deep_gp(
            model, likelihood, train_x, train_y, val_x, val_y,
            num_epochs=args.num_epochs, lr=args.lr, verbose=True
        )
    else:
        train_losses, val_losses = train_variational_deep_gp(
            model, likelihood, train_x, train_y, val_x, val_y,
            num_epochs=args.num_epochs, lr=args.lr, verbose=True
        )
    
    # 保存模型
    print(f"\nSaving model to {args.save_model}...")
    torch.save({
        'model_state_dict': model.state_dict(),
        'likelihood_state_dict': likelihood.state_dict(),
        'hidden_dims': args.hidden_dims,
        'model_type': args.model_type,
        'input_dim': train_x.size(-1),
        'num_inducing': args.num_inducing if args.model_type == 'variational' else None,
    }, args.save_model)
    
    # 评估模型
    print("\n[5/5] Evaluating model...")
    predictions, std, metrics = evaluate_model(
        model, likelihood, test_x, test_y, data_loader
    )
    
    print("\n" + "=" * 60)
    print("Evaluation Results:")
    print("=" * 60)
    for metric_name, metric_value in metrics.items():
        print(f"  {metric_name}: {metric_value:.4f}")
    print("=" * 60)
    
    # 绘制结果
    print("\nGenerating plots...")
    plot_training_curves(train_losses, val_losses, save_path='training_curves.png')
    print("  - Training curves saved to training_curves.png")
    
    plot_predictions(test_y.numpy(), predictions, std, save_path='predictions.png')
    print("  - Predictions plot saved to predictions.png")
    
    # 示例预测
    print("\nExample prediction:")
    sample_idx = 0
    sample_x = test_x[sample_idx:sample_idx+1]
    pred, pred_std = predict(model, likelihood, sample_x, data_loader)
    true_val = test_y[sample_idx].item()
    if data_loader.normalize:
        true_val = data_loader.inverse_transform_target(
            np.array([[true_val]])
        )[0, 0]
    
    print(f"  Input features: {sample_x[0].numpy()}")
    print(f"  True value: {true_val:.2f}")
    print(f"  Predicted value: {pred[0]:.2f} ± {pred_std[0]:.2f}")
    
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
