"""
使用训练好的模型进行预测
"""
import torch
import numpy as np
from deep_gp_model import DeepGPModel
from data_loader import WeatherDataLoader
import pickle


def load_model(model_path, model_class=DeepGPModel):
    """
    加载训练好的模型
    
    Args:
        model_path: 模型保存路径
        model_class: 模型类
    """
    checkpoint = torch.load(model_path)
    return checkpoint


def predict(model, likelihood, X, data_loader=None, return_std=True):
    """
    使用模型进行预测
    
    Args:
        model: 训练好的模型
        likelihood: 似然函数
        X: 输入特征
        data_loader: 数据加载器（用于反标准化）
        return_std: 是否返回标准差
    
    Returns:
        predictions: 预测值
        std: 预测标准差（如果return_std=True）
    """
    model.eval()
    likelihood.eval()
    
    # 如果X是numpy数组，转换为tensor
    if isinstance(X, np.ndarray):
        X = torch.FloatTensor(X)
    
    # 如果使用了标准化，需要标准化输入
    if data_loader and data_loader.normalize:
        X = torch.FloatTensor(data_loader.preprocess(X.numpy(), fit=False))
    
    with torch.no_grad():
        output = model(X)
        predictions = likelihood(output).mean
        std = likelihood(output).stddev if return_std else None
    
    predictions_np = predictions.numpy()
    
    # 反标准化
    if data_loader and data_loader.normalize:
        predictions_np = data_loader.inverse_transform_target(
            predictions_np.reshape(-1, 1)
        ).flatten()
        if std is not None:
            # 标准差也需要反标准化
            std_np = std.numpy()
            std_np = std_np * data_loader.target_scaler.scale_[0]
            std = std_np
    
    if return_std:
        return predictions_np, std.numpy() if isinstance(std, torch.Tensor) else std
    else:
        return predictions_np


def predict_batch(model, likelihood, X_batch, batch_size=100, data_loader=None):
    """
    批量预测（适合大规模数据）
    """
    predictions_list = []
    std_list = []
    
    for i in range(0, len(X_batch), batch_size):
        X_chunk = X_batch[i:i+batch_size]
        pred, std = predict(model, likelihood, X_chunk, data_loader, return_std=True)
        predictions_list.append(pred)
        std_list.append(std)
    
    predictions = np.concatenate(predictions_list)
    std = np.concatenate(std_list)
    
    return predictions, std


if __name__ == "__main__":
    # 示例：使用训练好的模型进行预测
    print("This script provides prediction functions.")
    print("Use these functions in your main script or import them.")
