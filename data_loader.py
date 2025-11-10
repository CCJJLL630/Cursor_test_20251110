"""
天气数据加载和预处理模块
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import torch


class WeatherDataLoader:
    """
    天气数据加载器
    支持从CSV文件加载或生成模拟数据
    """
    def __init__(self, normalize=True, scaler_type='standard'):
        """
        Args:
            normalize: 是否标准化数据
            scaler_type: 'standard' 或 'minmax'
        """
        self.normalize = normalize
        self.scaler_type = scaler_type
        self.feature_scaler = None
        self.target_scaler = None
    
    def generate_synthetic_data(self, n_samples=1000, n_features=5, noise_level=0.1):
        """
        生成模拟天气数据用于演示
        
        Args:
            n_samples: 样本数量
            n_features: 特征数量（温度、湿度、气压、风速、云量等）
            noise_level: 噪声水平
        """
        np.random.seed(42)
        
        # 生成特征：模拟天气相关特征
        # 特征包括：温度、湿度、气压、风速、云量
        features = np.zeros((n_samples, n_features))
        
        # 温度：季节性变化 + 随机波动
        time = np.linspace(0, 365, n_samples)
        features[:, 0] = 20 + 10 * np.sin(2 * np.pi * time / 365) + np.random.normal(0, 2, n_samples)
        
        # 湿度：与温度负相关
        features[:, 1] = 60 - 0.5 * features[:, 0] + np.random.normal(0, 5, n_samples)
        features[:, 1] = np.clip(features[:, 1], 0, 100)
        
        # 气压：相对稳定但有波动
        features[:, 2] = 1013 + np.random.normal(0, 10, n_samples)
        
        # 风速：随机但有一定范围
        features[:, 3] = np.abs(np.random.normal(5, 3, n_samples))
        
        # 云量：0-100之间
        features[:, 4] = np.abs(np.random.normal(50, 20, n_samples))
        features[:, 4] = np.clip(features[:, 4], 0, 100)
        
        # 生成目标：明天的温度（基于今天的特征）
        # 使用非线性关系模拟真实天气预测
        target = (
            0.5 * features[:, 0] +  # 今天的温度
            0.1 * features[:, 1] -  # 湿度影响
            0.05 * features[:, 2] +  # 气压影响
            0.2 * features[:, 3] +  # 风速影响
            0.1 * np.sin(features[:, 0] / 10) +  # 非线性项
            np.random.normal(0, noise_level * 5, n_samples)
        )
        
        # 添加一些滞后特征（使用前几天的数据）
        if n_samples > 7:
            for i in range(7, n_samples):
                target[i] += 0.1 * features[i-1, 0] + 0.05 * features[i-2, 0]
        
        return features, target.reshape(-1, 1)
    
    def load_from_csv(self, filepath, feature_cols=None, target_col=None):
        """
        从CSV文件加载数据
        
        Args:
            filepath: CSV文件路径
            feature_cols: 特征列名列表
            target_col: 目标列名
        """
        df = pd.read_csv(filepath)
        
        if feature_cols is None:
            # 默认使用除目标列外的所有列
            feature_cols = [col for col in df.columns if col != target_col]
        
        features = df[feature_cols].values
        target = df[target_col].values.reshape(-1, 1)
        
        return features, target
    
    def preprocess(self, X, y=None, fit=True):
        """
        数据预处理
        
        Args:
            X: 特征数据
            y: 目标数据（可选）
            fit: 是否拟合scaler（训练时True，预测时False）
        """
        X = np.array(X)
        
        if fit:
            if self.scaler_type == 'standard':
                self.feature_scaler = StandardScaler()
            else:
                self.feature_scaler = MinMaxScaler()
            
            X_scaled = self.feature_scaler.fit_transform(X)
            
            if y is not None:
                y = np.array(y)
                if self.scaler_type == 'standard':
                    self.target_scaler = StandardScaler()
                else:
                    self.target_scaler = MinMaxScaler()
                y_scaled = self.target_scaler.fit_transform(y)
                return X_scaled, y_scaled
            else:
                return X_scaled
        else:
            # 预测时使用已拟合的scaler
            X_scaled = self.feature_scaler.transform(X)
            if y is not None:
                y = np.array(y)
                y_scaled = self.target_scaler.transform(y)
                return X_scaled, y_scaled
            else:
                return X_scaled
    
    def inverse_transform_target(self, y_scaled):
        """
        将标准化的目标值转换回原始尺度
        """
        if self.target_scaler is None:
            return y_scaled
        return self.target_scaler.inverse_transform(y_scaled)
    
    def prepare_data(self, X, y, test_size=0.2, val_size=0.1, random_state=42):
        """
        准备训练、验证和测试数据
        
        Args:
            X: 特征数据
            y: 目标数据
            test_size: 测试集比例
            val_size: 验证集比例（从训练集中划分）
            random_state: 随机种子
        """
        # 预处理
        if self.normalize:
            X_scaled, y_scaled = self.preprocess(X, y, fit=True)
        else:
            X_scaled, y_scaled = X, y
        
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_scaled, test_size=test_size, random_state=random_state
        )
        
        # 从训练集中划分验证集
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size, random_state=random_state
        )
        
        # 转换为PyTorch张量
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).squeeze()
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_tensor = torch.FloatTensor(y_val).squeeze()
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.FloatTensor(y_test).squeeze()
        
        return {
            'train': (X_train_tensor, y_train_tensor),
            'val': (X_val_tensor, y_val_tensor),
            'test': (X_test_tensor, y_test_tensor)
        }
