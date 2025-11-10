"""
优化的深度高斯过程模型
解决层数增加时预测误差增大的问题
"""
import torch
import gpytorch
from gpytorch.models import ExactGP, ApproximateGP
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy
from gpytorch.kernels import ScaleKernel, RBFKernel
from gpytorch.means import ConstantMean
from gpytorch.distributions import MultivariateNormal
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class LayerNormalization(nn.Module):
    """
    层归一化模块，用于稳定深层GP的训练
    """
    def __init__(self, dim, eps=1e-5):
        super(LayerNormalization, self).__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(1))
    
    def forward(self, x):
        # 计算均值和方差
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        # 归一化
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_norm + self.beta


class ResidualConnection(nn.Module):
    """
    残差连接模块，允许信息直接传递到更深层
    解决梯度消失和训练困难问题
    """
    def __init__(self, dim_in, dim_out, use_projection=False):
        super(ResidualConnection, self).__init__()
        self.use_projection = use_projection
        if use_projection and dim_in != dim_out:
            self.projection = nn.Linear(dim_in, dim_out, bias=False)
        else:
            self.projection = None
    
    def forward(self, x, residual):
        """
        Args:
            x: 当前层的输出
            residual: 残差（前一层或更早层的输出）
        """
        if self.projection is not None:
            residual = self.projection(residual)
        # 残差连接：当前输出 + 残差
        return x + residual


class StableCovarianceKernel(ScaleKernel):
    """
    稳定的协方差核，添加数值稳定性约束
    """
    def __init__(self, base_kernel, eps=1e-6):
        super(StableCovarianceKernel, self).__init__(base_kernel)
        self.eps = eps
    
    def forward(self, x1, x2=None, **params):
        covar = super().forward(x1, x2, **params)
        # 添加小的正则项确保数值稳定性
        if covar.dim() == 2:
            covar = covar + torch.eye(covar.size(-1), device=covar.device) * self.eps
        return covar


class OptimizedDeepGPModel(ExactGP):
    """
    优化的深度GP模型
    包含以下优化：
    1. 残差连接（Residual Connections）
    2. 层归一化（Layer Normalization）
    3. 稳定的协方差核
    4. 改进的权重初始化
    """
    def __init__(self, train_x, train_y, likelihood, hidden_dims=[32, 16],
                 use_residual=True, use_layer_norm=True, residual_alpha=0.5):
        """
        Args:
            train_x: 训练输入
            train_y: 训练目标
            likelihood: 似然函数
            hidden_dims: 隐藏层维度列表
            use_residual: 是否使用残差连接
            use_layer_norm: 是否使用层归一化
            residual_alpha: 残差连接的权重（0-1之间）
        """
        super(OptimizedDeepGPModel, self).__init__(train_x, train_y, likelihood)
        
        self.hidden_dims = hidden_dims
        self.use_residual = use_residual
        self.use_layer_norm = use_layer_norm
        self.residual_alpha = residual_alpha
        
        input_dim = train_x.size(-1)
        
        # 第一层：输入到第一个隐藏层
        self.mean_module_1 = ConstantMean()
        self.covar_module_1 = StableCovarianceKernel(
            RBFKernel(ard_num_dims=input_dim)
        )
        
        # 隐藏层GP模块
        self.mean_modules = nn.ModuleList()
        self.covar_modules = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        self.residual_connections = nn.ModuleList()
        
        prev_dim = input_dim
        for i, hidden_dim in enumerate(hidden_dims):
            # GP层
            self.mean_modules.append(ConstantMean())
            self.covar_modules.append(StableCovarianceKernel(
                RBFKernel(ard_num_dims=prev_dim)
            ))
            
            # 层归一化
            if use_layer_norm:
                self.layer_norms.append(LayerNormalization(prev_dim))
            else:
                self.layer_norms.append(nn.Identity())
            
            # 残差连接
            if use_residual:
                use_proj = (prev_dim != hidden_dim)
                self.residual_connections.append(
                    ResidualConnection(prev_dim, hidden_dim, use_proj)
                )
            else:
                self.residual_connections.append(nn.Identity())
            
            prev_dim = hidden_dim
        
        # 输出层
        self.mean_module_out = ConstantMean()
        self.covar_module_out = StableCovarianceKernel(
            RBFKernel(ard_num_dims=hidden_dims[-1])
        )
        
        # 改进的权重初始化
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        改进的权重初始化策略
        """
        # 初始化均值模块
        for mean_module in [self.mean_module_1] + list(self.mean_modules) + [self.mean_module_out]:
            if hasattr(mean_module, 'constant'):
                nn.init.normal_(mean_module.constant, mean=0.0, std=0.1)
        
        # 初始化核函数参数
        for covar_module in [self.covar_module_1] + list(self.covar_modules) + [self.covar_module_out]:
            if hasattr(covar_module, 'base_kernel'):
                if hasattr(covar_module.base_kernel, 'lengthscale'):
                    # 初始化长度尺度
                    nn.init.uniform_(
                        covar_module.base_kernel.lengthscale,
                        0.5, 2.0
                    )
                if hasattr(covar_module, 'outputscale'):
                    # 初始化输出尺度
                    nn.init.uniform_(
                        covar_module.outputscale,
                        0.5, 2.0
                    )
    
    def forward(self, x):
        """
        优化的前向传播
        """
        # 保存输入用于残差连接
        residual_stack = [x] if self.use_residual else []
        
        # 第一层
        mean_x = self.mean_module_1(x)
        covar_x = self.covar_module_1(x)
        dist = MultivariateNormal(mean_x, covar_x)
        
        if self.training:
            h = dist.mean
        else:
            h = dist.sample()
        
        # 通过隐藏层
        for i, (mean_mod, covar_mod, layer_norm, residual_conn) in enumerate(
            zip(self.mean_modules, self.covar_modules, 
                self.layer_norms, self.residual_connections)
        ):
            # 层归一化
            h_normalized = layer_norm(h)
            
            # GP层
            mean_h = mean_mod(h_normalized)
            covar_h = covar_mod(h_normalized)
            dist_h = MultivariateNormal(mean_h, covar_h)
            
            if self.training:
                h_new = dist_h.mean
            else:
                h_new = dist_h.sample()
            
            # 残差连接
            if self.use_residual and len(residual_stack) > 0:
                # 使用最近的残差
                residual = residual_stack[-1]
                # 如果维度不匹配，使用投影
                if residual.size(-1) != h_new.size(-1):
                    # 简单的线性投影
                    if residual.size(-1) < h_new.size(-1):
                        # 扩展维度
                        padding = h_new.size(-1) - residual.size(-1)
                        residual = F.pad(residual, (0, padding))
                    else:
                        # 截断维度
                        residual = residual[..., :h_new.size(-1)]
                
                # 加权残差连接
                h_new = (1 - self.residual_alpha) * h_new + self.residual_alpha * residual
            
            h = h_new
            
            # 更新残差栈（保留最近的几层）
            if self.use_residual:
                residual_stack.append(h)
                if len(residual_stack) > 3:  # 只保留最近3层
                    residual_stack.pop(0)
        
        # 输出层
        mean_out = self.mean_module_out(h)
        covar_out = self.covar_module_out(h)
        
        return MultivariateNormal(mean_out, covar_out)


class OptimizedVariationalDeepGP(ApproximateGP):
    """
    优化的变分深度GP模型
    包含改进的变分推断和稳定性优化
    """
    def __init__(self, input_dim, hidden_dims=[32, 16], num_inducing=50,
                 use_residual=True, use_layer_norm=True, residual_alpha=0.5):
        """
        Args:
            input_dim: 输入特征维度
            hidden_dims: 隐藏层维度列表
            num_inducing: 每层的诱导点数量
            use_residual: 是否使用残差连接
            use_layer_norm: 是否使用层归一化
            residual_alpha: 残差连接的权重
        """
        # 第一层
        inducing_points_1 = torch.randn(num_inducing, input_dim)
        # 改进的诱导点初始化
        inducing_points_1 = inducing_points_1 * 0.1  # 缩小初始范围
        
        variational_distribution_1 = CholeskyVariationalDistribution(num_inducing)
        variational_strategy_1 = VariationalStrategy(
            self, inducing_points_1, variational_distribution_1, 
            learn_inducing_locations=True
        )
        super(OptimizedVariationalDeepGP, self).__init__(variational_strategy_1)
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.use_residual = use_residual
        self.use_layer_norm = use_layer_norm
        self.residual_alpha = residual_alpha
        
        # 第一层GP
        self.mean_module_1 = ConstantMean()
        self.covar_module_1 = StableCovarianceKernel(
            RBFKernel(ard_num_dims=input_dim)
        )
        
        # 隐藏层GP
        self.mean_modules = nn.ModuleList()
        self.covar_modules = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        self.residual_connections = nn.ModuleList()
        self.variational_strategies = nn.ModuleList()
        
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            # 改进的诱导点初始化
            inducing = torch.randn(num_inducing, prev_dim) * 0.1
            var_dist = CholeskyVariationalDistribution(num_inducing)
            var_strategy = VariationalStrategy(
                self, inducing, var_dist, learn_inducing_locations=True
            )
            self.variational_strategies.append(var_strategy)
            
            # GP层
            self.mean_modules.append(ConstantMean())
            self.covar_modules.append(StableCovarianceKernel(
                RBFKernel(ard_num_dims=prev_dim)
            ))
            
            # 层归一化
            if use_layer_norm:
                self.layer_norms.append(LayerNormalization(prev_dim))
            else:
                self.layer_norms.append(nn.Identity())
            
            # 残差连接
            if use_residual:
                self.residual_connections.append(
                    ResidualConnection(prev_dim, hidden_dim, 
                                     use_projection=(prev_dim != hidden_dim))
                )
            else:
                self.residual_connections.append(nn.Identity())
            
            prev_dim = hidden_dim
        
        # 输出层
        self.mean_module_out = ConstantMean()
        self.covar_module_out = StableCovarianceKernel(
            RBFKernel(ard_num_dims=hidden_dims[-1])
        )
        
        # 权重初始化
        self._initialize_weights()
    
    def _initialize_weights(self):
        """改进的权重初始化"""
        for mean_module in [self.mean_module_1] + list(self.mean_modules) + [self.mean_module_out]:
            if hasattr(mean_module, 'constant'):
                nn.init.normal_(mean_module.constant, mean=0.0, std=0.1)
        
        for covar_module in [self.covar_module_1] + list(self.covar_modules) + [self.covar_module_out]:
            if hasattr(covar_module, 'base_kernel'):
                if hasattr(covar_module.base_kernel, 'lengthscale'):
                    nn.init.uniform_(
                        covar_module.base_kernel.lengthscale,
                        0.5, 2.0
                    )
                if hasattr(covar_module, 'outputscale'):
                    nn.init.uniform_(
                        covar_module.outputscale,
                        0.5, 2.0
                    )
    
    def forward(self, x):
        """优化的前向传播"""
        residual_stack = [x] if self.use_residual else []
        
        # 第一层
        mean_x = self.mean_module_1(x)
        covar_x = self.covar_module_1(x)
        dist = MultivariateNormal(mean_x, covar_x)
        
        if self.training:
            h = dist.mean
        else:
            h = dist.sample()
        
        # 通过隐藏层
        for i, (mean_mod, covar_mod, layer_norm, residual_conn) in enumerate(
            zip(self.mean_modules, self.covar_modules,
                self.layer_norms, self.residual_connections)
        ):
            # 层归一化
            h_normalized = layer_norm(h)
            
            # GP层
            mean_h = mean_mod(h_normalized)
            covar_h = covar_mod(h_normalized)
            dist_h = MultivariateNormal(mean_h, covar_h)
            
            if self.training:
                h_new = dist_h.mean
            else:
                h_new = dist_h.sample()
            
            # 残差连接
            if self.use_residual and len(residual_stack) > 0:
                residual = residual_stack[-1]
                if residual.size(-1) != h_new.size(-1):
                    if residual.size(-1) < h_new.size(-1):
                        padding = h_new.size(-1) - residual.size(-1)
                        residual = F.pad(residual, (0, padding))
                    else:
                        residual = residual[..., :h_new.size(-1)]
                
                h_new = (1 - self.residual_alpha) * h_new + self.residual_alpha * residual
            
            h = h_new
            
            if self.use_residual:
                residual_stack.append(h)
                if len(residual_stack) > 3:
                    residual_stack.pop(0)
        
        # 输出层
        mean_out = self.mean_module_out(h)
        covar_out = self.covar_module_out(h)
        
        return MultivariateNormal(mean_out, covar_out)
