"""
深度高斯过程模型实现
Deep Gaussian Process for Weather Prediction
"""
import torch
import gpytorch
from gpytorch.models import AbstractVariationalGP
from gpytorch.variational import CholeskyVariationalDistribution
from gpytorch.variational import VariationalStrategy
from gpytorch.kernels import ScaleKernel, RBFKernel
from gpytorch.means import ConstantMean
from gpytorch.distributions import MultivariateNormal
import torch.nn as nn


class DeepGP(AbstractVariationalGP):
    """
    深度高斯过程模型
    通过堆叠多个GP层来构建深度模型
    """
    def __init__(self, input_dim, hidden_dims, output_dim=1, num_inducing=50):
        """
        Args:
            input_dim: 输入维度
            hidden_dims: 隐藏层维度列表，例如 [32, 16] 表示两层隐藏层
            output_dim: 输出维度（默认1，用于回归）
            num_inducing: 每个GP层的诱导点数量
        """
        # 初始化变分分布和策略
        inducing_points = torch.randn(num_inducing, input_dim)
        variational_distribution = CholeskyVariationalDistribution(num_inducing)
        variational_strategy = VariationalStrategy(
            self, inducing_points, variational_distribution, learn_inducing_locations=True
        )
        super(DeepGP, self).__init__(variational_strategy)
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.num_inducing = num_inducing
        
        # 构建GP层
        self.gp_layers = nn.ModuleList()
        
        # 第一层：从输入到第一个隐藏层
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            inducing = torch.randn(num_inducing, prev_dim)
            var_dist = CholeskyVariationalDistribution(num_inducing)
            var_strategy = VariationalStrategy(
                self, inducing, var_dist, learn_inducing_locations=True
            )
            mean_module = ConstantMean()
            covar_module = ScaleKernel(RBFKernel(ard_num_dims=prev_dim))
            self.gp_layers.append({
                'strategy': var_strategy,
                'mean': mean_module,
                'covar': covar_module
            })
            prev_dim = hidden_dim
        
        # 输出层
        inducing_out = torch.randn(num_inducing, hidden_dims[-1])
        var_dist_out = CholeskyVariationalDistribution(num_inducing)
        var_strategy_out = VariationalStrategy(
            self, inducing_out, var_dist_out, learn_inducing_locations=True
        )
        mean_module_out = ConstantMean()
        covar_module_out = ScaleKernel(RBFKernel(ard_num_dims=hidden_dims[-1]))
        self.gp_layers.append({
            'strategy': var_strategy_out,
            'mean': mean_module_out,
            'covar': covar_module_out
        })
    
    def forward(self, x):
        """
        前向传播
        """
        # 通过每一层GP
        for i, layer in enumerate(self.gp_layers):
            mean_x = layer['mean'](x)
            covar_x = layer['covar'](x)
            dist = MultivariateNormal(mean_x, covar_x)
            # 采样作为下一层的输入
            if i < len(self.gp_layers) - 1:
                x = dist.sample()
            else:
                return dist
        return dist


class DeepGPModel(gpytorch.models.ExactGP):
    """
    简化的深度GP模型，使用GPyTorch的ExactGP
    更适合小到中等规模的数据集
    """
    def __init__(self, train_x, train_y, likelihood, hidden_dims=[32, 16]):
        super(DeepGPModel, self).__init__(train_x, train_y, likelihood)
        
        self.hidden_dims = hidden_dims
        
        # 输入层到第一个隐藏层
        self.mean_module_1 = ConstantMean()
        self.covar_module_1 = ScaleKernel(RBFKernel(ard_num_dims=train_x.size(-1)))
        
        # 隐藏层之间的GP
        self.mean_modules = nn.ModuleList()
        self.covar_modules = nn.ModuleList()
        
        prev_dim = train_x.size(-1)
        for hidden_dim in hidden_dims:
            self.mean_modules.append(ConstantMean())
            self.covar_modules.append(ScaleKernel(RBFKernel(ard_num_dims=prev_dim)))
            prev_dim = hidden_dim
        
        # 最后一层到输出
        self.mean_module_out = ConstantMean()
        self.covar_module_out = ScaleKernel(RBFKernel(ard_num_dims=hidden_dims[-1]))
    
    def forward(self, x):
        """
        前向传播：通过多层GP
        注意：在训练时使用均值，在预测时可以使用采样
        """
        # 第一层
        mean_x = self.mean_module_1(x)
        covar_x = self.covar_module_1(x)
        dist = MultivariateNormal(mean_x, covar_x)
        
        # 通过隐藏层：使用均值而不是采样（保证可导性）
        # 在训练时使用均值，预测时可以采样
        if self.training:
            h = dist.mean  # 训练时使用均值
        else:
            h = dist.sample()  # 预测时可以采样
        
        for mean_mod, covar_mod in zip(self.mean_modules, self.covar_modules):
            mean_h = mean_mod(h)
            covar_h = covar_mod(h)
            dist_h = MultivariateNormal(mean_h, covar_h)
            if self.training:
                h = dist_h.mean
            else:
                h = dist_h.sample()
        
        # 输出层
        mean_out = self.mean_module_out(h)
        covar_out = self.covar_module_out(h)
        
        return MultivariateNormal(mean_out, covar_out)


class VariationalDeepGP(gpytorch.models.ApproximateGP):
    """
    使用变分推断的深度GP模型
    适合大规模数据集
    """
    def __init__(self, input_dim, hidden_dims=[32, 16], num_inducing=50):
        """
        Args:
            input_dim: 输入特征维度
            hidden_dims: 隐藏层维度列表
            num_inducing: 每层的诱导点数量
        """
        # 第一层
        inducing_points_1 = torch.randn(num_inducing, input_dim)
        variational_distribution_1 = CholeskyVariationalDistribution(num_inducing)
        variational_strategy_1 = VariationalStrategy(
            self, inducing_points_1, variational_distribution_1, learn_inducing_locations=True
        )
        super(VariationalDeepGP, self).__init__(variational_strategy_1)
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        
        # 第一层GP
        self.mean_module_1 = ConstantMean()
        self.covar_module_1 = ScaleKernel(RBFKernel(ard_num_dims=input_dim))
        
        # 隐藏层GP
        self.mean_modules = nn.ModuleList()
        self.covar_modules = nn.ModuleList()
        self.variational_strategies = nn.ModuleList()
        
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            inducing = torch.randn(num_inducing, prev_dim)
            var_dist = CholeskyVariationalDistribution(num_inducing)
            var_strategy = VariationalStrategy(
                self, inducing, var_dist, learn_inducing_locations=True
            )
            self.variational_strategies.append(var_strategy)
            self.mean_modules.append(ConstantMean())
            self.covar_modules.append(ScaleKernel(RBFKernel(ard_num_dims=prev_dim)))
            prev_dim = hidden_dim
        
        # 输出层
        self.mean_module_out = ConstantMean()
        self.covar_module_out = ScaleKernel(RBFKernel(ard_num_dims=hidden_dims[-1]))
    
    def forward(self, x):
        """
        前向传播
        """
        # 第一层
        mean_x = self.mean_module_1(x)
        covar_x = self.covar_module_1(x)
        dist = MultivariateNormal(mean_x, covar_x)
        
        # 训练时使用均值，预测时采样
        if self.training:
            h = dist.mean
        else:
            h = dist.sample()
        
        # 通过隐藏层
        for mean_mod, covar_mod in zip(self.mean_modules, self.covar_modules):
            mean_h = mean_mod(h)
            covar_h = covar_mod(h)
            dist_h = MultivariateNormal(mean_h, covar_h)
            if self.training:
                h = dist_h.mean
            else:
                h = dist_h.sample()
        
        # 输出层
        mean_out = self.mean_module_out(h)
        covar_out = self.covar_module_out(h)
        
        return MultivariateNormal(mean_out, covar_out)
