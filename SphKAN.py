import torch
import torch.nn.functional as F
import math
import numpy as np


class SphericalHarmonicsKANLinear(torch.nn.Module):
    def __init__(
            self,
            in_features,
            out_features,
            max_degree=3,
            scale_base=0.25,
            scale_sh=0.5,
            base_activation=torch.nn.SiLU,
            use_bias=True,
            rotation_specific=True  # 新增参数，针对旋转任务优化
    ):
        """
        改进的SphericalHarmonicsKANLinear层，特别针对旋转回归任务优化。

        参数:
            in_features (int): 输入特征的维度。
            out_features (int): 输出特征的维度。
            max_degree (int): 球谐函数的最高阶数。
            scale_base (float): 基础权重初始化的缩放因子。
            scale_sh (float): 球谐系数初始化的缩放因子。
            base_activation (nn.Module): 基础激活函数类。
            use_bias (bool): 是否使用偏置项。
            rotation_specific (bool): 是否针对旋转任务进行特殊优化。
        """
        super(ImprovedSphericalHarmonicsKANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.max_degree = max_degree
        self.scale_base = scale_base
        self.scale_sh = scale_sh
        self.base_activation = base_activation()
        self.use_bias = use_bias
        self.rotation_specific = rotation_specific

        # 计算球谐函数的数量 (l从0到max_degree，m从-l到l)
        self.num_sh = sum(2 * l + 1 for l in range(max_degree + 1))

        # 预计算归一化常数
        self.register_buffer('normalization_factors', self._precompute_normalization_factors())

        # 初始化基础权重参数
        self.base_weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))

        # 初始化球谐系数参数
        self.sh_coeffs = torch.nn.Parameter(
            torch.Tensor(out_features, in_features, self.num_sh)
        )

        # 针对旋转任务的特殊参数
        if self.rotation_specific:
            # 旋转特征变换矩阵
            self.rotation_transform = torch.nn.Parameter(
                torch.eye(3, device=self.base_weight.device) if in_features >= 3 else
                torch.eye(in_features, device=self.base_weight.device)
            )
            # 旋转权重，用于加权不同阶数的球谐函数贡献
            self.rotation_weights = torch.nn.Parameter(torch.ones(max_degree + 1))

        if self.use_bias:
            self.bias = torch.nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def _precompute_normalization_factors(self):
        """预计算球谐函数的归一化常数"""
        factors = []
        for l in range(self.max_degree + 1):
            for m in range(-l, l + 1):
                abs_m = abs(m)
                # 计算归一化因子
                factor = math.sqrt(
                    (2 * l + 1) * math.factorial(l - abs_m) /
                    (4 * math.pi * math.factorial(l + abs_m))
                )
                factors.append(factor)
        return torch.tensor(factors)

    def reset_parameters(self):
        # 使用 Kaiming 初始化基础权重参数 base_weight
        torch.nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)

        # 初始化球谐系数参数 sh_coeffs
        with torch.no_grad():
            std = self.scale_sh / (self.in_features * math.sqrt(self.num_sh))
            self.sh_coeffs.normal_(mean=0.0, std=std)

        # 初始化旋转特定参数
        if self.rotation_specific:
            torch.nn.init.orthogonal_(self.rotation_transform)
            torch.nn.init.normal_(self.rotation_weights, mean=1.0, std=0.1)

        if self.use_bias:
            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.base_weight)
            bound = 1 / math.sqrt(fan_in)
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def _compute_spherical_coordinates(self, x):
        """
        计算球面坐标，针对旋转任务进行优化。

        参数:
            x (torch.Tensor): 输入张量，形状为 (batch_size, in_features)

        返回:
            tuple: (theta, phi) 球面坐标，确保至少有1维
        """
        batch_size, in_features = x.size()

        # 针对旋转任务的特殊处理
        if self.rotation_specific and in_features >= 3:
            # 使用可学习的变换矩阵处理前3个特征（假设它们是旋转相关特征）
            rotation_features = x[:, :3] if in_features >= 3 else x
            transformed_features = torch.mm(rotation_features, self.rotation_transform)

            # 计算球面坐标
            r = torch.norm(transformed_features, dim=1, keepdim=True) + 1e-8
            theta = torch.acos(torch.clamp(transformed_features[:, 2:3] / r, -1.0 + 1e-6, 1.0 - 1e-6))
            phi = torch.atan2(transformed_features[:, 1:2], transformed_features[:, 0:1] + 1e-8)
        else:
            # 通用处理
            x_norm = torch.tanh(x)

            if in_features >= 2:
                # 使用切片保持维度
                x0 = x_norm[:, 0:1]
                x1 = x_norm[:, 1:2] if in_features > 1 else torch.zeros_like(x0)

                r = torch.sqrt(x0 ** 2 + x1 ** 2 + 1e-8)
                theta = torch.acos(torch.clamp(x0 / r, -1.0 + 1e-6, 1.0 - 1e-6))
                phi = torch.atan2(x1, x0 + 1e-8)
            else:
                # 确保至少有1维
                theta = torch.full((batch_size, 1), math.pi / 2, device=x.device, dtype=x.dtype)
                phi = torch.full((batch_size, 1), 0.0, device=x.device, dtype=x.dtype)

        # 确保角度在有效范围内
        theta = torch.clamp(theta, 1e-6, math.pi - 1e-6)
        phi = torch.clamp(phi, -2 * math.pi, 2 * math.pi)

        # 确保至少有1维
        if theta.dim() == 1:
            theta = theta.unsqueeze(1)
        if phi.dim() == 1:
            phi = phi.unsqueeze(1)

        return theta, phi

    def spherical_harmonics(self, x: torch.Tensor):
        """
        计算输入 x 的球谐函数值，针对旋转任务优化。

        参数:
            x (torch.Tensor): 输入张量，形状为 (batch_size, in_features)

        返回:
            torch.Tensor: 球谐函数值，形状为 (batch_size, in_features, num_sh)
        """
        batch_size, in_features = x.size()

        # 计算球面坐标
        theta, phi = self._compute_spherical_coordinates(x)

        # 计算球谐函数值
        sh_list = []
        norm_factors = self.normalization_factors.to(x.device, dtype=x.dtype)

        idx = 0
        for l in range(self.max_degree + 1):
            for m in range(-l, l + 1):
                # 计算关联勒让德多项式
                legendre = self._associated_legendre(l, abs(m), theta)

                # 应用归一化因子
                norm_factor = norm_factors[idx]

                # 计算三角函数部分
                if m < 0:
                    trig_part = torch.sin(abs(m) * phi)
                else:
                    trig_part = torch.cos(m * phi)

                # 计算球谐函数值
                sh_value = norm_factor * legendre * trig_part

                # 应用Condon-Shortley相位因子
                if m < 0 and abs(m) % 2 == 1:
                    sh_value = -sh_value

                # 针对旋转任务的加权
                if self.rotation_specific:
                    sh_value = sh_value * self.rotation_weights[l]

                # 确保sh_value至少有两个维度 [batch_size, ...]
                if sh_value.dim() == 1:
                    sh_value = sh_value.unsqueeze(1)  # 添加特征维度

                # 将值扩展到所有输入特征
                # 原来的代码：sh_value_expanded = sh_value.unsqueeze(1).expand(-1, in_features).unsqueeze(-1)
                # 修复后的代码：
                sh_value_expanded = sh_value.unsqueeze(-1)  # 添加最后一个维度
                sh_value_expanded = sh_value_expanded.expand(-1, in_features, 1)  # 扩展到所有特征

                sh_list.append(sh_value_expanded)

                idx += 1

        # 连接所有球谐函数值
        sh_values = torch.cat(sh_list, dim=-1)
        return sh_values

    def _associated_legendre(self, l: int, m: int, theta: torch.Tensor):
        """
        计算关联勒让德多项式 P_l^m(cosθ)，使用更稳定的计算方法。
        """
        # 使用更稳定的递归计算方法
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)

        # 基础情况
        if m == 0 and l == 0:
            return torch.ones_like(theta)
        elif m == 0 and l == 1:
            return cos_theta
        elif m == 1 and l == 1:
            return -sin_theta

        # 递归计算
        p_mm = torch.ones_like(theta)
        if m > 0:
            somx2 = torch.sqrt((1 - cos_theta) * (1 + cos_theta))
            fact = 1.0
            for i in range(1, m + 1):
                p_mm = p_mm * (-fact * somx2)
                fact += 2.0

        if l == m:
            return p_mm

        p_mmp1 = cos_theta * (2 * m + 1) * p_mm
        if l == m + 1:
            return p_mmp1

        p_ll = torch.zeros_like(theta)
        for ll in range(m + 2, l + 1):
            p_ll = (cos_theta * (2 * ll - 1) * p_mmp1 - (ll + m - 1) * p_mm) / (ll - m)
            p_mm = p_mmp1
            p_mmp1 = p_ll

        return p_ll

    def forward(self, x: torch.Tensor):
        """
        实现模型的前向传播。

        参数:
            x (torch.Tensor): 输入张量，形状为 (..., in_features)。

        返回:
            torch.Tensor: 输出张量，形状为 (..., out_features)。
        """
        # 保存输入张量的原始形状
        original_shape = x.shape

        # 将输入展平成二维张量，形状为 (-1, in_features)
        x = x.view(-1, self.in_features)

        # 计算基础线性变换的输出
        base_output = F.linear(self.base_activation(x), self.base_weight)

        # 计算球谐函数的值
        sh_values = self.spherical_harmonics(x)  # 形状为 (batch_size, in_features, num_sh)

        # 计算球谐部分的输出
        sh_output = torch.einsum('bik,oik->bo', sh_values, self.sh_coeffs)

        # 合并基础输出和球谐输出
        output = base_output + sh_output

        # 加上偏置项
        if self.use_bias:
            output += self.bias

        # 恢复输出张量的形状
        output = output.view(*original_shape[:-1], self.out_features)

        return output

    def regularization_loss(self, regularize_coeffs=1.0):
        """
        计算球谐系数的正则化损失。

        参数:
            regularize_coeffs (float): 正则化系数。

        返回:
            torch.Tensor: 正则化损失值。
        """
        # 计算球谐系数的 L2 范数
        coeffs_l2 = self.sh_coeffs.pow(2).mean()

        # 添加旋转特定参数的正则化
        rotation_reg = 0
        if self.rotation_specific:
            rotation_reg = self.rotation_weights.pow(2).mean() * 0.1

        return regularize_coeffs * (coeffs_l2 + rotation_reg)


class ImprovedSphericalHarmonicsKAN(torch.nn.Module):
    def __init__(
            self,
            input_dim,
            output_dim,
            hidden_dims=None,
            max_degree=3,
            scale_base=1.0,
            scale_sh=1.0,
            base_activation=torch.nn.SiLU,
            use_bias=True,
            rotation_specific=True,  # 默认针对旋转任务优化
            residual_connections=True  # 新增残差连接
    ):
        """
        改进的SphericalHarmonicsKAN模型，特别针对旋转回归任务优化。

        参数:
            input_dim (int): 输入特征的维度。
            output_dim (int): 输出特征的维度。
            hidden_dims (list): 隐藏层的维度列表。如果为None，则使用默认的隐藏层结构。
            max_degree (int): 球谐函数的最高阶数。
            scale_base (float): 基础权重初始化时的缩放系数。
            scale_sh (float): 球谐系数初始化时的缩放系数。
            base_activation (nn.Module): 基础激活函数类。
            use_bias (bool): 是否使用偏置项。
            rotation_specific (bool): 是否针对旋转任务进行特殊优化。
            residual_connections (bool): 是否使用残差连接。
        """
        super(ImprovedSphericalHarmonicsKAN, self).__init__()

        # 设置默认的隐藏层结构
        if hidden_dims is None:
            hidden_dims = [128, 256, 128]  # 针对旋转任务调整隐藏层大小

        # 构建完整的层维度列表
        layers_hidden = [input_dim] + hidden_dims + [output_dim]

        # 初始化模型层
        self.layers = torch.nn.ModuleList()
        self.residual_connections = residual_connections

        for i, (in_features, out_features) in enumerate(zip(layers_hidden, layers_hidden[1:])):
            self.layers.append(
                ImprovedSphericalHarmonicsKANLinear(
                    in_features,
                    out_features,
                    max_degree=max_degree,
                    scale_base=scale_base,
                    scale_sh=scale_sh,
                    base_activation=base_activation,
                    use_bias=use_bias,
                    rotation_specific=rotation_specific and (i == 0 or i == len(layers_hidden) - 2)
                )
            )

    def forward(self, x: torch.Tensor):
        """
        实现模型的前向传播。

        参数:
            x (torch.Tensor): 输入张量，形状为 (..., input_dim)。

        返回:
            torch.Tensor: 输出张量，形状为 (..., output_dim)。
        """
        # 保存初始输入用于残差连接
        if self.residual_connections and x.size(-1) == self.layers[-1].out_features:
            residual = x

        # 逐层处理
        for i, layer in enumerate(self.layers):
            x = layer(x)

            # 添加残差连接
            if self.residual_connections and i < len(self.layers) - 1:
                if x.size(-1) == residual.size(-1):
                    x = x + residual
                    residual = x

        return x

    def regularization_loss(self, regularize_coeffs=1.0):
        """
        计算模型的正则化损失。

        参数:
            regularize_coeffs (float): 正则化系数。

        返回:
            float: 总的正则化损失。
        """
        return sum(
            layer.regularization_loss(regularize_coeffs)
            for layer in self.layers
        )