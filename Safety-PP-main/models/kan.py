import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class KANLinear(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3, scale_noise=0.1, scale_base=1.0, scale_spline=1.0, base_activation=torch.nn.SiLU, grid_eps=0.02, grid_range=[-1, 1]):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        # 1. 基础激活 (b(x))
        self.base_activation = base_activation()
        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))

        # 2. 样条部分 (Spline)
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = ((torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0]).expand(in_features, -1).contiguous())
        self.register_buffer("grid", grid)

        self.spline_weight = nn.Parameter(torch.Tensor(out_features, in_features, grid_size + spline_order))
        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.grid_eps = grid_eps

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            # 这里的 grid_size + spline_order 是之前修正过的，保持原样
            noise = (torch.rand(self.grid_size + self.spline_order, self.in_features, self.out_features) - 1 / 2) * self.scale_noise / self.grid_size
            self.spline_weight.data.copy_(
                (self.scale_spline * noise).permute(2, 1, 0)
            )

    def b_splines(self, x: torch.Tensor):
        """ 计算 B-spline 基函数，支持任意维度输入 """
        # x shape: [..., in_features]
        grid: torch.Tensor = self.grid  # [in, grid+order+1]
        
        x = x.unsqueeze(-1) # [..., in, 1]
        
        # 利用广播机制处理 Batch 和 Vehicle 维度
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (x - grid[:, : -(k + 1)]) / (grid[:, k:-1] - grid[:, : -(k + 1)]) * bases[:, :, :-1] + \
                    (grid[:, k + 1:] - x) / (grid[:, k + 1:] - grid[:, 1:(-k)]) * bases[:, :, 1:]
        return bases.contiguous()

    def forward(self, x):
        # 1. 记录原始形状，例如 [Batch, Vehicles, Features]
        input_shape = x.shape
        output_shape = input_shape[:-1] + (self.out_features,)
        
        # 2. 展平为 2D [Total_Samples, Features]
        # === 🔴 核心修正点 ===
        # 原代码: x_flat = x.view(-1, self.in_features)
        # 修正为: 使用 .reshape() 以兼容非连续 Tensor (如切片后的数据)
        x_flat = x.reshape(-1, self.in_features)
        
        # 3. 基础部分计算
        base_output = F.linear(self.base_activation(x_flat), self.base_weight)
        
        # 4. 样条部分计算
        x_clamped = x_flat.clamp(min=self.grid[0, 0] + self.grid_eps, max=self.grid[0, -1] - self.grid_eps)
        spline_basis = self.b_splines(x_clamped) # [Total_Samples, In, Grid]
        
        # 这里也要改为 reshape，以防万一
        spline_output = F.linear(spline_basis.reshape(x_flat.size(0), -1), self.spline_weight.view(self.out_features, -1))
        
        output = base_output + spline_output
        
        # 5. 恢复形状 [Batch, Vehicles, Out]
        # === 🔴 核心修正点 ===
        # 同样使用 reshape 恢复形状
        return output.reshape(*output_shape)

    def regularization_loss(self, l1_decay=0.0, l2_decay=0.0):
        l1_loss = self.spline_weight.abs().mean()
        l2_loss = self.spline_weight.pow(2).mean()
        return l1_decay * l1_loss + l2_decay * l2_loss

# 纯 KAN 网络 (备用)
class KANSafeNetwork(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=64):
        super(KANSafeNetwork, self).__init__()
        self.kan1 = KANLinear(input_dim, hidden_dim)
        self.kan2 = KANLinear(hidden_dim, hidden_dim)
        self.q_head = KANLinear(hidden_dim, output_dim)
        self.psi_head = KANLinear(hidden_dim, output_dim)
        
    def forward(self, x):
        x = self.kan1(x)
        x = self.kan2(x)
        q = self.q_head(x)
        psi = torch.sigmoid(self.psi_head(x))
        return q, psi

    def output_forward(self, x):
        x = self.kan1(x)
        x = self.kan2(x)
        return self.q_head(x)

    def vp_forward(self, x):
        x = self.kan1(x)
        x = self.kan2(x)
        return torch.sigmoid(self.psi_head(x))

    def get_reg_loss(self, l1=1e-4, l2=1e-4):
        loss = 0
        for layer in [self.kan1, self.kan2, self.q_head, self.psi_head]:
            loss += layer.regularization_loss(l1, l2)
        return loss