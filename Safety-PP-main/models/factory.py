# 导入 PyTorch 核心库
import torch
# 导入 PyTorch 的函数式接口（如损失函数 mse_loss, l1_loss 等）
from torch.nn import functional as F
# 导入 PyTorch 的神经网络模块
import torch.nn as nn
# 导入 Gymnasium 的空间定义，用于检测环境的状态和动作空间类型
from gymnasium import spaces
# 导入 Numpy 用于数值计算（如计算乘积）
import numpy as np

# 从 models.base 导入多层感知机 (MLP) 和带 VP 层的 MLP
from models.base import MultiLayerPerceptron, MLPWithVp
# 从 models.attention 导入注意力机制网络 (EgoAttention)
from models.attention import EgoAttentionNetwork, EgoAttentionNetworkWithVp

# 从 models.kan 导入 KAN (Kolmogorov-Arnold Networks) 网络
# KAN 是相比 MLP 更较新的网络架构，使用可学习的激活函数
from models.kan import KANSafeNetwork
# 从 models.kan_attention 导入结合了 KAN 和注意力的混合网络
from models.kan_attention import KANEgoAttentionNetworkWithVp

# 定义模型工厂函数
# 输入：配置字典 config；输出：PyTorch 神经网络模块
def model_factory(config: dict) -> nn.Module:
     #新增：KAN 混合注意力网络
     # 根据配置类型字符串，实例化 KAN 与 EgoAttention 结合的带 VP 输出的网络
    if config["type"] == "KANEgoAttentionNetworkWithVp":
        return KANEgoAttentionNetworkWithVp(config)
    
    # 如果类型是纯 KAN 网络
    if config["type"] == "KAN":
        # 这里的 input_dim 和 output_dim 需要在 config 中指定
        # 作为一个备用纯 KAN 选项，直接实例化 KANSafeNetwork
        return KANSafeNetwork(config["in"], config["out"])
    
    # 如果类型是标准的多层感知机 (MLP)
    if config["type"] == "MultiLayerPerceptron":
        return MultiLayerPerceptron(config)

    # 如果类型是自我注意力网络 (处理变长车辆输入)
    elif config["type"] == "EgoAttentionNetwork":
        return EgoAttentionNetwork(config)
    
    # 如果类型是带 VP 输出头的自我注意力网络
    elif config["type"] == "EgoAttentionNetworkWithVp":
        return EgoAttentionNetworkWithVp(config)
    
    # 如果类型是带 VP 输出头的 MLP
    elif config["type"] == "MLPWithVp":
        return MLPWithVp(config)

    # 如果配置了未知的类型，抛出错误
    else:
        raise ValueError("Unknown model type")
    

# 定义统计可训练参数数量的辅助函数
def trainable_parameters(model):
    # 遍历模型所有参数，如果 requires_grad 为 True，则计算其元素个数并求和
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# 定义自动调整模型配置大小的函数
# 这是一个非常重要的辅助函数，用于将环境的维度注入到模型配置中
def size_model_config(env, model_config):
    """
        Update the configuration of a model depending on the environment observation/action spaces
        根据环境的观测/动作空间更新模型配置

        Typically, the input/output sizes.
        通常是输入/输出的大小。

    :param env: 交互的环境对象
    :param model_config: 模型的配置字典（将被原地修改）
    """

    # 处理观测空间 (输入维度)
    # 如果观测空间是 Box (连续空间，如图像或向量)
    if isinstance(env.observation_space, spaces.Box):
        obs_shape = env.observation_space.shape
    # 如果观测空间是 Tuple (多智能体或多模态输入)，取第一个元素的形状
    elif isinstance(env.observation_space, spaces.Tuple):
        obs_shape = env.observation_space.spaces[0].shape
    
    # 如果模型类型是卷积网络 (CNN)
    if model_config["type"] == "ConvolutionalNetwork":  # Assume CHW observation space (通道, 高, 宽)
        model_config["in_channels"] = int(obs_shape[0])
        model_config["in_height"] = int(obs_shape[1])
        model_config["in_width"] = int(obs_shape[2])
    # 如果是其他网络 (如 MLP, Attention)，通常接收扁平化的向量
    else:
        # 如果配置中没有指定 "in" (输入维度)
        if not model_config.get("in", None):
            # 将观测形状的所有维度相乘 (Flatten)，作为输入维度
            model_config["in"] = int(np.prod(obs_shape))

    # 处理动作空间 (输出维度)
    # 如果配置中没有指定 "out" (输出维度)
    if not model_config.get("out", None):
        # 如果动作空间是离散的 (Discrete)，输出维度等于动作数量
        if isinstance(env.action_space, spaces.Discrete):
            model_config["out"] = int(env.action_space.n)
        # 如果动作空间是 Tuple (通常出现在多智能体设置中)
        elif isinstance(env.action_space, spaces.Tuple):
            # 取第一个动作空间的维度
            model_config["out"] = int(env.action_space.spaces[0].n)


# 定义损失函数工厂
# 将字符串名称映射为 PyTorch 的函数
def loss_function_factory(loss_function):
    # L2 损失 (均方误差 MSE)
    if loss_function == "l2":
        return F.mse_loss
    # L1 损失 (绝对值误差 MAE)
    elif loss_function == "l1":
        return F.l1_loss
    # Smooth L1 损失 (Huber Loss 的一种，对异常值更鲁棒)
    elif loss_function == "smooth_l1":
        return F.smooth_l1_loss
    # 二元交叉熵损失 (用于二分类或概率预测)
    elif loss_function == "bce":
        return F.binary_cross_entropy
    else:
        raise ValueError("Unknown loss function : {}".format(loss_function))


# 定义优化器工厂
# 根据类型字符串创建优化器实例
def optimizer_factory(optimizer_type, params, lr=None, weight_decay=None, k=None, **kwargs):
    # Adam 优化器
    if optimizer_type == "ADAM":
        return torch.optim.Adam(params=params, lr=lr, weight_decay=weight_decay)
    # RMSProp 优化器
    elif optimizer_type == "RMS_PROP":
        return torch.optim.RMSprop(params=params, weight_decay=weight_decay)
    else:
        raise ValueError("Unknown optimizer type: {}".format(optimizer_type))
    
# 定义新的优化器工厂
# 这个版本接受 param_groups，通常用于更高级的参数分组优化（例如不同层使用不同学习率）
# 或者用于直接传递 **kwargs 给优化器
def optimizer_factory_new(optimizer_type, param_groups, **kwargs):
    if optimizer_type == "ADAM":
        return torch.optim.Adam(param_groups, **kwargs)
    elif optimizer_type == "RMS_PROP":
        return torch.optim.RMSprop(param_groups, **kwargs)
    else:
        raise ValueError("Unknown optimizer type: {}".format(optimizer_type))