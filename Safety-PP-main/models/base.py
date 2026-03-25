# 导入 PyTorch 核心库
import torch
# 导入 PyTorch 的函数式接口（如 relu, tanh）
from torch.nn import functional as F
# 导入 PyTorch 的神经网络模块
import torch.nn as nn

# 从 configuration 模块导入 Configurable 类，用于处理配置参数
from configuration import Configurable

# 定义模型工厂函数
# 作用：根据配置字典中的 "type" 字段动态创建模型实例
def base_model_factory(config: dict) -> nn.Module:
    # 如果配置类型是 MLP (多层感知机)
	if config["type"] == "MultiLayerPerceptron":
		return MultiLayerPerceptron(config)
	else:
        # 如果类型未知，抛出异常
		raise ValueError("Unknown model type")

# 定义激活函数工厂
# 作用：将字符串配置映射为具体的 PyTorch 激活函数
def activation_factory(activation_type):
    if activation_type == "RELU":
        return F.relu
    elif activation_type == "TANH":
        return torch.tanh
    elif activation_type == 'SIGMOID':
        return torch.sigmoid
    # --- 新增以下两行 ---
    elif activation_type == 'SOFTMAX':
        return nn.Softmax(dim=-1)
    # --------------------
    else:
        raise ValueError("Unknown activation_type: {}".format(activation_type))

# 定义 BaseModule 类
# 继承自 torch.nn.Module，是项目中所有自定义神经网络的基类
class BaseModule(torch.nn.Module):
	"""
		Base torch.nn.Module implementing basic features:
			- initialization factory (初始化工厂)
			- normalization parameters (归一化参数)
	"""
    # 初始化方法
    # activation_type: 默认激活函数类型
    # reset_type: 权重初始化方式 (XAVIER 或 ZEROS)
    # normalize: 是否启用输入归一化
	def __init__(self, activation_type="RELU", reset_type="XAVIER", normalize=None):
		super().__init__()
        # 设置激活函数
		self.activation = activation_factory(activation_type)
        # 记录初始化类型
		self.reset_type = reset_type
        # 记录归一化标志
		self.normalize = normalize
        # 初始化均值和标准差为 None，稍后由 set_normalization_params 设置
		self.mean = None
		self.std = None

    # 定义内部权重初始化逻辑
    # m: 传入的网络层对象
	def _init_weights(self, m):
        # 如果该层有权重参数 (weight)
		if hasattr(m, 'weight'):
            # 使用 Xavier 均匀分布初始化 (适合 Tanh/Sigmoid/ReLU)
			if self.reset_type == "XAVIER":
				torch.nn.init.xavier_uniform_(m.weight.data)
            # 使用全 0 初始化 (极少用于权重，通常会导致网络无法学习)
			elif self.reset_type == "ZEROS":
				torch.nn.init.constant_(m.weight.data, 0.)
			else:
				raise ValueError("Unknown reset type")
        # 如果该层有偏置参数 (bias)，通常初始化为 0
		if hasattr(m, 'bias') and m.bias is not None:
			torch.nn.init.constant_(m.bias.data, 0.)

    # 设置归一化参数的方法
    # 用于接收环境统计出的均值和方差
	def set_normalization_params(self, mean, std):
		if self.normalize:
            # 防止除以 0，将 0 替换为 1
			std[std == 0.] = 1.
		self.std = std
		self.mean = mean

    # 重置模型参数的方法
    # 会递归地对所有子模块应用 _init_weights
	def reset(self):
		self.apply(self._init_weights)

    # 前向传播基类方法
    # 主要处理输入的归一化
	def forward(self, *input):
		if self.normalize:
            # 执行标准化公式: (x - mean) / std
			input = (input.float() - self.mean.float()) / self.std.float()
        # 基类不实现具体计算，抛出异常
		return NotImplementedError

# 定义多层感知机 (MLP) 类
# 继承自 BaseModule (具备初始化能力) 和 Configurable (具备读配置能力)
class MultiLayerPerceptron(BaseModule, Configurable):
	def __init__(self, config):
        # 调用 BaseModule 的初始化
		super().__init__()
        # 调用 Configurable 的初始化
		Configurable.__init__(self, config)
        # 构建网络层大小列表：[输入维度, 隐藏层1, 隐藏层2, ...]
		sizes = [self.config["in"]] + self.config["layers"]
        # 获取隐藏层的激活函数
		self.activation = activation_factory(self.config["activation"])
        # 如果配置了输出层激活函数，则获取它
		if self.config.get("output_activate", None) is not None:
			self.output_activation = activation_factory(self.config["output_activation"])
        # 使用列表推导式创建一系列线性层 (Linear)
		layers_list = [nn.Linear(sizes[i], sizes[i + 1]) for i in range(len(sizes) - 1)]
        # 将普通列表转换为 PyTorch 的 ModuleList，以便正确注册参数
		self.layers = nn.ModuleList(layers_list)
        # 如果配置了 "out" (输出维度)，则额外添加一个最终预测层
		if self.config.get("out", None):
			self.predict = nn.Linear(sizes[-1], self.config["out"])

    # 定义默认配置
	@classmethod
	def default_config(cls):
		return {"in": None,                 # 输入维度
				"layers": [64, 64],         # 隐藏层结构
				"activation": "RELU",       # 激活函数
				"reshape": "True",          # 是否展平输入
				"output_activation": None,  # 输出层激活函数
				"out": None}                # 输出维度

    # 前向传播逻辑
	def forward(self, x):
        # 如果需要 reshape，将输入展平为 (Batch_Size, Feature_Dim)
		if self.config["reshape"]:
			x = x.reshape(x.shape[0], -1)  # We expect a batch of vectors
        # 遍历隐藏层：Linear -> Activation
		for layer in self.layers:
			x = self.activation(layer(x))
        # 如果有最终预测层，通过该层
		if self.config.get("out", None):
			x = self.predict(x)
        # 如果有输出层激活函数，应用它
		if self.config.get("output_activate", None) is not None:
			x = self.output_activation(x)
		return x


# 定义带 VP 层的 MLP 类
# 这看起来是一个双头网络结构，继承自 BaseModule 和 Configurable
class MLPWithVp(BaseModule, Configurable):
	def __init__(self, config):
		super().__init__()
		Configurable.__init__(self, config)
        # 将总配置中的输入输出维度传递给子配置
        # output_layer 是主任务网络
		self.config["output_layer"]["in"] = config["in"]
		self.config["output_layer"]["out"] = config["out"]
        # vp_layer 是辅助任务网络 (VP 可能代表 Value Projection 或 Valid Probability)
		self.config["vp_layer"]["in"] = config["in"]
		self.config["vp_layer"]["out"] = config["out"]
        
        # 实例化两个独立的 MLP
		self.output_layer = MultiLayerPerceptron(self.config['output_layer'])
		self.vp_layer = MultiLayerPerceptron(self.config['vp_layer'])
		print('Using MLP with vp...')
	
    # 默认配置
	@classmethod
	def default_config(cls):
		return {"in": None,
				"output_layer": {
					"type": "MultiLayerPerceptron",
					"layers": [128,128],
					"reshape": True
				},
				"vp_layer": {
					"type": "MultiLayerPerceptron",
					"layers": [128,128],
					"reshape": True
				},
				"out": None}
	
    # 仅通过 output_layer 前向传播
	def output_forward(self, x):
		return self.output_layer.forward(x)
	
    # 仅通过 vp_layer 前向传播
	def vp_forward(self, x):
		return self.vp_layer.forward(x)
	
    # "Crisp" 前向传播 (离散化/硬化输出)
    # 通常用于将连续的概率或分数转换为 0/1 的掩码
	def crisp_forward(self,x, threshold=0.5):
        # 先通过 vp 层
		x = self.vp_forward(x)
        # 如果值小于阈值，置为 0
		x = torch.where(x<threshold, 0, x)
        # 如果值大于等于阈值，置为 1
		x = torch.where(x>=threshold, 1, x)
		return x