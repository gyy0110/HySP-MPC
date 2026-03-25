import torch  # 导入PyTorch库
from torch.nn import functional as F  # 导入PyTorch的函数式接口，常用于激活函数等
import torch.nn as nn  # 导入PyTorch的神经网络模块
import numpy as np  # 导入NumPy库，用于数学运算
from torch.nn.functional import one_hot  # 导入one_hot编码函数，用于Top-K注意力机制

from configuration import Configurable  # 从自定义模块导入Configurable类，用于处理配置参数
from models.base import BaseModule, base_model_factory  # 从自定义模块导入基础模型类和模型工厂函数


class EgoAttention(BaseModule, Configurable):
	"""
	自车注意力机制模块。
	计算自车（Ego）查询（Query）与其他车辆（Key/Value）之间的注意力。
	"""
	def __init__(self, config):
		super().__init__()  # 初始化父类BaseModule
		Configurable.__init__(self, config)  # 初始化Configurable，加载配置
		# 计算每个注意力头（Head）的特征维度 = 总特征维度 / 头数
		self.features_per_head = int(self.config["feature_size"] / self.config["heads"])

		# 定义线性层：用于计算所有实体的Value（值）
		self.value_all = nn.Linear(self.config["feature_size"], self.config["feature_size"], bias=False)
		# 定义线性层：用于计算所有实体的Key（键）
		self.key_all = nn.Linear(self.config["feature_size"], self.config["feature_size"], bias=False)
		# 定义线性层：仅用于计算自车（Ego）的Query（查询），注意这里只变换自车特征
		self.query_ego = nn.Linear(self.config["feature_size"], self.config["feature_size"], bias=False)
		# 定义线性层：用于将注意力输出投影回原来的特征空间
		self.attention_combine = nn.Linear(self.config["feature_size"], self.config["feature_size"], bias=False)

	@classmethod
	def default_config(cls):
		# 返回默认配置字典
		return {
			"feature_size": 64,  # 特征维度
			"heads": 4,          # 注意力头的数量
			"dropout_factor": 0, # Dropout概率
			"k_attn": -1,        # Top-K注意力的K值，-1表示不使用
		}

	def forward(self, ego, others, mask=None):
		# ego: 自车特征 [batch_size, 1, feature_size] (通常squeeze后输入，这里假设处理过)
		# others: 他车特征 [batch_size, num_others, feature_size]
		batch_size = others.shape[0]  # 获取批次大小
		n_entities = others.shape[1] + 1  # 实体总数 = 他车数量 + 1个自车
		
		# 将自车特征reshape并与他车特征拼接，形成完整的输入 [batch, n_entities, feature_size]
		input_all = torch.cat((ego.view(batch_size, 1, self.config["feature_size"]), others), dim=1)
		
		# 计算Key和Value，并重塑维度为多头形式
		# 原始维度: [batch, n_entities, feature_size] -> 变换后: [batch, n_entities, heads, features_per_head]
		key_all = self.key_all(input_all).view(batch_size, n_entities, self.config["heads"], self.features_per_head)
		value_all = self.value_all(input_all).view(batch_size, n_entities, self.config["heads"], self.features_per_head)
		
		# 计算自车的Query，维度: [batch, 1, heads, features_per_head]
		query_ego = self.query_ego(ego).view(batch_size, 1, self.config["heads"], self.features_per_head)

		# 调整维度顺序以适应矩阵乘法: [Batch, Head, Entity, Feature_per_head]
		key_all = key_all.permute(0, 2, 1, 3)
		value_all = value_all.permute(0, 2, 1, 3)
		query_ego = query_ego.permute(0, 2, 1, 3)
		
		# 处理掩码（Mask），防止关注不存在的实体
		if mask is not None:
			# 将掩码维度扩展以匹配多头注意力维度: [batch, heads, 1, n_entities]
			mask = mask.view((batch_size, 1, 1, n_entities)).repeat((1, self.config["heads"], 1, 1))
		
		# 调用底层的注意力计算函数
		value, attention_matrix = attention(query_ego, key_all, value_all, mask,
											nn.Dropout(self.config["dropout_factor"]), 
											self.config["k_attn"])
		
		# Jinpeng 202305: 这是一个特定的修改标记
		# 将多头注意力的输出展平回 [batch, feature_size]，通过线性层融合
		# 然后加上自车的原始特征（残差连接/Skip Connection）
		# 最后除以2进行归一化/平均
		result = (self.attention_combine(value.reshape((batch_size, self.config["feature_size"]))) + ego.squeeze(1))/2
		
		# 返回最终特征和注意力矩阵
		return result, attention_matrix


class SelfAttention(BaseModule, Configurable):
	"""
	自注意力机制模块。
	场景中所有实体互相计算注意力。
	"""
	def __init__(self, config):
		super().__init__()  # 初始化父类
		Configurable.__init__(self, config)  # 加载配置
		# 计算每个头的特征维度
		self.features_per_head = int(self.config["feature_size"] / self.config["heads"])

		# 定义线性变换层，用于计算Value, Key, Query
		self.value_all = nn.Linear(self.config["feature_size"], self.config["feature_size"], bias=False)
		self.key_all = nn.Linear(self.config["feature_size"], self.config["feature_size"], bias=False)
		self.query_all = nn.Linear(self.config["feature_size"], self.config["feature_size"], bias=False)
		self.attention_combine = nn.Linear(self.config["feature_size"], self.config["feature_size"], bias=False)

	@classmethod
	def default_config(cls):
		# 默认配置
		return {
			"feature_size": 64,
			"heads": 4,
			"dropout_factor": 0,
			"k_attn": -1,
		}

	def forward(self, ego, others, mask=None):
		batch_size = others.shape[0]  # 获取批次大小
		n_entities = others.shape[1] + 1  # 实体总数
		
		# 拼接自车和他车特征
		input_all = torch.cat((ego.view(batch_size, 1, self.config["feature_size"]), others), dim=1)
		
		# 计算Key, Value, Query，并重塑为多头形状
		# 维度: [batch, n_entities, heads, features_per_head]
		key_all = self.key_all(input_all).view(batch_size, n_entities, self.config["heads"], self.features_per_head)
		value_all = self.value_all(input_all).view(batch_size, n_entities, self.config["heads"], self.features_per_head)
		# 注意：SelfAttention中Query是针对所有实体的
		query_all = self.query_all(input_all).view(batch_size, n_entities, self.config["heads"], self.features_per_head)

		# 调整维度顺序为: [Batch, Head, Entity, Feature_per_head]
		key_all = key_all.permute(0, 2, 1, 3)
		value_all = value_all.permute(0, 2, 1, 3)
		query_all = query_all.permute(0, 2, 1, 3)
		
		# 处理掩码
		if mask is not None:
			mask = mask.view((batch_size, 1, 1, n_entities)).repeat((1, self.config["heads"], 1, 1))
		
		# 计算注意力
		value, attention_matrix = attention(query_all, key_all, value_all, mask,
											nn.Dropout(self.config["dropout_factor"]),
											self.config["k_attn"])
		
		# 残差连接：注意力输出 + 原始输入，然后平均
		result = (self.attention_combine(value.reshape((batch_size, n_entities, self.config["feature_size"]))) + input_all)/2
		return result, attention_matrix


class EgoAttentionNetwork(BaseModule, Configurable):
	"""
	自车注意力网络封装类。
	包含特征嵌入层（Embedding）、可选的自注意力层、自车注意力层以及输出层。
	"""
	def __init__(self, config):
		super().__init__()  # 初始化父类
		Configurable.__init__(self, config)  # 加载配置
		print("Using MLP ego attention...")  # 打印日志信息
		self.config = config  # 保存配置
		
		# 自动推断输入输出维度，如果未在配置中指定
		if not self.config["embedding_layer"]["in"]:
			self.config["embedding_layer"]["in"] = self.config["in"]
		if not self.config["others_embedding_layer"]["in"]:
			self.config["others_embedding_layer"]["in"] = self.config["in"]
		if self.config["output_layer"]:
			self.config["output_layer"]["in"] = self.config["attention_layer"]["feature_size"]
			self.config["output_layer"]["out"] = self.config["out"]

		# 初始化自车特征嵌入层（通常是MLP）
		self.ego_embedding = base_model_factory(self.config["embedding_layer"])
		# 初始化他车特征嵌入层
		self.others_embedding = base_model_factory(self.config["others_embedding_layer"])
		
		# 初始化可选的自注意力层
		self.self_attention_layer = None
		if self.config["self_attention_layer"]:
			self.self_attention_layer = SelfAttention(self.config["self_attention_layer"])
		
		# 初始化自车注意力层
		self.attention_layer = EgoAttention(self.config["attention_layer"])
		
		# 初始化可选的输出层（如计算Q值）
		if self.config["output_layer"]:
			self.output_layer = base_model_factory(self.config["output_layer"])

	@classmethod
	def default_config(cls):
		# 默认网络配置
		return {
			"in": None,  # 输入维度
			"out": None, # 输出维度
			"presence_feature_idx": 0, # 用于判断实体是否存在的特征索引
			"embedding_layer": {
				"type": "MultiLayerPerceptron", # 嵌入层类型
				"layers": [128, 128, 128],      # 隐藏层结构
				"reshape": False
			},
			"others_embedding_layer": {
				"type": "MultiLayerPerceptron",
				"layers": [128, 128, 128],
				"reshape": False
			},
			"self_attention_layer": {
				"type": "SelfAttention",
				"feature_size": 128,
				"heads": 4,
				"k_attn": -1,
			},
			"attention_layer": {
				"type": "EgoAttention",
				"feature_size": 128,
				"heads": 4,
				"k_attn": -1,
			},
			"output_layer": {
				"type": "MultiLayerPerceptron",
				"layers": [128, 128, 128],
				"reshape": False
			},
		}

	def forward(self, x):
		# Jinpeng 202305: 修改标记
		# 先经过注意力机制提取特征
		ego_embedded_att, _ = self.forward_attention(x)
		# 如果有输出层，则通过输出层，否则直接返回特征
		if self.config["output_layer"]:
			return self.output_layer(ego_embedded_att)
		else:
			return ego_embedded_att

	def split_input(self, x, mask=None):
		# 分割输入张量
		# x 维度: [batch, entities, features]
		# 假设第0个实体是自车
		ego = x[:, 0:1, :]
		# 剩余的是他车
		others = x[:, 1:, :]
		# 如果未提供mask，则根据presence特征计算mask（如果值<0.5认为不存在）
		if mask is None:
			mask = x[:, :, self.config["presence_feature_idx"]:self.config["presence_feature_idx"] + 1] < 0.5
		return ego, others, mask

	def forward_attention(self, x):
		# 1. 分割输入
		ego, others, mask = self.split_input(x)
		# 2. 特征嵌入（通过MLP提取特征）
		ego, others = self.ego_embedding(ego), self.others_embedding(others)
		# 3. (可选) 先过一层自注意力层，增强交互特征
		if self.self_attention_layer:
			self_att, _ = self.self_attention_layer(ego, others, mask)
			# 更新ego和他车特征
			ego, others, mask = self.split_input(self_att, mask=mask)
		# 4. 最后过一层自车注意力层，聚焦于对自车重要的信息
		return self.attention_layer(ego, others, mask)

	def get_attention_matrix(self, x):
		# 辅助函数：仅获取注意力矩阵，用于可视化分析
		_, attention_matrix = self.forward_attention(x)
		return attention_matrix


class AttentionNetwork(BaseModule, Configurable):
	"""
	通用注意力网络。
	只使用自注意力层，没有专门区分Ego和Others的特殊处理逻辑（相比EgoAttentionNetwork简化）。
	"""
	def __init__(self, config):
		super().__init__()
		Configurable.__init__(self, config)
		self.config = config
		# 配置维度推断
		if not self.config["embedding_layer"]["in"]:
			self.config["embedding_layer"]["in"] = self.config["in"]
		self.config["output_layer"]["in"] = self.config["attention_layer"]["feature_size"]
		self.config["output_layer"]["out"] = self.config["out"]

		# 初始化层
		self.embedding = base_model_factory(self.config["embedding_layer"])
		self.attention_layer = SelfAttention(self.config["attention_layer"])
		self.output_layer = base_model_factory(self.config["output_layer"])

	@classmethod
	def default_config(cls):
		# 默认配置
		return {
			"in": None,
			"out": None,
			"presence_feature_idx": 0,
			"embedding_layer": {
				"type": "MultiLayerPerceptron",
				"layers": [128, 128, 128],
				"reshape": False
			},
			"attention_layer": {
				"type": "SelfAttention",
				"feature_size": 128,
				"heads": 4,
				"k_attn": -1,
			},
			"output_layer": {
				"type": "MultiLayerPerceptron",
				"layers": [128, 128, 128],
				"reshape": False
			},
		}

	def forward(self, x):
		# 分割输入
		ego, others, mask = self.split_input(x)
		# 直接通过embedding -> 自注意力层
		# 注意这里embedding只处理了ego，代码逻辑似乎假设self.others_embedding存在但未在init中定义，
		# 这可能是一个潜在的Bug，或者是为了演示（self.embedding和self.others_embedding可能指向同一个对象如果被正确初始化的话，但此类中未定义others_embedding）
		# *修正理解*: 看着像引用错误，此类中确实没有定义others_embedding，运行时可能会报错。
		ego_embedded_att, _ = self.attention_layer(self.embedding(ego), self.others_embedding(others), mask)
		return self.output_layer(ego_embedded_att)

	def split_input(self, x):
		# 分割逻辑同上
		# Dims: batch, entities, features
		ego = x[:, 0:1, :]
		others = x[:, 1:, :]
		mask = x[:, :, self.config["presence_feature_idx"]:self.config["presence_feature_idx"] + 1] < 0.5
		return ego, others, mask

	def get_attention_matrix(self, x):
		# 获取注意力矩阵
		ego, others, mask = self.split_input(x)
		_, attention_matrix = self.attention_layer(self.embedding(ego), self.others_embedding(others), mask)
		return attention_matrix


def attention(query, key, value, mask=None, dropout=None, k_attn=-1):
	"""
		计算缩放点积注意力 (Scaled Dot Product Attention)。
	:param query: 尺寸: batch, head, 1 (自车实体), features (或者是所有实体)
	:param key:  尺寸: batch, head, entities, features
	:param value: 尺寸: batch, head, entities, features
	:param mask: 尺寸: batch, head, 1 (是否存在特征), 1 (自车实体/所有实体)
	:param dropout: dropout层对象
	:param k_attn: Top-K注意力的K值
	:return: 注意力加权后的值 (output), 注意力概率分布 (p_attn)
	"""
	# Jinpeng 202305
	# 修改点: 选择前k个最大的分数
	d_k = query.size(-1)  # 获取特征维度，用于缩放
	# 计算注意力分数: Q * K^T / sqrt(d_k)
	scores = torch.matmul(query, key.transpose(-2, -1)) / np.sqrt(d_k)
	
	# 如果提供了mask，将mask对应位置填充为一个极小的数（-1e9），使其在softmax后接近0
	if mask is not None:
		scores = scores.masked_fill(mask, -1e9)
	
	# 计算Softmax，得到注意力权重
	p_attn = F.softmax(scores, dim=-1) # p_attn: size: batch, head, 1, entities
	
	# 应用Dropout
	if dropout is not None:
		p_attn = dropout(p_attn)
	
	# 如果启用了Top-K注意力
	if k_attn > 0:
		# 找到前k个最大的权重的索引
		_, idx = torch.topk(p_attn, k=k_attn, dim = -1) 
		# 创建一个掩码，只保留Top-K的位置为1，其余为0
		mask_attn = one_hot(idx, num_classes = p_attn.shape[-1]).sum(dim=-2)
		# 将非Top-K的权重置零
		p_attn = p_attn * mask_attn
	
	# 用注意力权重对Value进行加权求和
	output = torch.matmul(p_attn, value)
	return output, p_attn



########################################


class EgoAttentionNetworkWithVp(BaseModule, Configurable):
	"""
	带VP（Violation Probability，违规概率/安全概率）预测头的自车注意力网络。
	除了输出动作价值/策略外，还输出一个安全相关的概率值。
	"""
	def __init__(self, config):
		super().__init__()
		Configurable.__init__(self, config)
		print("Using MLP ego attention with vp...")
		self.config = config
		# 自动配置维度
		if not self.config["embedding_layer"]["in"]:
			self.config["embedding_layer"]["in"] = self.config["in"]
		if not self.config["others_embedding_layer"]["in"]:
			self.config["others_embedding_layer"]["in"] = self.config["in"]
		if self.config["output_layer"]:
			self.config["output_layer"]["in"] = self.config["attention_layer"]["feature_size"]
			self.config["output_layer"]["out"] = self.config["out"]
		# 配置VP层的输入输出维度
		if self.config["vp_layer"]:
			self.config["vp_layer"]["in"] = self.config["attention_layer"]["feature_size"]
			self.config["vp_layer"]["out"] = self.config["out"]

		# 初始化各层
		self.ego_embedding = base_model_factory(self.config["embedding_layer"])
		self.others_embedding = base_model_factory(self.config["others_embedding_layer"])
		
		# 可选自注意力层
		self.self_attention_layer = None
		if self.config["self_attention_layer"]:
			self.self_attention_layer = SelfAttention(self.config["self_attention_layer"])
		
		# 自车注意力层
		self.attention_layer = EgoAttention(self.config["attention_layer"])
		
		# 主输出层（通常是Q值）
		if self.config["output_layer"]:
			self.output_layer = base_model_factory(self.config["output_layer"])
		
		# VP输出层（预测安全概率）
		if self.config["vp_layer"]:
			self.vp_layer = base_model_factory(self.config["vp_layer"])

	@classmethod
	def default_config(cls):
		# 默认配置
		return {
			"in": None,
			"out": None,
			"presence_feature_idx": 0,
			"embedding_layer": {
				"type": "MultiLayerPerceptron",
				"layers": [128, 128, 128],
				"reshape": False
			},
			"others_embedding_layer": {
				"type": "MultiLayerPerceptron",
				"layers": [128, 128, 128],
				"reshape": False
			},
			"self_attention_layer": {
				"type": "SelfAttention",
				"feature_size": 128,
				"heads": 4,
				"k_attn": -1,
			},
			"attention_layer": {
				"type": "EgoAttention",
				"feature_size": 128,
				"heads": 4,
				"k_attn": -1,
			},
			"output_layer": {
				"type": "MultiLayerPerceptron",
				"layers": [128, 128, 128],
				"reshape": False
			},
			"vp_layer": {
				"type": "MultiLayerPerceptron",
				"layers": [128, 128, 128],
				"reshape": False,
				"output_activation": "SIGMOID"  # 使用Sigmoid激活函数将输出映射到[0,1]
			},
		}

	def output_forward(self, x):
		# 前向传播：计算主输出（如Q值）
		# Jinpeng 202305
		ego_embedded_att, _ = self.forward_attention(x)
		if self.config["output_layer"]:
			return self.output_layer(ego_embedded_att)
		else:
			return ego_embedded_att
		
	def vp_forward(self, x):
		# 前向传播：计算VP值（安全概率）
		ego_embedded_att, _ = self.forward_attention(x)
		if self.config["vp_layer"]:
			return self.vp_layer(ego_embedded_att)
		else:
			return ego_embedded_att
	
	def crisp_forward(self,x, threshold=0.5):
		# 离散化VP输出：根据阈值将概率二值化为0或1
		x = self.vp_forward(x)
		x = torch.where(x<threshold, 0, x)
		x = torch.where(x>=threshold, 1, x)
		return x


	def split_input(self, x, mask=None):
		# 分割输入，逻辑同上
		# Dims: batch, entities, features
		ego = x[:, 0:1, :]
		others = x[:, 1:, :]
		if mask is None:
			mask = x[:, :, self.config["presence_feature_idx"]:self.config["presence_feature_idx"] + 1] < 0.5
		return ego, others, mask

	def forward_attention(self, x):
		# 注意力特征提取流程，逻辑同EgoAttentionNetwork
		ego, others, mask = self.split_input(x)
		ego, others = self.ego_embedding(ego), self.others_embedding(others)
		if self.self_attention_layer:
			self_att, _ = self.self_attention_layer(ego, others, mask)
			ego, others, mask = self.split_input(self_att, mask=mask)
		return self.attention_layer(ego, others, mask)

	def get_attention_matrix(self, x):
		# 获取注意力矩阵
		_, attention_matrix = self.forward_attention(x)
		return attention_matrix