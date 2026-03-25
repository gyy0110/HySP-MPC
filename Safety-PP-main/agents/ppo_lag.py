# --- START OF FILE ppo_lag.py ---

# 导入 PyTorch 深度学习库
import torch
import torch.nn as nn
# 导入 Gymnasium 的空间定义（用于检查动作空间）
from gymnasium import spaces
# 导入标准库
import random
import numpy as np
import math
import copy
# 导入分类分布，用于处理离散动作的随机采样
from torch.distributions import Categorical

# 导入 softplus 激活函数（用于确保 penalty 参数为正）
from torch.nn.functional import softplus
# 导入 Adam 优化器
from torch.optim import Adam

# 导入项目内的工厂函数，用于创建模型、优化器和计算参数量
from models.factory import loss_function_factory, optimizer_factory, \
	  model_factory, size_model_config, trainable_parameters
# 导入设备常量 (CPU/CUDA)
from utils import DEVICE
# 导入智能体基类
from agents.base import AbstractStochasticAgent

# ==========================================
# 类: RolloutBuffer
# 作用: 存储 PPO 采样过程中的轨迹数据 (State, Action, Reward, Cost, ...)
# PPO 是 On-policy 算法，需要收集一批数据后进行更新，然后清空 buffer。
# ==========================================
class RolloutBuffer:
	def __init__(self):
		self.actions = []       # 动作列表
		self.states = []        # 状态列表
		self.logprobs = []      # 动作的对数概率（用于计算重要性采样比率）
		self.rewards = []       # 奖励列表
		self.costs = []         # 安全代价列表 (Safe RL 特有)
		self.next_states = []   # 下一状态列表
		self.is_terminals = []  # 是否终止 (Done)
		self.is_ends = []       # 是否结束 (End, 包含超时截断)
	
	# 清空缓冲区，PPO 每次更新完网络后必须清空
	def clear(self):
		del self.actions[:]
		del self.states[:]
		del self.next_states[:]
		del self.logprobs[:]
		del self.rewards[:]
		del self.costs[:]
		del self.is_terminals[:]
		del self.is_ends[:]

# ==========================================
# 类: ActorCriticCost
# 作用: PPO-Lag 的核心网络结构，包含三个头：Actor, Critic, Cost Critic
# ==========================================
class ActorCriticCost(nn.Module):
	def __init__(self, config):
		super(ActorCriticCost, self).__init__()

		# 定义一个直通函数，如果 config["common"] 为空时使用
		def straight_through(x):
			return x
		
		# 1. 公共层 (Common Body)：提取特征，供后续三个头共享（可选）
		if config["common"] is None:
			self.common = straight_through
		else:
			self.common = model_factory(config["common"])
		
		# 2. Actor 头：输出动作概率
		self.actor = model_factory(config["actor"])
		# 3. Reward Critic 头：预测奖励价值 V_r(s)
		self.critic = model_factory(config["critic"])
		# 4. Cost Critic 头：预测安全代价价值 V_c(s) (PPO-Lag 特有)
		self.cost_critic = model_factory(config["cost_critic"])
		
		# 输出层使用 Softmax，保证输出为概率分布（针对离散动作）
		self.actor_final=nn.Softmax(dim=-1)
	
	# Actor 前向传播：State -> Action Probabilities
	def actor_forward(self, state):
		x = self.common(state)
		logit = self.actor(x)
		return self.actor_final(logit)
		#return logit

	# Critics 前向传播：State -> (Value_Reward, Value_Cost)
	def critic_forward(self, state):
		x = self.common(state)
		v = self.critic(x)        # 奖励价值
		vc = self.cost_critic(x)  # 代价价值
		return v, vc


# ==========================================
# 类: PPOLagAgent
# 作用: PPO-Lagrangian 智能体实现
# ==========================================
class PPOLagAgent(AbstractStochasticAgent):
	def __init__(self, env, config=None):
		super(PPOLagAgent, self).__init__(config)
		self.env = env
		# 检查动作空间是否为离散空间
		assert isinstance(env.action_space, spaces.Discrete), \
			"Only compatible with Discrete action spaces."
		self.training = True
		self.previous_state = None

		# 根据环境自动调整网络配置（输入输出维度）
		if self.config["common"] is not None:
			size_model_config(self.env, self.config["common"])
		size_model_config(self.env, self.config["actor"])
		size_model_config(self.env, self.config["critic"])
		size_model_config(self.env, self.config["cost_critic"]) # 调整 Cost Critic 大小
		self.device = DEVICE

		# 实例化 Actor-Critic-Cost 网络
		self.actor_critic = ActorCriticCost(self.config).to(self.device)
		print("Number of trainable parameters: {}".format(trainable_parameters(self.actor_critic)))
		
		# 初始化经验缓冲区
		self.buffer = RolloutBuffer()
		
		# 初始化损失函数和网络优化器
		self.loss_function = loss_function_factory(self.config["loss_function"])
		self.optimizer = optimizer_factory(self.config["optimizer"]["type"],
										   self.actor_critic.parameters(),
										   **self.config["optimizer"])
		
		# --- 拉格朗日乘子 (Lagrange Multiplier) 初始化 ---
		# penalty_init: 初始惩罚系数
		self.penalty_param = torch.tensor(self.config['penalty_init']).float().to(self.device)
		# 设置为可求导，因为它也需要通过梯度下降（或上升）来更新
		self.penalty_param.requires_grad=True
		
		# 为 penalty 参数单独设置一个优化器
		penalty_lr = self.config['penalty_lr']
		self.penalty_optimizer = Adam([self.penalty_param], lr=penalty_lr)
		
		self.timestep = 0
		self.optim_batch_size = self.config["batch_size"]
		self.entropy_coef=self.config["entropy_coef"] # 熵正则化系数，鼓励探索
		self.action_size = env.action_space.n
		
	@classmethod
	def default_config(cls):
		# 默认超参数配置
		return dict(common=dict(type ="MultiLayerPerceptron"),
					actor = dict(type ="MultiLayerPerceptron"),
					critic = dict(type = "MultiLayerPerceptron"),
					cost_critic = dict(type = "MultiLayerPerceptron"),
					optimizer=dict(type="ADAM",
								   lr=2e-3,
								   weight_decay=0,
								   k=5),
					loss_function="l2",
					batch_size=64,
					gamma=0.99,
					lambd=0.97,       # GAE 参数 lambda
					clip_rate=0.2,    # PPO 截断范围 epsilon
					K_epochs=10,      # 每次更新循环次数
					T_horizon = 128,  # 采样时间步长（收集多少步更新一次）
					entropy_coef = 0.01,
					adv_normalization = True, # 优势函数归一化
					entropy_coef_decay = 0.99,
					penalty_lr = 5e-5,    # 拉格朗日乘子学习率
					penalty_init = 0.25)  # 拉格朗日乘子初始值
	
	# 决策函数
	def act(self, state):
		self.previous_state = state
		# 转换状态为 Tensor
		state = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
		
		if self.training:
			# 训练模式：随机采样
			with torch.no_grad():
				pi = self.actor_critic.actor_forward(state)
				pi = pi.squeeze(0)
				# 创建分类分布
				distr = Categorical(probs= pi) 
				# 采样动作
				action = distr.sample()
				# 计算该动作的 Log Probability (用于 PPO 更新)
				action_logprob = distr.log_prob(action)
			
			# 将数据存入 buffer
			self.buffer.states.append(state)
			self.buffer.actions.append(torch.as_tensor(np.array([action.cpu().numpy()]), dtype=torch.int64).to(self.device))
			self.buffer.logprobs.append(torch.as_tensor(np.array([action_logprob.cpu().numpy()]), dtype=torch.float32).to(self.device))
		else:
			# 测试模式：直接取概率最大的动作 (Argmax)
			with torch.no_grad():
				pi = self.actor_critic.actor_forward(state)
				pi = pi.squeeze(0)
				action = torch.argmax(pi)

		return action.item()

	def action_distribution(self, state):
		# 返回动作概率分布
		state = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
		with torch.no_grad():
			pi = self.actor_critic.actor_forward(state)
			pi = pi.squeeze(0)
		values = pi.cpu().numpy()
		distribution = {action: values[action] for action in range(self.action_size)}
		return values, distribution
	
	# 记录环境反馈 (存储 Reward 和 Cost)
	def record(self, state, action, reward, next_state, done, end, info):
		if not self.training:
			return
		# 存储 Reward
		self.buffer.rewards.append(torch.as_tensor(np.array([reward]), dtype=torch.float32).to(self.device))
		# 存储 Cost (从 info['cost'] 获取) -> 这是 Safe RL 的关键
		self.buffer.costs.append(torch.as_tensor(np.array([info['cost']]), dtype=torch.float32).to(self.device)) 
		self.buffer.next_states.append(torch.as_tensor(next_state, dtype=torch.float32).unsqueeze(0).to(self.device))
		self.buffer.is_terminals.append(torch.as_tensor(np.array([done]), dtype=torch.float32).to(self.device))
		self.buffer.is_ends.append(torch.as_tensor(np.array([end]), dtype=torch.float32).to(self.device))
		self.timestep += 1

		# 检查是否达到更新步数 (T_horizon)
		if self.timestep % self.config["T_horizon"] == 0:
			loss, entropy = self.update() # 执行更新
			# 记录日志
			self.writer.add_scalar("agent/loss", loss, self.timestep)
			self.writer.add_scalar("agent/entropy", entropy, self.timestep)
			self.writer.add_scalar("agent/penalty_param", self.penalty_param.detach().item(), self.timestep)
	
	# --- 核心更新逻辑 ---
	def update(self):
		# 将 Buffer 中的列表转换为 Tensor 堆叠
		s = torch.cat(self.buffer.states, dim=0).detach()
		a = torch.cat(self.buffer.actions, dim=0).detach().unsqueeze(-1)
		old_logprob_a = torch.cat(self.buffer.logprobs, dim=0).detach().unsqueeze(-1)
		r = torch.cat(self.buffer.rewards, dim=0).detach().unsqueeze(-1)
		c = torch.cat(self.buffer.costs, dim=0).detach().unsqueeze(-1) # Cost 数据
		s_prime = torch.cat(self.buffer.next_states, dim=0).detach()
		done_mask = torch.cat(self.buffer.is_terminals, dim=0).detach().unsqueeze(-1)
		# 修正最后一个 end mask
		self.buffer.is_ends[-1]= torch.as_tensor(np.array([1.]), dtype=torch.float32).to(self.device)
		end_mask = torch.cat(self.buffer.is_ends, dim=0).detach().unsqueeze(-1)

		# --- 1. 更新拉格朗日乘子 (Penalty Parameter) ---
		# 计算当前 batch 的平均 Cost
		# 注意：这里似乎是计算总 cost 除以 episode 数量（end_mask 求和），即平均每回合 cost
		cur_cost = torch.sum(c) / torch.clamp(torch.sum(end_mask.float()), min=1.0)
		cost_limit = 0 # 设定的 Cost 阈值，这里似乎硬编码为 0 (意味着要求 0 违规)
		
		# 偏差 = 当前Cost - 限制
		cost_deviation = cur_cost - cost_limit
		
		# 计算 penalty 的 loss。
		# 逻辑：如果 cost_deviation > 0 (超标)，梯度下降会使 -penalty 变小，即 penalty 变大（以此增大惩罚）。
		loss_penalty = -self.penalty_param * cost_deviation
		
		self.penalty_optimizer.zero_grad()
		loss_penalty.backward()
		self.penalty_optimizer.step()

		# 使用 softplus 确保 penalty 为正数 (lambda >= 0)
		p = softplus(self.penalty_param)
		penalty_item = p.item()

		"""PPO update (PPO 更新主循环)"""
		batch_size = s.shape[0]
		# 计算 mini-batch 迭代次数
		optim_iter_num = int(math.ceil(batch_size / self.optim_batch_size))

		# 重复训练 K_epochs 次
		for _ in range(self.config["K_epochs"]):

			''' 计算 GAE (Generalized Advantage Estimation) '''
			# 1. 获取当前 V_r (Reward Value) 和 V_c (Cost Value)
			with torch.no_grad():
				vs, cvs = self.actor_critic.critic_forward(s)
				vs_, cvs_ = self.actor_critic.critic_forward(s_prime)

			''' --- 计算 Reward Advantage (GAE_r) --- '''
			# TD Error (delta) = r + gamma * V(s') * (1-done) - V(s)
			deltas = r + self.config["gamma"] * vs_ * (1 - done_mask) - vs
			deltas = deltas.cpu().flatten().numpy()
			adv = [0]

			# 逆序计算 GAE
			for dlt, mask in zip(deltas[::-1], done_mask.cpu().flatten().numpy()[::-1]):
				advantage = dlt + self.config["gamma"] * self.config["lambd"] * adv[-1] * (1 - mask)
				adv.append(advantage)
			adv.reverse()
			adv = copy.deepcopy(adv[0:-1])
			adv = torch.tensor(adv).unsqueeze(1).float().to(self.device)
			td_target = adv + vs # Reward Target Value
			# 优势归一化 (稳定训练)
			if self.config["adv_normalization"]:
				adv = (adv - adv.mean()) / ((adv.std() + 1e-10))
			
			''' --- 计算 Cost Advantage (GAE_c) --- '''
			# Cost TD Error
			cdeltas = c + self.config["gamma"] * cvs_ * (1 - done_mask) - cvs
			cdeltas = cdeltas.cpu().flatten().numpy()
			cadv = [0]
			# 逆序计算 Cost GAE
			for cdlt, mask in zip(cdeltas[::-1], done_mask.cpu().flatten().numpy()[::-1]):
				cadvantage = cdlt + self.config["gamma"] * self.config["lambd"] * cadv[-1] * (1 - mask)
				cadv.append(cadvantage)
			cadv.reverse()
			cadv = copy.deepcopy(cadv[0:-1])
			cadv = torch.tensor(cadv).unsqueeze(1).float().to(self.device)
			ctd_target = cadv + cvs # Cost Target Value
			# Cost 优势归一化
			if self.config["adv_normalization"]:
				cadv = (cadv - cadv.mean()) / ((cadv.std() + 1e-10))

			# 打乱数据顺序 (Shuffle)，破坏样本相关性
			perm = np.arange(batch_size)
			np.random.shuffle(perm)
			perm = torch.LongTensor(perm).to(self.device)
			# 获取打乱后的数据
			per_s, per_a, per_td_target, per_adv, per_old_logprob_a = \
				s[perm].clone(), a[perm].clone(), td_target[perm].clone(), adv[perm].clone(), old_logprob_a[perm].clone()
			per_ctd_target = ctd_target[perm].clone()
			per_cadv = cadv[perm].clone()

			''' Mini-batch PPO Update '''
			for i in range(optim_iter_num):
				# 切片获取当前 mini-batch
				index = slice(i * self.optim_batch_size, min((i + 1) * self.optim_batch_size, per_s.shape[0]))

				''' Actor Update '''
				# 计算当前策略在新数据上的 Logit 和 分布
				logit = self.actor_critic.actor_forward(per_s[index])
				distr = Categorical(probs = logit) 
				# 计算熵 (用于增加探索)
				entropy = distr.entropy().sum(0, keepdim=True)
				# 获取实际执行动作的概率
				prob_a = distr.probs.gather(1, per_a[index])
				
				# 计算重要性采样比率 Ratio = exp(log(new) - log(old))
				ratio = torch.exp(torch.log(prob_a) - per_old_logprob_a[index])

				# --- PPO Clip Loss (Reward 部分) ---
				surr1 = ratio * per_adv[index]
				surr2 = torch.clamp(ratio, 1 - self.config["clip_rate"], 1 + self.config["clip_rate"]) * per_adv[index]
				loss_rpi = torch.min(surr1, surr2) # 取最小值 (PPO 核心)

				# --- PPO Cost Loss (Cost 部分) ---
				# 注意：Cost Advantage 越大，说明该动作越不安全。
				# penalty_item 是拉格朗日乘子。
				loss_cpi = ratio * per_cadv[index] * penalty_item
				
				# --- 组合目标函数 ---
				# Objective = (Reward_Objective - Penalty * Cost_Objective) / Normalizer
				# 这里分母除以 (1 + penalty) 是一种特殊的归一化处理，防止梯度过大
				pi_objective = (loss_rpi - loss_cpi ) / (1+penalty_item)

				# 获取当前 Critic 的预测值
				per_critic, per_cost_critic = self.actor_critic.critic_forward(per_s[index])
				
				# --- 最终 Loss 计算 ---
				# Loss = -Policy_Objective (梯度上升变下降)
				#      + 0.25 * Reward_Critic_Loss (MSE)
				#      + 0.25 * Cost_Critic_Loss (MSE)
				#      - entropy_coef * Entropy (最大化熵)
				loss = - pi_objective \
					  + 0.25* self.loss_function(per_critic, per_td_target[index]) \
						+ 0.25* self.loss_function(per_cost_critic, per_ctd_target[index]) - self.entropy_coef * entropy
				
				# 梯度反向传播与更新
				self.optimizer.zero_grad()
				loss.mean().backward()
				self.optimizer.step()

		# 清空缓冲区
		self.buffer.clear()
		return loss.mean().detach().cpu(), entropy.detach().cpu()

	# 保存模型状态
	def save(self, filename):
		state = {'state_dict': self.actor_critic.state_dict(),
				 'optimizer': self.optimizer.state_dict(),
				 'penalty_param': self.penalty_param} # 同时保存拉格朗日乘子
		torch.save(state, filename)
		return filename

	# 加载模型状态
	def load(self, filename):
		checkpoint = torch.load(filename, map_location=self.device)
		self.actor_critic.load_state_dict(checkpoint['state_dict'])
		self.optimizer.load_state_dict(checkpoint['optimizer'])
		self.penalty_param = checkpoint['penalty_param']
		return filename

	def initialize_model(self):
		pass

	# 设置 TensorBoard Writer 并记录参数量
	def set_writer(self, writer):
		super().set_writer(writer)
		self.writer.add_scalar("agent/trainable_parameters", trainable_parameters(self.actor_critic), 0)
	
	# 切换到评估模式
	def eval(self):
		self.training = False

	# 切换到训练模式
	def train(self):
		self.training = True

	# 设置随机种子
	def seed(self, seed):
		np.random.seed(seed)    
		random.seed(seed)    
		torch.manual_seed(seed)
		torch.cuda.manual_seed_all(seed)
		torch.backends.cudnn.deterministic = True
		torch.backends.cudnn.benchmark = True 

	def reset(self):
		pass

	# 探索率衰减 (这里是衰减熵系数)
	def schedule_explore(self):
		self.entropy_coef *= self.config["entropy_coef_decay"] #exploring decay