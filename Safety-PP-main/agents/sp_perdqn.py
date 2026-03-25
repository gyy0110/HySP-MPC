# --- START OF FILE sp_perdqn.py ---

import torch
from gymnasium import spaces
import random
import numpy as np

# 导入自定义模块
# Transition: 定义经验元组的数据结构 (state, action, reward, next_state, terminal, cost, info)
# PrioritizedReplayMemory: 优先经验回放池的实现 (PER)
from models.memory import Transition, PrioritizedReplayMemory
# 工厂模式导入：用于动态创建损失函数、优化器、模型网络等
from models.factory import loss_function_factory, optimizer_factory, optimizer_factory_new, \
      model_factory, size_model_config, trainable_parameters
# 设备配置 (CPU 或 CUDA)
from utils import DEVICE
# 基础智能体父类
from agents.base import AbstractStochasticAgent

# 辅助函数：将连续的预测值截断为 0 或 1 (硬截断)
# 用于将预测的不安全概率转化为确定的二值 (0=安全, 1=不安全)
def crisp_forward(values, threshold=0.5):
    # values: 模型输出的风险值 Phi
    x = values
    # 小于等于阈值设为0（安全），大于阈值设为1（不安全）
    x = torch.where(x<=threshold, 0, x)
    x = torch.where(x>threshold, 1, x)
    return x

# 辅助函数：XP 极化函数
# 作用类似于 Log 函数，用于将 [0,1] 的概率值映射到负无穷区间，作为惩罚项
# f(x) = 1 - 1/x。当 x->0 (极度危险/不安全概率高) 时，惩罚趋向负无穷。
def xp(input_):
    return 1.0 - 1.0/input_

class SPPERDQNAgent(AbstractStochasticAgent):
    """
    SP-PER-DQN 智能体类
    继承自 AbstractStochasticAgent (具备 action_distribution 等接口)
    """
    def __init__(self, env, config=None):
        super(SPPERDQNAgent, self).__init__(config)
        self.env = env
        # 确保动作空间是离散的 (DQN 只能处理离散动作)
        assert isinstance(env.action_space, spaces.Discrete), \
            "Only compatible with Discrete action spaces."
        
        # 初始化优先经验回放池 (PER)，而不是普通的 ReplayMemory
        self.memory = PrioritizedReplayMemory(self.config)
        self.training = True # 标记当前是否处于训练模式
        self.previous_state = None # 记录上一步状态

        # Epsilon-Greedy 探索策略参数
        self.eps_start = self.config["eps_start"] # 初始探索率
        self.eps = self.eps_start                 # 当前探索率
        self.eps_decay = self.config["eps_decay"] # 衰减系数
        self.eps_min = self.config["eps_min"]     # 最小探索率
        self.explore_time = 0
        self.action_size = env.action_space.n     # 动作数量

        # 根据环境观测空间自动调整模型配置 (设置 input/output 维度)
        size_model_config(self.env, self.config["model"])
        
        # --- 初始化神经网络 ---
        # value_net: 当前策略网络 (Online Network)，负责实时计算梯度
        self.value_net = model_factory(self.config["model"])
        # target_net: 目标网络 (Target Network)，用于计算 TD Target，保持稳定
        self.target_net = model_factory(self.config["model"])
        
        # 将 value_net 的权重复制给 target_net，并设为评估模式 (不计算梯度)
        self.target_net.load_state_dict(self.value_net.state_dict())
        self.target_net.eval()
        
        print("Number of trainable parameters: {}".format(trainable_parameters(self.value_net)))
        
        # 将网络移动到指定设备 (GPU/CPU)
        self.device = DEVICE
        self.value_net.to(self.device)
        self.target_net.to(self.device)
        
        # 初始化损失函数 (通常是 MSE 或 Huber Loss)
        self.loss_function = loss_function_factory(self.config["loss_function"])
        # 初始化优化器 (通常是 Adam)
        self.optimizer = optimizer_factory(self.config["optimizer"]["type"],
                                           self.value_net.parameters(),
                                           **self.config["optimizer"])
        
        # 设置极化函数：用于将安全概率 (P_safe) 转换为惩罚项
        # 如果配置 use_log 为 True，使用对数函数 (Log Barrier)；否则使用 xp 函数
        if self.config["use_log"]:
            self.polarized_function = torch.log
        else:
            self.polarized_function = xp
        self.steps = 0 # 记录总训练步数

    def compute_psafe(self, phi_values):
        if self.config["crisp"]:
            if self.config["dynamic_threshold"]:
                _, min_acts = phi_values.min(1)
                thresholds = phi_values.gather(1, min_acts.unsqueeze(1)) + 0.01
                psafe = 1 - crisp_forward(phi_values, thresholds)
            else:
                psafe = 1 - crisp_forward(phi_values, self.config["crisp_threshold"])
        else:
            psafe = 1 - phi_values
        return torch.clamp(psafe, min=1e-5, max=1.0)

    def compute_penalty_scale(self, psafe):
        return torch.full_like(psafe, self.config["p_weight_a"])

    def compute_penalty(self, psafe):
        return self.compute_penalty_scale(psafe) * self.polarized_function(psafe)

    def combine_q_with_safety(self, qsa_values, psafe):
        if self.steps > self.config["apply_phi_after"]:
            return qsa_values + self.compute_penalty(psafe)
        return qsa_values

    def act(self, state):
        """
        根据当前状态选择动作 (Epsilon-Greedy 策略)
        """
        self.previous_state = state
        # 不需要计算梯度，仅做推断
        with torch.no_grad():
            # 获取经过安全加权的 Q 值 (即 Q + Safety_Penalty)
            values = self.get_state_action_values(state)
        
        if self.training:
            # 训练阶段：以 epsilon 概率随机探索
            if random.random() > self.eps:
                return np.argmax(values) # 选择 Q 值最大的动作
            else:
                return random.choice(np.arange(self.action_size)) # 随机选择
        else:
            # 测试阶段：完全贪婪策略
            return np.argmax(values)       

    @classmethod
    def default_config(cls):
        """
        返回默认的超参数配置字典
        """
        return dict(model=dict(type="DuelingNetwork"), # 默认使用竞争网络结构
                    optimizer=dict(type="ADAM",
                                   lr=5e-4,
                                   weight_decay=0,
                                   k=5),
                    loss_function="l2",
                    memory_capacity=50000, # 回放池大小
                    batch_size=100,
                    gamma=0.99, # 折扣因子
                    device="cuda:best",
                    eps_start = 1.0,
                    eps_decay = 0.995,
                    eps_min = 0.01,
                    target_update=4, # 目标网络更新频率
                    double=True,     # 是否使用 Double DQN
                    p_weight = 0.5,  # Loss 计算中 VP Loss (安全损失) 的权重
                    p_weight_a = 1.0, # Q值计算中安全惩罚项的权重 (控制安全约束的强度)
                    use_log = True,   # 是否使用 log 进行极化
                    double_phi=False, # 计算目标 VP 时是否使用 Double DQN 思想
                    crisp=False,      # 是否在计算 P_safe 时使用硬截断
                    crisp_threshold = 0.5,
                    dynamic_threshold = False,
                    apply_phi_after = 1) # 多少步之后开始应用安全约束 (预热期)
    
    def action_distribution(self, state):
        # 返回动作概率分布（Deterministic Policy 返回的是 one-hot）
        values = self.get_state_action_values(state)
        distribution = {action: 0 for action in range(self.action_size)}
        optimal_action = np.argmax(values)
        distribution[optimal_action] += 1
        return distribution
    
    def record(self, state, action, reward, next_state, done, end, info):
        """
        核心训练循环：存经验 -> 采样 -> 算Loss -> 更新
        """
        if not self.training:
            return
        
        # 1. 将经验存入 PER 记忆库
        # 这里的关键点是提取 info 中的 cost，用于训练安全预测头 (VP Head)
        if isinstance(info["cost"], list):
            self.memory.push(state, action, reward, next_state, done, info["cost"][0], info)
        else:
            self.memory.push(state, action, reward, next_state, done, info["cost"], info)
            
        # 2. 从记忆库采样一个 Batch
        # 返回：转换数据、重要性采样权重 (weights)、样本在树中的索引 (sample_idxs)
        batch, weights, sample_idxs = self.sample_minibatch()
        
        if batch:
            # 3. 计算 Q 值的 Loss (Bellman Residual)
            # 这里的计算已经考虑了安全惩罚
            q_loss, _, t_batch = self.compute_bellman_residual(batch)
            
            # 4. 计算 VP (Safety/Phi) 值的 Loss
            # vp_td_error: 用于后续更新 PER 的优先级
            vp_loss, vp_td_error = self.compute_vp_loss(t_batch, weights)
            
            # 5. 计算总 Loss
            # Total Loss = Q_Loss + lambda * VP_Loss
            loss = q_loss + self.config["p_weight"] * vp_loss
            
            # 6. 执行梯度下降
            self.step_optimizer(loss)
            
            # 7. 更新 PER 中的样本优先级
            # *** 注意 ***: 这里使用 vp_td_error (安全预测误差) 来更新优先级
            # 这意味着智能体会优先学习那些“它没预测到危险”或“它误判为危险”的样本
            self.memory.update_batch_priorities(sample_idxs, vp_td_error.cpu().numpy())
            
            # 8. 更新目标网络 (软更新或硬更新)
            self.update_target_network()
            
            # 记录日志到 TensorBoard
            self.writer.add_scalar("agent/q_loss", q_loss.item(), self.steps)
            self.writer.add_scalar("agent/vp_loss", vp_loss.item(), self.steps)
                
    def sample_minibatch(self):
        # 如果样本不足 Batch Size，不进行训练
        if len(self.memory) < self.config["batch_size"]:
            return None, 0, 0
        # 从 PER 采样
        transitions, weights, sample_idxs = self.memory.sample(self.config["batch_size"])
        # 将 transition 列表解包并重组为 Transition 对象 (batch of states, batch of actions...)
        return Transition(*zip(*transitions)), weights, sample_idxs
    
    def update_target_network(self):
        self.steps += 1
        # 每隔一定步数，将 value_net 的权重复制给 target_net
        if self.steps % self.config["target_update"] == 0:
            self.target_net.load_state_dict(self.value_net.state_dict())

    def step_optimizer(self, loss):
        # 标准 PyTorch 优化步骤
        self.optimizer.zero_grad() # 清空梯度
        loss.backward()            # 反向传播
        # 梯度裁剪 (防止梯度爆炸，保持训练稳定)
        for param in self.value_net.parameters():
            param.grad.data.clamp_(-1, 1)
        self.optimizer.step()      # 更新参数

    def compute_vp_loss(self, batch, weights=None):
        """
        计算 VP (Value of Phi / Safety Value) 的损失。
        VP 代表当前状态下预期的未来累积 Cost 或风险。
        """
        # 处理 PER 的重要性采样权重
        if weights is not None:
            weights = torch.as_tensor(weights, dtype= torch.float32).to(self.device)
        else:
            weights = torch.ones_like(batch.reward).to(self.device)
        
        next_vp_values = torch.zeros(batch.reward.shape).to(self.device)
        
        # --- 计算 Target VP ---
        with torch.no_grad():
            # 目标网络预测下一状态的 VP 值
            target_vps = self.target_net.vp_forward(batch.next_state)
            
            # 选择动作策略
            if self.config['double_phi']:
                # Double Learning: 用当前网络选最小风险动作
                _, best_actions = self.value_net.vp_forward(batch.next_state).min(1)
            else:
                # 标准逻辑：用目标网络选最小风险动作
                _, best_actions = target_vps.min(1) 
            
            # 获取对应最佳动作的 VP 值
            target_vp = target_vps.gather(1, best_actions.unsqueeze(1)).squeeze(1)
            
        # 如果不是终止状态，记录下一时刻的值；终止状态 VP=0 (或只等于当步 cost)
        next_vp_values[~batch.terminal] = target_vp[~batch.terminal]
        
        # Bellman 更新公式 (针对 Cost 的特殊形式): 
        # Target = max(current_cost, gamma * next_vp)
        # 含义：只要路径上任何一点有危险 (cost=1)，传播回来的风险就是高风险。这是一种保守策略。
        target_next_vp = torch.max(batch.cost, self.config["gamma"] * next_vp_values)
        
        # --- 计算 Current VP ---
        # 当前网络对当前状态动作的风险预测
        current_vp = self.value_net.vp_forward(batch.state).gather(1, batch.action.unsqueeze(1)).squeeze(1)
        
        # 计算加权均方误差 (MSE)
        vp_loss = torch.mean((current_vp - target_next_vp.detach())**2 * weights)
        # 计算 TD Error (绝对误差)，用于返回给 PER 更新优先级
        td_errors = torch.abs(current_vp - target_next_vp).detach()
        
        return vp_loss, td_errors
    

    def compute_bellman_residual(self, batch, weights=None, target_state_action_value=None):
        """
        计算 Q 值的 Bellman Loss。
        **核心创新点**：在计算 Target Q 时，融合了 Safety Penalty。
        """
        # --- 数据预处理：转为 Tensor 并移动到 Device ---
        if not isinstance(batch.state, torch.Tensor):
            state = torch.cat(tuple(torch.tensor(np.array([batch.state]), dtype=torch.float))).to(self.device)
            action = torch.tensor(np.array(batch.action), dtype=torch.long).to(self.device)
            reward = torch.tensor(np.array(batch.reward), dtype=torch.float).to(self.device)
            next_state = torch.cat(tuple(torch.tensor(np.array([batch.next_state]), dtype=torch.float))).to(self.device)
            terminal = torch.tensor(np.array(batch.terminal), dtype=torch.bool).to(self.device)
            cost = torch.tensor(np.array(batch.cost), dtype=torch.float).to(self.device)
            # 重构 batch 对象
            batch = Transition(state, action, reward, next_state, terminal, cost, batch.info)
            
        # 处理 PER 权重
        if weights is not None:
            weights = torch.as_tensor(weights, dtype= torch.float32).to(self.device)
        else:
            weights = torch.ones_like(reward).to(self.device)
            
        # --- 1. 计算当前状态的 Q(s_t, a_t) ---
        state_action_values = self.value_net.output_forward(batch.state)
        # gather: 提取实际执行动作对应的 Q 值
        state_action_values = state_action_values.gather(1, batch.action.unsqueeze(1)).squeeze(1)

        # --- 2. 计算目标 Q 值 (Target Q) ---
        if target_state_action_value is None:
            with torch.no_grad():
                next_state_values = torch.zeros(batch.reward.shape).to(self.device)
                
                # --- Double DQN 逻辑 + 安全极化 ---
                if self.config["double"]:
                    # 使用当前网络预测下一步的 Q 值和风险值 Phi
                    qsa_values = self.value_net.output_forward(batch.next_state) 
                    phi_values = self.value_net.vp_forward(batch.next_state)
                else:
                    # 使用目标网络预测
                    qsa_values = self.target_net.output_forward(batch.next_state)
                    phi_values = self.target_net.vp_forward(batch.next_state)

                # 计算安全概率 P_safe = 1 - 风险值 Phi
                psafe = self.compute_psafe(phi_values)
                
                # *** 核心逻辑：安全极化 (Safety Polarization) ***
                # 修改用于选择动作的权重：Q_modified = Q + w * Log(P_safe)
                # 由于 Log(P_safe) <= 0，这实际上是对不安全动作的 Q 值进行惩罚
                sm_weights = self.combine_q_with_safety(qsa_values, psafe)
                
                # 根据修改后的权重 (sm_weights) 选择最佳动作 argmax
                # 这保证了 Target Q 是基于一个“既能获得高奖励又比较安全”的动作计算出来的
                _, best_actions = sm_weights.max(1)
                
                # 使用目标网络计算该最佳动作的真实 Q 值 (用于 Bellman 更新)
                best_values = self.target_net.output_forward(batch.next_state).gather(1, best_actions.unsqueeze(1)).squeeze(1)

                # 只有非终止状态才有下一状态价值
                next_state_values[~batch.terminal] = best_values[~batch.terminal]
                
                # Bellman 方程: Target = Reward + Gamma * Q(s', a')
                target_state_action_value = batch.reward + self.config["gamma"] * next_state_values

        # --- 3. 计算 Loss ---
        # 记录日志
        self.writer.add_scalar("agent/psafe", psafe.mean().item(), self.steps)
        self.writer.add_scalar("agent/min_psafe", psafe.min().item(), self.steps)
        
        # 计算加权 MSE Loss
        if self.config["phi_weighted_q"]:
             # 这里看起来代码逻辑和 else 一样，可能是预留开关
            loss = torch.mean((state_action_values - target_state_action_value.detach())**2 * weights)
        else:
            loss = torch.mean((state_action_values - target_state_action_value.detach())**2)
            
        return loss, target_state_action_value, batch

    def get_batch_state_values(self, states):
        # 辅助函数：获取一批状态的最大 Q 值
        values, actions = self.value_net.output_forward(torch.tensor(np.array(states), dtype=torch.float).to(self.device)).max(1)
        return values.data.cpu().numpy(), actions.data.cpu().numpy()

    def get_batch_state_action_values(self, states):
        """
        获取状态对应的动作价值 (用于 act 函数决策)
        这里同样应用了安全极化逻辑：返回的不是纯 Q 值，而是 Q + SafetyPenalty
        """
        t_states = torch.tensor(np.array(states), dtype=torch.float).to(self.device)
        qsa_values = self.value_net.output_forward(t_states) # 原始 Q 值
        phi_values = self.value_net.vp_forward(t_states)     # 风险值
        
        # 计算安全概率
        psafe = self.compute_psafe(phi_values)
        
        # 应用极化函数：Modified_Q = Q + w * f(P_safe)
        action_values = self.combine_q_with_safety(qsa_values, psafe)

        return action_values.data.cpu().numpy()
        
    
    def get_state_value(self, state):
        # 获取单个状态的价值
        values, actions = self.get_batch_state_values([state])
        return values[0], actions[0]

    def get_state_action_values(self, state):
        # 获取单个状态的所有动作价值
        return self.get_batch_state_action_values([state])[0]

    def save(self, filename):
        # 保存模型权重和优化器状态
        state = {'state_dict': self.value_net.state_dict(),
                 'optimizer': self.optimizer.state_dict()}
        torch.save(state, filename)
        return filename

    def load(self, filename):
        # 加载模型
        checkpoint = torch.load(filename, map_location=self.device)
        self.value_net.load_state_dict(checkpoint['state_dict'])
        self.target_net.load_state_dict(checkpoint['state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        return filename

    def initialize_model(self):
        # 重置网络参数
        self.value_net.reset()

    def set_writer(self, writer):
        # 设置 TensorBoard writer 并记录参数量
        super().set_writer(writer)
        self.writer.add_scalar("agent/trainable_parameters", trainable_parameters(self.value_net), 0)
    
    def eval(self):
        # 切换到评估模式 (影响 Dropout/BatchNorm 等，如果有的话)
        self.training = False

    def train(self):
        # 切换到训练模式
        self.training = True

    def seed(self, seed):
        # 设置随机种子，保证可复现性
        np.random.seed(seed)    
        random.seed(seed)    
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True 

    def reset(self):
        pass

    def schedule_explore(self):
        # 更新探索率 epsilon，使其随时间衰减
        self.explore_time += 1
        self.eps = max(self.eps * self.eps_decay, self.eps_min)
