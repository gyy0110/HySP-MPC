import random
import torch
import torch.nn as nn
from gymnasium import spaces
import numpy as np
import copy
from torch.distributions import Categorical
from torch.nn.utils import parameters_to_vector, vector_to_parameters, clip_grad_norm_

# 导入 MaxSafe 基础模块 (无需修改)
from models.memory import PrioritizedReplayMemory, Transition
from models.factory import loss_function_factory, optimizer_factory, \
      model_factory, size_model_config, trainable_parameters
from utils import DEVICE
from agents.base import AbstractStochasticAgent

# ==========================================
# 1. 基础组件：On-Policy 缓冲区
# ==========================================
class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.costs = []
        self.next_states = []
        self.is_terminals = []
    
    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.costs[:]
        del self.next_states[:]
        del self.is_terminals[:]

# ==========================================
# 2. 核心智能体：SP-TRPO (MaxSafe Enhanced)
# ==========================================
class SPTRPOAgent(AbstractStochasticAgent):
    """
    SP-TRPO: Safety-Polarized Trust Region Policy Optimization
    结合了 MaxSafe 的双头 Critic (VP/Q) 和 TRPO 的稳定 Actor 更新。
    """
    def __init__(self, env, config=None):
        super(SPTRPOAgent, self).__init__(config)
        self.env = env
        assert isinstance(env.action_space, spaces.Discrete), "Only Discrete spaces supported."
        self.training = True
        self.device = DEVICE

        # 1. 自动调整模型输入输出维度
        size_model_config(self.env, self.config["actor"])
        size_model_config(self.env, self.config["critic_vp"])

        # 2. 初始化神经网络
        # Actor: 输出动作概率 (Softmax)
        self.actor = model_factory(self.config["actor"]).to(self.device)
        
        # Critic & VP: 双头网络，同时输出 Q值 和 风险值(VP)
        self.critic_vp_net = model_factory(self.config["critic_vp"]).to(self.device)
        
        # Target Critic: 用于稳定 Off-Policy 训练
        self.target_critic_vp_net = model_factory(self.config["critic_vp"]).to(self.device)
        self.target_critic_vp_net.load_state_dict(self.critic_vp_net.state_dict())
        self.target_critic_vp_net.eval()

        print(f"Trainable Actor Params: {trainable_parameters(self.actor)}")
        print(f"Trainable Critic-VP Params: {trainable_parameters(self.critic_vp_net)}")
        
        # 3. 初始化双缓冲区
        self.buffer = RolloutBuffer() # On-Policy: 给 TRPO 用
        self.vp_buffer = PrioritizedReplayMemory(config=self.config["memory"]) # Off-Policy (PER): 给 Critic 用

        self.loss_function = loss_function_factory(self.config["loss_function"])
        
        # Critic 优化器 (Actor 使用共轭梯度，不需要优化器)
        self.critic_optimizer = optimizer_factory(self.config["optimizer"]["type"],
                                           self.critic_vp_net.parameters(),
                                           **self.config["optimizer"])
        
        self.timestep = 0
        self.action_size = env.action_space.n
        
        # 极化函数: 将安全概率映射为负数惩罚
        # P_safe -> 1.0 (安全) => log(1) = 0
        # P_safe -> 0.0 (危险) => log(0) = -inf
        self.polarized_function = torch.log if self.config["use_log"] else (lambda x: 1.0 - 1.0/x)

    @classmethod
    def default_config(cls):
        # 默认配置，通常会被 json 覆盖
        return dict(
            actor=dict(type="EgoAttentionNetwork", output_layer=dict(output_activation="SOFTMAX")),
            critic_vp=dict(type="EgoAttentionNetworkWithVp"),
            optimizer=dict(type="ADAM", lr=3e-4),
            memory=dict(memory_capacity=50000, alpha=0.6, beta=0.4),
            loss_function="l2",
            gamma=0.99,
            lambd=0.95,
            T_horizon=2048, # TRPO 需要较大的 Batch 来准确估计梯度
            target_kl=0.01,
            damping_coeff=0.1,
            cg_steps=10,
            max_backtrack=10,
            shrink_factor=0.8,
            p_weight_a=2.0, # 极化权重（TRPO 对数值敏感，保持温和）
            use_log=True,
            apply_phi_after=2000,
            critic_update_iters=40, # Critic 训练次数
            critic_batch_size=256,
            target_update_tau=0.005,
            critic_grad_clip=1.0,
            warmup_steps=2048,           # 预训练 Critic 的步数（约 1 个 horizon），期间 Actor 不更新
            warmup_random_policy=True    # 预训练阶段是否用随机策略收集数据
        )

    # --- 交互逻辑 ---
    def act(self, state):
        state = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            # 预热阶段可选随机策略，避免早期错误 VP 误导 Actor
            if self.training and self.timestep < self.config.get("warmup_steps", 0) and self.config.get("warmup_random_policy", True):
                action = torch.randint(0, self.action_size, (1,), device=self.device)
                return action.item()

            probs = self.actor(state)
            if self.training:
                # 训练时按概率采样，保持探索
                dist = Categorical(probs=probs)
                action = dist.sample()
            else:
                # 测试时取最大概率
                action = torch.argmax(probs)
        return action.item()

    def record(self, state, action, reward, next_state, done, end, info):
        if not self.training: return
        
        # 1. 存入 On-Policy Buffer (用于 TRPO 更新 Actor)
        # 注意：这里存的是 Tensor 以减少 GPU/CPU 传输开销
        self.buffer.rewards.append(torch.as_tensor(np.array([reward]), dtype=torch.float32).to(self.device))
        self.buffer.states.append(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device))
        self.buffer.next_states.append(torch.as_tensor(next_state, dtype=torch.float32).unsqueeze(0).to(self.device))
        self.buffer.is_terminals.append(torch.as_tensor(np.array([done]), dtype=torch.float32).to(self.device))
        
        # 重新计算旧策略的 Log Prob (用于 Importance Sampling Ratio)
        with torch.no_grad():
            s_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
            pi = self.actor(s_tensor).squeeze(0)
            dist = Categorical(probs=pi)
            action_tensor = torch.as_tensor(np.array([action]), dtype=torch.int64).to(self.device)
            log_prob = dist.log_prob(action_tensor)
        
        self.buffer.actions.append(action_tensor)
        self.buffer.logprobs.append(log_prob)
        
        # 2. 存入 Off-Policy PER Buffer (用于训练 Critic 识别危险)
        # 提取 Cost，这对于 MaxSafe 至关重要
        c = info.get('cost', 0)
        c = c[0] if isinstance(c, (list, np.ndarray)) else c
        self.vp_buffer.push(state, action, reward, next_state, done, c, info)
        
        self.timestep += 1
        # 当收集到足够的时间步 (T_horizon) 后，触发更新
        if self.timestep % self.config["T_horizon"] == 0:
            self.update()

    # --- 核心更新逻辑 ---
    def update(self):
        # [增强] 预热检查：如果 Off-Policy 样本太少，强行推迟更新，优先把 Critic 缓冲填满
        if len(self.vp_buffer) < self.config["memory"]["memory_capacity"] * 0.05:  # 例如先存满 5%
            # 可选：打印日志 "Warming up critic buffer..."
            self.buffer.clear()  # 清空 On-Policy buffer，等待下一次收集
            return
        print(f"Updates at step {self.timestep}...")
        
        # ==========================================
        # 阶段 A: 训练 Critic & VP (Value & Safety)
        # 使用 Off-Policy 数据 + 优先经验回放 (PER)
        # ==========================================
        if len(self.vp_buffer) > self.config["critic_batch_size"]:
            
            # [改进] 增加 Critic 更新次数，确保它比 Actor 更“懂”环境
            for _ in range(self.config["critic_update_iters"]):
                # 1. 采样
                transitions, weights, idxs = self.vp_buffer.sample(self.config["critic_batch_size"])
                b = Transition(*zip(*transitions))
                
                # 数据转 Tensor
                b_s, b_a, b_r, b_ns, b_d, b_c, b_w = (
                    torch.as_tensor(np.array(d), dtype=torch.float32).to(self.device) for d in 
                    [b.state, b.action, b.reward, b.next_state, b.terminal, b.cost, weights]
                )
                b_a = b_a.long().unsqueeze(-1)
                b_d, b_c, b_r, b_w = (t.unsqueeze(-1) for t in [b_d, b_c, b_r, b_w])
                
                # 2. 计算 Target (Bellman Backup)
                with torch.no_grad():
                    # Target Q: Double DQN 思想
                    # 用当前网络选动作，用目标网络算价值
                    next_a = torch.argmax(self.critic_vp_net.output_forward(b_ns), dim=1, keepdim=True)
                    target_q_next = self.target_critic_vp_net.output_forward(b_ns).gather(1, next_a)
                    target_q = b_r + self.config["gamma"] * target_q_next * (1 - b_d)
                    
                    # Target VP: MaxSafe 核心思想 (保守估计)
                    # [关键修改] 不使用 argmax Q 的动作，而是寻找“最安全”的动作作为 Target
                    # 这迫使网络学习到：如果存在一条安全路径，则当前状态是安全的
                    all_next_vp = self.target_critic_vp_net.vp_forward(b_ns)
                    min_next_vp, _ = torch.min(all_next_vp, dim=1, keepdim=True)
                    # Bellman: Max(Current_Cost, Gamma * Next_Safe_Prob)
                    target_vp = torch.max(b_c, self.config["gamma"] * min_next_vp * (1 - b_d))
                
                # 3. 计算 Current Prediction
                cur_q = self.critic_vp_net.output_forward(b_s).gather(1, b_a)
                cur_vp = self.critic_vp_net.vp_forward(b_s).gather(1, b_a)
                
                # 4. 计算 Loss (加权 MSE)
                critic_loss = (b_w * (cur_q - target_q)**2).mean()
                vp_loss = (b_w * (cur_vp - target_vp)**2).mean()
                total_loss = critic_loss + vp_loss
                
                # 5. 反向传播
                self.critic_optimizer.zero_grad()
                total_loss.backward()
                # 梯度裁剪防止爆炸
                clip_grad_norm_(self.critic_vp_net.parameters(), self.config.get("critic_grad_clip", 0.0) or float("inf"))
                self.critic_optimizer.step()
                
                # 6. 更新 PER 优先级 (基于 VP 误差，优先复习“意外危险”样本)
                td_errors = torch.abs(cur_vp - target_vp).detach().cpu().numpy()
                self.vp_buffer.update_batch_priorities(idxs, td_errors)

                # 7. [改进] 软更新 Target Network (移动到循环内，更平滑)
                for target_p, p in zip(self.target_critic_vp_net.parameters(), self.critic_vp_net.parameters()):
                    target_p.data.copy_(target_p.data * (1.0 - self.config["target_update_tau"]) + p.data * self.config["target_update_tau"])
        
        # ==========================================
        # 阶段 B: 训练 Actor (TRPO)
        # 使用 On-Policy 数据
        # ==========================================
        # 整理数据
        s = torch.cat(self.buffer.states, dim=0).detach()
        a = torch.cat(self.buffer.actions, dim=0).unsqueeze(-1).detach()
        r = torch.cat(self.buffer.rewards, dim=0).unsqueeze(-1).detach()
        s_p = torch.cat(self.buffer.next_states, dim=0).detach()
        done = torch.cat(self.buffer.is_terminals, dim=0).unsqueeze(-1).detach()
        
        # 1. 计算极化后的奖励 (Reward Polarization)
        with torch.no_grad():
            # 获取当前状态的 V 值和 VP 值
            vals_all = self.critic_vp_net.output_forward(s)
            vp_vals_all = self.critic_vp_net.vp_forward(s)
            vals = vals_all.gather(1, a.long())
            vp_vals = vp_vals_all.gather(1, a.long())
            
            # 计算下一状态的 V 值 (用于 GAE)，使用当前策略选动作
            next_probs = self.actor(s_p)
            next_action = torch.argmax(next_probs, dim=1, keepdim=True)
            next_vals = self.critic_vp_net.output_forward(s_p).gather(1, next_action)
            
            # 安全概率 P_safe
            psafe = torch.clamp(1.0 - vp_vals, min=1e-4, max=1.0)
            
            if self.timestep > self.config["apply_phi_after"]:
                raw_penalty = self.config["p_weight_a"] * self.polarized_function(psafe)
                
                # [新增技巧] 动态截断：随着训练进行，允许更大的惩罚
                # 初期防止 -inf 导致梯度爆炸，后期允许重罚以杜绝碰撞
                current_clip = -10.0 if self.timestep < 50000 else -100.0
                penalty = torch.clamp(raw_penalty, min=current_clip)
            else:
                penalty = torch.zeros_like(r)
            
            # 极化奖励
            r_pol = r + penalty
            
            # 记录到 Tensorboard
            if self.writer:
                self.writer.add_scalar("agent/penalty_mean", penalty.mean().item(), self.timestep)
                self.writer.add_scalar("agent/psafe_mean", psafe.mean().item(), self.timestep)

            # 2. 计算优势函数 (GAE)
            # TD Error = r_pol + gamma * V(s') * (1-d) - V(s)
            deltas = r_pol + self.config["gamma"] * next_vals * (1 - done) - vals
            advantage = self.compute_gae(deltas, done)
            # 归一化 Advantage，TRPO 标准操作
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        # 预训练阶段：仅训练 Critic，不更新 Actor
        if self.timestep < self.config.get("warmup_steps", 0):
            self.buffer.clear()
            return

        # 3. TRPO 更新步
        self.update_actor(s, a, advantage)
        
        # 清空 On-Policy Buffer
        self.buffer.clear()

    def compute_gae(self, deltas, dones):
        """计算广义优势估计 (GAE) - 纯 torch 版本，避免频繁 CPU/GPU 拷贝。"""
        gae = torch.zeros_like(deltas)
        gae_next = torch.zeros(1, device=deltas.device)
        for t in range(deltas.shape[0] - 1, -1, -1):
            gae_next = deltas[t] + self.config["gamma"] * self.config["lambd"] * gae_next * (1 - dones[t])
            gae[t] = gae_next
        return gae
        
    def update_actor(self, state, action, advantage):
        """TRPO 核心更新逻辑: 共轭梯度 + 线搜索"""
        # 保存旧策略分布，用于计算 KL 散度
        with torch.no_grad():
            old_probs = self.actor(state)
            old_dist = Categorical(probs=old_probs)
            # squeeze 确保维度匹配
            old_log_probs = old_dist.log_prob(action.squeeze()).detach()
        
        # 定义 Loss 函数闭包
        def get_loss_kl():
            probs = self.actor(state)
            dist = Categorical(probs=probs)
            log_probs = dist.log_prob(action.squeeze())
            
            # Ratio = pi_new / pi_old
            ratio = torch.exp(log_probs - old_log_probs)
            # TRPO Surrogate Loss
            surr_loss = -(ratio * advantage.squeeze()).mean()
            
            # KL Divergence
            kl = torch.distributions.kl.kl_divergence(old_dist, dist).mean()
            return surr_loss, kl
        
        # 1. 计算梯度 g
        loss, _ = get_loss_kl()
        grads = torch.autograd.grad(loss, self.actor.parameters())
        loss_grad = parameters_to_vector(grads)
        
        # 如果梯度太小，直接跳过
        if loss_grad.norm() < 1e-8: return
        
        # 2. 使用共轭梯度法计算 H^-1 * g (Fisher Information Matrix 的逆乘梯度)
        # 定义 Fisher 向量积函数 (Hvp)
        def Fvp(v):
            _, kl = get_loss_kl()
            grads = torch.autograd.grad(kl, self.actor.parameters(), create_graph=True)
            flat_grad_kl = parameters_to_vector(grads)
            # 计算 KL 对参数的二阶导与 v 的乘积
            kl_v = (flat_grad_kl * v).sum()
            grads = torch.autograd.grad(kl_v, self.actor.parameters())
            flat_grad_grad_kl = parameters_to_vector(grads)
            # 加上阻尼项，保证正定
            return flat_grad_grad_kl + v * self.config["damping_coeff"]
        
        # 计算搜索方向 step_dir = H^-1 * (-g)
        step_dir = self.conjugate_gradient(Fvp, -loss_grad)
        
        # 3. 计算步长 (Lagrange Multiplier)
        # shs = g^T * H^-1 * g
        shs = 0.5 * (step_dir * Fvp(step_dir)).sum(0, keepdim=True)
        if shs <= 0: return # 数值错误保护
        
        # 最大步长 lambda
        lm = torch.sqrt(shs / self.config["target_kl"])
        full_step = step_dir / lm[0]
        
        # 4. 线搜索 (Line Search) 确保满足 KL 约束且 Loss 下降
        old_params = parameters_to_vector(self.actor.parameters())
        success, new_params = self.line_search(get_loss_kl, old_params, full_step, loss.item())
        
        # 5. 更新参数
        if success:
            vector_to_parameters(new_params, self.actor.parameters())

    def conjugate_gradient(self, f_Ax, b):
        """共轭梯度法求解 Ax = b"""
        p = b.clone().detach()
        r = b.clone().detach()
        x = torch.zeros_like(b).float()
        rdotr = torch.dot(r, r)
        for _ in range(self.config["cg_steps"]):
            z = f_Ax(p)
            v = rdotr / (torch.dot(p, z) + 1e-8)
            x += v * p
            r -= v * z
            newrdotr = torch.dot(r, r)
            if newrdotr < 1e-10: break
            mu = newrdotr / rdotr
            p = r + mu * p
            rdotr = newrdotr
        return x

    def line_search(self, get_loss_kl_fn, old_params, full_step, old_loss):
        """回溯线搜索"""
        shrink_factor = self.config.get("shrink_factor", 0.8)
        for i in range(self.config["max_backtrack"]):
            # 指数衰减步长
            step = (shrink_factor ** i) * full_step
            new_params = old_params + step
            vector_to_parameters(new_params, self.actor.parameters())
            
            with torch.no_grad():
                new_loss, kl = get_loss_kl_fn()
            
            # 检查条件: Loss 确实下降了 AND KL 散度在约束范围内
            # 允许 1.5 倍的 KL 误差冗余
            if kl <= self.config["target_kl"] * 1.5 and new_loss < old_loss:
                return True, new_params
        
        # 搜索失败，回滚参数
        vector_to_parameters(old_params, self.actor.parameters())
        return False, old_params

    # --- 辅助函数 ---
    def save(self, filename):
        state = {
            'actor_state_dict': self.actor.state_dict(),
            'critic_vp_state_dict': self.critic_vp_net.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict()
        }
        torch.save(state, filename)
        return filename

    def load(self, filename):
        checkpoint = torch.load(filename, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic_vp_net.load_state_dict(checkpoint['critic_vp_state_dict'])
        # 同步 Target Net
        self.target_critic_vp_net.load_state_dict(self.critic_vp_net.state_dict())
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        print(f"SP-TRPO model loaded from {filename}")
        return filename

    def set_writer(self, writer):
        super().set_writer(writer)
        # 记录参数量
        self.writer.add_scalar("agent/actor_params", trainable_parameters(self.actor), 0)
        self.writer.add_scalar("agent/critic_vp_params", trainable_parameters(self.critic_vp_net), 0)
    
    def eval(self):
        self.training = False
        self.actor.eval()
        self.critic_vp_net.eval()

    def train(self):
        self.training = True
        self.actor.train()
        self.critic_vp_net.train()
    
    def seed(self, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
    
    def reset(self):
        pass
    
    def schedule_explore(self):
        pass

    def action_distribution(self, state):
        state = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = self.actor(state).squeeze(0).cpu().numpy()
        return {a: probs[a] for a in range(len(probs))}