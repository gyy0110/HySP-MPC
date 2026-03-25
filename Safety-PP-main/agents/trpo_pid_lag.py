import random
import torch
import torch.nn as nn
from gymnasium import spaces
import numpy as np
import math
import copy
from collections import deque
from torch.distributions import Categorical
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from torch.nn.functional import softplus
from torch.optim import Adam

from models.factory import loss_function_factory, optimizer_factory, \
      model_factory, size_model_config, trainable_parameters
from utils import DEVICE
from agents.base import AbstractStochasticAgent

# ==========================================
# 1. 基础组件：Buffer 和 Network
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
        self.is_ends = []
    
    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.next_states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.costs[:]
        del self.is_terminals[:]
        del self.is_ends[:]

class ActorCriticCost(nn.Module):
    def __init__(self, config):
        super(ActorCriticCost, self).__init__()
        def straight_through(x): return x
        if config["common"] is None:
            self.common = straight_through
        else:
            self.common = model_factory(config["common"])
        self.actor = model_factory(config["actor"])
        self.critic = model_factory(config["critic"])
        self.cost_critic = model_factory(config["cost_critic"])
        self.actor_final = nn.Softmax(dim=-1)
    
    def actor_forward(self, state):
        x = self.common(state)
        logit = self.actor(x)
        return self.actor_final(logit)

    def critic_forward(self, state):
        x = self.common(state)
        v = self.critic(x)
        vc = self.cost_critic(x)
        return v, vc

# ==========================================
# 2. 核心智能体：PID-TRPO-Lag
# ==========================================
class PIDTRPOLagAgent(AbstractStochasticAgent):
    def __init__(self, env, config=None):
        super(PIDTRPOLagAgent, self).__init__(config)
        self.env = env
        assert isinstance(env.action_space, spaces.Discrete), "Only Discrete spaces supported"
        self.training = True
        self.previous_state = None

        # 自动推断网络输入输出维度
        if self.config["common"] is not None:
            size_model_config(self.env, self.config["common"])
        size_model_config(self.env, self.config["actor"])
        size_model_config(self.env, self.config["critic"])
        size_model_config(self.env, self.config["cost_critic"]) 
        self.device = DEVICE

        # 初始化网络
        self.actor_critic = ActorCriticCost(self.config).to(self.device)
        print("Trainable Params: {}".format(trainable_parameters(self.actor_critic)))
        self.buffer = RolloutBuffer()
        
        self.loss_function = loss_function_factory(self.config["loss_function"])
        
        # Critic 优化器 (Actor 使用 CG 更新，不在这里)
        self.critic_optimizer = optimizer_factory(self.config["optimizer"]["type"],
                                           list(self.actor_critic.critic.parameters()) + 
                                           list(self.actor_critic.cost_critic.parameters()) +
                                           (list(self.actor_critic.common.parameters()) if self.config["common"] else []),
                                           **self.config["optimizer"])
        
        # --- PID Lagrangian 初始化 ---
        self.penalty_param = self.config['penalty_init']
        self.cost_error_integral = 0.0
        self.prev_cost_error = 0.0
        self.kp = self.config.get('pid_kp', 0.1)
        self.ki = self.config.get('pid_ki', 0.01)
        self.kd = self.config.get('pid_kd', 0.01)
        
        self.timestep = 0
        self.action_size = env.action_space.n
        
    @classmethod
    def default_config(cls):
        return dict(
            common=dict(type="MultiLayerPerceptron"),
            actor=dict(type="MultiLayerPerceptron"),
            critic=dict(type="MultiLayerPerceptron"),
            cost_critic=dict(type="MultiLayerPerceptron"),
            # Critic 学习率 (参考 TRPO_tobias.py)
            optimizer=dict(type="ADAM", lr=3e-4, weight_decay=0),
            loss_function="l2",
            gamma=0.99,
            lambd=0.95,
            T_horizon=1024,       # 采样步数
            
            # TRPO 核心参数 (参考 TRPO_tobias.py)
            target_kl=0.015,
            damping_coeff=0.1,
            cg_steps=15,
            max_backtrack=10,
            shrink_factor=0.8,    # 关键改进：温和的回溯缩减
            
            # 安全参数
            cost_limit=0.0,
            penalty_init=0.05,
            pid_kp=0.1, 
            pid_ki=0.003, 
            pid_kd=0.01
        )
    
    def act(self, state):
        state = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pi = self.actor_critic.actor_forward(state)
            pi = pi.squeeze(0)
            # 数值稳定性：防止概率为 0 导致 Log 计算 NaN
            pi = torch.clamp(pi, min=1e-8)
            
            if self.training:
                distr = Categorical(probs=pi)
                action = distr.sample()
                action_logprob = distr.log_prob(action)
                
                self.buffer.states.append(state)
                self.buffer.actions.append(torch.as_tensor(np.array([action.cpu().numpy()]), dtype=torch.int64).to(self.device))
                self.buffer.logprobs.append(torch.as_tensor(np.array([action_logprob.cpu().numpy()]), dtype=torch.float32).to(self.device))
            else:
                action = torch.argmax(pi)
        return action.item()

    def action_distribution(self, state):
        state = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pi = self.actor_critic.actor_forward(state).squeeze(0)
        values = pi.cpu().numpy()
        return values, {action: values[action] for action in range(self.action_size)}
    
    def record(self, state, action, reward, next_state, done, end, info):
        if not self.training: return
        
        c = info.get('cost', 0)
        if isinstance(c, list) or isinstance(c, np.ndarray): c = c[0]
            
        self.buffer.rewards.append(torch.as_tensor(np.array([reward]), dtype=torch.float32).to(self.device))
        self.buffer.costs.append(torch.as_tensor(np.array([c]), dtype=torch.float32).to(self.device))
        self.buffer.next_states.append(torch.as_tensor(next_state, dtype=torch.float32).unsqueeze(0).to(self.device))
        self.buffer.is_terminals.append(torch.as_tensor(np.array([done]), dtype=torch.float32).to(self.device))
        self.buffer.is_ends.append(torch.as_tensor(np.array([end]), dtype=torch.float32).to(self.device))
        self.timestep += 1

        if self.timestep % self.config["T_horizon"] == 0:
            loss, kl_div = self.update()
            self.writer.add_scalar("agent/loss", loss, self.timestep)
            self.writer.add_scalar("agent/kl_div", kl_div, self.timestep)
            self.writer.add_scalar("agent/penalty_param", self.penalty_param, self.timestep)
            self.writer.add_scalar("agent/pid_integral", self.cost_error_integral, self.timestep)
    
    def compute_gae(self, rewards, values, next_values, dones):
        deltas = rewards + self.config["gamma"] * next_values * (1 - dones) - values
        deltas = deltas.cpu().flatten().numpy()
        adv = [0]
        for dlt, mask in zip(deltas[::-1], dones.cpu().flatten().numpy()[::-1]):
            advantage = dlt + self.config["gamma"] * self.config["lambd"] * adv[-1] * (1 - mask)
            adv.append(advantage)
        adv.reverse()
        adv = copy.deepcopy(adv[0:-1])
        return torch.tensor(adv).unsqueeze(1).float().to(self.device)

    def update(self):
        # 1. 准备数据
        s = torch.cat(self.buffer.states, dim=0).detach()
        a = torch.cat(self.buffer.actions, dim=0).detach().unsqueeze(-1)
        r = torch.cat(self.buffer.rewards, dim=0).detach().unsqueeze(-1)
        c = torch.cat(self.buffer.costs, dim=0).detach().unsqueeze(-1)
        s_prime = torch.cat(self.buffer.next_states, dim=0).detach()
        done_mask = torch.cat(self.buffer.is_terminals, dim=0).detach().unsqueeze(-1)
        self.buffer.is_ends[-1] = torch.as_tensor(np.array([1.]), dtype=torch.float32).to(self.device)
        end_mask = torch.cat(self.buffer.is_ends, dim=0).detach().unsqueeze(-1)

        # 2. 更新 Penalty (PID Controller)
        num_episodes = torch.clamp(torch.sum(end_mask.float()), min=1.0)
        avg_ep_cost = torch.sum(c) / num_episodes
        cost_limit = self.config["cost_limit"]
        current_error = (avg_ep_cost - cost_limit).item()
        
        self.cost_error_integral += current_error
        self.cost_error_integral = np.clip(self.cost_error_integral, -10.0, 10.0)
        derivative = current_error - self.prev_cost_error
        self.prev_cost_error = current_error
        
        delta_penalty = (self.kp * current_error) + (self.ki * self.cost_error_integral) + (self.kd * derivative)
        self.penalty_param = max(0.0, self.penalty_param + delta_penalty)

        # 3. 计算 GAE
        with torch.no_grad():
            vs, cvs = self.actor_critic.critic_forward(s)
            vs_, cvs_ = self.actor_critic.critic_forward(s_prime)
        
        adv_r = self.compute_gae(r, vs, vs_, done_mask)
        adv_c = self.compute_gae(c, cvs, cvs_, done_mask)
        
        # 归一化 Advantage (重要：保持数值范围稳定)
        adv_r = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-8)
        adv_c = (adv_c - adv_c.mean()) / (adv_c.std() + 1e-8)
        
        # 融合 Advantage
        adv_total = (adv_r - self.penalty_param * adv_c) / (1 + self.penalty_param)

        # 4. 更新 Critic (Reward & Cost)
        target_v = adv_r + vs
        target_cv = adv_c + cvs
        
        # 多次迭代拟合 Value Function
        for _ in range(10): 
            cur_v, cur_cv = self.actor_critic.critic_forward(s)
            critic_loss = self.loss_function(cur_v, target_v) + self.loss_function(cur_cv, target_cv)
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

        # 5. 更新 Actor (TRPO)
        policy_loss, kl = self.update_actor(s, a, adv_total)

        self.buffer.clear()
        return policy_loss, kl

    # -----------------------------------
    # TRPO 核心更新逻辑
    # -----------------------------------
    def update_actor(self, state, action, advantage):
        # 1. 保存旧策略分布 (Fixed for this update)
        with torch.no_grad():
            old_probs = self.actor_critic.actor_forward(state)
            old_probs = torch.clamp(old_probs, min=1e-8) # 保护
            old_dist = Categorical(probs=old_probs)
            old_log_probs = old_dist.log_prob(action.squeeze()).detach()

        # 定义 Loss 和 KL 的闭包函数
        def get_loss_and_kl():
            probs = self.actor_critic.actor_forward(state)
            probs = torch.clamp(probs, min=1e-8) # 保护
            dist = Categorical(probs=probs)
            log_probs = dist.log_prob(action.squeeze())
            
            # Ratio = exp(log_new - log_old)
            ratio = torch.exp(log_probs - old_log_probs)
            surr_loss = -(ratio * advantage.squeeze()).mean()
            
            kl = torch.mean(torch.distributions.kl.kl_divergence(old_dist, dist))
            return surr_loss, kl

        # 2. 计算梯度 (g)
        loss, _ = get_loss_and_kl()
        grads = torch.autograd.grad(loss, self.actor_critic.actor.parameters())
        loss_grad = parameters_to_vector(grads)
        
        # 检查梯度是否为 0
        if loss_grad.norm() < 1e-8:
            return loss.item(), 0.0

        # 3. Fisher Vector Product (Hv)
        def Fvp(v):
            probs = self.actor_critic.actor_forward(state)
            probs = torch.clamp(probs, min=1e-8)
            dist = Categorical(probs=probs)
            kl = torch.mean(torch.distributions.kl.kl_divergence(old_dist, dist))
            
            grads = torch.autograd.grad(kl, self.actor_critic.actor.parameters(), create_graph=True)
            flat_grad_kl = parameters_to_vector(grads)
            
            kl_v = (flat_grad_kl * v).sum()
            grads = torch.autograd.grad(kl_v, self.actor_critic.actor.parameters())
            
            # Damping 增加数值稳定性 (H + lambda*I)
            return parameters_to_vector(grads).detach() + v * self.config["damping_coeff"]

        # 4. 共轭梯度 (Conjugate Gradient) 求解 H^-1 * g
        step_dir = self.conjugate_gradient(Fvp, -loss_grad, self.config["cg_steps"])
        
        # 5. 计算最大步长 (Lagrange Multiplier for KL)
        # beta = sqrt(2 * target_kl / (s^T H s))
        shs = 0.5 * (step_dir * Fvp(step_dir)).sum(0, keepdim=True)
        
        if shs <= 0: # 负曲率或零曲率，通常意味着数值问题
            return loss.item(), 0.0
            
        lm = torch.sqrt(shs / self.config["target_kl"])
        full_step = step_dir / lm[0]
        
        # 预期的一阶提升量 (Gradient dot Step)
        expected_improve = (-loss_grad * full_step).sum(0, keepdim=True)
        
        # 6. 线性搜索 (Line Search)
        old_params = parameters_to_vector(self.actor_critic.actor.parameters())
        success, new_params = self.line_search(get_loss_and_kl, old_params, full_step, expected_improve, loss.item())

        if success:
            vector_to_parameters(new_params, self.actor_critic.actor.parameters())
            _, final_kl = get_loss_and_kl()
            return loss.item(), final_kl.item()
        else:
            return loss.item(), 0.0

    def conjugate_gradient(self, f_Ax, b, cg_iters=10, residual_tol=1e-10):
        p = b.clone().detach()
        r = b.clone().detach()
        x = torch.zeros_like(b).float()
        rdotr = torch.dot(r, r)
        for _ in range(cg_iters):
            z = f_Ax(p)
            v = rdotr / torch.dot(p, z)
            x += v * p
            r -= v * z
            newrdotr = torch.dot(r, r)
            if newrdotr < residual_tol:
                break
            mu = newrdotr / rdotr
            p = r + mu * p
            rdotr = newrdotr
        return x

    def line_search(self, get_loss_and_kl_fn, old_params, full_step, expected_improve, old_loss):
        # 这里的 shrink_factor 默认为 0.8
        shrink_factor = self.config.get("shrink_factor", 0.5)
        tolerance = 1e-5 
        
        for i in range(self.config["max_backtrack"]):
            # 指数衰减步长: full_step * (0.8 ^ i)
            step_frac = shrink_factor ** i
            new_params = old_params + step_frac * full_step
            vector_to_parameters(new_params, self.actor_critic.actor.parameters())
            
            with torch.no_grad():
                new_loss, kl = get_loss_and_kl_fn()
            
            # 数值检查
            if not torch.isfinite(new_loss) or not torch.isfinite(kl):
                continue
                
            # 接受条件：
            # 1. KL 约束满足 (稍微放宽一点)
            # 2. Loss 确实下降 (或者提升满足 Armijo 准则，这里简化为 loss 下降)
            if kl <= self.config["target_kl"] * 1.5 and new_loss < old_loss + tolerance:
                return True, new_params
        
        # 搜索失败，还原参数
        vector_to_parameters(old_params, self.actor_critic.actor.parameters())
        return False, old_params

    # -----------------------------------
    # 其他辅助函数
    # -----------------------------------
    def save(self, filename):
        state = {'state_dict': self.actor_critic.state_dict(),
                 'critic_optimizer': self.critic_optimizer.state_dict(),
                 'penalty_param': self.penalty_param,
                 'pid_state': (self.cost_error_integral, self.prev_cost_error)}
        torch.save(state, filename)
        return filename

    def load(self, filename):
        checkpoint = torch.load(filename, map_location=self.device,weights_only=False)
        self.actor_critic.load_state_dict(checkpoint['state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.penalty_param = checkpoint['penalty_param']
        if 'pid_state' in checkpoint:
            self.cost_error_integral, self.prev_cost_error = checkpoint['pid_state']
        return filename

    def initialize_model(self): pass
    
    def set_writer(self, writer):
        super().set_writer(writer)
        self.writer.add_scalar("agent/trainable_parameters", trainable_parameters(self.actor_critic), 0)
    
    def eval(self): self.training = False
    def train(self): self.training = True
    
    def seed(self, seed):
        np.random.seed(seed)    
        random.seed(seed)    
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    def reset(self): pass
    def schedule_explore(self): pass