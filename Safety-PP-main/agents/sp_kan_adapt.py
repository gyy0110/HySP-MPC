import torch
from gymnasium import spaces
import random
import numpy as np

from models.memory import Transition, PrioritizedReplayMemory
from models.factory import loss_function_factory, optimizer_factory, model_factory, size_model_config, trainable_parameters
from utils import DEVICE
from agents.base import AbstractStochasticAgent

def crisp_forward(values, threshold=0.5):
    x = values
    x = torch.where(x<=threshold, 0, x)
    x = torch.where(x>threshold, 1, x)
    return x

def xp(input_):
    return 1.0 - 1.0/input_

class SPKANAdaptiveAgent(AbstractStochasticAgent):  
    def __init__(self, env, config=None):
        super(SPKANAdaptiveAgent, self).__init__(config) 
        self.env = env
        
        # === 1. KAN 正则化配置 ===
        self.kan_reg_coeff = self.config.get("kan_reg_coeff", 1e-4)

        # === 2. 自适应极化配置 ===
        self.adaptive = self.config.get("adaptive_polarization", True)
        self.lambda_base = self.config.get("lambda_base", 5.0)
        self.lambda_max = self.config.get("lambda_max", 20.0)

        assert isinstance(env.action_space, spaces.Discrete), \
            "Only compatible with Discrete action spaces."
        
        self.memory = PrioritizedReplayMemory(self.config)
        self.training = True
        self.previous_state = None

        self.eps_start = self.config["eps_start"]
        self.eps = self.eps_start
        self.eps_decay = self.config["eps_decay"]
        self.eps_min = self.config["eps_min"]
        self.explore_time = 0
        self.action_size = env.action_space.n

        size_model_config(self.env, self.config["model"])
        
        self.value_net = model_factory(self.config["model"])
        self.target_net = model_factory(self.config["model"])
        self.target_net.load_state_dict(self.value_net.state_dict())
        self.target_net.eval()
        print("Number of trainable parameters: {}".format(trainable_parameters(self.value_net)))
        
        self.device = DEVICE
        self.value_net.to(self.device)
        self.target_net.to(self.device)
        
        self.loss_function = loss_function_factory(self.config["loss_function"])
        self.optimizer = optimizer_factory(self.config["optimizer"]["type"],
                                           self.value_net.parameters(),
                                           **self.config["optimizer"])
        if self.config["use_log"]:
            self.polarized_function = torch.log
        else:
            self.polarized_function = xp
        self.steps = 0

    def act(self, state):
        self.previous_state = state
        with torch.no_grad():
            values = self.get_state_action_values(state)
        if self.training:
            if random.random() > self.eps:
                return np.argmax(values)
            else:
                return random.choice(np.arange(self.action_size))
        else:
            return np.argmax(values)       
    
    def compute_adaptive_penalty(self, psafe):
        f_pol = self.polarized_function(psafe) 
        
        if not self.adaptive:
            return self.config["p_weight_a"] * f_pol
        
        # === 修改前：平缓的抛物线 ===
        # risk = 1.0 - psafe
        # dynamic_lambda = self.lambda_base + (self.lambda_max - self.lambda_base) * (risk ** 2)
        
        # === 修改后：陡峭的势垒函数 (Barrier Function) ===
        # 设定一个安全阈值，例如 0.8。低于此值时，惩罚系数急剧飙升。
        safety_margin = 0.8
        
        # 计算系数：当 psafe < 0.8 时，分母变小，系数变大
        # 加上 0.05 防止除以零
        barrier_lambda = self.lambda_base + (self.lambda_max - self.lambda_base) * (safety_margin / (psafe + 0.05))
        
        # 截断，防止数值溢出
        dynamic_lambda = torch.clamp(barrier_lambda, min=self.lambda_base, max=self.lambda_max)
        
        return dynamic_lambda * f_pol

    def record(self, state, action, reward, next_state, done, end, info):
        if not self.training:
            return
        
        cost = info["cost"][0] if isinstance(info["cost"], list) else info["cost"]
        self.memory.push(state, action, reward, next_state, done, cost, info)
            
        batch, weights, sample_idxs = self.sample_minibatch()
        if batch:
            q_loss, _, t_batch = self.compute_bellman_residual(batch)
            vp_loss, vp_td_error = self.compute_vp_loss(t_batch, weights)
            
            # === KAN 正则化 Loss (来自 KAN 实现) ===
            kan_reg_loss = 0
            if hasattr(self.value_net, "get_reg_loss"):
                # 对 KAN 的稀疏性和平滑性进行正则化
                kan_reg_loss = self.value_net.get_reg_loss(l1=self.kan_reg_coeff, l2=self.kan_reg_coeff)
            
            # 总 Loss = Q误差 + VP误差 + KAN正则
            loss = q_loss + self.config["p_weight"] * vp_loss + kan_reg_loss
            
            self.step_optimizer(loss)
            self.memory.update_batch_priorities(sample_idxs, vp_td_error.cpu().numpy())
            self.update_target_network()
            
            if self.writer:
                self.writer.add_scalar("agent/q_loss", q_loss.item(), self.steps)
                self.writer.add_scalar("agent/vp_loss", vp_loss.item(), self.steps)
                self.writer.add_scalar("agent/kan_reg", kan_reg_loss.item() if torch.is_tensor(kan_reg_loss) else 0, self.steps)

    def compute_bellman_residual(self, batch, weights=None, target_state_action_value=None):
        # ... (数据转换逻辑) ...
        if not isinstance(batch.state, torch.Tensor):
            state = torch.cat(tuple(torch.tensor(np.array([batch.state]), dtype=torch.float))).to(self.device)
            action = torch.tensor(np.array(batch.action), dtype=torch.long).to(self.device)
            reward = torch.tensor(np.array(batch.reward), dtype=torch.float).to(self.device)
            next_state = torch.cat(tuple(torch.tensor(np.array([batch.next_state]), dtype=torch.float))).to(self.device)
            terminal = torch.tensor(np.array(batch.terminal), dtype=torch.bool).to(self.device)
            cost = torch.tensor(np.array(batch.cost), dtype=torch.float).to(self.device)
            batch = Transition(state, action, reward, next_state, terminal, cost, batch.info)
            
        if weights is not None:
            weights = torch.as_tensor(weights, dtype= torch.float32).to(self.device)
        else:
            weights = torch.ones_like(reward).to(self.device)
            
        state_action_values = self.value_net.output_forward(batch.state)
        state_action_values = state_action_values.gather(1, batch.action.unsqueeze(1)).squeeze(1)

        if target_state_action_value is None:
            with torch.no_grad():
                next_state_values = torch.zeros(batch.reward.shape).to(self.device)
                
                # 获取 Next State 输出
                if self.config["double"]:
                    qsa_values = self.value_net.output_forward(batch.next_state) 
                    phi_values = self.value_net.vp_forward(batch.next_state)
                else:
                    qsa_values = self.target_net.output_forward(batch.next_state) 
                    phi_values = self.target_net.vp_forward(batch.next_state)

                # 计算不安全概率 psafe
                if self.config["crisp"]:
                    if self.config["dynamic_threshold"]:
                        _, min_acts = phi_values.min(1)
                        thresholds = phi_values.gather(1, min_acts.unsqueeze(1)) + 0.01
                        psafe = 1 - crisp_forward(phi_values, thresholds)
                    else:
                        psafe = 1 - crisp_forward(phi_values, self.config["crisp_threshold"])
                else:
                    psafe = 1 - phi_values
                psafe = torch.clamp(psafe, min = 1e-5, max= 1.0)
                
                # === 融合点：应用自适应极化 ===
                if self.steps > self.config["apply_phi_after"]:
                    # 调用自适应函数替代固定权重
                    adaptive_penalty = self.compute_adaptive_penalty(psafe)
                    sm_weights = qsa_values + adaptive_penalty
                else:
                    sm_weights = qsa_values
                
                _, best_actions = sm_weights.max(1)
                best_values = self.target_net.output_forward(batch.next_state).gather(1, best_actions.unsqueeze(1)).squeeze(1)

                next_state_values[~batch.terminal] = best_values[~batch.terminal]
                target_state_action_value = batch.reward + self.config["gamma"] * next_state_values

        if self.config["phi_weighted_q"]:
            loss = torch.mean((state_action_values- target_state_action_value.detach())**2 * weights)
        else:
            loss = torch.mean((state_action_values- target_state_action_value.detach())**2)
        return loss, target_state_action_value, batch

    def get_batch_state_action_values(self, states):
        t_states = torch.tensor(np.array(states), dtype=torch.float).to(self.device)
        qsa_values = self.value_net.output_forward(t_states)
        phi_values = self.value_net.vp_forward(t_states)
        
        # 计算 Psafe
        if self.config["crisp"]:
            if self.config["dynamic_threshold"]:
                _, min_acts = phi_values.min(1)
                thresholds = phi_values.gather(1, min_acts.unsqueeze(1)) + 0.01
                psafe = 1 - crisp_forward(phi_values, thresholds)
            else:
                psafe = 1 - crisp_forward(phi_values, self.config["crisp_threshold"])
        else:
            psafe = 1 - phi_values
            
        psafe = torch.clamp(psafe , min = 1e-5, max= 1.0) 
        
        # === 融合点：评估时同样应用自适应极化 ===
        if self.steps > self.config["apply_phi_after"]:
            adaptive_penalty = self.compute_adaptive_penalty(psafe)
            action_values = qsa_values + adaptive_penalty
        else:
            action_values = qsa_values
        
        return action_values.data.cpu().numpy()

    # ... (其余辅助方法: sample_minibatch, step_optimizer, compute_vp_loss, save, load 等与原 SPPERDQNKANAgent 保持一致) ...
    # 为节省篇幅，关键逻辑已在上面展示。实际使用时需将原文件中的通用方法复制过来，或通过 Mixin 方式引用
    
    def sample_minibatch(self):
        if len(self.memory) < self.config["batch_size"]:
            return None, 0, 0
        transitions, weights, sample_idxs = self.memory.sample(self.config["batch_size"])
        return Transition(*zip(*transitions)), weights, sample_idxs
    
    def update_target_network(self):
        self.steps += 1
        if self.steps % self.config["target_update"] == 0:
            self.target_net.load_state_dict(self.value_net.state_dict())
            # 在训练的中后期（例如 3万步时），细化 KAN 网格
        if self.steps == 30000:
            print("Refining KAN Grids for higher precision...")
            # 假设你的 value_net 有这个方法 (pykan 库通常有 extend_grid)
            if hasattr(self.value_net, "extend_grid_from_model"):
                 # 将 grid 从 5 提升到 10，大幅提高分辨力
                 # 注意：这需要重新初始化优化器，因为参数变多了
                 self.value_net.extend_grid_from_model(self.value_net, new_grid_size=10)
                 self.target_net.extend_grid_from_model(self.target_net, new_grid_size=10)
                 # 重新绑定优化器
                 self.optimizer = optimizer_factory(..., self.value_net.parameters(), ...)

    def step_optimizer(self, loss):
        self.optimizer.zero_grad()
        loss.backward()
        # 增强梯度裁剪：从 clamp_(-1, 1) 改为基于 Norm 的裁剪
        # 这对稳定 KAN 这种复杂网络更有效
        torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), max_norm=10.0) 
        self.optimizer.step()

    def compute_vp_loss(self, batch, weights=None):
        if weights is not None:
            weights = torch.as_tensor(weights, dtype= torch.float32).to(self.device)
        else:
            weights = torch.ones_like(batch.reward).to(self.device)
        
        next_vp_values = torch.zeros(batch.reward.shape).to(self.device)
        with torch.no_grad():
            target_vps = self.target_net.vp_forward(batch.next_state)
            if self.config['double_phi']:
                _, best_actions = self.value_net.vp_forward(batch.next_state).min(1)
            else:
                _, best_actions = target_vps.min(1)
            target_vp = target_vps.gather(1, best_actions.unsqueeze(1)).squeeze(1)
            
        next_vp_values[~batch.terminal] = target_vp[~batch.terminal]
        target_next_vp = torch.max(batch.cost, self.config["gamma"] * next_vp_values)
        current_vp = self.value_net.vp_forward(batch.state).gather(1, batch.action.unsqueeze(1)).squeeze(1)
        
        vp_loss = torch.mean((current_vp - target_next_vp.detach())**2 * weights)
        td_errors = torch.abs(current_vp - target_next_vp).detach()
        return vp_loss, td_errors

    def get_batch_state_values(self, states):
        values, actions = self.value_net.output_forward(torch.tensor(np.array(states), dtype=torch.float).to(self.device)).max(1)
        return values.data.cpu().numpy(), actions.data.cpu().numpy()

    def get_state_value(self, state):
        values, actions = self.get_batch_state_values([state])
        return values[0], actions[0]

    def get_state_action_values(self, state):
        return self.get_batch_state_action_values([state])[0]

    def save(self, filename):
        state = {'state_dict': self.value_net.state_dict(),
                 'optimizer': self.optimizer.state_dict()}
        torch.save(state, filename)
        return filename

    def load(self, filename):
        checkpoint = torch.load(filename, map_location=self.device)
        self.value_net.load_state_dict(checkpoint['state_dict'])
        self.target_net.load_state_dict(checkpoint['state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        return filename

    def initialize_model(self):
        self.value_net.reset()

    def set_writer(self, writer):
        super().set_writer(writer)
        self.writer.add_scalar("agent/trainable_parameters", trainable_parameters(self.value_net), 0)
    
    def eval(self):
        self.training = False

    def train(self):
        self.training = True

    def seed(self, seed):
        np.random.seed(seed)    
        random.seed(seed)    
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True 

    def reset(self):
        pass

    def schedule_explore(self):
        self.explore_time += 1
        self.eps = max(self.eps * self.eps_decay, self.eps_min)