import time
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from utils import load_agent, load_environment
from highway_env import register_highway_envs

# 注册环境
register_highway_envs()

# ================= 配置区域 =================
ENV_CONFIG = 'Safety-PP-main/configs/RoundaboutEnv/env.json'
AGENT_CONFIG = 'Safety-PP-main/configs/RoundaboutEnv/agents/sp_perdqn.json'
# 请确保这里指向你训练出的 best 模型 (或者 final)
MODEL_PATH = 'out/RoundaboutEnv/SPPERDQNAgent/run_20251126-170441_29508/checkpoint-final.tar'

# 动作映射表 (Highway-env Roundabout 默认动作)
ACTIONS = {
    0: "LANE_LEFT",
    1: "IDLE",
    2: "LANE_RIGHT",
    3: "FASTER",
    4: "SLOWER"
}
# ===========================================

# 注册环境
register_highway_envs()

def get_risk_estimation(agent, obs):
    """
    【核心论文逻辑】基于风险可达性 (Risk Reachability) 的估计
    从神经网络中提取 phi 值，代表采取该动作后的潜在碰撞概率。
    """
    # 1. 增加 Batch 维度并转为 Tensor
    obs_tensor = torch.tensor(np.array([obs]), dtype=torch.float).to(agent.device)
    
    # 2. 前向传播计算风险值 (vp_forward)
    with torch.no_grad():
        # 在 SPOM 算法中，vp_forward 输出的通常直接是 Cost 或 风险概率(Phi)
        phi_values = agent.value_net.vp_forward(obs_tensor)
    
    # 3. 转换为 Numpy 数组
    # 修正：直接使用 phi_values 作为风险值 (Risk)
    # 此时：0.0 表示非常安全，1.0 表示肯定碰撞
    risk_scores = phi_values.cpu().numpy()[0]
    
    # 截断修正，确保数值在 [0, 1] 范围内
    risk_scores = np.clip(risk_scores, 0.0, 1.0)
    
    return risk_scores

def visualize_interpretation():
    # 1. 初始化环境
    print("-" * 30)
    print("正在初始化环境...")
    env = load_environment(ENV_CONFIG)
    
    # 强制开启渲染窗口
    try:
        env.unwrapped.config["render_mode"] = "human"
    except:
        pass
    env.unwrapped.config["offscreen_rendering"] = False
    
    # 2. 初始化智能体
    print("正在加载智能体...")
    agent = load_agent(AGENT_CONFIG, env)
    
    # 3. 加载训练好的权重
    print(f"正在加载模型权重: {MODEL_PATH}")
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
        # 兼容不同的保存格式
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            agent.value_net.load_state_dict(checkpoint['state_dict'])
        elif isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            agent.value_net.load_state_dict(checkpoint['model_state_dict'])
        else:
            if hasattr(agent, 'load'):
                agent.load(MODEL_PATH)
        print("✅ 模型加载成功！")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 4. 切换到评估模式 (关闭 Dropout 等，关闭随机探索)
    agent.value_net.eval()
    if hasattr(agent, 'eval'):
        agent.eval()

    # 5. 初始化 Matplotlib 可视化面板
    plt.ion() # 开启交互模式
    fig = plt.figure(figsize=(14, 7))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.2]) # 右侧图表稍微宽一点
    
    # 左侧：文字说明区 (代替 Pygame 窗口占位，实际看屏幕上的 Pygame 窗口)
    ax_text = plt.subplot(gs[0])
    ax_text.axis('off')
    
    # 右侧：风险热力图 (柱状图)
    ax_bar = plt.subplot(gs[1])
    action_labels = list(ACTIONS.values())
    x_pos = np.arange(len(action_labels))
    bars = ax_bar.bar(x_pos, [0]*5, align='center', alpha=0.7, capsize=10)
    
    # 设置图表样式
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(action_labels)
    ax_bar.set_ylim(0, 1.05)
    ax_bar.set_ylabel("Predicted Risk Probability ($\phi(s,a)$)", fontsize=12)
    ax_bar.set_title("Risk Reachability Estimation (Interpretable AI)", fontsize=14, fontweight='bold')
    
    # 添加一条 0.5 的警戒线
    ax_bar.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)

    print("🚀 开始演示...请观察新弹出的图表窗口")

    # 循环演示 5 个回合
    for episode in range(100): 
        obs, info = env.reset()
        done = False
        truncated = False
        step = 0
        
        while not (done or truncated):
            # A. 智能体决策 (移除 evaluation 参数)
            action = agent.act(obs)
            
            # B. 获取可解释性数据：风险预估
            risks = get_risk_estimation(agent, obs)
            
            # C. 环境步进
            next_obs, reward, done, truncated, info = env.step(action)
            env.render()
            
            # D. 更新可视化图表
            # 1. 更新柱子高度和颜色
            for i, (rect, h) in enumerate(zip(bars, risks)):
                rect.set_height(h)
                
                # 颜色逻辑：RdYlGn_r (Reversed) -> 0是绿(安全), 1是红(危险)
                rect.set_color(plt.cm.RdYlGn_r(1 - h)) 
                
                # 高亮当前选中的动作
                if i == action:
                    rect.set_edgecolor('black')
                    rect.set_linewidth(3)
                    rect.set_alpha(1.0)
                else:
                    rect.set_edgecolor('none')
                    rect.set_alpha(0.6)

            # 2. 更新左侧文字分析
            ax_text.clear()
            ax_text.axis('off')
            
            chosen_action_str = ACTIONS.get(action, f"Action {action}")
            current_risk = risks[action]
            
            # 构建解释性文本 (适合毕设展示)
            analysis_text = (
                f"Episode: {episode+1} | Step: {step}\n"
                f"--------------------------------\n"
                f"Decision:  [{chosen_action_str}]\n"
                f"Risk Value: {current_risk:.3f}\n\n"
                f"Risk Reachability Analysis:\n"
            )
            
            if current_risk < 0.2:
                analysis_text += (
                    "● Environment is SAFE.\n"
                    "● Agent prioritizes efficiency (Reward).\n"
                )
                status_color = "green"
            elif current_risk < 0.6:
                analysis_text += (
                    "● Moderate risk detected.\n"
                    "● Agent is navigating carefully.\n"
                )
                status_color = "orange"
            else:
                analysis_text += (
                    "● ⚠️ HIGH COLLISION RISK!\n"
                    "● Safety Policy Activated.\n"
                    "● Agent is trying to avoid near-miss.\n"
                )
                status_color = "red"
            
            ax_text.text(0.05, 0.5, analysis_text, fontsize=14, va='center', family='monospace', color='black')
            ax_text.text(0.05, 0.2, f"Status: {status_color.upper()}", fontsize=16, fontweight='bold', color=status_color)
            
            # 刷新图表
            plt.pause(0.001) 
            
            obs = next_obs
            step += 1
            
            # 如果演示太快看不清，可以取消下面的注释
            time.sleep(0.05)

    print("演示结束。")
    plt.ioff()
    plt.show() # 保持窗口不关闭
    env.close()

if __name__ == "__main__":
    visualize_interpretation()