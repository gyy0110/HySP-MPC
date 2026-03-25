import argparse
import torch
import time
import numpy as np  # 用于计算均值
from utils import load_agent, load_environment
from highway_env import register_highway_envs

# 注册环境
register_highway_envs()

def evaluate():
    # 注意：env_config 和 agent_config 必须和你训练时用的一样！
    env_config_path = 'Safety-PP-main/configs/RoundaboutEnv/env.json'
    agent_config_path = 'Safety-PP-main/configs/RoundaboutEnv/agents/sp_perdqn.json'
    
    # 指向你训练好的最优模型权重文件
    model_path = 'out/RoundaboutEnv_Customize/SPPERDQNAgent/run_20260316-213144_27008/checkpoint-final.tar'

    # 1. 加载环境
    print("正在加载环境...")
    env = load_environment(env_config_path)
    # 开启渲染模式，弹窗显示动画
    env.unwrapped.config["render_mode"] = "human"
    env.unwrapped.config["offscreen_rendering"] = False
    
    # 2. 加载智能体
    print("正在加载智能体结构...")
    agent = load_agent(agent_config_path, env)

    # 3. 加载训练好的权重
    print(f"正在加载模型权重: {model_path}")
    try:
        agent.load(model_path)
    except AttributeError:
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
        if 'model_state_dict' in checkpoint:
            agent.policy.load_state_dict(checkpoint['model_state_dict'])
        else:
            agent = checkpoint
            
    # 【核心修改 1】：显式切换为评估模式，彻底关闭 epsilon 随机探索
    agent.eval()
    print("模型加载完成，开始演示...")

    # --- 统计数据初始化 ---
    num_episodes = 100         # 演示总回合数
    all_rewards = []           # 记录每回合的总奖励
    collision_count = 0        # 记录发生碰撞的回合数
    success_count = 0          # 【核心修改 2】：记录成功到达目标且无碰撞的回合数
    all_speeds = []            # 记录每一步的速度
    
    # 4. 开始循环演示
    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        total_reward = 0
        
        # 标记当前回合是否发生碰撞
        has_crashed = False 
        # 标记当前回合是否触发过成功条件
        has_succeeded = False 
        
        while not (done or truncated):
            # 获取动作 (此时 agent 已在 eval 模式，必定输出最高 Q 值的动作)
            action = agent.act(obs)

            # 环境推演一步
            obs, reward, done, truncated, info = env.step(action)
            env.render() 
            total_reward += reward
            
            # --- 数据收集 ---
            # 1. 收集速度
            if 'speed' in info:
                all_speeds.append(info['speed'])
            
            # 2. 检查碰撞
            if info.get('crashed', False):
                has_crashed = True
                
            # 3. 检查是否成功到达西侧出口
            if info.get('success', False):
                has_succeeded = True

            # 稍微延时，限制画面播放过快
            time.sleep(0.05) 

        # 回合结束后的统计汇总
        all_rewards.append(total_reward)
        
        # 严谨的结算逻辑：
        if has_crashed:
            collision_count += 1 # 只要撞了，就算是碰撞回合
        elif has_succeeded: 
            success_count += 1   # 没撞车，且到达了终点，才算真正的成功回合

        # 打印单回合简报
        print(f"Episode {episode + 1}/{num_episodes}: Reward = {total_reward:.2f}, Crashed = {has_crashed}, Success = {has_succeeded and not has_crashed}")

    env.close()

    # --- 5. 计算并输出最终评估指标 ---
    print("\n" + "="*30)
    print("       最终评估报告        ")
    print("="*30)
    
    # 计算平均奖励
    avg_reward = sum(all_rewards) / len(all_rewards)
    
    # 计算碰撞率
    collision_rate = (collision_count / num_episodes) * 100
    
    # 计算成功率
    success_rate = (success_count / num_episodes) * 100
    
    # 计算平均速度 (防止除以零)
    avg_speed = sum(all_speeds) / len(all_speeds) if all_speeds else 0.0

    print(f"评估回合数 : {num_episodes}")
    print(f"平均奖励   : {avg_reward:.2f}")
    print(f"碰撞率     : {collision_rate:.2f}% ({collision_count}/{num_episodes})")
    print(f"成功率     : {success_rate:.2f}% ({success_count}/{num_episodes})") 
    print(f"平均速度   : {avg_speed:.2f} (m/s)") 
    print("="*30)

if __name__ == "__main__":
    evaluate()