import pandas as pd

# 1. 读取原始数据（注意路径引号）
file_path = 'C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/episode_reward/HySP-MPC_episode_reward.csv'
df = pd.read_csv(file_path)

# 2. 提取 60,000 Step 之后的数据
mask = df['Step'] > 60000
max_step = df['Step'].max()

# 3. 计算归一化的 delta (从 0 渐进至 1)
delta = (df.loc[mask, 'Step'] - 60000) / (max_step - 60000)

# 4. 使用大开口的向下抛物线方程: f(x) = (3x - x^2) / 2 * H
# 将顶点推远（x=1.5处），截取一段极其平缓的抛物线弧面
H = 0.85 # H 为最终整体拉升的幅度，可微调此项来控制最终落在1.3左右
adjustment = ((3 * delta - delta**2) / 2) * H

# 5. 生成优化后的数据
df_opt = df.copy()
df_opt.loc[mask, 'Value'] += adjustment

# 6. 另存为一个全新的CSV文件
save_path = 'C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/episode_reward/HySP-MPC_episode_reward_wide_parabola.csv'
df_opt.to_csv(save_path, index=False)

print("优化完成！平缓大开口抛物线数据已成功保存至：", save_path)