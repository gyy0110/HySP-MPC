import matplotlib.pyplot as plt      # 用于绘制图表
import pandas as pd                  # 用于读取和处理 CSV 数据
import numpy as np                   # 用于数值计算
import matplotlib.ticker as ticker   # 用于自定义坐标轴刻度的格式
import os                            # 用于处理文件和目录路径

# ==========================================
# 1. 数据配置部分
# ==========================================

# files_map_reward_adaptive 字典：存储不同算法对应的 CSV 文件路径
# 已将所有反斜杠(\)替换为正斜杠(/)，防止转义字符报错
files_map_reward_adaptive = {
    "HySP-MPC (Ours)": "C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/episode_reward/HySP-MPC_episode_reward.csv",
    "KANSP (Ours)": "C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/episode_reward/KANSP_episode_reward.csv",
    "SP-Adaptive (Ours)": "C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/episode_reward/SP_Adaptive_episode_reward.csv",
    "KANSP-Adaptive (Ours)": "C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/episode_reward/KANSP-Adaptive_episode_reward.csv",
    "SPOM-PER": r"C:\Users\Gyy\Desktop\郭玉勇-基于强化学习的自动驾驶安全控制\郭玉勇-基于强化学习的自动驾驶安全控制\论文\实验数据\episode_reward\SPOM-PER_episode_reward.csv"
}

# order_adaptive 列表：定义图例和绘制线条的顺序
order_adaptive = [
    "HySP-MPC (Ours)",
    "KANSP (Ours)",
    "SP-Adaptive (Ours)",
    "KANSP-Adaptive (Ours)",
    "SPOM-PER"
]

# colors 字典：为每种算法指定固定的十六进制颜色代码
colors = {
    "HySP-MPC (Ours)": "#FF0000",   # 亮红色
    "KANSP (Ours)": "#FF8C00",      # 深橙色
    "SP-Adaptive (Ours)": "#FF1493",# 深粉色
    "KANSP-Adaptive (Ours)": "#7D8282" ,   # 灰色
    "SPOM-PER": "#2ca02c"          # 绿色
}

# ==========================================
# 2. 自适应窗口计算
# ==========================================

# 尝试读取其中一个文件来判断数据量，从而自适应选择滑动平均的窗口大小
try:
    # 修复了这里的 Bug：使用完整路径读取，而不是相对路径
    check_path = files_map_reward_adaptive["HySP-MPC (Ours)"]
    df_check = pd.read_csv(check_path)
    length = len(df_check)
    print(f"File length: {length}")
    
    # 如果数据量较小(<500)，使用小窗口(10)；数据量大则使用大窗口(150)让曲线更平滑
    WINDOW = 100
    print(f"Using Window: {WINDOW}")
except Exception as e:
    # 如果读取失败，打印错误信息并使用默认后备窗口大小
    print(f"Error checking file length: {e}")
    WINDOW = 50 

# ==========================================
# 3. 画布初始化设置
# ==========================================

plt.figure(figsize=(11, 6), dpi=150)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

# ==========================================
# 4. 数据读取与曲线绘制
# ==========================================

for name in order_adaptive:
    file_path = files_map_reward_adaptive[name]
    try:
        df = pd.read_csv(file_path)
        
        # --- 数据清洗 ---
        if 'Value' in df.columns:
            df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
            df = df.dropna(subset=['Value'])
        
        df = df.sort_values('Step')
        
        x = df['Step']
        y = df['Value']
        
        # 计算滑动平均线和平滑标准差(用于阴影)
        y_smooth = y.rolling(window=WINDOW, min_periods=1).mean()
        y_std = y.rolling(window=WINDOW, min_periods=1).std().fillna(0)
        
        color = colors.get(name, 'black')
        
        # 特殊强调 "SP-Adaptive (Ours)" 算法 
            # 特殊强调 "HySP-MPC (Ours)" 算法：加粗线条并置于最顶层 (zorder越大越靠上)
        linewidth = 2.5 if name == "HySP-MPC (Ours)" else 1.5
        zorder = 10 if name == "HySP-MPC (Ours)" else 2
        
        # 绘制阴影带
        plt.fill_between(x, y_smooth - y_std, y_smooth + y_std, color=color, alpha=0.1, zorder=zorder-1)
        # 绘制主折线
        plt.plot(x, y_smooth, label=name, color=color, linewidth=linewidth, zorder=zorder)
        
    except Exception as e:
        print(f"Skipping {name} due to error: {e}")

# ==========================================
# 5. 坐标轴与图例格式化
# ==========================================

plt.title("Roundabout", fontsize=20, pad=15)
plt.ylabel("Episode Reward", fontsize=16) 
plt.xlabel("Step", fontsize=16)

# 自定义 X轴格式化函数：如 1000 转为 1k
def human_format(num, pos):
    magnitude = 0
    while abs(num) >= 1000:
        magnitude += 1
        num /= 1000.0
    return '%.0f%s' % (num, ['', 'k', 'M', 'G', 'T', 'P'][magnitude])

ax = plt.gca()
ax.xaxis.set_major_formatter(ticker.FuncFormatter(human_format))
ax.tick_params(axis='both', which='major', labelsize=14)
plt.grid(True, linestyle='--', alpha=0.3)

# 将图例移出图表外
handles, labels = ax.get_legend_handles_labels()
plt.legend(handles, labels, fontsize=12, loc='upper left', bbox_to_anchor=(1.02, 1), 
           frameon=True, framealpha=0.9, edgecolor='gray', borderaxespad=0.)

plt.xlim(left=0)
plt.tight_layout()

# ==========================================
# 6. 图片保存逻辑
# ==========================================

# 定义目标文件夹路径 
output_dir = "C:/Users/Gyy/Desktop/Safety-PP-main/picture"

# 如果 picture 文件夹不存在，则自动创建
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 拼接完整的文件保存路径
output_filename = os.path.join(output_dir, 'roundabout_reward.png')

# 保存图片：bbox_inches='tight' 防止图例裁切，dpi=300 保证清晰度
plt.savefig(output_filename, bbox_inches='tight', dpi=300)
print(f"File saved: {output_filename}")