import matplotlib.pyplot as plt      # 用于绘制图表
import pandas as pd                  # 用于读取和处理 CSV 数据
import numpy as np                   # 用于数值计算
import matplotlib.ticker as ticker   # 用于自定义坐标轴刻度的格式
import os                            # 用于处理文件和目录路径

# ==========================================
# 1. 数据配置部分
# ==========================================

# files_map_length_adaptive 字典：存储不同算法对应的 CSV 文件路径
files_map_length_adaptive = {
    "HySP-MPC (Ours)": "C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/eposide_length/HySP-MPC_episode_length.csv",
    "KANSP (Ours)": "C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/eposide_length/KANSP_episode_length.csv",
    "SP-Adaptive (Ours)": "C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/eposide_length/SP_Adaptive_episode_length.csv",
    "KANSP-Adaptive (Ours)": "C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/eposide_length/KANSP-Adaptive_episode_length.csv",
    "SPOM-PER": "C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/eposide_length/SPOM-PER_episode_length.csv"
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

try:
    # 尝试读取其中一个文件来判断数据量，从而自适应选择滑动平均的窗口大小
    check_path = files_map_length_adaptive["SP-Adaptive (Ours)"]
    df_check = pd.read_csv(check_path)
    length = len(df_check)
    print(f"File length: {length}")
    
    # 根据数据量选择窗口大小
    WINDOW = 150 if length > 500 else 10
    print(f"Using Window: {WINDOW}")
except Exception as e:
    print(f"Error checking file: {e}")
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
    file_path = files_map_length_adaptive[name]
    try:
        df = pd.read_csv(file_path)
        
        # --- 数据清洗 ---
        if 'Value' in df.columns:
            df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
            df = df.dropna(subset=['Value'])
        
        # 按照 Step 排序
        df = df.sort_values('Step')
        
        x = df['Step']
        y = df['Value']
        
        # 计算滑动平均线和平滑标准差
        y_smooth = y.rolling(window=WINDOW, min_periods=1).mean()
        y_std = y.rolling(window=WINDOW, min_periods=1).std().fillna(0)
        
        color = colors.get(name, 'black')
        
        # --- 取消加粗效果 ---
        # 所有线条统一使用相同的宽度 (1.5)
        linewidth = 1.5 
        
        # 保留 zorder 设定，依然将我们自己的重点算法放在最顶层，防止被其他线条遮挡
        zorder = 10 if name == "SP-Adaptive (Ours)" else 2
        
        # 绘制阴影带
        plt.fill_between(x, y_smooth - y_std, y_smooth + y_std, color=color, alpha=0.1, zorder=zorder-1)
        # 绘制主折线
        plt.plot(x, y_smooth, label=name, color=color, linewidth=linewidth, zorder=zorder)
        
    except Exception as e:
        print(f"Skipping {name} due to error: {e}")

# ==========================================
# 5. 坐标轴与图例格式化
# ==========================================

# 确保所有字体标题均未加粗 (无 weight='bold' 属性)
plt.title("Roundabout", fontsize=20, pad=15)
plt.ylabel("Episode Length", fontsize=16) 
plt.xlabel("Step", fontsize=16)

# 自定义 X轴格式化函数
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

# 图例移出图表外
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

# 自动创建 picture 文件夹（如果不存在）
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 修改了保存文件名，去除了 "thick" 后缀
output_filename = os.path.join(output_dir, 'roundabout_length.png')

plt.savefig(output_filename, bbox_inches='tight', dpi=300)
print(f"File saved: {output_filename}")