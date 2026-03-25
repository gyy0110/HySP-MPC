import matplotlib.pyplot as plt      # 用于绘制图表
import pandas as pd                  # 用于读取和处理 CSV 数据
import numpy as np                   # 用于数值计算
import matplotlib.ticker as ticker   # 用于自定义坐标轴刻度的格式
import os                            # 用于处理文件和目录路径

# ==========================================
# 1. 数据配置部分
# ==========================================

# files_map_speed 字典：存储不同算法名称对应的本地 CSV 文件路径 (全部使用正斜杠防止转义报错)
files_map_speed = {
    "HySP-MPC (Ours)": "C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/speed/HySP-MPC(ours)_speed.csv",
    "KANSP (Ours)": "C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/speed/KANSP(ours)_speed.csv",
    "SP-Adaptive (Ours)": "C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/speed/SP-Adaptive(ours)_speed.csv",
    "KANSP-Adaptive (Ours)": "C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/speed/KANSP-Adaptive_speed.csv",
    "SPOM-PER": "C:/Users/Gyy/Desktop/郭玉勇-基于强化学习的自动驾驶安全控制/郭玉勇-基于强化学习的自动驾驶安全控制/论文/实验数据/speed/SPOM-PER_peed.csv",
}

# order 列表：定义图例和绘制线条的顺序（通常把自己的算法放在最前面）
order = [
    "HySP-MPC (Ours)",
    "KANSP (Ours)",
    "SP-Adaptive (Ours)",
    "KANSP-Adaptive (Ours)",
    "SPOM-PER"
]

# colors 字典：为每种算法指定一条固定的十六进制颜色代码，保证图表美观且区分度高
colors = {
    "HySP-MPC (Ours)": "#FF0000",   # 亮红色
    "KANSP (Ours)": "#FF8C00",      # 深橙色
    "SP-Adaptive (Ours)": "#FF1493",# 深粉色
    "KANSP-Adaptive (Ours)": "#7D8282" ,   # 灰色
    "SPOM-PER": "#2ca02c"          # 绿色
}

# ==========================================
# 2. 画布初始化设置
# ==========================================

# 设置画布大小为 11x6 英寸，分辨率(DPI)为 150，用于代码运行时的窗口预览
plt.figure(figsize=(11, 6), dpi=150)

# 设置全局字体，优先使用无衬线字体 Arial，如果没有则使用 DejaVu Sans
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

# 定义平滑窗口大小：用于计算滑动平均值。这里设为 150，数值越大曲线越平滑，抗噪能力越强
WINDOW = 150

# ==========================================
# 3. 数据读取与曲线绘制
# ==========================================

# 遍历顺序列表，逐个绘制算法的曲线
for name in order:
    file_path = files_map_speed[name]
    try:
        # 读取 CSV 数据为 DataFrame
        df = pd.read_csv(file_path)
        
        # --- 数据清洗 ---
        # 检查是否存在 'Value' 列，将该列强制转换为数值类型，遇到无法转换的非数字字符则变为 NaN
        if 'Value' in df.columns:
            df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
            # 删除 'Value' 列中包含 NaN (空值) 的行，防止绘图时报错断线
            df = df.dropna(subset=['Value'])
        
        # 确保数据按照训练步数 (Step) 从小到大排序
        df = df.sort_values('Step')
        
        x = df['Step']                   # X轴数据：训练步数
        y = df['Value']                  # Y轴数据：平均速度
        
        # 计算平滑后的均值线 (滑动平均) 和 标准差 (用于绘制阴影)
        # min_periods=1 保证在数据初期不足 WINDOW 长度时也能计算均值
        y_smooth = y.rolling(window=WINDOW, min_periods=1).mean()
        y_std = y.rolling(window=WINDOW, min_periods=1).std().fillna(0)
        
        # 获取当前算法对应的颜色，如果没有在 colors 字典中找到则默认用黑色
        color = colors.get(name, 'black')
        
        # 特殊强调 "HySP-MPC (Ours)" 算法：加粗线条并置于最顶层 (zorder 越大越靠上)
        linewidth = 2.5 if name == "HySP-MPC (Ours)" else 1.5
        zorder = 10 if name == "HySP-MPC (Ours)" else 2
        
        # 绘制阴影带（表示方差/波动范围），alpha=0.1 表示透明度，zorder 确保阴影在折线下方
        plt.fill_between(x, y_smooth - y_std, y_smooth + y_std, color=color, alpha=0.1, zorder=zorder-1)
        
        # 绘制平滑后的主折线
        plt.plot(x, y_smooth, label=name, color=color, linewidth=linewidth, zorder=zorder)
        
    except FileNotFoundError:
        # 如果文件不存在，打印警告信息而不中断整个程序
        print(f"Warning: File {file_path} not found.")
    except Exception as e:
        # 捕获其他未知错误
        print(f"Skipping {name} due to error: {e}")

# ==========================================
# 4. 坐标轴与图例格式化
# ==========================================

# 设置图表标题和坐标轴标签 (取消了加粗效果)
plt.title("Roundabout", fontsize=20, pad=15)
plt.ylabel("Average Speed", fontsize=16) 
plt.xlabel("Step", fontsize=16)

# 自定义 X轴格式化函数：将大数字转换为带字母后缀的易读格式 (例如 1000 变成 1k)
def human_format(num, pos):
    magnitude = 0
    while abs(num) >= 1000:
        magnitude += 1
        num /= 1000.0
    return '%.0f%s' % (num, ['', 'k', 'M', 'G', 'T', 'P'][magnitude])

ax = plt.gca() # 获取当前坐标轴对象
ax.xaxis.set_major_formatter(ticker.FuncFormatter(human_format)) # 应用自定义的格式化函数
ax.tick_params(axis='both', which='major', labelsize=14)         # 设置坐标轴刻度数字的大小

# 添加虚线网格，alpha=0.3 让网格颜色变淡，不喧宾夺主
plt.grid(True, linestyle='--', alpha=0.3)

# 图例设置：将其移出图表区域(右侧)，避免遮挡曲线
handles, labels = ax.get_legend_handles_labels()
plt.legend(handles, labels, fontsize=12, loc='upper left', bbox_to_anchor=(1.02, 1), 
           frameon=True, framealpha=0.9, edgecolor='gray', borderaxespad=0.)

# 确保 X 轴从 0 开始
plt.xlim(left=0)

# 自动调整子图参数，使图表完全填充图像区域，不留过多白边
plt.tight_layout()

# ==========================================
# 5. 图片保存逻辑 (修改了保存路径)
# ==========================================

# 定义目标文件夹路径 (使用正斜杠)
output_dir = "C:/Users/Gyy/Desktop/Safety-PP-main/picture"

# 如果 picture 文件夹不存在，则自动创建它
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 拼接完整的文件保存路径
output_filename = os.path.join(output_dir, 'roundabout_speed.png')

# 保存图片：
# bbox_inches='tight' 确保被移出图表外的图例不会被裁切掉
# dpi=300 保证学术论文级的高清输出分辨率
plt.savefig(output_filename, bbox_inches='tight', dpi=300)

# 打印成功保存的提示及路径
print(f"File saved: {output_filename}")