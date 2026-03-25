# --- START OF FILE main_highway.py ---

# 从 trainer 模块导入 Trainer 类
# Trainer 是负责执行训练主循环（环境交互、数据收集、模型更新）的引擎
from trainer import Trainer

# 从 utils 模块导入加载函数
# load_agent: 读取 JSON 配置并实例化智能体 (如 agents/dqn.py 中的 DQNAgent)
# load_environment: 读取 JSON 配置并实例化 Gym 环境 (如 highway-env)
from utils import load_agent, load_environment

# 导入 argparse 模块，用于解析命令行参数
import argparse

# 导入 highway_env 库，这是本项目依赖的自动驾驶仿真环境库
import highway_env
# 导入注册函数，用于将 highway_env 中的各种场景（高速、路口等）注册到 Gymnasium 的注册表中
from highway_env import register_highway_envs

# 执行注册操作，确保后续可以通过 gym.make("highway-v0") 等方式创建环境
register_highway_envs()


# 定义一个辅助函数，将字符串转换为布尔值
# 因为 argparse 默认将非空字符串视为 True (例如 bool("False") 是 True)，所以需要这个函数来正确处理 "False", "no", "0" 等输入
def str2bool(v):
    # 如果已经是布尔值，直接返回
	if isinstance(v, bool):
		return v
    # 如果是 'yes', 'true', 't', 'y', '1' (不区分大小写)，返回 True
	if v.lower() in ('yes', 'true', 't', 'y', '1'):
		return True
    # 如果是 'no', 'false', 'f', 'n', '0'，返回 False
	elif v.lower() in ('no', 'false', 'f', 'n', '0'):
		return False
	else:
        # 如果输入了其他无法识别的字符串，抛出类型错误
		raise argparse.ArgumentTypeError('Boolean value expected.')

# 初始化参数解析器，description 用于帮助文档显示
parser = argparse.ArgumentParser(description='PyTorch RL example')

# 添加 '--seed' 参数：随机种子，默认 0。用于保证实验可复现性。
parser.add_argument('--seed', type=int, default=0, help='random seed')

# 添加 '--num_episodes' 参数：训练的总回合数，默认 4000 回合。
parser.add_argument('--num_episodes', type=int, default=4000, help='number of training episodes')

# 添加 '--total_steps' 参数：训练的总步数 (单位是 k/千步)，默认 100k 步。
parser.add_argument('--total_steps', type=int, default=100, help='number of total steps (k)')

# 添加 '--use_total_steps' 参数：是否使用总步数作为终止条件 (覆盖 num_episodes)。
# 这里使用了自定义的 type=str2bool 来正确解析布尔值。
parser.add_argument('--use_total_steps', type=str2bool, default=True, help='whether use_total_steps')

# 添加 '--env_config' 参数：环境配置文件的路径。
# 默认指向 configs/MergeEnv/env.json (汇入匝道场景)。
parser.add_argument('--env_config', type=str, default='configs/MergeEnv/env.json')

# 添加 '--agent_config' 参数：智能体配置文件的路径。
# 默认指向 configs/MergeEnv/agents/sac_lag.json (Lagrangian SAC 算法，一种安全RL算法)。
parser.add_argument('--agent_config', type=str, default='configs/MergeEnv/agents/sac_lag.json')

# 添加 '--exp_dir' 参数：实验输出目录。如果为 None，Trainer 会自动生成带时间戳的目录。
parser.add_argument('--exp_dir', type=str, default=None)

# 解析命令行参数，将结果存储在 args 对象中
args = parser.parse_args()

# 1. 加载环境
# 读取 args.env_config 指向的 JSON 文件，创建 Gymnasium 环境对象
env = load_environment(args.env_config)

# 2. 加载智能体
# 读取 args.agent_config 指向的 JSON 文件。
# 注意：必须传入 env 对象，因为 Agent 需要知道 env.observation_space (输入维度) 和 env.action_space (输出维度) 来构建神经网络。
agent = load_agent(args.agent_config, env)

# 3. 动态修改环境配置
# 关闭离屏渲染 (Offscreen Rendering)。通常在服务器上训练时不需要渲染画面，设为 False 可以节省资源。
# env.unwrapped 访问被各种 Wrapper 包裹下的原始环境对象。
env.unwrapped.config["offscreen_rendering"] = False

# 设置显示标志
display_agent = False # 不显示 Agent 的内部状态可视化
display_env = False   # 不实时弹窗显示环境画面 (训练通常在后台进行)

# 4. 实例化训练器 (Trainer)
# 将环境、智能体和所有控制参数打包给 Trainer
trainer = Trainer(env, 
                  agent, 
                  num_episodes=args.num_episodes, 
                  use_total_steps = args.use_total_steps,
                  total_steps = int(args.total_steps * 1000), # 注意：将输入的 '100' 转换为 '100,000' 步
                  display_env=display_env,
                  display_agent= display_agent, 
                  sim_seed=args.seed,
                  directory= args.exp_dir) # 指定输出目录

# 打印提示信息，确认训练主体
print(f"Ready to train {agent} on {env}")

# 5. 开始训练
# 这一行执行后，程序将进入 Trainer.train() 的主循环，直到训练结束。
trainer.train()