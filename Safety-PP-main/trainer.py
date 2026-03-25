# --- START OF FILE trainer.py ---

# 导入日期时间模块，用于生成带时间戳的运行目录名
import datetime
# 导入 json 模块，用于保存元数据配置
import json
# 导入 os 模块，用于文件路径操作和获取进程 ID
import os
# 导入 time 模块，用于计算训练耗时
import time
# 导入 random 模块，用于随机数生成
import random
# 从 pathlib 导入 Path，提供面向对象的文件路径操作（比 os.path 更现代）
from pathlib import Path
# 导入 numpy 进行数值计算
import numpy as np
# 导入 TensorboardX 的 SummaryWriter，用于记录训练曲线（Loss, Reward 等）
from tensorboardX import SummaryWriter
# 导入 Gymnasium 的包装器：
# RecordVideo: 自动录制环境运行视频
# RecordEpisodeStatistics: 自动统计每回合的奖励和长度
# capped_cubic_video_schedule: 视频录制的调度策略（刚开始频次高，后面频次低）
from gymnasium.wrappers import RecordVideo, RecordEpisodeStatistics, capped_cubic_video_schedule

# 从 configuration 模块导入 serialize 函数，用于将对象配置转为字典
from configuration import serialize
# 导入 Agent 的图形化显示工具（可能用于渲染 Agent 的注意力热力图等）
from agents.graphics import AgentGraphics
# 导入 pickle 模块，用于序列化 Python 对象（如保存 crash_ids 列表）
import pickle

# 定义日志记录和评估的步数间隔（每 500 步记录一次）
GAP = 500


# 定义 Trainer 类
class Trainer(object):
    """
        The trainer of an agent interacting with an environment to maximize its expected reward.
        智能体与环境交互以最大化期望回报的训练器类。
    """

    # 定义输出文件的根目录名称
    OUTPUT_FOLDER = 'out'
    # 定义保存模型检查点（Checkpoints）的文件夹名称
    SAVED_MODELS_FOLDER = 'saved_models'
    # 定义每次运行的文件夹命名格式：run_时间戳_进程ID
    RUN_FOLDER = 'run_{}_{}'
    # 定义元数据文件名
    METADATA_FILE = 'metadata.json'
    # 定义日志文件名模板
    LOGGING_FILE = 'logging.{}.log'

    # 初始化方法
    def __init__(self,
                 env,                          # 要解决的环境对象
                 agent,                        # 智能体对象
                 directory=None,               # 工作空间根目录
                 run_directory=None,           # 本次实验的具体运行目录
                 num_episodes=1000,            # 训练的总回合数
                 use_total_steps = False,      # 是否使用总步数作为终止条件
                 total_steps = 100000,         # 总训练步数限制
                 training=True,                # 标记当前是训练模式还是测试模式
                 sim_seed=0,                   # 模拟环境的随机种子
                 recover=None,                 # 是否从文件恢复模型（断点续训）
                 display_env=True,             # 是否渲染/录制环境视频
                 display_agent=False,          # 是否在视频中显示 Agent 的内部状态（如注意力）
                 display_rewards=False,        # 是否显示奖励曲线（未在代码中明显使用）
                 close_env=True,               # 结束时是否关闭环境
                 step_callback_fn=None):       # 每步执行后的回调函数
        """
        构造函数详细注释同上
        """
        # 保存环境对象
        self.env = env
        # 保存智能体对象
        self.agent = agent
        # 保存计划运行的回合数
        self.num_episodes = num_episodes
        # 保存计划运行的总步数
        self.total_steps = total_steps
        # 保存是否使用总步数模式的标志
        self.use_total_steps = use_total_steps
        # 保存训练模式标志
        self.training = training
        # 设置随机种子：如果传入了种子则使用，否则生成一个 0 到 100万 之间的随机整数
        self.sim_seed = sim_seed if sim_seed is not None else np.random.randint(0, 1e6)
        # 保存结束时是否关闭环境的标志
        self.close_env = close_env
        # 保存是否显示环境的标志
        self.display_env = display_env
        # 保存是否显示 Agent 图形的标志（前提是必须开启 display_env）
        self.display_agent = display_agent and display_env
        # 保存回调函数
        self.step_callback_fn = step_callback_fn

        # 设置根目录：如果有传入则使用传入值，否则使用 default_directory 属性生成的路径
        self.directory = Path(directory or self.default_directory)
        # 设置运行目录：拼接根目录和本次运行的子目录名
        self.run_directory = self.directory / (run_directory or self.default_run_directory)
        
        # --- 环境包装 ---
        # 使用 RecordVideo 包装原始环境，设置视频保存路径
        # episode_trigger: 决定哪些回合需要录制。
        # 如果 display_env 为 True，则 trigger 设为 None (由底层逻辑或 render 调用控制)
        # 否则设为 lambda e: False (永远不录制)
        self.wrapped_env = RecordVideo(env,
                                       self.run_directory,
                                       episode_trigger=(None if self.display_env else lambda e: False))
        
        # 尝试将视频录制包装器注入到原始环境的最底层 (unwrapped)
        # 这样做是为了让底层的环境代码能访问录制器，可能用于手动触发录制
        try:
            self.wrapped_env.unwrapped.set_record_video_wrapper(self.wrapped_env)
        except AttributeError:
            # 如果环境不支持此方法，忽略错误
            pass
            
        # 再套一层包装器：自动统计每回合的累积奖励和长度，并在 info 中返回
        self.wrapped_env = RecordEpisodeStatistics(self.wrapped_env)
        
        # 初始化当前回合计数器
        self.episode = 0
        # 初始化当前回合内的步数计数器
        self.ep_step = 0
        
        # 初始化 TensorBoard 的 SummaryWriter，指定日志目录为运行目录
        self.writer = SummaryWriter(str(self.run_directory))
        
        # 将 writer 传递给 Agent，这样 Agent 内部（如 Loss 计算处）可以直接写日志
        self.agent.set_writer(self.writer)
        # self.agent.evaluation = self (已注释，可能用于循环引用，现已弃用)
        
        # 将当前的配置元数据写入 json 文件
        self.write_metadata()
        
        # 初始化用于保存最佳模型的统计变量
        self.filtered_agent_stats = 0  # 奖励的滑动平均值
        self.best_agent_stats = -np.infty, 0 # 记录 (最高奖励, 对应的回合数)

        # --- 模型恢复逻辑 ---
        self.recover = recover
        # 如果指定了 recover 参数
        if self.recover:
            # 调用加载模型的方法
            self.load_agent_model(self.recover)
        
        # 初始化奖励查看器（未具体使用，设为 None）
        self.reward_viewer = None
        # 初始化观测变量
        self.observation = None

    # 定义 default_directory 属性：生成默认输出路径
    @property
    def default_directory(self):
        # 路径格式：out / 环境类名 / Agent类名
        # 例如：out/HighwayEnv/DQNAgent
        return Path(self.OUTPUT_FOLDER) / self.env.unwrapped.__class__.__name__ / self.agent.__class__.__name__

    # 定义 default_run_directory 属性：生成默认运行目录名
    @property
    def default_run_directory(self):
        # 目录格式：run_日期时间_进程ID
        # 加上进程 ID 是为了防止并行运行时目录冲突
        return self.RUN_FOLDER.format(datetime.datetime.now().strftime('%Y%m%d-%H%M%S'), os.getpid())
    
    # 训练主入口方法
    def train(self):
        # 设置内部标志为训练模式
        self.training = True
        # 尝试调用 Agent 的 train() 方法（例如开启 Dropout，开启 Epsilon 探索）
        try:
            self.agent.train()
        except AttributeError:
            # 如果 Agent 没有 train 方法，打印提示并忽略
            print("No train() method.")
            pass
            
        # 根据初始化参数选择循环模式
        if self.use_total_steps:
            # 模式 1：按总步数运行（常用于 Frame-limited 训练）
            self.run_total_steps()
        else:
            # 模式 2：按回合数运行（常用于 Episode-limited 训练）
            self.run_episodes()
            
        # 训练结束后关闭资源
        self.close()

    # 测试主入口方法
    def test(self):
        """
        Test the agent.
        测试智能体。

        If applicable, the agent model should be loaded before using the recover option.
        如果适用，应在使用 recover 选项前加载智能体模型。
        """
        # 设置内部标志为非训练模式
        self.training = False
        # image = self.env.render() (已注释的渲染代码)
        
        # 如果需要显示环境，强制将视频录制触发器设为“总是录制”
        if self.display_env:
            self.wrapped_env.episode_trigger = lambda e: True
            
        # 尝试调用 Agent 的 eval() 方法（例如关闭 Dropout，固定 Epsilon=0）
        try:
            self.agent.eval()
        except AttributeError:
            print("No eval() method.")
            pass
            
        # 运行测试循环（复用 run_episodes 逻辑）
        self.run_episodes()
        # self.run_episodes_heter() (已注释的异构环境测试代码)
        
        # 测试结束关闭资源
        self.close()

    # --- 循环逻辑 A: 按总步数运行 ---
    def run_total_steps(self):
        # 初始化统计变量
        crash_times = 0      # 碰撞总次数
        success_times = 0    # 成功到达终点总次数
        current_step = 0     # 全局当前步数

        terminal = False     # 终止标志
        rewards = []         # 存储单回合奖励序列
        speeds = []          # 存储单回合速度序列
        start_time = time.time() # 记录开始时间
        self.ep_step = 0     # 初始化回合内步数
        
        # 重置环境，设置种子确保可复现性
        self.reset(seed=self.episode * (self.sim_seed + 1))
        
        # 用于 TensorBoard 记录的临时列表
        ep_rewards= []; ep_crashes=[]
        
        # 主循环：当全局步数小于设定总步数时
        while current_step <= self.total_steps:
            current_step += 1 # 全局步数 +1
            # Run episode
            self.ep_step += 1 # 回合内步数 +1
            
            # *** 核心交互 ***：执行一步环境
            # 这里调用了 self.step()，详情见下方 definition
            reward, terminal, info = self.step()
            
            # 记录奖励
            rewards.append(reward)
            
            # 处理 Info 中的速度和碰撞信息
            # 兼容多智能体（list）和单智能体（scalar）的情况
            if isinstance(info['speed'], list):
                # 如果是列表，取第一个（Ego Vehicle）的数据
                speeds.append(info['speed'][0])
                if info['crashed'][0]: crash_times += 1
            else:
                # 如果是标量，直接使用
                speeds.append(info['speed'])    
                if info['crashed']: crash_times += 1        
            
            # 累加成功次数（如果 info 中有 success 字段）
            success_times += float(info.get('success', 0))

            # 每隔 GAP 步记录一次评估数据到 TensorBoard
            if current_step % GAP == 0:
                if len(ep_rewards)>0:
                    self.writer.add_scalar("eval/ep_rewards", np.mean(ep_rewards), current_step)
                    self.writer.add_scalar("eval/crash_ratio", np.mean(ep_crashes), current_step)
                    # 清空临时列表
                    ep_rewards=[]; ep_crashes=[]
            
            # 如果当前回合结束（terminal 为 True）
            if terminal:
                # 记录本回合最终的碰撞状态
                if isinstance(info['crashed'], list):
                    ep_crashes.append(float(info['crashed'][0]))
                else:
                    ep_crashes.append(float(info['crashed']))
                # 记录本回合总奖励
                ep_rewards.append(sum(rewards))
                
                # 计算本回合耗时
                duration = time.time() - start_time
                
                # 记录累积统计数据到 TensorBoard (x轴为 current_step)
                self.writer.add_scalar("agent/success", success_times, current_step)
                self.writer.add_scalar("agent/crash", crash_times, current_step)
                self.writer.add_scalar("agent/speed", np.mean(speeds), current_step)
                
                # 执行回合结束后的回调（打印日志、探索率衰减）
                self.after_all_episodes(current_step, rewards, duration) # logger
                # 执行定期保存逻辑
                self.after_some_episodes(self.episode, rewards)
                
                # 回合数 +1
                self.episode += 1

                # 重置变量，开始新回合
                terminal = False
                rewards = []
                speeds = []
                start_time = time.time()
                self.ep_step = 0
                # 重置环境
                self.reset(seed=self.episode * (self.sim_seed + 1))   
    
    # --- 循环逻辑 B: 按回合数运行 ---
    def run_episodes(self):
        crash_times = 0      # 碰撞次数
        success_times = 0    # 成功次数
        crash_ids = []       # 记录发生碰撞的回合 ID
        
        # --- 下面这一大段被注释掉的代码是旧版本的逻辑 ---
        # 包含了一些显式的 render 调用和 pickle 读取
        # 为了简洁，此处不详细翻译注释块，因为它不执行。
        # with open('crash_ids.pickle', 'rb') as f: ...
        # ...
        # self.after_some_episodes(self.episode, rewards)
            
                
        # --- 实际执行的测试/训练循环 ---   
        for self.episode in range(self.num_episodes):
            episode_crash_times = 0 # 当前回合内的碰撞次数
            
            # 视频录制调度 + Agent 可视化逻辑
            # capped_cubic_video_schedule 是一个函数，决定当前 episode 是否需要录制
            if capped_cubic_video_schedule(self.episode) and self.display_agent:
                try:
                    # 渲染环境
                    self.env.render()
                    # 设置 viewer 的保存目录
                    self.env.unwrapped.viewer.directory = self.run_directory
                    # 设置 viewer 的 Agent 显示回调函数
                    # AgentGraphics.display 通常用于在屏幕上绘制 Q值热力图、注意力权重等
                    self.env.unwrapped.viewer.set_agent_display(
                        lambda agent_surface, sim_surface: AgentGraphics.display(self.agent, agent_surface, sim_surface))
                    self.env.unwrapped.viewer.directory = self.run_directory
                except AttributeError:
                    print("The environment viewer doesn't support agent rendering.")
            
            # 回合初始化
            terminal = False
            # 重置环境，确保种子随回合数变化
            self.reset(seed=self.episode * (self.sim_seed + 1))
            rewards = []
            speeds = []
            start_time = time.time()
            self.ep_step = 0
            
            # 步进循环：直到回合结束
            while not terminal:
                self.ep_step += 1
                
                # 执行一步环境交互
                reward, terminal, info = self.step()
                rewards.append(reward)
                
                # 统计速度和碰撞信息
                if isinstance(info['speed'], list):
                    speeds.append(info['speed'][0])
                    if info['crashed'][0]: 
                        crash_times += 1 
                        episode_crash_times += 1
                else:
                    speeds.append(info['speed'])  
                    if info['crashed']: 
                        crash_times += 1  
                        episode_crash_times += 1
                
                # 累加成功标志
                success_times += float(info.get('success', 0))

                # 捕获外部中断 (处理某些环境手动设置 done 的情况)
                try:
                    if self.env.unwrapped.done:
                        break
                except AttributeError:
                    pass
            
            # 如果本回合发生了碰撞，记录回合 ID
            if episode_crash_times > 0:
                crash_ids.append(self.episode)
                
            # 回合结束处理
            duration = time.time() - start_time
            # 记录数据到 TensorBoard (x轴为 self.episode)
            self.writer.add_scalar("agent/success", success_times, self.episode)
            self.writer.add_scalar("agent/crash", crash_times, self.episode)
            self.writer.add_scalar("agent/speed", np.mean(speeds), self.episode)
            
            # 日志打印和探索率更新
            self.after_all_episodes(self.episode, rewards, duration)
            # 模型保存检查
            self.after_some_episodes(self.episode, rewards)
            
        # 循环结束后，将发生碰撞的回合 ID 保存到文件 (注释状态)
        # with open("crash_ids.pickle", "wb") as f:
        #     pickle.dump(crash_ids, f)
    
    # --- 核心方法：执行一步 (Step) ---
    def step(self):
        """
            Plan a sequence of actions according to the agent policy, and step the environment accordingly.
            根据智能体策略规划动作序列，并相应地推演环境。
        """
        # 1. 智能体决策：传入当前观测，返回动作序列
        actions = self.agent.plan(self.observation)
        # 完整性检查：如果没返回动作，抛出异常
        if not actions:
            raise Exception("The agent did not plan any action")

        # 将动作序列传给环境查看器 (Viewer)，用于可视化预测轨迹（如果支持）
        try:
            self.env.unwrapped.viewer.set_agent_action_sequence(actions)
        except AttributeError:
            pass

        # 2. 环境步进
        # 获取当前观测
        previous_observation, action = self.observation, actions[0]
        # 调用包装后的环境执行动作
        transition = self.wrapped_env.step(action)
        # 解包返回的元组：新观测、奖励、完成标志、截断标志、额外信息
        self.observation, reward, done, truncated, info = transition
        
        # 3. 安全性判断逻辑 (Safety-PP 关键代码)
        feasible, infeasible = False, False
        # 检查 info 中的 'cost' 字段。如果 cost > 0，通常意味着发生了不安全事件（如碰撞或越界）
        if isinstance(info.get('cost', 0), list):
            # 多智能体情况
            if info.get('cost', 0)[0] > 0: infeasible = True 
        else:
            # 单智能体情况
            if info.get('cost', 0) > 0: infeasible = True 
        
        # 强制将第一步标记为可行 (Feasible)，避免初始状态就被误判
        if self.ep_step == 1: feasible = True 
        
        # 将可行性标记写回 info 字典，供后续记录使用
        info['feasible'] = feasible
        info['infeasible'] = infeasible

        #print(info) # 调试打印 (注释)
        
        # 合并 Gym 的 done 和 truncated 为统一的 terminal 标志
        terminal = done or truncated

        # 4. 回调函数
        # 如果设置了每步回调，在这里执行 (例如用于高级日志记录或实时分析)
        if self.step_callback_fn is not None:
            self.step_callback_fn(self.episode, self.wrapped_env, self.agent, transition, self.writer)

        # 5. 记录经验 (Experience Replay)
        # 调用智能体的 record 方法，将转换数据 (s, a, r, s', done, info) 存入 Replay Buffer
        try:
            self.agent.record(previous_observation, action, reward, self.observation, done, terminal, info)
        except NotImplementedError:
            # 如果 Agent 没实现 record (例如纯规划 Agent)，忽略
            pass

        # 返回奖励、终止标志和信息
        return reward, terminal, info
    
    # --- 回合后处理逻辑 ---
    def after_all_episodes(self, episode, rewards, duration):
        # 将奖励列表转为 numpy 数组
        rewards = np.array(rewards)
        # 获取 Agent 的折扣因子 gamma (默认 1)
        gamma = self.agent.config.get("gamma", 1)
        
        # 记录每回合长度
        self.writer.add_scalar('episode/length', len(rewards), episode)
        # 记录每回合总奖励
        self.writer.add_scalar('episode/total_reward', sum(rewards), episode)
        # 以下两行被注释：记录折扣回报和 FPS
        #self.writer.add_scalar('episode/return', sum(r*gamma**t for t, r in enumerate(rewards)), episode)
        #self.writer.add_scalar('episode/fps', len(rewards) / max(duration, 1e-6), episode)
        #self.writer.add_histogram('episode/rewards', rewards, episode)
        
        # 打印控制台日志
        print("Episode {} score: {:.1f}".format(episode, sum(rewards)))
        
        # 如果在训练模式，调用 Agent 的探索率调度函数 (例如衰减 Epsilon)
        if self.training:
            try:
                self.agent.schedule_explore()
            except AttributeError:
                pass

    # --- 定期保存逻辑 ---
    def after_some_episodes(self, episode, rewards,
                            best_increase=1.1,     # 判定为“最佳模型”所需的提升倍率
                            episodes_window=50):   # 计算滑动平均的窗口大小
        # 按照 cubic schedule (频繁->稀疏) 决定是否保存常规 Checkpoint
        if capped_cubic_video_schedule(episode):
            # Save the model
            if self.training:
                self.save_agent_model(episode)

        if self.training:
            # 保存目前为止的最佳模型 (Best Model)
            # 获取之前的最佳记录
            best_reward, best_episode = self.best_agent_stats
            # 更新当前奖励的滑动平均值 (Exponential Moving Average 逻辑)
            self.filtered_agent_stats += 1 / episodes_window * (np.sum(rewards) - self.filtered_agent_stats)
            
            # 如果当前平滑奖励显著超过了之前的最佳奖励，且距离上次更新有一定间隔
            if self.filtered_agent_stats > best_increase * best_reward \
                    and episode >= best_episode + episodes_window:
                # 更新最佳记录
                self.best_agent_stats = (self.filtered_agent_stats, episode)
                # 保存名为 "best" 的模型
                self.save_agent_model("best")

    # --- 保存模型文件 ---
    def save_agent_model(self, identifier, do_save=True):
        # 创建保存目录：out/.../saved_models
        permanent_folder = self.directory / self.SAVED_MODELS_FOLDER
        os.makedirs(permanent_folder, exist_ok=True) # 如果目录存在则不报错

        episode_path = None
        if do_save:
            # 构造具体的文件路径：.../run_xxx/checkpoint-id.tar
            episode_path = Path(self.run_directory) / "checkpoint-{}.tar".format(identifier)
            try:
                # 1. 保存一份到 saved_models/latest.tar (始终覆盖，保持最新)
                self.agent.save(filename=permanent_folder / "latest.tar")
                # 2. 保存一份到本次 run 目录下的 checkpoint 文件
                episode_path = self.agent.save(filename=episode_path)
                if episode_path:
                    print("Saved {} model to {}".format(self.agent.__class__.__name__, episode_path))
            except NotImplementedError:
                pass
        return episode_path

    # --- 加载模型文件 ---
    def load_agent_model(self, model_path):
        # 如果参数是 True，默认加载 saved_models/latest.tar
        if model_path is True:
            model_path = self.directory / self.SAVED_MODELS_FOLDER / "latest.tar"
        
        # 如果是字符串路径
        if isinstance(model_path, str):
            model_path = Path(model_path)
            # 如果路径不存在，尝试在 saved_models 目录下查找
            if not model_path.exists():
                model_path = self.directory / self.SAVED_MODELS_FOLDER / model_path
        
        # 尝试加载
        try:
            # 调用 Agent 的 load 方法
            model_path = self.agent.load(filename=model_path)
            if model_path:
                print("Loaded {} model from {}".format(self.agent.__class__.__name__, model_path))
        except FileNotFoundError:
            print("No pre-trained model found at the desired location.")
        except NotImplementedError:
            pass

    # --- 写入元数据 ---
    def write_metadata(self):
        # 构建元数据字典：序列化 Env 配置、Agent 配置和种子
        metadata = dict(env=serialize(self.env), agent=serialize(self.agent), sim_seed = self.sim_seed)
        #file_infix = '{}.{}'.format(id(self.wrapped_env), os.getpid())
        # 目标文件路径
        file = self.run_directory / self.METADATA_FILE
        # 写入 JSON
        with file.open('w') as f:
            json.dump(metadata, f, sort_keys=True, indent=4)

    # --- 环境重置 ---
    def reset(self, seed=0):
        # 计算本次重置的随机种子
        seed = self.sim_seed + seed if self.sim_seed is not None else None
        
        # 设置全局随机种子
        np.random.seed(seed)    
        random.seed(seed)   
        
        # 重置环境，并传入种子
        self.observation, info = self.wrapped_env.reset(seed=seed)
        
        # 重置 Agent 的种子和内部状态
        self.agent.seed(seed)  # Seed the agent with the main environment seed
        self.agent.reset()

    # --- 关闭训练器 ---
    def close(self):
        """
            Close the evaluation.
            结束评估/训练。
        """
        # 如果是训练模式，退出前保存最终模型 "final"
        if self.training:
            self.save_agent_model("final")
        
        # 关闭环境包装器（停止录像、保存缓冲区）
        self.wrapped_env.close()
        # 关闭 TensorBoard writer
        self.writer.close()
        # 如果设置了关闭底层环境，则关闭
        if self.close_env:
            self.env.close()