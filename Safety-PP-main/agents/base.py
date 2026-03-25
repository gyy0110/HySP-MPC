# 导入 Python 标准库中的抽象基类模块
# ABC: Abstract Base Class，用于定义抽象基类
# abstractmethod: 装饰器，用于标记必须在子类中实现的方法
from abc import ABC, abstractmethod

# 从 configuration 模块导入 Configurable 类
# 这意味着 AbstractAgent 可以处理配置字典（如解析 JSON 参数）
from configuration import Configurable


# 定义 AbstractAgent 类
# 继承自 Configurable (具备配置功能) 和 ABC (它是抽象的，不能直接实例化)
class AbstractAgent(Configurable, ABC):

    # 初始化方法
    # config: 传入的配置字典（通常来自 json 文件）
    def __init__(self, config=None):
        # 调用父类 Configurable 的初始化方法，处理配置参数
        super(AbstractAgent, self).__init__(config)
        # 初始化 Tensorboard 记录器为 None，后续通过 set_writer 设置
        self.writer = None  # Tensorboard writer
        # 初始化运行目录为 None，用于保存模型或日志
        self.directoy = None  # Run directory

    """
        An abstract class specifying the interface of a generic agent.
        这是一个指定通用智能体接口的抽象类。
    """
    
    # 定义抽象方法 record
    # 作用：记录环境转换（Transition）并触发智能体的更新/学习逻辑
    # 注意：子类必须实现这个方法，否则报错
    @abstractmethod
    def record(self, state, action, reward, next_state, done, end, info):
        """
            Record a transition of the environment to update the agent
            记录环境的一次转换以更新智能体
            
        :param state: s, 智能体当前的观测状态
        :param action: a, 执行的动作
        :param reward: r(s, a), 获得的奖励
        :param next_state: s', 执行动作后的新状态
        :param done: 标记 next_state 是否是终止状态（如撞车、游戏结束）
        :param end: 标记回合（episode）是否结束（有时 done=True 但 end=False，视具体环境定义）
        :return: 无返回值
        """
        # 抛出未实现异常，强制子类覆盖此方法
        raise NotImplementedError()

    # 定义抽象方法 act
    # 作用：根据当前状态进行决策
    @abstractmethod
    def act(self, state):
        """
            Pick an action
            选择一个动作
        :param state: s, 智能体当前的观测状态
        :return: a, 要执行的动作
        """
        # 强制子类实现
        raise NotImplementedError()

    # 定义 plan 方法
    # 作用：规划未来的轨迹。
    # 这是一个非抽象方法，提供了一个默认实现：只返回当前的一步动作。
    # 像 MCTS (蒙特卡洛树搜索) 或 MPC (模型预测控制) 等规划类 Agent 可以覆盖此方法返回一系列动作。
    def plan(self, state):
        """
            Plan an optimal trajectory from an initial state.
            从初始状态规划一条最优轨迹。

        :param state: s, 智能体的初始状态
        :return: [a0, a1, a2...], 要执行的动作序列
        """
        # 默认行为：只调用一次 act，返回包含单个动作的列表
        return [self.act(state)]

    # 定义抽象方法 reset
    # 作用：重置智能体的内部状态（例如清空 LSTM 的隐藏状态，或重置噪声生成器）
    @abstractmethod
    def reset(self):
        """
            Reset the agent to its initial internal state
            重置智能体到初始内部状态
        """
        raise NotImplementedError()

    # 定义 seed 方法
    # 作用：设置随机种子，确保实验可复现
    def seed(self, seed=None):
        """
            Seed the agent's random number generator
            设置智能体随机数生成器的种子
        :param seed: 用于生成随机数的种子值
        :return: 使用的种子
        """
        # 虽然这里抛出了 NotImplementedError，但它没加 @abstractmethod
        # 意味着这是一个可选实现的接口，但如果调用了未实现的 seed 方法会报错
        raise NotImplementedError()

    # 定义抽象方法 save
    # 作用：保存模型参数（通常是神经网络权重）
    @abstractmethod
    def save(self, filename):
        """
            Save the model parameters to a file
            将模型参数保存到文件
        :param str filename: 保存模型参数的文件路径
        """
        raise NotImplementedError()

    # 定义抽象方法 load
    # 作用：加载模型参数
    @abstractmethod
    def load(self, filename):
        """
            Load the model parameters from a file
            从文件加载模型参数
        :param str filename: 加载模型参数的文件路径
        """
        raise NotImplementedError()

    # 定义 eval 方法
    # 作用：切换到“评估/测试”模式
    # 通常用于关闭探索（如 Epsilon-Greedy）或 Dropout 层
    def eval(self):
        """
            Set to testing mode. Disable any unnecessary exploration.
            设置为测试模式。禁用任何不必要的探索。
        """
        # 默认什么都不做，子类需要根据需要重写（例如设置 self.training = False）
        pass

    # 定义 train 方法
    # 作用：切换到“训练”模式
    def train(self):
        """
            Set to training mode. Enable exploration.
            设置为训练模式。启用探索。
        """
        # 默认什么都不做，子类需重写（例如设置 self.training = True）
        pass

    # 定义 set_writer 方法
    # 作用：注入 TensorBoard 的 SummaryWriter 对象，用于记录 Loss、Reward 等曲线
    def set_writer(self, writer):
        """
            Set a tensorboard writer to log the agent internal variables.
            设置 tensorboard 写入器以记录智能体内部变量。
        :param SummaryWriter writer: summary writer 对象
        """
        self.writer = writer

    # 定义 set_directory 方法
    # 作用：告诉 Agent 当前实验的输出目录在哪里
    def set_directory(self, directory):
        self.directory = directory

    # 定义 set_time 方法
    # 作用：更新智能体内部的时间概念（用于控制衰减调度等）
    def set_time(self, time):
        """ Set a local time, to control the agent internal schedules (e.g. exploration) """
        # 默认实现为空
        pass

    # 定义 schedule_explore 方法
    # 作用：更新探索率（例如降低 epsilon 的值）
    def schedule_explore(self):
        # 默认实现为空
        pass


# 定义 AbstractStochasticAgent 类
# 继承自 AbstractAgent，专门用于随机策略（Stochastic Policy）的智能体
# 例如：PPO, SAC, 或输出概率分布的 DQN
class AbstractStochasticAgent(AbstractAgent):
    """
        Agents that implement a stochastic policy
        实现随机策略的智能体
    """
    
    # 新增一个方法 action_distribution
    # 作用：不仅返回动作，还要返回动作的概率分布
    def action_distribution(self, state):
        """
            Compute the distribution of actions for a given state
            计算给定状态下的动作分布
        :param state: 当前状态
        :return: 一个字典 {action: probability}，表示每个动作对应的概率
        """
        # 强制子类实现，因为随机策略智能体必须知道概率分布才能计算 KL 散度等指标
        raise NotImplementedError()