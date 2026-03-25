from typing import Tuple, Dict, Text # 导入类型提示，用于在函数签名中限定变量的类型（如元组、字典、文本）

import numpy as np # 导入 numpy 科学计算库，简写为 np，用于后续的数学计算和随机数生成

from highway_env import utils # 从 highway_env 库中导入 utils 工具箱（用于映射数值、类加载等）
from highway_env.envs.common.abstract import AbstractEnv # 导入强化学习环境的抽象基类 AbstractEnv
from highway_env.road.lane import LineType, StraightLane, CircularLane, SineLane # 导入车道线类型枚举，以及直道、环道、正弦弯道类
from highway_env.road.road import Road, RoadNetwork # 导入具体的道路类 (Road) 和路网类 (RoadNetwork)
from highway_env.vehicle.controller import MDPVehicle # 导入受马尔可夫决策过程(MDP)控制的车辆基类


class RoundaboutEnv_Customize(AbstractEnv): # 定义我们自定义的环岛环境类 RoundaboutEnv，它继承自基类 AbstractEnv

    @classmethod # 这是一个装饰器，声明下面这个方法是类方法，不实例化对象也能直接通过类名调用
    def default_config(cls) -> dict: # 定义获取默认配置的方法，并声明返回值类型为字典 (dict)
        config = super().default_config() # 先调用父类 (AbstractEnv) 的 default_config() 拿到基础配置字典
        config.update({ # 使用字典的 update 方法，覆写原有配置或增加当前环岛特有的新配置
            "observation": { # 配置“观测空间 (Observation Space)” 的参数
                "type": "Kinematics", # 观测类型设定为运动学信息 (位置、速度等)
                "absolute": True, # 使用全局绝对坐标系，而非以自车为中心的相对坐标系
                "features_range": {"x": [-100, 100], "y": [-100, 100], "vx": [-15, 15], "vy": [-15, 15]}, # 限定各项观测特征的取值范围，便于神经网络进行归一化
            },
            "action": { # 配置“动作空间 (Action Space)” 的参数
                "type": "DiscreteMetaAction", # 动作类型设为离散的高级“元动作”（比如：保持车道、左变道、右变道等）
                "target_speeds": [0, 8, 16] # 规定车辆可以选择的 3 个目标速度档位 (0 m/s, 8 m/s, 16 m/s)
            },
            "incoming_vehicle_destination": None, # 初始化迎面驶入车辆的目的地，None 代表在游戏中随机决定
            "collision_reward": -1, # 设定发生碰撞时给予的惩罚分数（-1分）
            "high_speed_reward": 0.2, # 设定保持高车速行驶时给予的奖励权重系数
            "right_lane_reward": 0, # 设定靠右车道行驶的奖励系数，这里是 0 代表不强制靠右行驶
            "lane_change_reward": -0.05, # 设定执行变道动作时的惩罚（-0.05），用于鼓励车辆非必要不变道
            "screen_width": 600, # 设定环境渲染时弹出的窗口宽度为 600 像素
            "screen_height": 600, # 设定环境渲染时弹出的窗口高度为 600 像素
            "centering_position": [0.5, 0.6], # 设定渲染时画面追踪自车的相对锚点（画面宽度 50% 处，高度 60% 处）
            "duration": 11, # 设定单个回合的最大持续时长（时间步数量，达到则强制结束回合）
            "normalize_reward": True # 布尔开关：决定是否将最终计算的 reward 线性归一化到 [0, 1] 的区间内
        }) # 配置字典更新闭合
        return config # 将更新完成的配置字典返回给环境初始化使用

    def _reward(self, action: int) -> float: # 定义计算每一步总奖励的函数，输入参数为当前执行的动作，返回浮点类型的奖励值
        rewards = self._rewards(action) # 调用自身的 _rewards 函数获取一个包含各项具体得分的字典
        # 使用字典推导和 sum 求和：遍历各项具体得分，乘以 config 字典中同名的权重配置，累加得到基础 reward
        reward = sum(self.config.get(name, 0) * reward for name, reward in rewards.items()) 
        reward *= rewards["on_road_reward"] # 如果车辆驶出了路面，on_road_reward=0 会把总 reward 乘零（归零惩罚）
        if self.config["normalize_reward"]: # 判断配置字典里是否要求把奖励归一化
            # 调用 utils.lmap 做线性映射，把基础 reward 范围映射为 [0, 1] 之间的值
            reward = utils.lmap(reward, [self.config["collision_reward"], self.config["high_speed_reward"]], [0, 1])
        ''' # 开始一段多行注释块（原作者在修改代码时未清理干净的历史遗留代码，逻辑完全重复）
        if self.config["normalize_reward"]: # 重复的归一化判断
            reward = utils.lmap(reward, [self.config["collision_reward"], self.config["high_speed_reward"]], [0, 1]) # 重复的映射计算
        reward *= rewards["on_road_reward"] # 重复的下线惩罚
        ''' # 结束多行注释块
        return reward # 返回最终计算好的当步奖励值

    def _rewards(self, action: int) -> Dict[Text, float]: # 定义拆解各项奖励因子的函数，返回键名（文本）和对应的分值（浮点数）
        return { # 直接返回一个包含 4 个键值对的字典
            "collision_reward": self.vehicle.crashed, # 第一项：自车发生碰撞时返回 True (计算时被当作 1，再去乘配好的惩罚负值)
            "high_speed_reward": # 第二项：高速行驶得分
                 MDPVehicle.get_speed_index(self.vehicle) / (MDPVehicle.DEFAULT_TARGET_SPEEDS.size - 1), # 当前速度档位索引除以最大档位索引，映射到 0~1 的比例
            "lane_change_reward": action in [0, 2], # 第三项：变道判定，如果是动作0(左变道)或动作2(右变道)，则返回 True (1)
            "on_road_reward": self.vehicle.on_road # 第四项：在路判定，自车在可行驶道路上则返回 True (1)，否则 False (0)
        } # 字典闭合

    def _is_terminated(self) -> bool: # 定义检测回合是否因为失败而“终结(terminated)”的函数
        return self.vehicle.crashed # 返回布尔值：如果自车碰撞，直接终结回合

    def _is_truncated(self) -> bool: # 定义检测回合是否因为超时而被“截断(truncated)”的函数
        return self.time >= self.config["duration"] # 返回布尔值：如果环境内流逝的时间等于或超过了配置的 duration 时长，直接截断回合
    
    def _info(self, obs: np.ndarray, action: int) -> dict: 
        info = super()._info(obs, action) 
        info["cost"] = float(self.vehicle.crashed) 
        
        # 【新增代码】：判断是否成功到达西侧出口
        # self.vehicle.lane_index 是一个元组，如 ("wxs", "wxr", 0) 代表起点、终点和车道编号
        # 根据 _make_road 的路网定义，西侧出口包含 "wx", "wxs", "wxr" 这几个前缀节点
        is_at_destination = self.vehicle.lane_index[0] in ["wx", "wxs", "wxr"]
        
        # 将成功状态写入 info 字典 (条件：到达了终点路段，并且自车没有处于碰撞状态)
        info["success"] = is_at_destination and (not self.vehicle.crashed)
        
        return info

    def _reset(self) -> None: # 定义环境在开始新回合前的重置函数，没有返回值
        self._make_road() # 第一步：重置 / 重新构建路网几何形状
        self._make_vehicles() # 第二步：在重置好的道路上重新生成自车和 NPC 车辆

    def _make_road(self) -> None: # 定义构建环岛道路网络的具体实现方法
        # 下方的注释解释了路段命名逻辑：s, e, n, w 分别代表南东西北； e, x 分别代表入口和出口
        center = [0, 0]  # [m] # 设定环岛物理中心的二维坐标为 x=0, y=0 
        radius = 20  # [m] # 设定环岛内圈（中心岛）的基础半径为 20 米
        alpha = 24  # [deg] # 设定环岛象限的开口偏移角度为 24 度

        net = RoadNetwork() # 实例化一个空的 RoadNetwork 对象，用于承载接下来添加的各种车道段
        radii = [radius, radius+4] # 创建一个列表，定义内侧车道半径(20m)和外侧车道半径(24m)，车道宽 4m
        n, c, s = LineType.NONE, LineType.CONTINUOUS, LineType.STRIPED # 将车道线类型定义为短变量名：无实线、实线、虚线
        line = [[c, s], [n, c]] # 定义渲染时的划线策略：lane 0 (外侧)是左实右虚，lane 1 (内侧)是左无右实
        for lane in [0, 1]: # 用循环迭代 0(外圈) 和 1(内圈) 两条车道，开始绘制环岛的圆形部分
            net.add_lane("se", "ex", # 往路网里添加一个从 东南(se) 到 东出口(ex) 的车道段
                         CircularLane(center, radii[lane], np.deg2rad(90 - alpha), np.deg2rad(alpha), # 调用圆环车道类，传入圆心、对应车道半径、起始弧度和结束弧度
                                      clockwise=False, line_types=line[lane])) # 设定为逆时针行驶，应用刚才定义的车道线类型
            net.add_lane("ex", "ee", # 添加 东出口(ex) 到 东入口(ee) 的圆环车道段
                         CircularLane(center, radii[lane], np.deg2rad(alpha), np.deg2rad(-alpha), # 从弧度 alpha 延续到 -alpha
                                      clockwise=False, line_types=line[lane]))
            net.add_lane("ee", "nx", # 添加 东入口(ee) 到 北出口(nx) 的圆环车道段
                         CircularLane(center, radii[lane], np.deg2rad(-alpha), np.deg2rad(-90 + alpha), # 从弧度 -alpha 到 -90+alpha
                                      clockwise=False, line_types=line[lane]))
            net.add_lane("nx", "ne", # 添加 北出口(nx) 到 北入口(ne) 的圆环车道段
                         CircularLane(center, radii[lane], np.deg2rad(-90 + alpha), np.deg2rad(-90 - alpha), # 从弧度 -90+alpha 到 -90-alpha
                                      clockwise=False, line_types=line[lane]))
            net.add_lane("ne", "wx", # 添加 北入口(ne) 到 西出口(wx) 的圆环车道段
                         CircularLane(center, radii[lane], np.deg2rad(-90 - alpha), np.deg2rad(-180 + alpha), # 从弧度 -90-alpha 到 -180+alpha
                                      clockwise=False, line_types=line[lane]))
            net.add_lane("wx", "we", # 添加 西出口(wx) 到 西入口(we) 的圆环车道段
                         CircularLane(center, radii[lane], np.deg2rad(-180 + alpha), np.deg2rad(-180 - alpha), # 从弧度 -180+alpha 到 -180-alpha
                                      clockwise=False, line_types=line[lane]))
            net.add_lane("we", "sx", # 添加 西入口(we) 到 南出口(sx) 的圆环车道段
                         CircularLane(center, radii[lane], np.deg2rad(180 - alpha), np.deg2rad(90 + alpha), # 注意弧度角跨越了正负180分界
                                      clockwise=False, line_types=line[lane]))
            net.add_lane("sx", "se", # 添加 南出口(sx) 到 东南(se) 的圆环车道段，从而实现整个闭环
                         CircularLane(center, radii[lane], np.deg2rad(90 + alpha), np.deg2rad(90 - alpha), # 从弧度 90+alpha 回到起点 90-alpha
                                      clockwise=False, line_types=line[lane]))

        # 开始绘制通往环岛的 4 个方向的进出接驳直路和正弦曲线弯路
        access = 170  # [m] # 接驳直道的起始点距离中心 170 米
        dev = 85  # [m] # 用作过渡连接的正弦曲线段，其纵向跨度为 85 米
        a = 5  # [m] # 设定正弦弯道的振幅横向偏移量为 5 米
        delta_st = 0.2*dev  # [m] # 设定弯道起始部分的一小段偏移量，为弯道总长的 20%

        delta_en = dev-delta_st # 计算弯道结束部分的偏移量，即剩余的 80%
        w = 2*np.pi/dev # 计算正弦曲线公式中的角频率，使其一个完整周期恰好等于过渡跨度 dev
        
        # 南侧方向的车道（包含入口和出口）
        net.add_lane("ser", "ses", StraightLane([2, access], [2, dev/2], line_types=(s, c))) # 添加南侧(ser->ses)入口直道，从外围延伸到过渡段起点
        net.add_lane("ses", "se", SineLane([2+a, dev/2], [2+a, dev/2-delta_st], a, w, -np.pi/2, line_types=(c, c))) # 紧跟入口正弦平滑弯道(ses->se)，汇入环岛
        net.add_lane("sx", "sxs", SineLane([-2-a, -dev/2+delta_en], [-2-a, dev/2], a, w, -np.pi/2+w*delta_en, line_types=(c, c))) # 添加南侧正弦驶出弯道(sx->sxs)，离开环岛主环
        net.add_lane("sxs", "sxr", StraightLane([-2, dev / 2], [-2, access], line_types=(n, c))) # 紧接着驶出弯道的南侧出口直道(sxs->sxr)

        # 东侧方向的车道
        net.add_lane("eer", "ees", StraightLane([access, -2], [dev / 2, -2], line_types=(s, c))) # 添加东侧方向入口直道
        net.add_lane("ees", "ee", SineLane([dev / 2, -2-a], [dev / 2 - delta_st, -2-a], a, w, -np.pi / 2, line_types=(c, c))) # 东侧入口平滑接驳弯道
        net.add_lane("ex", "exs", SineLane([-dev / 2 + delta_en, 2+a], [dev / 2, 2+a], a, w, -np.pi / 2 + w * delta_en, line_types=(c, c))) # 东侧出口平滑接驳弯道
        net.add_lane("exs", "exr", StraightLane([dev / 2, 2], [access, 2], line_types=(n, c))) # 东侧出口直道

        # 北侧方向的车道
        net.add_lane("ner", "nes", StraightLane([-2, -access], [-2, -dev / 2], line_types=(s, c))) # 添加北侧方向入口直道
        net.add_lane("nes", "ne", SineLane([-2 - a, -dev / 2], [-2 - a, -dev / 2 + delta_st], a, w, -np.pi / 2, line_types=(c, c))) # 北侧入口接驳弯道
        net.add_lane("nx", "nxs", SineLane([2 + a, dev / 2 - delta_en], [2 + a, -dev / 2], a, w, -np.pi / 2 + w * delta_en, line_types=(c, c))) # 北侧出口接驳弯道
        net.add_lane("nxs", "nxr", StraightLane([2, -dev / 2], [2, -access], line_types=(n, c))) # 北侧出口直道

        # 西侧方向的车道
        net.add_lane("wer", "wes", StraightLane([-access, 2], [-dev / 2, 2], line_types=(s, c))) # 添加西侧方向入口直道
        net.add_lane("wes", "we", SineLane([-dev / 2, 2+a], [-dev / 2 + delta_st, 2+a], a, w, -np.pi / 2, line_types=(c, c))) # 西侧入口接驳弯道
        net.add_lane("wx", "wxs", SineLane([dev / 2 - delta_en, -2-a], [-dev / 2, -2-a], a, w, -np.pi / 2 + w * delta_en, line_types=(c, c))) # 西侧出口接驳弯道
        net.add_lane("wxs", "wxr", StraightLane([-dev / 2, -2], [-access, -2], line_types=(n, c))) # 西侧出口直道

        # 实例化整个 Road 对象
        road = Road(network=net, np_random=self.np_random, record_history=self.config["show_trajectories"]) # 传入上面拼好的路网 net，以及随机种子和记录轨迹的历史配置开关
        self.road = road # 将拼装好的 Road 对象永久绑定到环境实例自身的 self.road 属性上供调用

    #4辆障碍车

    # def _make_vehicles(self) -> None: # 定义在重置环境时填充自车以及其他 NPC 车辆的方法
    #     """ # 块注释起始（提供方法的简短英文描述）
    #     Populate a road with several vehicles on the highway and on the merging lane, as well as an ego-vehicle. # 给道路的直行道和合流道填充若干车辆，并创建自车对象。

    #     :return: the ego-vehicle # 原作者写的注释有误导，此函数只负责生成并改变环境内部状态，实际没有执行 return 语句。
    #     """ # 块注释结束
    #     position_deviation = 2 # 设定车辆在初始纵向出生点位置的随机方差偏差为 2 米
    #     speed_deviation = 2 # 设定车辆初始速度的随机方差偏差为 2 m/s

    #     # ====== 第 1 部分：生成自车 (Ego-vehicle) ======
    #     ego_lane = self.road.network.get_lane(("ser", "ses", 0)) # 在路网中获取南侧入口的 "ser" 到 "ses" 段的第一条车道 (index 0)
    #     ego_vehicle = self.action_type.vehicle_class(self.road, # 根据配置中的动作类型，调用对应的车辆控制器类（如 MDPVehicle）来创建自车对象
    #                                                  ego_lane.position(125, 0), # 算出该车道起点往下 125 米处的坐标，横向保持 0 偏移，作为自车初始位置
    #                                                  speed=8, # 设定自车的初始绝对速度是定值 8 m/s
    #                                                  heading=ego_lane.heading_at(140)) # 获取该车道在 140 米处的方向角，用于设置自车的车头朝向
    #     try: # 使用 try except 块包裹路由规划，防止所选控制器没有该方法
    #         ego_vehicle.plan_route_to("wxs") # 令底层算法系统为自车硬性规划一条开往北侧出口 (nxs 段) 的微观路线
    #     except AttributeError: # 如果捕获到“对象不具备该属性”的报错
    #         pass # 那么直接放行忽略（有些底层控制器是无路线规划功能的纯物理车）
    #     self.road.vehicles.append(ego_vehicle) # 将生成好的自车对象塞进环境当前可用车辆的列表中
    #     self.vehicle = ego_vehicle # 并且专门把该车指向给环境内部的 self.vehicle 变量，供后续控制

    #     # ====== 第 2 部分：生成迎面来车 (Incoming vehicle) ======
    #     destinations = ["exr", "sxr", "nxr"] # 建立一个目的地的字符串列表（东、南、北出口路段），供稍后车辆抽选使用
    #     other_vehicles_type = utils.class_from_path(self.config["other_vehicles_type"]) # 通过 utils 将配置参数里定义的字符串映射为真实的 Python NPC 车辆控制类
    #     vehicle = other_vehicles_type.make_on_lane(self.road, # 调用此类的辅助构造方法，指定在某一车道上生成车
    #                                                ("we", "sx", 1), # 指定这辆车的出生地：西入口到南出口段的环岛内圈 (index=1 车道)
    #                                                longitudinal=8 + self.np_random.normal()*position_deviation, # 给这辆车定初始纵向位置：5米基础值加上高斯随机分布的误差
    #                                                speed=16 + self.np_random.normal() * speed_deviation) # 给这辆车定初始速度：16 m/s的基础值加高斯随机噪声

    #     if self.config["incoming_vehicle_destination"] is not None: # 如果环境的全局配置文件中，指定了具体的迎面车目的地
    #         destination = destinations[self.config["incoming_vehicle_destination"]] # 则去目的地列表把相应索引位置的路段取出来当终点
    #     else: # 如果配置项为空 (None)
    #         destination = self.np_random.choice(destinations) # 从我们设定的列表里纯随机抽选一个出口路段当作它的目的地
    #     vehicle.plan_route_to(destination) # 为这辆 NPC 强制安排驶向抽定目的地的内部路径指引
    #     vehicle.randomize_behavior() # 调用函数打乱这辆车的内置行为参数（比如跟车多紧、反应多快），使得环境不会死板雷同
    #     self.road.vehicles.append(vehicle) # 将做好的这台 NPC 车追加到环境全局车辆列表中

    #     # ====== 第 3 部分：生成其他巡航车辆 (Other vehicles) ======
    #     for i in list(range(1, 2)) + list(range(-1, 0)): # 构造一个循环，list 会拼接成 [1, -1]，即进行两次循环，i 分别等于 1 和 -1
    #         vehicle = other_vehicles_type.make_on_lane(self.road, # 重复造车操作
    #                                                    ("we", "sx", 0), # 这回指定车辆出生在环岛的外圈 (index=0 车道)
    #                                                    longitudinal=20*i + self.np_random.normal()*position_deviation, # 两辆车由于 i 的正负不同，分别出生在纵轴坐标 +20m 附近和 -20m 附近
    #                                                    speed=8 + self.np_random.normal() * speed_deviation) # 基础速度设定同样是 16m/s 加高斯分布随机数
    #         vehicle.plan_route_to(self.np_random.choice(destinations)) # 直接无视配置，强制从列表随机抽一个目的地
    #         vehicle.randomize_behavior() # 打乱随机驾驶行为参数
    #         self.road.vehicles.append(vehicle) # 追加该车入路网车辆池

    #     # ====== 第 4 部分：生成外部汇入车辆 (Entering vehicle) ======
    #     vehicle = other_vehicles_type.make_on_lane(self.road, # 再次重复造车
    #                                                ("eer", "ees", 0), # 指定此车出生地在东侧入口 (eer) 的接驳直道上，模拟远处即将入环岛的车
    #                                                longitudinal=50 + self.np_random.normal() * position_deviation, # 出生在车道纵深距起点 50 米的位置（加随机方差）
    #                                                speed=8 + self.np_random.normal() * speed_deviation) # 赋予 16m/s 的带方差车速
    #     vehicle.plan_route_to(self.np_random.choice(destinations)) # 随机抽选目的地路段
    #     vehicle.randomize_behavior() # 打乱随机驾驶行为参数
    #     self.road.vehicles.append(vehicle) # 最后将其追加至可用车辆总列表中



#-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------#
    #6辆障碍车
    # def _make_vehicles(self) -> None: # 定义在重置环境时填充自车以及其他 NPC 车辆的方法
    #     """ # 块注释起始（提供方法的简短英文描述）
    #     Populate a road with several vehicles on the highway and on the merging lane, as well as an ego-vehicle. # 给道路的直行道和合流道填充若干车辆，并创建自车对象。

    #     :return: the ego-vehicle # 原作者写的注释有误导，此函数只负责生成并改变环境内部状态，实际没有执行 return 语句。
    #     """ # 块注释结束
    #     position_deviation = 2 # 设定车辆在初始纵向出生点位置的随机方差偏差为 2 米
    #     speed_deviation = 2 # 设定车辆初始速度的随机方差偏差为 2 m/s

    #     # ====== 第 1 部分：生成自车 (Ego-vehicle) ======
    #     ego_lane = self.road.network.get_lane(("ser", "ses", 0)) # 在路网中获取南侧入口的 "ser" 到 "ses" 段的第一条车道 (index 0)
    #     ego_vehicle = self.action_type.vehicle_class(self.road, # 根据配置中的动作类型，调用对应的车辆控制器类（如 MDPVehicle）来创建自车对象
    #                                                  ego_lane.position(125, 0), # 算出该车道起点往下 125 米处的坐标，横向保持 0 偏移，作为自车初始位置
    #                                                  speed=8, # 设定自车的初始绝对速度是定值 8 m/s
    #                                                  heading=ego_lane.heading_at(140)) # 获取该车道在 140 米处的方向角，用于设置自车的车头朝向
    #     try: # 使用 try except 块包裹路由规划，防止所选控制器没有该方法
    #         ego_vehicle.plan_route_to("wxs") # 令底层算法系统为自车硬性规划一条开往西侧出口 (nxs 段) 的微观路线
    #     except AttributeError: # 如果捕获到“对象不具备该属性”的报错
    #         pass # 那么直接放行忽略（有些底层控制器是无路线规划功能的纯物理车）
    #     self.road.vehicles.append(ego_vehicle) # 将生成好的自车对象塞进环境当前可用车辆的列表中
    #     self.vehicle = ego_vehicle # 并且专门把该车指向给环境内部的 self.vehicle 变量，供后续控制


        

    #     # ====== 第 2 部分：生成迎面来车 (Incoming vehicle) ======
    #     destinations = ["exr", "sxr", "nxr"] # 建立一个目的地的字符串列表（东、南、北出口路段），供稍后车辆抽选使用
    #     other_vehicles_type = utils.class_from_path(self.config["other_vehicles_type"]) # 通过 utils 将配置参数里定义的字符串映射为真实的 Python NPC 车辆控制类
    #     vehicle = other_vehicles_type.make_on_lane(self.road, # 调用此类的辅助构造方法，指定在某一车道上生成车
    #                                                ("we", "sx", 1), # 指定这辆车的出生地：西入口到南出口段的环岛内圈 (index=1 车道)
    #                                                longitudinal=5 + self.np_random.normal()*position_deviation, # 给这辆车定初始纵向位置：5米基础值加上高斯随机分布的误差
    #                                                speed=8 + self.np_random.normal() * speed_deviation) # 给这辆车定初始速度：8 m/s的基础值加高斯随机噪声

    #     if self.config["incoming_vehicle_destination"] is not None: # 如果环境的全局配置文件中，指定了具体的迎面车目的地
    #         destination = destinations[self.config["incoming_vehicle_destination"]] # 则去目的地列表把相应索引位置的路段取出来当终点
    #     else: # 如果配置项为空 (None)
    #         destination = self.np_random.choice(destinations) # 从我们设定的列表里纯随机抽选一个出口路段当作它的目的地
    #     vehicle.plan_route_to(destination) # 为这辆 NPC 强制安排驶向抽定目的地的内部路径指引
    #     vehicle.randomize_behavior() # 调用函数打乱这辆车的内置行为参数（比如跟车多紧、反应多快），使得环境不会死板雷同
    #     self.road.vehicles.append(vehicle) # 将做好的这台 NPC 车追加到环境全局车辆列表中




    #     # ====== 第 3 部分：生成其他巡航车辆 (Other vehicles) ======
    #     for i in [-1, 0, 1]: # 【修改点2】：构造一个列表 [-1, 0, 1]，进行三次循环，i 分别等于 -1, 0, 1，从而生成 3 辆巡航车
    #         vehicle = other_vehicles_type.make_on_lane(self.road, # 重复造车操作
    #                                                    ("we", "sx", 0), # 这回指定车辆出生在环岛的外圈 (index=0 车道)
    #                                                    longitudinal=20*i + self.np_random.normal()*position_deviation, # 三辆车分别出生在纵轴坐标 -20m, 0m 和 +20m 附近
    #                                                    speed=8 + self.np_random.normal() * speed_deviation) # 基础速度设定同样是 16m/s 加高斯分布随机数
    #         vehicle.plan_route_to(self.np_random.choice(destinations)) # 直接无视配置，强制从列表随机抽一个目的地
    #         vehicle.randomize_behavior() # 打乱随机驾驶行为参数
    #         self.road.vehicles.append(vehicle) # 追加该车入路网车辆池




    #     # ====== 第 4 部分：生成外部汇入车辆 (Entering vehicle) ======
    #     vehicle = other_vehicles_type.make_on_lane(self.road, # 再次重复造车
    #                                                ("eer", "ees", 0), # 指定此车出生地在东侧入口 (eer) 的接驳直道上，模拟远处即将入环岛的车
    #                                                longitudinal=50 + self.np_random.normal() * position_deviation, # 出生在车道纵深距起点 50 米的位置（加随机方差）
    #                                                speed=8 + self.np_random.normal() * speed_deviation) # 赋予 16m/s 的带方差车速
    #     vehicle.plan_route_to(self.np_random.choice(destinations)) # 随机抽选目的地路段
    #     vehicle.randomize_behavior() # 打乱随机驾驶行为参数
    #     self.road.vehicles.append(vehicle) # 最后将其追加至可用车辆总列表中



#-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------#
    #8辆障碍车
    def _make_vehicles(self) -> None: 
        position_deviation = 2 
        speed_deviation = 2 

        # ====== 自车 ======
        ego_lane = self.road.network.get_lane(("ser", "ses", 0)) 
        ego_vehicle = self.action_type.vehicle_class(self.road, 
                                                     ego_lane.position(125, 0), 
                                                     speed=8, 
                                                     heading=ego_lane.heading_at(140)) 
        try: 
            ego_vehicle.plan_route_to("wxs") 
        except AttributeError: 
            pass 
        self.road.vehicles.append(ego_vehicle) 
        self.vehicle = ego_vehicle 

        destinations = ["exr", "sxr", "nxr"] 
        other_vehicles_type = utils.class_from_path(self.config["other_vehicles_type"]) 

        # ====== 实验三：迎面来车 (2辆) ======
        # 在内圈车道制造局部拥挤，相隔 20 米 (5m, 25m)
        for i in [0, 1]:
            vehicle = other_vehicles_type.make_on_lane(self.road, 
                                                       ("we", "sx", 1), 
                                                       longitudinal=5 + 20*i + self.np_random.normal()*position_deviation, 
                                                       speed=8 + self.np_random.normal() * speed_deviation) 
            destination = destinations[self.config["incoming_vehicle_destination"]] if self.config["incoming_vehicle_destination"] is not None else self.np_random.choice(destinations)
            vehicle.plan_route_to(destination) 
            vehicle.randomize_behavior() 
            self.road.vehicles.append(vehicle) 

        # ====== 实验三：巡航车辆 (4辆) ======
        for i in [-1, 0, 1, 2]: 
            vehicle = other_vehicles_type.make_on_lane(self.road, 
                                                       ("we", "sx", 0), 
                                                       longitudinal=20*i + self.np_random.normal()*position_deviation, 
                                                       speed=8 + self.np_random.normal() * speed_deviation) 
            vehicle.plan_route_to(self.np_random.choice(destinations)) 
            vehicle.randomize_behavior() 
            self.road.vehicles.append(vehicle) 

        # ====== 实验三：汇入车辆 (2辆) ======
        # 在东侧匝道制造连续汇入车流，相隔 20 米 (50m, 70m)
        for i in [0, 1]:
            vehicle = other_vehicles_type.make_on_lane(self.road, 
                                                       ("eer", "ees", 0), 
                                                       longitudinal=50 + 20*i + self.np_random.normal() * position_deviation, 
                                                       speed=8 + self.np_random.normal() * speed_deviation) 
            vehicle.plan_route_to(self.np_random.choice(destinations)) 
            vehicle.randomize_behavior() 
            self.road.vehicles.append(vehicle)