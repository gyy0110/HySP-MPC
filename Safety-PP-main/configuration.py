# 从 collections.abc 导入 Mapping，用于判断一个对象是否类似于字典（支持键值对）
from collections.abc import Mapping
# 导入 Gymnasium 的环境基类，用于后续判断对象是否为强化学习环境
from gymnasium.core import Env


# ==========================================
# 类: Configurable (核心配置基类)
# 作用: 所有需要读取参数的类（Agent, Model, Environment）都继承自它。
# ==========================================
class Configurable(object):
    """
        This class is a container for a configuration dictionary.
        这是一个配置字典的容器类。
        
        It allows to provide a default_config function with pre-filled configuration.
        它允许通过 default_config 函数提供预填充的默认配置。
        
        When provided with an input configuration, the default one will recursively be updated,
        当提供输入配置时，默认配置将被递归更新。
        
        and the input configuration will also be updated with the resulting configuration.
        同时，输入的配置对象本身也会被更新为最终的完整配置。
    """
    def __init__(self, config=None):
        # 1. 加载类定义的默认配置 (通常在子类中重写 default_config 实现)
        self.config = self.default_config()
        
        if config:
            # Override default config with variant
            # 2. 用传入的 config (用户配置) 递归覆盖 self.config (默认配置)
            # 此时 self.config 变成了：默认值 + 用户修改的值
            Configurable.rec_update(self.config, config)
            
            # Override incomplete variant with completed variant
            # 3. 反向更新：将补全后的 self.config 写回传入的 config 对象
            # 这是一个副作用 (Side Effect)，确保外部持有的 config 引用也是完整的配置
            Configurable.rec_update(config, self.config)

    # 提供一个方法，允许在对象初始化之后再次更新配置
    def update_config(self, config):
        Configurable.rec_update(self.config, config)

    # 类方法：定义默认配置
    # 子类必须重写此方法来定义自己的默认超参数
    @classmethod
    def default_config(cls):
        """
            Override this function to provide the default configuration of the child class
            重写此函数以提供子类的默认配置
        :return: a configuration dictionary
        """
        return {}

    # 静态方法：递归更新字典 (核心工具)
    @staticmethod
    def rec_update(d, u):
        """
            Recursive update of a mapping
            映射的递归更新 (Deep Merge)
        :param d: 原始字典 (destination)
        :param u: 更新字典 (update)
        :return: 更新后的 d
        """
        #print('d, u', d, u) # 调试打印（注释状态）
        
        # 遍历更新字典 u 的所有键值对
        for k, v in u.items():
            #print(k, v)
            # 如果值 v 也是一个字典（Mapping），且键 k 在原字典 d 中也存在
            if isinstance(v, Mapping):
                # 递归调用：深入下一层级进行更新，而不是直接覆盖
                # d.get(k, {}) 确保如果 d 中没有 k，就创建一个空字典来接收
                d[k] = Configurable.rec_update(d.get(k, {}), v)
            else:
                # 否则（值是基本类型或列表），直接覆盖
                d[k] = v
        return d


# ==========================================
# 辅助类: Dummy 和 _ignored_keys
# 作用: 用于识别 Python 对象默认自带的属性，以便在序列化时忽略它们。
# ==========================================
class Dummy(object):
    pass

# 获取一个空对象的所有默认属性（如 __doc__, __module__, __weakref__ 等）
# 在序列化时，我们不想把这些Python内部属性保存到 JSON 里
_ignored_keys = set(Dummy.__dict__.keys())


# ==========================================
# 类: Serializable
# 作用: 提供了将对象转为字典(to_dict)和从字典恢复(from_dict)的能力。
# ==========================================
class Serializable(dict):
    """
        Automatically serialize all fields of an object to a dictionary.
        自动将对象的所有字段序列化为字典。

    Keys correspond to field names, and values correspond to field values representation by default but are
    recursively expanded to sub-dictionaries for any Serializable field.
    键对应字段名，值默认为字段值的字符串表示(repr)，但如果字段本身也是 Serializable，则递归展开为子字典。
    """
    def to_dict(self):
        d = dict()
        # 遍历对象的所有属性 (__dict__)
        for (key, value) in self.__dict__.items():
            # 跳过 Python 的内置属性
            if key not in _ignored_keys:
                # 如果属性值也是 Serializable 的子类，递归调用 to_dict
                if isinstance(value, Serializable):
                    d[key] = value.to_dict()
                else:
                    # 否则，将值转换为字符串表示 (repr)
                    d[key] = repr(value)
        return d

    # 从字典恢复对象属性
    def from_dict(self, dictionary):
        for (key, value) in dictionary.items():
            # 只有当对象确实有这个属性时才恢复
            if key in self.__dict__:
                # 如果属性是 Serializable 对象，调用它的 from_config (这里应该是 from_dict 的笔误，或者是别处定义的方法)
                if isinstance(value, Serializable):
                    self.__dict__[key].from_config(dictionary)
                else:
                    self.__dict__[key] = value


# ==========================================
# 函数: serialize
# 作用: 全局通用的序列化函数，用于将任意对象转为可存盘的字典格式。
# ==========================================
def serialize(obj):
    """
        Serialize any object to a dictionary, so that it can be dumped easily to a JSON file.
        将任何对象序列化为字典，以便轻松转储为 JSON 文件。

     Four rules are applied (应用四条规则):
        - To be able to recreate the object, specify its class, or its spec id if the object is an Env.
          为了重建对象，记录其类名；如果是环境，记录 spec id。
        - If the object has a config dictionary field, use it. It is assumed that this config suffices to recreate a similar object.
          如果对象有 config 字段，直接使用它（假设 config 足够重建对象）。
        - If the object is Serializable, use its recursive conversion to a dictionary.
          如果对象是 Serializable，使用递归转换。
        - Else, use its __dict__ by applying repr() on its values
          否则，使用 repr() 处理其 __dict__ 中的值。
    :param obj: an object
    :return: a dictionary describing the object
    """
    # 规则 1: 如果对象有 config 属性（例如继承自 Configurable 的 Agent），直接保存 config
    if hasattr(obj, "config"):
        d = obj.config
    # 规则 2: 如果对象是 Serializable 实例
    elif isinstance(obj, Serializable):
        d = obj.to_dict()
    # 规则 3: 普通对象，暴力保存所有属性
    else:
        d = {key: repr(value) for (key, value) in obj.__dict__.items()}
    
    # 记录对象的类路径（例如 'agents.dqn.DQNAgent'），以便反序列化时知道实例化哪个类
    d['__class__'] = repr(obj.__class__)
    
    # 特殊处理 Gymnasium 环境对象
    if isinstance(obj, Env):
        # 记录环境 ID (例如 'highway-v0')
        d['id'] = obj.spec.id
        # 记录需要导入的模块
        d['import_module'] = getattr(obj, "import_module", None)
    return d