import json
import os
import redis
from mongoengine import connect

# ==============================================================================
# 1. Config: 初始化为空字典，后续使用 update() 填充
# 这样所有 import 过去的文件都能看到更新后的内容，因为引用地址没变
# ==============================================================================
config = {} 

# ==============================================================================
# 2. Redis: 使用代理类 (Lazy Proxy)
# 解决 rd 在 import * 时为 None，而 init_common 后其他文件拿不到新连接的问题
# ==============================================================================
class LazyRedis:
    def __init__(self):
        self.real_redis = None
    
    def connect(self, host, port, db):
        self.real_redis = redis.StrictRedis(host=host, port=port, db=db)
        
    def __getattr__(self, item):
        # 拦截所有方法调用（如 lrange, set, get），转发给真实的 redis 对象
        if self.real_redis is None:
            raise RuntimeError("Redis尚未连接，请先在 main.py 中调用 init_common()")
        return getattr(self.real_redis, item)

rd = LazyRedis()

_global_dict = {}

# 常量定义
NEWS_HOT_VAL_LIST_RANKED = "newsHotListRanked"
NEWS_CHANNEL_TOP_K = "newsChannelTopK"
NEWS_HOT_MAP = "newsHotMap"
NEWS_UTILS = "news_utils"
WORD_EMBEDDING_PATH = "word_embedding_path"
MODEL_WEIGHTS_PATH = "model_weights_path"
DICT_PATH = "dict_path"
WORD_EMBEDDING_MATRIX = "word_embedding_matrix"
WORD2IDX = "word2idx"
IDX2WORD = "idx2word"
RANK_MODEL = "RANK_MODEL"
NEWS_ID2IDX = "NEWS_ID2IDX"

def init_common():
    global _global_dict
    _global_dict = {}
    print("加载配置文件")
    
    # 路径处理
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, "config.json")
    if not os.path.exists(config_path):
        config_path = "./config.json"
    
    assert os.path.exists(config_path), f"配置文件不存在: {config_path}"
    
    with open(config_path, mode="r", encoding="utf-8") as file:
        data = json.load(file)
        # 【核心修复】原地更新字典，不改变内存地址，解决 NoneType 报错
        config.clear()
        config.update(data)
        
    print("连接数据库")
    # 【核心修复】通过代理对象连接，不重新赋值 rd 变量
    rd.connect(host=config["DBConfig"]["redis"]["host"], 
               port=config["DBConfig"]["redis"]["port"], 
               db=0)
    
    connect(config["DBConfig"]["mongoDB"]["name"], alias="default")

def set_val(key: str, val: object):
    _global_dict[key] = val

def get_val(key):
    # 使用 .get() 避免 KeyError
    return _global_dict.get(key)