import os
from pathlib import Path

from dotenv import load_dotenv

# TODO: 这不是一个好的实践方式
load_dotenv("../.env")

class Config:
    """路径配置"""  
    # 临时目录，用于存储处理后的数据和模型，从环境变量 FUNREC_PROCESSED_DATA_PATH 获取路径
    TEMP_DIR = Path(os.getenv("FUNREC_PROCESSED_DATA_PATH")) / "web_project"
    # 原始数据集目录，从环境变量 FUNREC_RAW_DATA_PATH 获取路径
    DATASET_DIR = Path(os.getenv("FUNREC_RAW_DATA_PATH"))
    
    # 确保临时目录存在
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    SAVED_MODELS_DIR = TEMP_DIR / "saved_models"
    # 确保保存模型的目录存在
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    # 特征工程配置
    MAX_SEQ_LEN = 10       # 最大序列长度，用于限制输入序列的最大长度
    EMB_DIM = 16           # 嵌入维度，定义词向量的维度大小
    NEG_SAMPLE_SIZE = 20   # 负采样大小，用于负采样时的负采样数量
    
    # 训练配置
    BATCH_SIZE = 128 # 批次大小，用于训练时的批次大小
    EPOCHS = 3     # 训练轮数，用于训练时的轮数
    LEARNING_RATE = 0.001 # 学习率，用于训练时的学习率
    
    # 模型部署目录（用于在线服务加载模型）
    DEPLOY_DIR = TEMP_DIR / "deployed_models"
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    
    # Redis 配置，从环境变量获取 REDIS_URL ,默认为本地 Redis
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    
    # 特征存储键名
    USER_PROFILE_PREFIX = "user:{}:profile" # 用户特征键名前缀，用于存储用户特征
    USER_HISTORY_PREFIX = "user:{}:history" # 用户历史键名前缀，用于存储用户历史行为
    
    # 文件路径 - 召回模型 (YoutubeDNN)
    TRAIN_DATA_PATH = TEMP_DIR / "train_eval_sample_final.pkl" # 召回模型训练数据路径
    FEATURE_DICT_PATH = TEMP_DIR / "feature_dict.pkl" # 特征字典路径
    VOCAB_DICT_PATH = TEMP_DIR / "vocab_dict.pkl" # 词汇表字典路径  
    ITEM_EMB_PATH = TEMP_DIR / "item_embeddings.npy" # 物品嵌入向量文件路径
    MOVIE_IDS_PATH = TEMP_DIR / "movie_ids.npy" # 电影ID文件路径
    
    # 文件路径 - 精排模型 (DeepFM)
    RANKING_TRAIN_DATA_PATH = TEMP_DIR / "ranking_train_eval_sample.pkl" # 精排模型训练数据路径
    RANKING_FEATURE_DICT_PATH = TEMP_DIR / "ranking_feature_dict.pkl" # 精排模型特征字典路径
    RANKING_VOCAB_DICT_PATH = TEMP_DIR / "ranking_vocab_dict.pkl" # 精排模型词汇表字典路径
    RANKING_MODEL_PATH = SAVED_MODELS_DIR / "ranking_model" # 精排模型保存路径

config = Config() # 创建配置实例
