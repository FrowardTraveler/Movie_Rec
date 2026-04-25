"""使用 pydantic-settings 进行配置管理"""

from typing import Optional, List
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """应用配置"""

    # 应用配置
    app_name: str = "FunRec Movie Recommender"
    app_version: str = "0.1.0"
    debug: bool = True   #调试模式，开发环境 True ,生产环境 False

    # 数据库配置： postgreSQL 数据库连接字符串，格式为 postgresql://用户名:密码@主机:端口/数据库名
    database_url: str = "postgresql://funrec:funrec123@localhost:5432/funrec_db"

    # Redis 配置： Redis 连接地址，格式为 redis://主机:端口/数据库编号
    redis_url: str = "redis://localhost:6379/0"
    redis_ttl: int = 600  # 缓存过期时间：10分钟

    # Elasticsearch 配置： Elasticsearch 服务地址，用于电影数据的索引和搜索
    elasticsearch_url: str = "http://localhost:9200"

    # 安全配置  ： JWT 密钥、算法和过期时间
    secret_key: str = "your-secret-key-change-in-production-please-use-long-random-string"  #JWT 签名密钥，生产环境应使用长随机字符串
    algorithm: str = "HS256" #JWT 算法，默认使用 HMAC SHA-25
    access_token_expire_minutes: int = 10080  # 7天 (7 * 24 * 60) #访问令牌过期时间（分钟），默认 7 天

    # 文件上传配置
    max_poster_size_mb: int = 5 #海报图片最大大小（MB
    allowed_poster_types: List[str] = ["image/png", "image/jpeg"]

    # API 配置
    api_prefix: str = "/api"  #API 路由前缀，所有 API 接口都会以 /api 开头

    # 数据路径 - 使用环境变量或默认值
    # Docker 环境: /data (从主机挂载)
    # 本地环境: 数据集的绝对路径
    data_dir: str = "/data"  #数据存储目录，Docker 环境下从主机挂载
    poster_dir: str = "/data/image" #海报图片存储目录
    
    # 分页配置
    default_page_size: int = 20  #默认分页大小
    max_page_size: int = 100  #最大分页大小，防止请求过多数据

    # 推荐系统配置
    recall_candidate_size: int = 1000      # 召回候选集大小
    ranking_candidate_size: int = 200      # 精排候选集大小
    reranking_result_size: int = 50        # 重排序结果大小
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

# 全局配置实例
settings = Settings()
