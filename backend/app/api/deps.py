"""API 依赖注入"""

from typing import Generator
from app.database import SessionLocal


def get_db() -> Generator:
    """提供一个数据库会话的依赖注入功能，用于在请求处理期间创建和关闭数据库会话"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
