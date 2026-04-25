"""
召回策略基类

定义所有召回策略的抽象接口。
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any

class RecallStrategy(ABC):
    """召回策略抽象基类"""
    
    @abstractmethod
    async def recall(self, user_context: Dict[str, Any], k: int) -> List[Dict[str, Any]]:
        """
        执行召回
        
        该方法是一个异步方法，用于根据用户上下文信息召回相关的物品（如电影）。
        它接收用户特征和历史记录作为输入，返回指定数量的召回结果。
        Args:
            user_context: 包含用户特征和历史的字典
                - 该字典可能包含用户的浏览历史、评分记录、偏好等信息
                - 类型为 Dict[str, Any]，表示键为字符串，值可以是任意类型
            k: 要召回的物品数量
            
                - 类型为整数，指定需要返回的物品数量
                - 例如设置为5表示返回5个最相关的物品
        Returns:
            召回物品列表（包含 movie_id、score 等的字典）
                - 返回一个列表，列表中的每个元素是一个字典
                - 每个字典至少包含 movie_id（物品ID）和 score（相关性分数）等字段
                - 类型为 List[Dict[str, Any]]
        """
        pass

