from abc import ABC, abstractmethod
from typing import Optional
from langchain_core.embeddings import Embeddings
from langchain_community.chat_models.tongyi import BaseChatModel
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.chat_models.tongyi import ChatTongyi
from utils.config_handler import rag_conf


# ABC是个抽象基类, 只能被继承
class BaseModelFactory(ABC):
    @abstractmethod
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        pass


class ChatModelFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        return ChatTongyi(
            model=rag_conf["chat_model_name"],
            streaming=True,
        )


class EmbeddingModelFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        return DashScopeEmbeddings(model=rag_conf["embedding_model_name"])


_chat_model = None
_embedding_model = None


def get_chat_model():
    """惰性初始化对话模型单例，避免模块导入阶段强依赖 DASHSCOPE_API_KEY。"""
    global _chat_model
    if _chat_model is None:
        _chat_model = ChatModelFactory().generator()
    return _chat_model


def get_embedding_model():
    """惰性初始化向量模型单例，避免模块导入阶段强依赖 DASHSCOPE_API_KEY。"""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = EmbeddingModelFactory().generator()
    return _embedding_model


def __getattr__(name: str):
    """PEP 562 模块级兼容属性：按需懒加载 chat_model / embedding_model。"""
    if name == "chat_model":
        return get_chat_model()
    if name == "embedding_model":
        return get_embedding_model()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
