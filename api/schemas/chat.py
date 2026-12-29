"""
   定义请求结构
   定义响应结构
   避免接口里到处些裸字典
"""
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="用户输入的问题")
    session_id: Optional[str] = Field(default=None, max_length=64, description="会话ID")

    @field_validator("query")
    @classmethod
    def validate_query_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("问题不能为空")
        return value


class ChatResponse(BaseModel):
    answer: str = Field(..., description="智能客服回答")
    session_id: str = Field(..., description="会话ID")


class ChatMessageResponse(BaseModel):
    role: str = Field(..., description="消息角色, user or assistant")
    content: str = Field(..., description="消息内容")



