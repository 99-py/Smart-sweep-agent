from pydantic import BaseModel, Field, field_validator


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64, description="用户名")
    password: str = Field(..., min_length=6, max_length=72, description="密码, 至少6位且不超过72字节")

    @field_validator("password")
    @classmethod
    def validate_password_bytes(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("密码长度不能超过72字节")
        return value

class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64, description="用户名")
    password: str = Field(..., min_length=1, max_length=72, description="密码")

    @field_validator("password")
    @classmethod
    def validate_password_bytes(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("密码长度不能超过72字节")
        return value

class TokenData(BaseModel):
    access_token: str = Field(..., description="JWT token")
    token_type: str = Field(default="bearer", description="token类型")
    expires_in: int = Field(..., description="token过期时间(秒)")

class UserInfo(BaseModel):
    user_id: str = Field(..., description="用户ID")
    username: str = Field(..., description="用户名")
    created_at: str = Field(..., description="注册时间")











