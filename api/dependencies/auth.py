from typing import Optional
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession
from api.exceptions.business import UnauthorizedException
from session.session_manager import session_manager
from utils.db import get_async_db
from utils.jwt_handler import decode_access_token


security = HTTPBearer(auto_error=False)


# 强制性认证(必须登录才能使用的接口)
async def get_current_user(
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
        db: AsyncSession = Depends(get_async_db),
):
    if not credentials:
        raise UnauthorizedException("未提供认证令牌")

    payload = decode_access_token(credentials.credentials)
    if not payload:
        raise UnauthorizedException("令牌无效或已过期")

    user_id = payload.get("sub")
    if not user_id:
        raise UnauthorizedException("令牌数据异常")

    user = await session_manager.aget_user(db=db, user_id=user_id)
    if not user or not user.is_active:
        raise UnauthorizedException("用户不存在或已禁用")

    return user


# 可选性认证(支持匿名访问, 又想给登录用户提供额外功能的接口)
async def get_current_user_optional(
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
        db: AsyncSession = Depends(get_async_db),
):
    if not credentials:
        return None

    payload = decode_access_token(credentials.credentials)
    if not payload:
        return None

    user_id = payload.get("sub")
    if not user_id:
        return None

    user = await session_manager.aget_user(db=db, user_id=user_id)
    if not user or not user.is_active:
        return None

    return user
