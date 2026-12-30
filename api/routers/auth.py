import uuid
from datetime import timedelta
import anyio
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from api.dependencies.auth import get_current_user
from api.dependencies.rate_limit import auth_rate_limit
from api.exceptions.business import BusinessException
from api.context import request_id_var
from api.schemas.auth import LoginRequest, RegisterRequest, TokenData, UserInfo
from api.schemas.response import ApiResponse
from session.session_manager import session_manager
from utils.config_handler import auth_conf
from utils.db import get_async_db
from utils.jwt_handler import create_access_token
from utils.password_handler import hash_password, verify_password

router = APIRouter()


@router.post("/register", response_model=ApiResponse, status_code=201)
async def register(
        request: RegisterRequest,
        db: AsyncSession = Depends(get_async_db),
        _: None = Depends(auth_rate_limit),
):
    existing = await session_manager.aget_user_by_username(db=db, username=request.username)
    if existing:
        raise BusinessException(code=409, message="用户名已存在")

    # bcrypt 为 CPU 密集型计算，卸载到工作线程避免阻塞事件循环
    password_hash = await anyio.to_thread.run_sync(hash_password, request.password)
    user = await session_manager.acreate_user(
        db=db,
        user_id=str(uuid.uuid4()),
        username=request.username,
        password_hash=password_hash,
    )

    return ApiResponse(
        code=201,
        message="注册成功",
        data={"user_id": user.id, "username": user.username},
        request_id=request_id_var.get(),
    )


@router.post("/login", response_model=ApiResponse)
async def login(
        request: LoginRequest,
        db: AsyncSession = Depends(get_async_db),
        _: None = Depends(auth_rate_limit),
):
    user = await session_manager.aget_user_by_username(db=db, username=request.username)
    password_ok = False
    if user:
        password_ok = await anyio.to_thread.run_sync(
            verify_password,
            request.password,
            user.password_hash,
        )

    if not user or not password_ok:
        raise BusinessException(code=401, message="用户名或密码错误")

    if not user.is_active:
        raise BusinessException(code=403, message="账号已禁用")

    expire_minutes = auth_conf.get("access_token_expire_minutes", 60)
    access_token = create_access_token(
        data={"sub": user.id, "username": user.username},
        expires_delta=timedelta(minutes=expire_minutes),
    )

    return ApiResponse(
        code=200,
        message="登录成功",
        data=TokenData(
            access_token=access_token,
            token_type="bearer",
            expires_in=expire_minutes * 60,
        ),
        request_id=request_id_var.get(),
    )


@router.get("/me", response_model=ApiResponse)
async def get_me(current_user=Depends(get_current_user)):
    return ApiResponse(
        code=200,
        message="获取用户信息成功",
        data=UserInfo(
            user_id=current_user.id,
            username=current_user.username,
            created_at=current_user.created_at.isoformat(),
        ),
        request_id=request_id_var.get(),
    )
