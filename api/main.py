import os
import time
import uuid
from contextlib import asynccontextmanager

import session.models  # noqa: F401  确保 ORM 模型注册到 Base
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.context import request_id_var, request_start_time_var
from api.exceptions.business import BusinessException
from api.middleware.middleware import LoggingMiddleware
from api.routers import health, chat, auth
from utils.db import aclose_db, ainit_db
from utils.logger_handler import logger, shutdown_logging
from utils.redis_client import aclose_redis


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """应用生命周期管理：启动时异步初始化表结构，停机时释放异步连接池并刷空日志。"""
    await ainit_db()
    yield
    await aclose_redis()
    await aclose_db()
    shutdown_logging()


app = FastAPI(
    title="SmartSweepAgent API",
    description="智扫通机器人智能客服后端服务",
    version="0.5.0",
    lifespan=lifespan,
)

# 开发阶段允许本地来源, 生产环境可通过 CORS_ORIGINS（逗号分隔）扩展域名
origins = [
    "http://localhost:5173",    # vite默认端口
    "http://localhost:5174",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:5174",
]
extra_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
for origin in extra_origins:
    if origin not in origins:
        origins.append(origin)

app.include_router(health.router, prefix="/api", tags=["health"])
app.include_router(chat.router, prefix="/api", tags=["chat"])
app.include_router(auth.router, prefix="/api/auth", tags=["auth"])

app.add_middleware(LoggingMiddleware)


# 注册HTTP 中间件，对所有进入应用的请求都生效
@app.middleware("http")
async def add_request_context(request: Request, call_next):
    # 从请求头X-Request-ID中提取请求ID, 若没有则用UUID前8位生成
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
    # 将二者存入ContextVar, 供后续业务逻辑和异常处理器使用
    request_id_var.set(request_id)
    request_start_time_var.set(time.time())

    # 调用下一个中间件或路由
    response = await call_next(request)

    # 响应返回前, 把request_id 和 请求耗时 写入响应头
    response.headers["X-Request-ID"] = request_id
    elapsed = (time.time() - request_start_time_var.get()) * 1000
    response.headers["X-Elapsed-Ms"] = f"{elapsed:.2f}"

    return response


# Starlette 后注册的中间件位于最外层，确保错误响应也携带 CORS 头
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,      # 允许的来源
    allow_credentials=True,     # 允许携带 Cookie (JWT 存 Cookie 时需要)
    allow_methods=["*"],        # 允许所有 HTTP 方法(GET……)
    allow_headers=["*"],        # 允许所有的请求头(包括 Authorization)
)


# 捕获业务异常
@app.exception_handler(BusinessException)
async def business_exception_handler(request: Request, exc: BusinessException):
    request_id = request_id_var.get()
    elapsed = (time.time() - request_start_time_var.get()) * 1000

    logger.warning(f"[business_error] code={exc.code}, message={exc.message}, request_id={request_id}")

    return JSONResponse(
        status_code=exc.code if 400 <= exc.code < 600 else 400,
        content={
            "code": exc.code,
            "message": exc.message,
            "data": exc.data,
            "request_id": request_id,
            "elapsed_ms": round(elapsed, 2),
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """统一格式化 422 参数校验错误，避免 Pydantic v2 ctx 中的异常对象破坏 JSON 序列化。"""
    request_id = request_id_var.get()
    elapsed = (time.time() - request_start_time_var.get()) * 1000

    sanitized_errors = []
    messages = []
    for err in exc.errors():
        loc = [str(item) for item in err.get("loc", ())]
        msg = str(err.get("msg", "参数无效"))
        err_type = str(err.get("type", "validation_error"))
        sanitized_errors.append({
            "loc": loc,
            "msg": msg,
            "type": err_type,
        })
        field = ".".join(loc)
        messages.append(f"{field}: {msg}" if field else msg)

    summary = "；".join(messages) if messages else "请求参数格式不正确"
    return JSONResponse(
        status_code=422,
        content={
            "code": 422,
            "message": f"请求参数校验失败: {summary}",
            "data": {"errors": sanitized_errors},
            "request_id": request_id,
            "elapsed_ms": round(elapsed, 2),
        },
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    request_id = request_id_var.get()
    elapsed = (time.time() - request_start_time_var.get()) * 1000

    if isinstance(exc.detail, dict):
        message = exc.detail.get("message", "请求处理失败")
        data = exc.detail.get("data")
    else:
        message = str(exc.detail) if exc.detail else "请求处理失败"
        data = None

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": exc.status_code,
            "message": message,
            "data": data,
            "request_id": request_id,
            "elapsed_ms": round(elapsed, 2),
        },
        headers=exc.headers,
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    request_id = request_id_var.get()
    elapsed = (time.time() - request_start_time_var.get()) * 1000

    logger.error(f"[server_error] {type(exc).__name__}: {exc}, request_id={request_id}", exc_info=True)

    return JSONResponse(
        status_code=500,
        content={
            "code": 500,
            "message": "服务内部错误，请稍后重试",
            "data": None,
            "request_id": request_id,
            "elapsed_ms": round(elapsed, 2),
        },
    )


@app.get("/")
async def root():
    return {
        "message": "SmartSweepAgent API is running",
        "version": "0.5.0",
        "docs": "/docs",
        "health": "/api/health",
        "chat": "/api/chat",
    }
