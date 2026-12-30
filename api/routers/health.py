"""
    服务与依赖组件健康检查（Database / Redis / Chroma 向量库）
"""
import os
import sqlite3
import time
import anyio
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text
from api.context import request_id_var, request_start_time_var
from utils.config_handler import chroma_conf
from utils.db import async_db_session_scope
from utils.path_tool import get_abs_path
from utils.redis_client import get_async_redis

router = APIRouter()


async def _check_database() -> dict:
    try:
        async with async_db_session_scope() as db:
            await db.execute(text("SELECT 1"))
        return {"status": "ok"}
    except Exception as exc:
        return {"status": "error", "error": type(exc).__name__}


async def _check_redis() -> dict:
    try:
        client = await get_async_redis()
        if not client:
            return {"status": "degraded", "detail": "unavailable"}
        await client.ping()
        return {"status": "ok"}
    except Exception as exc:
        return {"status": "degraded", "error": type(exc).__name__}


def _check_chroma() -> dict:
    persist_dir = chroma_conf["persist_directory"]
    if not os.path.isabs(persist_dir):
        persist_dir = get_abs_path(persist_dir)

    db_file = os.path.join(persist_dir, "chroma.sqlite3")
    if not os.path.exists(db_file):
        return {"status": "empty", "documents": 0}

    conn = None
    try:
        conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, timeout=2.0)
        cursor = conn.execute("SELECT COUNT(*) FROM embeddings")
        row = cursor.fetchone()
        count = int(row[0]) if row else 0
        return {"status": "ok" if count > 0 else "empty", "documents": count}
    except Exception as exc:
        return {"status": "error", "error": type(exc).__name__}
    finally:
        if conn is not None:
            conn.close()


@router.get("/health")
async def health_check():
    db_status = await _check_database()
    redis_status = await _check_redis()
    chroma_status = await anyio.to_thread.run_sync(_check_chroma)

    components = {
        "database": db_status,
        "redis": redis_status,
        "chroma": chroma_status,
    }

    if db_status["status"] == "error":
        http_status = 503
        overall = "error"
        message = "数据库不可用"
    elif redis_status["status"] != "ok" or chroma_status["status"] != "ok":
        http_status = 200
        overall = "degraded"
        message = "服务可用（部分组件处于降级或未初始化状态）"
    else:
        http_status = 200
        overall = "ok"
        message = "服务正常"

    request_id = request_id_var.get()
    start_time = request_start_time_var.get()
    elapsed = (time.time() - start_time) * 1000 if start_time else 0.0

    return JSONResponse(
        status_code=http_status,
        content={
            "code": http_status,
            "status": overall,
            "message": message,
            "data": {
                "status": overall,
                "components": components,
            },
            "request_id": request_id,
            "elapsed_ms": round(elapsed, 2),
        },
    )
