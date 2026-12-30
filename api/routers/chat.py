"""
    接收用户问题
    获取/创建session
    异步调用Agent
    返回答案
"""
import asyncio
import json
import time

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from api.dependencies.rate_limit import rate_limit
from api.context import (
    request_id_var,
    request_start_time_var,
    current_user_id_var,
    current_session_id_var,
)
from api.schemas.chat import ChatRequest
from api.schemas.response import ChatApiResponse, ChatData, ApiResponse
from session.session_manager import session_manager
from utils.config_handler import agent_conf
from utils.db import async_db_session_scope, get_async_db
from utils.logger_handler import logger
from api.dependencies.auth import get_current_user, get_current_user_optional
from api.exceptions.business import (
    SessionNotFoundException,
    AgentException,
    ForbiddenException,
    RateLimitException,
)


router = APIRouter()


def _verify_session_access(session, current_user):
    if session.user_id is not None:
        if current_user is None or current_user.id != session.user_id:
            raise ForbiddenException("无权访问该会话")


def _sse_event(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


_agent = None
_async_chat_semaphore: asyncio.Semaphore | None = None


def get_agent():
    """惰性初始化 ReactAgent，避免模块导入阶段即依赖模型配置和外部密钥。"""
    global _agent
    if _agent is None:
        from agent.react_agent import ReactAgent
        _agent = ReactAgent()
    return _agent


def _get_async_chat_semaphore() -> asyncio.Semaphore:
    """协程级并发舱壁信号量，等待槽位期间不占用任何操作系统线程。"""
    global _async_chat_semaphore
    if _async_chat_semaphore is None:
        max_concurrent = max(1, int(agent_conf.get("max_concurrent_chats", 20)))
        _async_chat_semaphore = asyncio.Semaphore(max_concurrent)
    return _async_chat_semaphore


async def _acquire_chat_slot() -> asyncio.Semaphore:
    semaphore = _get_async_chat_semaphore()
    timeout = float(agent_conf.get("chat_acquire_timeout_seconds", 15))
    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=timeout)
    except asyncio.TimeoutError:
        raise RateLimitException(
            message="当前咨询人数较多，请稍后再试",
            data={"retry_after": 5},
        )
    return semaphore


async def _aload_chat_context(session_id: str | None, user_id: str | None, current_user):
    """在异步短事务内完成会话查询、归属校验和历史提取，立即归还数据库连接。"""
    async with async_db_session_scope() as db:
        session = await session_manager.aget_or_create_session(
            db=db,
            session_id=session_id,
            user_id=user_id,
        )
        _verify_session_access(session, current_user)
        history = await session_manager.aget_messages(
            db=db,
            session_id=session.id,
        )
        history_data = [
            {"role": item.role, "content": item.content}
            for item in history
        ]
        return session.id, history_data


async def _asave_turn(session_id: str, user_content: str, assistant_content: str):
    """在异步短单事务内原子写入用户提问与助手回复。"""
    async with async_db_session_scope() as db:
        await session_manager.aadd_turn_messages(
            db=db,
            session_id=session_id,
            user_content=user_content,
            assistant_content=assistant_content,
        )


@router.post("/chat", response_model=ChatApiResponse)
async def chat(
        request: ChatRequest,
        _: None = Depends(rate_limit),
        current_user=Depends(get_current_user_optional),
):
    start_time = request_start_time_var.get()
    request_id = request_id_var.get()
    user_id = current_user.id if current_user else None

    # 阶段 1：异步短事务读取并立即释放数据库连接
    session_id, history_data = await _aload_chat_context(request.session_id, user_id, current_user)

    # 阶段 2：零数据库连接占用、零线程常驻的异步 LLM 推理期
    semaphore = await _acquire_chat_slot()
    uid_token = current_user_id_var.set(user_id)
    sid_token = current_session_id_var.set(session_id)
    try:
        response_chunks = []
        async for chunk in get_agent().aexecute_stream(
            query=request.query,
            history=history_data,
        ):
            response_chunks.append(chunk)

        answer = "".join(response_chunks).strip()
    except Exception as e:
        logger.error(f"[chat] Agent执行失败: {e}", exc_info=True)
        raise AgentException(message="智能体服务暂时不可用，请稍后重试")
    finally:
        current_user_id_var.reset(uid_token)
        current_session_id_var.reset(sid_token)
        semaphore.release()

    if not answer:
        answer = "抱歉, 我暂时无法回答这个问题"

    # 阶段 3：异步短事务原子落库
    await _asave_turn(session_id, request.query, answer)

    elapsed = (time.time() - start_time) * 1000

    return ChatApiResponse(
        code=200,
        message="success",
        data=ChatData(
            answer=answer,
            session_id=session_id,
        ),
        request_id=request_id,
        elapsed_ms=round(elapsed, 2),
    )


# 原生异步 SSE 流式输出
@router.post("/chat/stream")
async def chat_stream(
        request: ChatRequest,
        _: None = Depends(rate_limit),
        current_user=Depends(get_current_user_optional),
):
    request_id = request_id_var.get()
    start_time = request_start_time_var.get()
    user_id = current_user.id if current_user else None

    session_id, history_data = await _aload_chat_context(request.session_id, user_id, current_user)
    semaphore = await _acquire_chat_slot()

    async def event_generator():
        answer_chunks = []
        persisted = False
        interrupted = False
        # 原生异步生成器始终运行在当前协程 Task Context 内，可直接安全 set/reset ContextVar
        uid_token = current_user_id_var.set(user_id)
        sid_token = current_session_id_var.set(session_id)

        try:
            yield _sse_event({
                "type": "session",
                "session_id": session_id,
                "request_id": request_id,
            })

            async for event in get_agent().aexecute_event_stream(
                query=request.query,
                history=history_data,
            ):
                event_type = event.get("type")
                content = event.get("content", "")

                if event_type == "thinking":
                    yield _sse_event({
                        "type": "thinking",
                        "content": content,
                    })
                elif event_type == "answer":
                    answer_chunks.append(content)
                    yield _sse_event({
                        "type": "answer",
                        "content": content,
                    })

            answer = "".join(answer_chunks).strip()
            if not answer:
                answer = "抱歉, 我暂时无法回答这个问题"
                yield _sse_event({
                    "type": "answer",
                    "content": answer,
                })

            await _asave_turn(session_id, request.query, answer)
            persisted = True

            elapsed = (time.time() - start_time) * 1000
            yield _sse_event({
                "type": "done",
                "request_id": request_id,
                "elapsed_ms": round(elapsed, 2),
            })

        except (GeneratorExit, asyncio.CancelledError):
            interrupted = True
            raise
        except Exception as e:
            logger.error(f"[chat_stream] Agent执行失败:{e}", exc_info=True)
            yield _sse_event({
                "type": "error",
                "message": "智能体服务暂时不可用，请稍后重试",
            })
        finally:
            if interrupted and not persisted and answer_chunks:
                partial_answer = "".join(answer_chunks).strip() + "\n\n[生成已中断]"
                try:
                    await asyncio.shield(_asave_turn(session_id, request.query, partial_answer))
                    persisted = True
                except Exception as save_exc:
                    logger.warning(f"[chat_stream] 中断后保存部分回答失败: {save_exc}")
            current_user_id_var.reset(uid_token)
            current_session_id_var.reset(sid_token)
            semaphore.release()

    try:
        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Request-ID": request_id,
            },
        )
    except Exception:
        semaphore.release()
        raise


@router.get("/session/{session_id}/messages")
async def get_session_messages(
        session_id: str,
        db: AsyncSession = Depends(get_async_db),
        current_user=Depends(get_current_user_optional),
):
    request_id = request_id_var.get()
    start_time = request_start_time_var.get()

    session = await session_manager.aget_session(db=db, session_id=session_id)
    if not session:
        raise SessionNotFoundException(session_id=session_id)

    _verify_session_access(session, current_user)

    messages = await session_manager.aget_messages(
        db=db,
        session_id=session_id,
    )

    elapsed = (time.time() - start_time) * 1000
    return ApiResponse(
        code=200,
        message="success",
        data={
            "session_id": session_id,
            "messages": [
                {
                    "role": message.role,
                    "content": message.content,
                    "created_at": message.created_at.isoformat(),
                }
                for message in messages
            ],
        },
        request_id=request_id,
        elapsed_ms=round(elapsed, 2),
    )


@router.get("/sessions")
async def list_sessions(
        db: AsyncSession = Depends(get_async_db),
        current_user=Depends(get_current_user),
):
    request_id = request_id_var.get()
    start_time = request_start_time_var.get()

    sessions = await session_manager.alist_sessions(db=db, user_id=current_user.id)

    elapsed = (time.time() - start_time) * 1000
    return ApiResponse(
        code=200,
        message="success",
        data={
            "sessions": [
                {
                    "id": session.id,
                    "title": session.title,
                    "created_at": session.created_at.isoformat(),
                    "updated_at": session.updated_at.isoformat(),
                }
                for session in sessions
            ],
        },
        request_id=request_id,
        elapsed_ms=round(elapsed, 2),
    )


@router.delete("/session/{session_id}")
async def delete_session(
        session_id: str,
        db: AsyncSession = Depends(get_async_db),
        current_user=Depends(get_current_user_optional),
):
    request_id = request_id_var.get()
    start_time = request_start_time_var.get()

    session = await session_manager.aget_session(db=db, session_id=session_id)
    if not session:
        raise SessionNotFoundException(session_id=session_id)

    _verify_session_access(session, current_user)

    success = await session_manager.adelete_session(
        db=db,
        session_id=session_id,
    )

    elapsed = (time.time() - start_time) * 1000
    return ApiResponse(
        code=200,
        message="success" if success else "删除失败",
        data={
            "session_id": session_id,
            "success": success,
        },
        request_id=request_id,
        elapsed_ms=round(elapsed, 2),
    )
