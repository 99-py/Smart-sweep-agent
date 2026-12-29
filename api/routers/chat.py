"""
    接收用户问题
    获取/创建session
    调用Agent
    返回答案
"""
import json
import threading
import time

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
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
from utils.db import db_session_scope, get_db
from utils.logger_handler import logger
from api.dependencies.auth import get_current_user, get_current_user_optional
from api.exceptions.business import (
    SessionNotFoundException,
    AgentException,
    ForbiddenException,
    RateLimitException,
)


router = APIRouter()

# 匿名会话没有归属人, 谁持有session_id谁就能访问, 一旦会话绑定用户, 就只有本人能碰, 既保证了匿名聊天的可用性, 又堵死了越权
def _verify_session_access(session, current_user):
    if session.user_id is not None:
        if current_user is None or current_user.id != session.user_id:
            raise ForbiddenException("无权访问该会话")


# SSE格式化函数
def _sse_event(data: dict) -> str:
    """
        SSE 实际传输格式是：
            data: {"type":"thinking","content":"正在检索知识库..."}

            data: {"type":"answer","content":"小户型"}

            data: {"type":"done"}
        每个事件后面要有两个换行。 否则浏览器端的 reader 可能无法正确识别一个事件结束
    """
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


_agent = None
_chat_semaphore = None
_chat_semaphore_lock = threading.Lock()


def get_agent():
    """惰性初始化 ReactAgent，避免模块导入阶段即依赖模型配置和外部密钥。"""
    global _agent
    if _agent is None:
        from agent.react_agent import ReactAgent
        _agent = ReactAgent()
    return _agent


def _get_chat_semaphore() -> threading.BoundedSemaphore:
    """并发舱壁信号量，防止慢速 LLM 请求耗尽线程池影响登录和查询接口。"""
    global _chat_semaphore
    if _chat_semaphore is None:
        with _chat_semaphore_lock:
            if _chat_semaphore is None:
                max_concurrent = max(1, int(agent_conf.get("max_concurrent_chats", 20)))
                _chat_semaphore = threading.BoundedSemaphore(max_concurrent)
    return _chat_semaphore


def _acquire_chat_slot() -> threading.BoundedSemaphore:
    semaphore = _get_chat_semaphore()
    timeout = float(agent_conf.get("chat_acquire_timeout_seconds", 15))
    if not semaphore.acquire(timeout=timeout):
        raise RateLimitException(
            message="当前咨询人数较多，请稍后再试",
            data={"retry_after": 5},
        )
    return semaphore


def _load_chat_context(session_id: str | None, user_id: str | None, current_user):
    """在短生命周期事务内完成会话查询、归属校验和历史提取，立即归还数据库连接。"""
    with db_session_scope() as db:
        session = session_manager.get_or_create_session(
            db=db,
            session_id=session_id,
            user_id=user_id,
        )
        _verify_session_access(session, current_user)
        history = session_manager.get_messages(
            db=db,
            session_id=session.id,
        )
        history_data = [
            {"role": item.role, "content": item.content}
            for item in history
        ]
        return session.id, history_data


def _save_turn(session_id: str, user_content: str, assistant_content: str):
    """在短生命周期单事务内原子写入用户提问与助手回复。"""
    with db_session_scope() as db:
        session_manager.add_turn_messages(
            db=db,
            session_id=session_id,
            user_content=user_content,
            assistant_content=assistant_content,
        )


@router.post("/chat", response_model=ChatApiResponse)
def chat(
        request: ChatRequest,
        # _ 是一个占位参数，它的目的是把 rate_limiter 作为一个“守卫”依赖挂在这个路由上，请求进来时先执行限流检查，通过了才进入真正的业务逻辑
        _: None = Depends(rate_limit),
        current_user = Depends(get_current_user_optional),
):
    start_time = request_start_time_var.get()
    request_id = request_id_var.get()
    user_id = current_user.id if current_user else None

    # 阶段 1：短事务读取并立即释放数据库连接
    session_id, history_data = _load_chat_context(request.session_id, user_id, current_user)

    # 阶段 2：零数据库连接占用的 LLM 推理期（受并发舱壁信号量保护）
    semaphore = _acquire_chat_slot()
    uid_token = current_user_id_var.set(user_id)
    sid_token = current_session_id_var.set(session_id)
    try:
        response_chunks = []
        for chunk in get_agent().execute_stream(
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

    # 阶段 3：短事务原子落库
    _save_turn(session_id, request.query, answer)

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


# 流式输出
@router.post("/chat/stream")
def chat_stream(
        request: ChatRequest,
        _: None = Depends(rate_limit),
        current_user = Depends(get_current_user_optional),
):
    request_id = request_id_var.get()
    start_time = request_start_time_var.get()
    user_id = current_user.id if current_user else None

    # 阶段 1：短事务读取并立即释放数据库连接
    session_id, history_data = _load_chat_context(request.session_id, user_id, current_user)

    # 在进入流式响应前先申请并发槽位，失败时直接返回 429
    semaphore = _acquire_chat_slot()

    def event_generator():
        answer_chunks = []
        persisted = False

        try:
            # 先把session_id返回给前端
            # 如果这是新对话, 前端需要立即知道新session_id
            yield _sse_event({
                "type": "session",
                "session_id": session_id,
                "request_id": request_id,
            })

            # Starlette 对同步生成器每次 next() 都会在独立的 Context 中执行，
            # 因此 ContextVar 的 set/reset 不能跨越 yield，需包裹每一次同步推进。
            uid_token = current_user_id_var.set(user_id)
            sid_token = current_session_id_var.set(session_id)
            try:
                event_iter = iter(get_agent().execute_event_stream(
                    query=request.query,
                    history=history_data,
                ))
            finally:
                current_user_id_var.reset(uid_token)
                current_session_id_var.reset(sid_token)

            while True:
                uid_token = current_user_id_var.set(user_id)
                sid_token = current_session_id_var.set(session_id)
                try:
                    event = next(event_iter)
                except StopIteration:
                    break
                finally:
                    current_user_id_var.reset(uid_token)
                    current_session_id_var.reset(sid_token)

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

            # 阶段 3：流式结束后开启短事务原子写入（不保存 thinking 过程）
            _save_turn(session_id, request.query, answer)
            persisted = True

            elapsed = (time.time() - start_time) * 1000

            yield _sse_event({
                "type": "done",
                "request_id": request_id,
                "elapsed_ms": round(elapsed, 2),
            })

        except GeneratorExit:
            # 客户端中途断连时，若已生成部分回复则尽力落库避免整轮对话丢失
            if not persisted and answer_chunks:
                partial_answer = "".join(answer_chunks).strip() + "\n\n[生成已中断]"
                try:
                    _save_turn(session_id, request.query, partial_answer)
                except Exception as save_exc:
                    logger.warning(f"[chat_stream] 中断后保存部分回答失败: {save_exc}")
            raise
        except Exception as e:
            logger.error(f"[chat_stream] Agent执行失败:{e}", exc_info=True)

            yield _sse_event({
                "type": "error",
                "message": "智能体服务暂时不可用，请稍后重试",
            })
        finally:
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
            }
        )
    except Exception:
        semaphore.release()
        raise


# 获取会话历史接口
@router.get("/session/{session_id}/messages")
def get_session_messages(
        session_id: str,
        db: Session = Depends(get_db),
        current_user = Depends(get_current_user_optional),
):
    request_id = request_id_var.get()
    start_time = request_start_time_var.get()

    session = session_manager.get_session(db=db, session_id=session_id)
    if not session:
        raise SessionNotFoundException(session_id=session_id)

    _verify_session_access(session, current_user)

    messages = session_manager.get_messages(
        db=db,
        session_id=session_id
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


# 获取当前账号下所有会话记录
@router.get("/sessions")
def list_sessions(
        db: Session = Depends(get_db),
        current_user = Depends(get_current_user),
):
    request_id = request_id_var.get()
    start_time = request_start_time_var.get()

    sessions = session_manager.list_sessions(db=db, user_id=current_user.id)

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
def delete_session(
        session_id: str,
        db: Session = Depends(get_db),
        current_user = Depends(get_current_user_optional),
):
    request_id = request_id_var.get()
    start_time = request_start_time_var.get()

    session = session_manager.get_session(db=db, session_id=session_id)
    if not session:
        raise SessionNotFoundException(session_id=session_id)

    _verify_session_access(session, current_user)

    success = session_manager.delete_session(
        db=db,
        session_id=session_id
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
