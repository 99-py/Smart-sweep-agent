import asyncio
import importlib
import json
import logging
import os
import queue
import sqlite3
import tempfile
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from starlette.requests import Request

from api import main as api_main
from api.exceptions.business import RateLimitException
from api.routers import chat as chat_router
from api.routers import health as health_router
from api.schemas.chat import ChatRequest
from utils import db as db_module
from utils import db_log_handler
from utils.logger_handler import NonBlockingQueueHandler


def _make_request(path: str = "/api/chat") -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "scheme": "http",
        "query_string": b"",
    }
    return Request(scope)


def test_chat_and_stream_release_db_before_llm_and_persist_atomically():
    active_conns = {"count": 0, "during_llm": None}
    saved_turns = []
    owned_session = SimpleNamespace(id="sess-pool", user_id="u1")

    @asynccontextmanager
    async def tracked_scope():
        active_conns["count"] += 1
        try:
            yield MagicMock()
        finally:
            active_conns["count"] -= 1

    class FakeAgent:
        async def aexecute_stream(self, query, history=None):
            active_conns["during_llm"] = active_conns["count"]
            yield "答案"

        async def aexecute_event_stream(self, query, history=None):
            active_conns["during_llm"] = active_conns["count"]
            yield {"type": "answer", "content": "流式答案"}

    async def record_turn(db, session_id, user_content, assistant_content, **kwargs):
        saved_turns.append((session_id, user_content, assistant_content))

    async def _run():
        with patch.object(chat_router, "async_db_session_scope", side_effect=tracked_scope), \
             patch.object(chat_router.session_manager, "aget_or_create_session", new=AsyncMock(return_value=owned_session)), \
             patch.object(chat_router.session_manager, "aget_messages", new=AsyncMock(return_value=[])), \
             patch.object(chat_router.session_manager, "aadd_turn_messages", side_effect=record_turn), \
             patch.object(chat_router, "get_agent", return_value=FakeAgent()):
            resp = await chat_router.chat(
                request=ChatRequest(query="问题1", session_id="sess-pool"),
                _=None,
                current_user=SimpleNamespace(id="u1"),
            )
            assert resp.data.answer == "答案"
            assert active_conns["during_llm"] == 0
            assert active_conns["count"] == 0

            stream_resp = await chat_router.chat_stream(
                request=ChatRequest(query="问题2", session_id="sess-pool"),
                _=None,
                current_user=SimpleNamespace(id="u1"),
            )
            async for _chunk in stream_resp.body_iterator:
                pass
            assert active_conns["during_llm"] == 0
            assert active_conns["count"] == 0

    asyncio.run(_run())
    assert saved_turns == [
        ("sess-pool", "问题1", "答案"),
        ("sess-pool", "问题2", "流式答案"),
    ]


def test_chat_stream_persists_partial_answer_on_disconnect_and_releases_slot():
    owned_session = SimpleNamespace(id="sess-disc", user_id="u1")
    saved_turns = []
    sem = asyncio.Semaphore(1)

    @asynccontextmanager
    async def fake_scope():
        yield MagicMock()

    class SlowAgent:
        async def aexecute_event_stream(self, query, history=None):
            yield {"type": "answer", "content": "已生成一半"}
            yield {"type": "answer", "content": "更多内容"}

    async def record_turn(db, session_id, user_content, assistant_content, **kwargs):
        saved_turns.append((session_id, user_content, assistant_content))

    async def _run():
        with patch.object(chat_router, "_get_async_chat_semaphore", return_value=sem), \
             patch.object(chat_router, "async_db_session_scope", side_effect=fake_scope), \
             patch.object(chat_router.session_manager, "aget_or_create_session", new=AsyncMock(return_value=owned_session)), \
             patch.object(chat_router.session_manager, "aget_messages", new=AsyncMock(return_value=[])), \
             patch.object(chat_router.session_manager, "aadd_turn_messages", side_effect=record_turn), \
             patch.object(chat_router, "get_agent", return_value=SlowAgent()):
            resp = await chat_router.chat_stream(
                request=ChatRequest(query="长问题", session_id="sess-disc"),
                _=None,
                current_user=SimpleNamespace(id="u1"),
            )
            async for item in resp.body_iterator:
                text = item.decode("utf-8") if isinstance(item, bytes) else item
                if '"type": "answer"' in text:
                    await resp.body_iterator.aclose()
                    break

        assert not sem.locked()

    asyncio.run(_run())
    assert len(saved_turns) == 1
    assert saved_turns[0][1] == "长问题"
    assert "已生成一半" in saved_turns[0][2]
    assert "[生成已中断]" in saved_turns[0][2]


def test_chat_bulkhead_semaphore_raises_429_when_saturated():
    async def _run():
        sem = asyncio.Semaphore(1)
        await sem.acquire()
        try:
            with patch.object(chat_router, "_get_async_chat_semaphore", return_value=sem), \
                 patch.dict(chat_router.agent_conf, {"chat_acquire_timeout_seconds": 0.01}):
                with pytest.raises(RateLimitException) as exc_info:
                    await chat_router._acquire_chat_slot()
            assert exc_info.value.code == 429
        finally:
            sem.release()

    asyncio.run(_run())


def test_build_engine_handles_sqlite_and_mysql_pool_args():
    with patch.object(db_module, "create_engine") as mock_create:
        db_module.build_engine("sqlite:///:memory:")
        sqlite_kwargs = mock_create.call_args.kwargs
        assert "pool_size" not in sqlite_kwargs
        assert "max_overflow" not in sqlite_kwargs
        assert sqlite_kwargs["connect_args"]["check_same_thread"] is False

        mock_create.reset_mock()
        db_module.build_engine("mysql+pymysql://u:p@localhost:3306/db")
        mysql_kwargs = mock_create.call_args.kwargs
        assert mysql_kwargs["pool_size"] == 10
        assert mysql_kwargs["max_overflow"] == 20
        assert mysql_kwargs["pool_pre_ping"] is True
        assert mysql_kwargs["pool_recycle"] == 1800


def test_non_blocking_queue_and_batched_db_log_handler_and_prune():
    bounded_q = queue.Queue(maxsize=2)
    q_handler = NonBlockingQueueHandler(bounded_q)
    rec = logging.LogRecord("agent", logging.INFO, "a.py", 1, "msg", (), None)
    q_handler.enqueue(rec)
    q_handler.enqueue(rec)
    q_handler.enqueue(rec)
    assert q_handler.dropped_count == 1
    assert bounded_q.qsize() == 2

    fake_db = MagicMock()
    handler = db_log_handler.DatabaseLogHandler(
        level=logging.INFO,
        batch_size=3,
        flush_interval=0,
        retention_days=30,
    )
    try:
        with patch.object(db_log_handler, "SessionLocal", return_value=fake_db):
            info_rec = logging.LogRecord("agent", logging.INFO, "a.py", 10, "info", (), None)
            err_rec = logging.LogRecord("agent", logging.ERROR, "a.py", 20, "boom", (), None)
            handler.emit(info_rec)
            handler.emit(info_rec)
            assert fake_db.commit.call_count == 0
            handler.emit(info_rec)
            assert fake_db.commit.call_count == 1
            assert len(fake_db.add_all.call_args.args[0]) == 3

            handler.emit(err_rec)
            assert fake_db.commit.call_count == 2
            assert len(fake_db.add_all.call_args.args[0]) == 1

            fake_db.query.return_value.filter.return_value.delete.return_value = 7
            deleted = db_log_handler.prune_old_logs(retention_days=30)
            assert deleted == 7
            assert db_log_handler.prune_old_logs(retention_days=0) == 0
    finally:
        handler.close()


def test_validation_exception_handler_sanitizes_pydantic_value_error():
    try:
        ChatRequest(query="   ")
    except ValidationError as exc:
        req_exc = RequestValidationError(exc.errors())

    resp = asyncio.run(api_main.validation_exception_handler(_make_request(), req_exc))
    body = json.loads(resp.body.decode("utf-8"))
    assert resp.status_code == 422
    assert body["code"] == 422
    assert "errors" in body["data"]
    assert body["data"]["errors"][0]["loc"] == ["query"]


def test_health_check_states_and_read_only_chroma_count():
    @asynccontextmanager
    async def ok_scope():
        db = MagicMock()
        db.execute = AsyncMock(return_value=MagicMock())
        yield db

    @asynccontextmanager
    async def broken_scope():
        raise RuntimeError("db down")
        yield  # pragma: no cover

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_file = os.path.join(tmp_dir, "chroma.sqlite3")
        conn = sqlite3.connect(db_file)
        conn.execute("CREATE TABLE embeddings (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO embeddings VALUES (1), (2)")
        conn.commit()
        conn.close()

        fake_redis = MagicMock()
        fake_redis.ping = AsyncMock(return_value=True)
        with patch.object(health_router, "async_db_session_scope", side_effect=ok_scope), \
             patch.object(health_router, "get_async_redis", new=AsyncMock(return_value=fake_redis)), \
             patch.dict(health_router.chroma_conf, {"persist_directory": tmp_dir}):
            resp_ok = asyncio.run(health_router.health_check())
        body_ok = json.loads(resp_ok.body.decode("utf-8"))
        assert resp_ok.status_code == 200
        assert body_ok["status"] == "ok"
        assert body_ok["data"]["components"]["chroma"]["documents"] == 2

        with patch.object(health_router, "async_db_session_scope", side_effect=ok_scope), \
             patch.object(health_router, "get_async_redis", new=AsyncMock(return_value=None)), \
             patch.dict(health_router.chroma_conf, {"persist_directory": os.path.join(tmp_dir, "missing")}):
            resp_deg = asyncio.run(health_router.health_check())
        body_deg = json.loads(resp_deg.body.decode("utf-8"))
        assert resp_deg.status_code == 200
        assert body_deg["status"] == "degraded"
        assert body_deg["data"]["components"]["redis"]["status"] == "degraded"
        assert body_deg["data"]["components"]["chroma"]["status"] == "empty"

        with patch.object(health_router, "async_db_session_scope", side_effect=broken_scope), \
             patch.object(health_router, "get_async_redis", new=AsyncMock(return_value=None)), \
             patch.dict(health_router.chroma_conf, {"persist_directory": tmp_dir}):
            resp_err = asyncio.run(health_router.health_check())
        body_err = json.loads(resp_err.body.decode("utf-8"))
        assert resp_err.status_code == 503
        assert body_err["status"] == "error"


def test_migrate_sqlite_to_mysql_module_imports_cleanly():
    mod = importlib.import_module("scripts.migrate_sqlite_to_mysql")
    assert callable(mod.migrate)
    src = open(mod.__file__, encoding="utf-8").read()
    assert "mysq+pymysql" not in src
