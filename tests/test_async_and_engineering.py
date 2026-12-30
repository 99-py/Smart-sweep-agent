import asyncio
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from langchain_core.documents import Document

from agent.react_agent import ReactAgent
from api.exceptions.business import BusinessException
from api.routers import auth as auth_router
from api.schemas.auth import LoginRequest, RegisterRequest
from rag import rag_service as rag_service_module
from rag.rag_service import RagSummarizeService
from session.repository import SessionRepository
from utils import db as db_module
from utils import jwt_handler, password_handler, redis_client
from utils.cache import CacheService

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_to_async_database_url_and_scope():
    assert db_module.to_async_database_url("sqlite:///data/test.db") == "sqlite+aiosqlite:///data/test.db"
    assert db_module.to_async_database_url("sqlite+aiosqlite:///data/test.db") == "sqlite+aiosqlite:///data/test.db"
    assert db_module.to_async_database_url("mysql+pymysql://u:p@host:3306/db") == "mysql+aiomysql://u:p@host:3306/db"
    assert db_module.to_async_database_url("mysql://u:p@host/db") == "mysql+aiomysql://u:p@host/db"
    assert db_module.to_async_database_url("mysql+aiomysql://u:p@host/db") == "mysql+aiomysql://u:p@host/db"

    fake_session = MagicMock()
    fake_session.rollback = AsyncMock()

    @asynccontextmanager
    async def fake_cm():
        yield fake_session

    fake_factory = MagicMock(return_value=fake_cm())

    async def _run():
        with patch.object(db_module, "get_async_session_factory", return_value=fake_factory):
            with pytest.raises(RuntimeError):
                async with db_module.async_db_session_scope() as db:
                    assert db is fake_session
                    raise RuntimeError("boom")

    asyncio.run(_run())
    fake_session.rollback.assert_awaited_once()


def test_async_redis_client_circuit_breaker_and_cache():
    fake_client = MagicMock()
    fake_client.ping = AsyncMock(return_value=True)
    fake_client.get = AsyncMock(return_value='{"ok": true}')
    fake_client.setex = AsyncMock()
    fake_client.delete = AsyncMock()
    fake_client.aclose = AsyncMock()

    async def _run():
        redis_client.AsyncRedisClient._instance = None
        redis_client.AsyncRedisClient._available = False
        redis_client.AsyncRedisClient._last_failed_at = 0

        with patch.object(redis_client.aioredis, "Redis", return_value=fake_client):
            c = await redis_client.get_async_redis()
            assert c is fake_client
            cached = await CacheService.aget("rag_docs", "q1")
            assert cached == {"ok": True}
            await CacheService.aset("rag_docs", "q1", value=[1, 2], ttl=60)
            await CacheService.adelete("rag_docs", "q1")
            await redis_client.aclose_redis()

        fake_client.aclose.assert_awaited_once()

        # 失败后进入 30s 冷却熔断，不再阻塞连接
        broken_client = MagicMock()
        broken_client.ping = AsyncMock(side_effect=ConnectionError("refused"))
        broken_client.aclose = AsyncMock()
        with patch.object(redis_client.aioredis, "Redis", return_value=broken_client) as ctor:
            assert await redis_client.get_async_redis() is None
            assert await redis_client.get_async_redis() is None
            assert ctor.call_count == 1

        await redis_client.aclose_redis()

    asyncio.run(_run())


def test_async_session_repository_methods():
    repo = SessionRepository()

    class FakeResult:
        def __init__(self, items):
            self._items = items

        def scalars(self):
            return self

        def first(self):
            return self._items[0] if self._items else None

        def all(self):
            return list(self._items)

    fake_db = MagicMock()
    fake_db.commit = AsyncMock()
    fake_db.refresh = AsyncMock()
    fake_db.delete = AsyncMock()
    fake_db.execute = AsyncMock()

    async def _run():
        # acreate_user
        user = await repo.acreate_user(fake_db, "u1", "alice", "hash")
        assert user.id == "u1"
        assert user.username == "alice"

        # aget_or_create_session（未找到则新建）
        fake_db.execute.return_value = FakeResult([])
        sess = await repo.aget_or_create_session(fake_db, session_id="missing", user_id="u1")
        assert sess.user_id == "u1"

        # aadd_turn_messages（单事务写入两条消息并生成标题）
        fake_db.execute.return_value = FakeResult([sess])
        u_msg, a_msg = await repo.aadd_turn_messages(fake_db, sess.id, "你好扫地机", "你好！")
        assert u_msg.role == "user"
        assert a_msg.role == "assistant"
        assert sess.title == "你好扫地机"

        # aget_messages / alist_sessions
        fake_db.execute.return_value = FakeResult([u_msg, a_msg])
        msgs = await repo.aget_messages(fake_db, sess.id)
        assert len(msgs) == 2

        fake_db.execute.return_value = FakeResult([sess])
        sessions = await repo.alist_sessions(fake_db, user_id="u1")
        assert sessions == [sess]

        # adelete_session
        fake_db.execute.return_value = FakeResult([sess])
        assert await repo.adelete_session(fake_db, sess.id) is True
        fake_db.delete.assert_awaited_once_with(sess)

        fake_db.execute.return_value = FakeResult([])
        assert await repo.adelete_session(fake_db, "none") is False

    asyncio.run(_run())


def test_async_rag_service_and_react_agent_astream():
    service = object.__new__(RagSummarizeService)
    service.retriever = MagicMock()
    service.retriever.retrieve.return_value = [
        Document(page_content="HEPA H13 滤网", metadata={"source": "选购指南.txt"})
    ]

    async def _run():
        with patch.object(rag_service_module.cache_service, "aget", new=AsyncMock(return_value=None)), \
             patch.object(rag_service_module.cache_service, "aset", new=AsyncMock()) as mock_aset:
            ctx = await service.aretrieve_context("  H13  ")
        assert "[参考资料1] (来源: 选购指南.txt)" in ctx
        mock_aset.assert_awaited_once()
        assert mock_aset.call_args.args == ("rag_docs", "H13")

        # ReactAgent.aexecute_stream & aexecute_event_stream
        agent = object.__new__(ReactAgent)

        class HumanMessage:
            type = "human"
            def __init__(self, content):
                self.content = content

        class ToolMessage:
            type = "tool"
            def __init__(self, content):
                self.content = content

        class AIMessage:
            type = "ai"
            def __init__(self, content="", tool_calls=None, tool_call_chunks=None):
                self.content = content
                self.tool_calls = tool_calls or []
                self.tool_call_chunks = tool_call_chunks or []

        class FakeAsyncRunnable:
            async def astream(self, input_dict, stream_mode="values", context=None):
                if stream_mode == "values":
                    yield {"messages": [HumanMessage("hi")]}
                    yield {"messages": [AIMessage("中间", tool_calls=[{"name": "rag_summarize"}])]}
                    yield {"messages": [AIMessage("异步")]}
                    yield {"messages": [AIMessage("异步回答")]}
                else:
                    yield AIMessage(tool_call_chunks=[{"name": "rag_summarize", "index": 0}]), {"langgraph_node": "model"}
                    yield ToolMessage("工具结果不透出"), {"langgraph_node": "tools"}
                    yield AIMessage(content="最终异步SSE"), {"langgraph_node": "model"}

        agent.agent = FakeAsyncRunnable()
        chunks = [c async for c in agent.aexecute_stream("hi")]
        assert "".join(chunks) == "异步回答"

        events = [e async for e in agent.aexecute_event_stream("hi")]
        assert any(e["type"] == "thinking" and "rag_summarize" in e["content"] for e in events)
        assert "".join(e["content"] for e in events if e["type"] == "answer") == "最终异步SSE"

    asyncio.run(_run())


def test_async_auth_routes_and_pyjwt_expiration():
    hashed = password_handler.hash_password("secret123")
    assert password_handler.verify_password("secret123", hashed) is True
    assert password_handler.verify_password("wrong", hashed) is False

    expired_token = jwt_handler.create_access_token(
        {"sub": "u1"},
        expires_delta=timedelta(seconds=-10),
    )
    assert jwt_handler.decode_access_token(expired_token) is None

    created_user = SimpleNamespace(
        id="u1",
        username="alice",
        password_hash=hashed,
        is_active=True,
        created_at=datetime.now(),
    )

    async def _run():
        with patch.object(auth_router.session_manager, "aget_user_by_username", new=AsyncMock(return_value=None)), \
             patch.object(auth_router.session_manager, "acreate_user", new=AsyncMock(return_value=created_user)):
            reg_resp = await auth_router.register(
                request=RegisterRequest(username="alice", password="secret123"),
                db=MagicMock(),
                _=None,
            )
            assert reg_resp.code == 201

        with patch.object(auth_router.session_manager, "aget_user_by_username", new=AsyncMock(return_value=created_user)):
            login_resp = await auth_router.login(
                request=LoginRequest(username="alice", password="secret123"),
                db=MagicMock(),
                _=None,
            )
            assert login_resp.code == 200
            assert jwt_handler.decode_access_token(login_resp.data.access_token)["sub"] == "u1"

            with pytest.raises(BusinessException) as exc_info:
                await auth_router.login(
                    request=LoginRequest(username="alice", password="wrong"),
                    db=MagicMock(),
                    _=None,
                )
            assert exc_info.value.code == 401

        me_resp = await auth_router.get_me(current_user=created_user)
        assert me_resp.data.username == "alice"

    asyncio.run(_run())


def test_engineering_artifacts_and_frontend_upgrades():
    # Docker Compose & CI YAML syntax and key sections
    compose_path = os.path.join(REPO_ROOT, "docker-compose.yml")
    with open(compose_path, "r", encoding="utf-8") as f:
        compose = yaml.safe_load(f)
    assert {"mysql", "redis", "backend", "frontend"}.issubset(set(compose["services"].keys()))

    ci_path = os.path.join(REPO_ROOT, ".github", "workflows", "ci.yml")
    with open(ci_path, "r", encoding="utf-8") as f:
        ci = yaml.safe_load(f)
    assert {"backend-tests", "frontend-build"}.issubset(set(ci["jobs"].keys()))

    assert os.path.isfile(os.path.join(REPO_ROOT, "Dockerfile"))
    assert os.path.isfile(os.path.join(REPO_ROOT, ".dockerignore"))
    assert os.path.isfile(os.path.join(REPO_ROOT, "frontend/smartsweep-fronted/Dockerfile"))

    nginx_conf = open(os.path.join(REPO_ROOT, "frontend/smartsweep-fronted/nginx.conf"), encoding="utf-8").read()
    assert "proxy_buffering off;" in nginx_conf
    assert "try_files $uri $uri/ /index.html;" in nginx_conf

    # 废弃模板已移除
    assert not os.path.exists(os.path.join(REPO_ROOT, "frontend/smartsweep-fronted/src/stores/counter.js"))

    # 前端关键交互升级就位
    chat_api = open(os.path.join(REPO_ROOT, "frontend/smartsweep-fronted/src/api/chat.js"), encoding="utf-8").read()
    assert "signal" in chat_api
    assert "?? 'http://localhost:8000'" in chat_api

    chat_store = open(os.path.join(REPO_ROOT, "frontend/smartsweep-fronted/src/stores/chat.js"), encoding="utf-8").read()
    assert "AbortController" in chat_store
    assert "stopGeneration" in chat_store
    assert "activeStreamId" in chat_store

    chat_view = open(os.path.join(REPO_ROOT, "frontend/smartsweep-fronted/src/views/ChatView.vue"), encoding="utf-8").read()
    assert "setInterval" not in chat_view
    assert "shouldAutoScroll" in chat_view
    assert "sidebarOpen" in chat_view


def test_lazy_model_factory_imports_without_dashscope_key():
    import importlib
    from model import factory as model_factory

    old_chat = model_factory._chat_model
    old_emb = model_factory._embedding_model
    model_factory._chat_model = None
    model_factory._embedding_model = None
    fake_chat = MagicMock()
    fake_emb = MagicMock()

    try:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DASHSCOPE_API_KEY", None)
            with patch.object(model_factory.ChatModelFactory, "generator", return_value=fake_chat) as chat_gen, \
                 patch.object(model_factory.EmbeddingModelFactory, "generator", return_value=fake_emb) as emb_gen:
                # 重新加载依赖模块不应触发模型初始化
                for mod_name in ("agent.react_agent", "rag.rag_service", "rag.vector_store", "api.main"):
                    mod = importlib.import_module(mod_name)
                    importlib.reload(mod)
                chat_gen.assert_not_called()
                emb_gen.assert_not_called()

                # 首次按需访问时才触发生成器（PEP 562 兼容属性 & getter）
                assert model_factory.chat_model is fake_chat
                assert model_factory.get_embedding_model() is fake_emb
                chat_gen.assert_called_once()
                emb_gen.assert_called_once()
    finally:
        model_factory._chat_model = old_chat
        model_factory._embedding_model = old_emb

