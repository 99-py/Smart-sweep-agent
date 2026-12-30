import asyncio
import json
import os
import re
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request

from agent.react_agent import ReactAgent
from agent.tools import agent_tools
from api.context import current_session_id_var, current_user_id_var
from api.dependencies.rate_limit import _RATE_LIMIT_LUA, RateLimiter
from api.exceptions.business import AgentException, ForbiddenException, RateLimitException
from api.routers import chat as chat_router
from api.schemas.auth import LoginRequest, RegisterRequest
from api.schemas.chat import ChatRequest
from utils import config_handler, file_handler, redis_client


def _make_request(path: str = "/api/chat", client_host: str = "203.0.113.10", headers: dict | None = None) -> Request:
    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": raw_headers,
        "client": (client_host, 12345),
        "scheme": "http",
        "query_string": b"",
    }
    return Request(scope)


def _invoke_tool(tool_obj, payload: dict | None = None):
    if hasattr(tool_obj, "invoke"):
        return tool_obj.invoke(payload or {})
    return tool_obj(**(payload or {}))


def test_verify_session_access_blocks_idor():
    owner = SimpleNamespace(id="user-1")
    other = SimpleNamespace(id="user-2")
    owned_session = SimpleNamespace(id="sess-1", user_id="user-1")
    anon_session = SimpleNamespace(id="sess-anon", user_id=None)

    chat_router._verify_session_access(owned_session, owner)
    chat_router._verify_session_access(anon_session, None)
    chat_router._verify_session_access(anon_session, other)

    with pytest.raises(ForbiddenException):
        chat_router._verify_session_access(owned_session, other)

    with pytest.raises(ForbiddenException):
        chat_router._verify_session_access(owned_session, None)


def _fake_async_db_scope():
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _scope():
        yield MagicMock()

    return _scope()


def test_chat_endpoint_blocks_cross_user_session_and_propagates_context():
    from unittest.mock import AsyncMock

    owned_session = SimpleNamespace(id="sess-1", user_id="user-1")
    other_user = SimpleNamespace(id="user-2")
    owner_user = SimpleNamespace(id="user-1")
    captured = {}

    class FakeAgent:
        async def aexecute_stream(self, query, history=None):
            captured["user_id"] = current_user_id_var.get()
            captured["session_id"] = current_session_id_var.get()
            yield "你好"
            yield "！"

    async def _run():
        with patch.object(chat_router, "async_db_session_scope", side_effect=lambda: _fake_async_db_scope()), \
             patch.object(chat_router.session_manager, "aget_or_create_session", new=AsyncMock(return_value=owned_session)), \
             patch.object(chat_router.session_manager, "aget_messages", new=AsyncMock(return_value=[])), \
             patch.object(chat_router.session_manager, "aadd_turn_messages", new=AsyncMock()), \
             patch.object(chat_router, "get_agent", return_value=FakeAgent()):
            with pytest.raises(ForbiddenException):
                await chat_router.chat(
                    request=ChatRequest(query="你好", session_id="sess-1"),
                    _=None,
                    current_user=other_user,
                )

            return await chat_router.chat(
                request=ChatRequest(query="你好", session_id="sess-1"),
                _=None,
                current_user=owner_user,
            )

    resp = asyncio.run(_run())
    assert resp.data.answer == "你好！"
    assert captured == {"user_id": "user-1", "session_id": "sess-1"}
    assert current_user_id_var.get() is None
    assert current_session_id_var.get() is None


def test_chat_endpoint_sanitizes_internal_errors():
    from unittest.mock import AsyncMock

    session = SimpleNamespace(id="sess-1", user_id="user-1")
    user = SimpleNamespace(id="user-1")

    class BrokenAgent:
        async def aexecute_stream(self, query, history=None):
            raise RuntimeError("SELECT * FROM secret_table failed at /srv/app.py")
            yield  # pragma: no cover

    async def _run():
        with patch.object(chat_router, "async_db_session_scope", side_effect=lambda: _fake_async_db_scope()), \
             patch.object(chat_router.session_manager, "aget_or_create_session", new=AsyncMock(return_value=session)), \
             patch.object(chat_router.session_manager, "aget_messages", new=AsyncMock(return_value=[])), \
             patch.object(chat_router, "get_agent", return_value=BrokenAgent()):
            with pytest.raises(AgentException) as exc_info:
                await chat_router.chat(
                    request=ChatRequest(query="你好", session_id="sess-1"),
                    _=None,
                    current_user=user,
                )
            return exc_info.value.message

    msg = asyncio.run(_run())
    assert "secret_table" not in msg
    assert "/srv/app.py" not in msg


def test_chat_stream_blocks_idor_sets_context_and_sanitizes_errors():
    from unittest.mock import AsyncMock

    owned_session = SimpleNamespace(id="sess-stream", user_id="user-1")
    other_user = SimpleNamespace(id="user-2")
    owner_user = SimpleNamespace(id="user-1")
    captured = {"steps": []}

    class FakeAgent:
        async def aexecute_event_stream(self, query, history=None):
            captured["steps"].append((current_user_id_var.get(), current_session_id_var.get()))
            yield {"type": "thinking", "content": "思考中"}
            captured["steps"].append((current_user_id_var.get(), current_session_id_var.get()))
            yield {"type": "answer", "content": "ok"}

    class BrokenAgent:
        async def aexecute_event_stream(self, query, history=None):
            raise RuntimeError("db password leaked")
            yield  # pragma: no cover

    async def _collect(resp):
        chunks = []
        async for item in resp.body_iterator:
            chunks.append(item.decode("utf-8") if isinstance(item, bytes) else item)
        return "".join(chunks)

    async def _run():
        with patch.object(chat_router, "async_db_session_scope", side_effect=lambda: _fake_async_db_scope()), \
             patch.object(chat_router.session_manager, "aget_or_create_session", new=AsyncMock(return_value=owned_session)), \
             patch.object(chat_router.session_manager, "aget_messages", new=AsyncMock(return_value=[])), \
             patch.object(chat_router.session_manager, "aadd_turn_messages", new=AsyncMock()), \
             patch.object(chat_router, "get_agent", return_value=FakeAgent()):
            with pytest.raises(ForbiddenException):
                await chat_router.chat_stream(
                    request=ChatRequest(query="你好", session_id="sess-stream"),
                    _=None,
                    current_user=other_user,
                )

            response = await chat_router.chat_stream(
                request=ChatRequest(query="你好", session_id="sess-stream"),
                _=None,
                current_user=owner_user,
            )
            body = await _collect(response)

        with patch.object(chat_router, "async_db_session_scope", side_effect=lambda: _fake_async_db_scope()), \
             patch.object(chat_router.session_manager, "aget_or_create_session", new=AsyncMock(return_value=owned_session)), \
             patch.object(chat_router.session_manager, "aget_messages", new=AsyncMock(return_value=[])), \
             patch.object(chat_router, "get_agent", return_value=BrokenAgent()):
            err_resp = await chat_router.chat_stream(
                request=ChatRequest(query="你好", session_id="sess-stream"),
                _=None,
                current_user=owner_user,
            )
            err_body = await _collect(err_resp)

        return body, err_body

    body, err_body = asyncio.run(_run())
    assert '"type": "answer"' in body
    assert captured["steps"] == [("user-1", "sess-stream"), ("user-1", "sess-stream")]
    assert current_user_id_var.get() is None
    assert current_session_id_var.get() is None
    assert '"type": "error"' in err_body
    assert "db password leaked" not in err_body


def test_agent_tools_month_user_id_location_weather():
    month = _invoke_tool(agent_tools.get_current_month)
    assert re.fullmatch(r"\d{4}-\d{2}", month)

    weather = _invoke_tool(agent_tools.get_weather, {"city": " 北京 "})
    assert "AQI 21" in weather
    assert "AOI21" not in weather

    uid_token = current_user_id_var.set("1003")
    sid_token = current_session_id_var.set("sess-a")
    try:
        assert _invoke_tool(agent_tools.get_user_id) == "1003"
    finally:
        current_user_id_var.reset(uid_token)
        current_session_id_var.reset(sid_token)

    uid_token = current_user_id_var.set("uuid-alice-123")
    try:
        first_uid = _invoke_tool(agent_tools.get_user_id)
        second_uid = _invoke_tool(agent_tools.get_user_id)
        first_city = _invoke_tool(agent_tools.get_user_location)
        second_city = _invoke_tool(agent_tools.get_user_location)
        assert first_uid == second_uid
        assert first_uid in agent_tools.user_ids
        assert first_city == second_city
    finally:
        current_user_id_var.reset(uid_token)


def test_fetch_external_data_parses_quoted_csv_and_returns_str():
    csv_content = (
        '"用户ID","特征","清洁效率","耗材","对比","时间"\n'
        '"2001","90㎡, 两居","覆盖率:90%\n漏扫:无","主刷:剩余30天","优于80%, 稳定","2025-05"\n'
    )
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".csv", delete=False) as tmp:
        tmp.write(csv_content)
        tmp_path = tmp.name

    old_cache = agent_tools.external_data.copy()
    agent_tools.external_data.clear()
    try:
        with patch.dict(agent_tools.agent_conf, {"external_data_path": tmp_path}):
            result = _invoke_tool(agent_tools.fetch_external_data, {"user_id": "2001", "month": "2025-05"})
            missing = _invoke_tool(agent_tools.fetch_external_data, {"user_id": "2001", "month": "2099-01"})
    finally:
        agent_tools.external_data.clear()
        agent_tools.external_data.update(old_cache)
        os.unlink(tmp_path)

    assert isinstance(result, str)
    parsed = json.loads(result)
    assert parsed["特征"] == "90㎡, 两居"
    assert "漏扫:无" in parsed["效率"]
    assert parsed["对比"] == "优于80%, 稳定"
    assert missing == ""


def test_react_agent_build_input_supports_dict_and_orm_history():
    fake_agent = object.__new__(ReactAgent)
    history = [
        {"role": "user", "content": "问题1"},
        SimpleNamespace(role="assistant", content="回答1"),
    ]
    payload = fake_agent._build_input("问题2", history=history)
    assert payload == {
        "messages": [
            {"role": "user", "content": "问题1"},
            {"role": "assistant", "content": "回答1"},
            {"role": "user", "content": "问题2"},
        ]
    }


def test_rate_limiter_proxy_trust_and_atomic_lua():
    untrusted_req = _make_request(client_host="203.0.113.99", headers={"X-Forwarded-For": "1.2.3.4"})
    proxy_req = _make_request(client_host="127.0.0.1", headers={"X-Forwarded-For": "198.51.100.7, 127.0.0.1"})

    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("TRUST_PROXY_HEADERS", None)
        limiter_default = RateLimiter(max_requests=2, window_seconds=60)
        assert limiter_default._get_client_ip(untrusted_req) == "203.0.113.99"
        assert limiter_default._get_client_ip(proxy_req) == "127.0.0.1"

    with patch.dict(os.environ, {"TRUST_PROXY_HEADERS": "true"}, clear=False):
        limiter_trusted = RateLimiter(max_requests=2, window_seconds=60)
        assert limiter_trusted._get_client_ip(untrusted_req) == "203.0.113.99"
        assert limiter_trusted._get_client_ip(proxy_req) == "198.51.100.7"

    from unittest.mock import AsyncMock

    fake_redis = MagicMock()
    fake_redis.eval = AsyncMock(return_value=3)
    with patch("api.dependencies.rate_limit.get_async_redis", new=AsyncMock(return_value=fake_redis)):
        with pytest.raises(RateLimitException) as exc_info:
            asyncio.run(limiter_default(untrusted_req))

    assert exc_info.value.code == 429
    assert exc_info.value.data == {"retry_after": 60}
    fake_redis.eval.assert_awaited_once_with(
        _RATE_LIMIT_LUA,
        1,
        "rate_limit:203.0.113.99:/api/chat",
        60,
    )


def test_request_schemas_validation():
    with pytest.raises(ValidationError):
        ChatRequest(query="   ")

    with pytest.raises(ValidationError):
        ChatRequest(query="a" * 2001)

    with pytest.raises(ValidationError):
        ChatRequest(query="ok", session_id="s" * 65)

    assert ChatRequest(query="扫地机器人保养").query == "扫地机器人保养"

    # 25 个中文字符 = 75 UTF-8 字节，字符数未超 72 但字节数超 72
    with pytest.raises(ValidationError):
        RegisterRequest(username="alice", password="密" * 25)

    with pytest.raises(ValidationError):
        LoginRequest(username="alice", password="密" * 25)

    with pytest.raises(ValidationError):
        LoginRequest(username="", password="secret")

    assert RegisterRequest(username="alice", password="valid-password").username == "alice"


def test_exception_handlers_hide_internal_error_and_unify_http_errors():
    with patch("utils.db.Base.metadata.create_all"):
        from api import main as api_main

    req = _make_request()
    resp_500 = asyncio.run(api_main.global_exception_handler(req, RuntimeError("internal SQL secret")))
    body_500 = json.loads(resp_500.body.decode("utf-8"))
    assert resp_500.status_code == 500
    assert body_500["data"] is None
    assert "internal SQL secret" not in body_500["message"]

    resp_404 = asyncio.run(api_main.http_exception_handler(req, StarletteHTTPException(status_code=404, detail="Not Found")))
    body_404 = json.loads(resp_404.body.decode("utf-8"))
    assert resp_404.status_code == 404
    assert body_404["code"] == 404
    assert body_404["message"] == "Not Found"


def test_load_auth_config_rejects_weak_secret_in_production():
    with patch.dict(os.environ, {"APP_ENV": "production"}, clear=False):
        os.environ.pop("JWT_SECRET_KEY", None)
        with pytest.raises(RuntimeError):
            config_handler.load_auth_config()

        with patch.dict(os.environ, {"JWT_SECRET_KEY": "a" * 32}, clear=False):
            cfg = config_handler.load_auth_config()
            assert cfg["secret_key"] == "a" * 32


def test_load_redis_config_env_overrides():
    with patch.dict(
        os.environ,
        {
            "REDIS_HOST": "redis.internal",
            "REDIS_PORT": "6380",
            "REDIS_DB": "2",
            "REDIS_PASSWORD": "secret",
        },
        clear=False,
    ):
        cfg = redis_client.load_redis_config()

    assert cfg["host"] == "redis.internal"
    assert cfg["port"] == 6380
    assert cfg["db"] == 2
    assert cfg["password"] == "secret"


def test_listdir_with_allowed_type_returns_empty_tuple_for_missing_dir():
    missing_dir = os.path.join(tempfile.gettempdir(), "smart_sweep_definitely_missing_dir_12345")
    assert file_handler.listdir_with_allowed_type(missing_dir, ("pdf", "txt")) == ()
