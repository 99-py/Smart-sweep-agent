import os
import time
from typing import Optional
import redis
import redis.asyncio as aioredis
import yaml
from utils.path_tool import get_abs_path
from utils.logger_handler import logger

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# Redis相关
def load_redis_config():
    config_path = get_abs_path("config/redis.yml")
    config = {}
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    except FileNotFoundError:
        logger.warning(f"[redis_client] Redis配置文件不存在:{config_path}")

    env_host = os.getenv("REDIS_HOST")
    env_port = os.getenv("REDIS_PORT")
    env_db = os.getenv("REDIS_DB")
    env_password = os.getenv("REDIS_PASSWORD")

    if env_host:
        config["host"] = env_host
    if env_port:
        config["port"] = int(env_port)
    if env_db is not None and env_db != "":
        config["db"] = int(env_db)
    if env_password is not None:
        config["password"] = env_password

    return config or None


redis_conf = load_redis_config()


def _build_redis_params() -> dict:
    params = {
        "host": redis_conf.get("host", "localhost"),
        "port": redis_conf.get("port", 6379),
        "db": redis_conf.get("db", 0),
        "decode_responses": redis_conf.get("decode_responses", True),
        "socket_connect_timeout": 2,
        "socket_timeout": 2,
        "protocol": 2,
    }
    password = redis_conf.get("password")
    if password:
        params["password"] = password
    return params


class RedisClient:
    """同步 Redis 单例客户端（供独立脚本或同步调用路径兼容使用）。"""
    _instance: Optional[redis.Redis] = None
    _available: bool = False
    _last_failed_at: float = 0
    _retry_interval: int = 30

    @classmethod
    def get_client(cls) -> Optional[redis.Redis]:
        now = time.time()

        if not cls._available and cls._last_failed_at:
            if now - cls._last_failed_at < cls._retry_interval:
                return None

        if cls._instance is not None and cls._available:
            return cls._instance

        if not redis_conf:
            cls._available = False
            cls._last_failed_at = now
            return None

        try:
            cls._instance = redis.Redis(**_build_redis_params())
            cls._instance.ping()
            cls._available = True
            cls._last_failed_at = 0
            logger.info("[redis_client] Redis连接成功")
            return cls._instance
        except Exception as e:
            logger.warning(f"[redis_client] Redis 连接失败, 将使用降级模式: {e}")
            cls._instance = None
            cls._available = False
            cls._last_failed_at = now
            return None

    @classmethod
    def is_available(cls) -> bool:
        if cls._instance is None:
            cls.get_client()
        return cls._available


class AsyncRedisClient:
    """原生异步 redis.asyncio 单例客户端（供 FastAPI 异步路由/限流/缓存使用）。"""
    _instance: Optional[aioredis.Redis] = None
    _available: bool = False
    _last_failed_at: float = 0
    _retry_interval: int = 30

    @classmethod
    async def get_client(cls) -> Optional[aioredis.Redis]:
        now = time.time()

        if not cls._available and cls._last_failed_at:
            if now - cls._last_failed_at < cls._retry_interval:
                return None

        if cls._instance is not None and cls._available:
            return cls._instance

        if not redis_conf:
            cls._available = False
            cls._last_failed_at = now
            return None

        client = None
        try:
            client = aioredis.Redis(**_build_redis_params())
            await client.ping()
            cls._instance = client
            cls._available = True
            cls._last_failed_at = 0
            logger.info("[redis_client] Async Redis连接成功")
            return cls._instance
        except Exception as e:
            if client is not None:
                try:
                    await client.aclose()
                except Exception:
                    pass
            logger.warning(f"[redis_client] Async Redis 连接失败, 将使用降级模式: {e}")
            cls._instance = None
            cls._available = False
            cls._last_failed_at = now
            return None

    @classmethod
    async def aclose(cls):
        client = cls._instance
        cls._instance = None
        cls._available = False
        cls._last_failed_at = 0
        if client is not None:
            try:
                await client.aclose()
            except Exception as e:
                logger.warning(f"[redis_client] 关闭 Async Redis 失败: {e}")


def get_redis() -> Optional[redis.Redis]:
    return RedisClient.get_client()


async def get_async_redis() -> Optional[aioredis.Redis]:
    return await AsyncRedisClient.get_client()


async def aclose_redis():
    await AsyncRedisClient.aclose()
