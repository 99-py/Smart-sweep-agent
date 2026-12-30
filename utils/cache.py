import json
import hashlib
from typing import Any, Optional
from utils.redis_client import get_async_redis, get_redis, redis_conf
from utils.logger_handler import logger


# Cache相关
class CacheService:
    @staticmethod
    def _get_cache_key(prefix: str, *args) -> str:
        raw = ":".join(str(arg) for arg in args)
        hash_part = hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]
        return f"{prefix}:{hash_part}"

    @staticmethod
    def _default_ttl() -> int:
        return (redis_conf or {}).get("cache", {}).get("rag_ttl", 300)

    @staticmethod
    def get(prefix: str, *args) -> Optional[Any]:
        client = get_redis()
        if not client:
            return None

        key = CacheService._get_cache_key(prefix, *args)
        try:
            value = client.get(key)
            if value:
                logger.debug(f"[cache] 命中缓存: {key}")
                return json.loads(value)
        except Exception as e:
            logger.error(f"[cache] 获取缓存失败: {e}")
        return None

    @staticmethod
    def set(prefix: str, *args, value: Any, ttl: Optional[int] = None):
        client = get_redis()
        if not client:
            return

        key = CacheService._get_cache_key(prefix, *args)
        try:
            resolved_ttl = CacheService._default_ttl() if ttl is None else ttl
            client.setex(key, resolved_ttl, json.dumps(value, ensure_ascii=False))
            logger.debug(f"[cache] 写入缓存: {key}, ttl={resolved_ttl}")
        except Exception as e:
            logger.warning(f"[cache] 写入缓存失败: {e}")

    @staticmethod
    def delete(prefix: str, *args):
        client = get_redis()
        if not client:
            return

        key = CacheService._get_cache_key(prefix, *args)
        try:
            client.delete(key)
            logger.debug(f"[cache] 删除缓存: {key}")
        except Exception as e:
            logger.warning(f"[cache] 删除缓存失败: {e}")

    @staticmethod
    async def aget(prefix: str, *args) -> Optional[Any]:
        client = await get_async_redis()
        if not client:
            return None

        key = CacheService._get_cache_key(prefix, *args)
        try:
            value = await client.get(key)
            if value:
                logger.debug(f"[cache] 异步命中缓存: {key}")
                return json.loads(value)
        except Exception as e:
            logger.error(f"[cache] 异步获取缓存失败: {e}")
        return None

    @staticmethod
    async def aset(prefix: str, *args, value: Any, ttl: Optional[int] = None):
        client = await get_async_redis()
        if not client:
            return

        key = CacheService._get_cache_key(prefix, *args)
        try:
            resolved_ttl = CacheService._default_ttl() if ttl is None else ttl
            await client.setex(key, resolved_ttl, json.dumps(value, ensure_ascii=False))
            logger.debug(f"[cache] 异步写入缓存: {key}, ttl={resolved_ttl}")
        except Exception as e:
            logger.warning(f"[cache] 异步写入缓存失败: {e}")

    @staticmethod
    async def adelete(prefix: str, *args):
        client = await get_async_redis()
        if not client:
            return

        key = CacheService._get_cache_key(prefix, *args)
        try:
            await client.delete(key)
            logger.debug(f"[cache] 异步删除缓存: {key}")
        except Exception as e:
            logger.warning(f"[cache] 异步删除缓存失败: {e}")


cache_service = CacheService()
