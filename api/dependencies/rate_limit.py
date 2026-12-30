import os
from fastapi import Request
from api.exceptions.business import BusinessException, RateLimitException
from utils.redis_client import get_async_redis, redis_conf
from utils.logger_handler import logger

# 使用 Lua 脚本保证 INCR 与 EXPIRE 的原子性，同时自愈历史遗留的 TTL=-1 键，防止永久封禁
_RATE_LIMIT_LUA = """
local current = redis.call("INCR", KEYS[1])
if current == 1 then
    redis.call("EXPIRE", KEYS[1], ARGV[1])
else
    if redis.call("TTL", KEYS[1]) == -1 then
        redis.call("EXPIRE", KEYS[1], ARGV[1])
    end
end
return current
"""


class RateLimiter:
    def __init__(
            self,
            max_requests: int = None,
            window_seconds: int = None,
    ):
        conf = redis_conf or {}
        cache_conf = conf.get("cache", {})
        self.max_requests = max_requests if max_requests is not None else cache_conf.get("rate_limit_max_requests", 10)
        self.window_seconds = window_seconds if window_seconds is not None else cache_conf.get("rate_limit_ttl", 60)

        env_trust = os.getenv("TRUST_PROXY_HEADERS")
        if env_trust is not None:
            self.trust_proxy_headers = env_trust.strip().lower() in ("1", "true", "yes")
        else:
            self.trust_proxy_headers = bool(conf.get("trust_proxy_headers", False))

        self.trusted_proxies = set(conf.get("trusted_proxies") or ["127.0.0.1", "::1"])

    def _get_client_ip(self, request: Request) -> str:
        direct_ip = request.client.host if request.client else "unknown"
        # 仅在显式开启代理信任且直连来源位于受信任代理列表时，才采信 X-Forwarded-For
        if self.trust_proxy_headers and direct_ip in self.trusted_proxies:
            forwarded = request.headers.get("X-Forwarded-For")
            if forwarded:
                first_ip = forwarded.split(",")[0].strip()
                if first_ip:
                    return first_ip
        return direct_ip

    async def __call__(self, request: Request):
        client = await get_async_redis()
        if not client:
            return

        client_ip = self._get_client_ip(request)
        path = request.url.path
        key = f"rate_limit:{client_ip}:{path}"

        try:
            current = int(await client.eval(_RATE_LIMIT_LUA, 1, key, self.window_seconds))
            if current > self.max_requests:
                logger.warning(f"[rate_limit]限流触发: ip={client_ip}, path={path}")
                raise RateLimitException(
                    message="请求过于繁忙, 请稍后再试",
                    data={"retry_after": self.window_seconds},
                )
        except BusinessException:
            raise
        except Exception as e:
            logger.warning(f"[rate_limit]限流异常: {e}")


_cache_conf = (redis_conf or {}).get("cache", {})
rate_limit = RateLimiter()
auth_rate_limit = RateLimiter(
    max_requests=_cache_conf.get("auth_rate_limit_max_requests", 5),
    window_seconds=_cache_conf.get("auth_rate_limit_ttl", 60),
)
