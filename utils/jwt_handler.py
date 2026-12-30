from datetime import datetime, timedelta, timezone
from typing import Optional
from utils.config_handler import auth_conf

try:
    import jwt
    from jwt.exceptions import PyJWTError as _JWTError
except ImportError:  # 兼容尚未重新安装依赖的旧环境
    from jose import JWTError as _JWTError, jwt


# 创建JWT
def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=auth_conf.get("access_token_expire_minutes", 60))
    )
    to_encode.update({"exp": expire})
    token = jwt.encode(
        to_encode,
        auth_conf.get("secret_key"),
        algorithm=auth_conf.get("algorithm"),
    )
    if isinstance(token, bytes):
        return token.decode("utf-8")
    return token


# 验证JWT
def decode_access_token(token: str) -> Optional[dict]:
    try:
        return jwt.decode(
            token,
            auth_conf.get("secret_key"),
            algorithms=[auth_conf.get("algorithm")],
        )
    except _JWTError:
        return None
