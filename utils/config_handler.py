# yaml-----k : v

import os
import yaml
from utils.path_tool import get_abs_path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

_DEFAULT_JWT_SECRET = "change-this-to-a-long-random-string-in-production"


def load_rag_config(config_path: str=get_abs_path("config/rag.yml"), encoding: str="utf-8"):
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.safe_load(f)

def load_chroma_config(config_path: str=get_abs_path("config/chroma.yml"), encoding: str="utf-8"):
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.safe_load(f)

def load_prompts_config(config_path: str=get_abs_path("config/prompts.yml"), encoding: str="utf-8"):
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.safe_load(f)

def load_agent_config(config_path: str=get_abs_path("config/agent.yml"), encoding: str="utf-8"):
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.safe_load(f)

def load_auth_config(config_path: str=get_abs_path("config/auth.yml"), encoding: str="utf-8"):
    with open(config_path, "r", encoding=encoding) as f:
        config = yaml.safe_load(f) or {}
    if os.getenv("JWT_SECRET_KEY"):
        config["secret_key"] = os.getenv("JWT_SECRET_KEY")

    env = (os.getenv("APP_ENV") or os.getenv("ENV") or "").strip().lower()
    if env in ("prod", "production"):
        secret_key = config.get("secret_key") or ""
        if len(secret_key) < 32 or secret_key == _DEFAULT_JWT_SECRET:
            raise RuntimeError("生产环境必须通过 JWT_SECRET_KEY 配置至少32位的强随机密钥")
    return config


rag_conf = load_rag_config()
chroma_conf = load_chroma_config()
prompts_conf = load_prompts_config()
agent_conf = load_agent_config()
auth_conf = load_auth_config()