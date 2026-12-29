import os
import sys
from contextlib import contextmanager
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, declarative_base
from dotenv import load_dotenv
from utils.path_tool import get_abs_path

# 读取env
load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{get_abs_path('data/smartsweep_agent.db')}"
)


def build_engine(database_url: str):
    """按数据库类型构造 SQLAlchemy Engine，避免 SQLite 传入不适用的连接池参数。"""
    if database_url.startswith("sqlite"):
        connect_args = {"check_same_thread": False, "timeout": 30}
        eng = create_engine(
            database_url,
            connect_args=connect_args,
        )
        # 对文件型 SQLite 启用 WAL 与外键约束，缓解并发读写锁冲突
        if ":memory:" not in database_url:
            try:
                @event.listens_for(eng, "connect")
                def _set_sqlite_pragma(dbapi_connection, _connection_record):
                    cursor = dbapi_connection.cursor()
                    cursor.execute("PRAGMA journal_mode=WAL")
                    cursor.execute("PRAGMA foreign_keys=ON")
                    cursor.close()
            except Exception:
                pass
        return eng

    return create_engine(
        database_url,
        pool_size=int(os.getenv("DB_POOL_SIZE", "10")),
        max_overflow=int(os.getenv("DB_MAX_OVERFLOW", "20")),
        pool_timeout=int(os.getenv("DB_POOL_TIMEOUT", "30")),
        pool_pre_ping=True,     # 每次连接前先ping, 防止连接断开
        pool_recycle=int(os.getenv("DB_POOL_RECYCLE", "1800")),
    )


engine = build_engine(DATABASE_URL)

# 会话工厂
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

Base = declarative_base()


def init_db():
    """初始化数据库表结构；容忍多 worker 并发启动时的已存在竞争错误。"""
    try:
        Base.metadata.create_all(bind=engine)
    except Exception as exc:
        if "already exists" in str(exc).lower():
            print(f"[db] 表结构并发创建提示(已忽略): {exc}", file=sys.stderr)
            return
        raise


@contextmanager
def db_session_scope():
    """短生命周期数据库会话上下文管理器，确保异常回滚并立即归还连接池。"""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
