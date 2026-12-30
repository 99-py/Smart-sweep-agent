import os
import sys
from contextlib import asynccontextmanager, contextmanager
import anyio
from sqlalchemy import create_engine, event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from dotenv import load_dotenv
from utils.path_tool import get_abs_path

# 读取env
load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{get_abs_path('data/smartsweep_agent.db')}"
)


def to_async_database_url(database_url: str) -> str:
    """将常见同步 SQLAlchemy 连接串自动映射为对应的异步驱动连接串。"""
    if database_url.startswith("sqlite+aiosqlite://"):
        return database_url
    if database_url.startswith("sqlite://"):
        return database_url.replace("sqlite://", "sqlite+aiosqlite://", 1)
    if database_url.startswith("mysql+aiomysql://"):
        return database_url
    if database_url.startswith("mysql+pymysql://"):
        return database_url.replace("mysql+pymysql://", "mysql+aiomysql://", 1)
    if database_url.startswith("mysql://"):
        return database_url.replace("mysql://", "mysql+aiomysql://", 1)
    return database_url


def _attach_sqlite_pragmas(target_engine, database_url: str):
    if ":memory:" in database_url:
        return
    try:
        @event.listens_for(target_engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    except Exception:
        pass


def build_engine(database_url: str):
    """按数据库类型构造同步 SQLAlchemy Engine（供日志线程、迁移脚本与同步单测使用）。"""
    if database_url.startswith("sqlite"):
        eng = create_engine(
            database_url,
            connect_args={"check_same_thread": False, "timeout": 30},
        )
        _attach_sqlite_pragmas(eng, database_url)
        return eng

    return create_engine(
        database_url,
        pool_size=int(os.getenv("DB_POOL_SIZE", "10")),
        max_overflow=int(os.getenv("DB_MAX_OVERFLOW", "20")),
        pool_timeout=int(os.getenv("DB_POOL_TIMEOUT", "30")),
        pool_pre_ping=True,
        pool_recycle=int(os.getenv("DB_POOL_RECYCLE", "1800")),
    )


def build_async_engine(database_url: str):
    """按数据库类型构造异步 SQLAlchemy AsyncEngine（供 FastAPI 异步路由使用）。"""
    async_url = to_async_database_url(database_url)
    if async_url.startswith("sqlite"):
        eng = create_async_engine(
            async_url,
            connect_args={"check_same_thread": False, "timeout": 30},
        )
        _attach_sqlite_pragmas(getattr(eng, "sync_engine", eng), async_url)
        return eng

    return create_async_engine(
        async_url,
        pool_size=int(os.getenv("DB_POOL_SIZE", "10")),
        max_overflow=int(os.getenv("DB_MAX_OVERFLOW", "20")),
        pool_timeout=int(os.getenv("DB_POOL_TIMEOUT", "30")),
        pool_pre_ping=True,
        pool_recycle=int(os.getenv("DB_POOL_RECYCLE", "1800")),
    )


engine = build_engine(DATABASE_URL)

# 同步会话工厂（供后台日志批写线程与脚本使用）
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

# 惰性异步引擎与会话工厂（避免导入阶段即依赖异步驱动或提前绑定事件循环）
_async_engine = None
_async_session_factory = None


def get_async_engine():
    global _async_engine
    if _async_engine is None:
        _async_engine = build_async_engine(DATABASE_URL)
    return _async_engine


def get_async_session_factory():
    global _async_session_factory
    if _async_session_factory is None:
        _async_session_factory = async_sessionmaker(
            bind=get_async_engine(),
            class_=AsyncSession,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
    return _async_session_factory


Base = declarative_base()


def init_db():
    """同步初始化数据库表结构；容忍多 worker 并发启动时的已存在竞争错误。"""
    try:
        Base.metadata.create_all(bind=engine)
    except Exception as exc:
        if "already exists" in str(exc).lower():
            print(f"[db] 表结构并发创建提示(已忽略): {exc}", file=sys.stderr)
            return
        raise


async def ainit_db():
    """异步初始化数据库表结构；若环境缺少异步驱动则回退线程池同步建表。"""
    try:
        async_engine = get_async_engine()
        async with async_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    except (ImportError, ModuleNotFoundError) as exc:
        print(f"[db] 异步驱动未就绪，回退同步建表: {exc}", file=sys.stderr)
        await anyio.to_thread.run_sync(init_db)
    except Exception as exc:
        if "already exists" in str(exc).lower():
            print(f"[db] 表结构并发创建提示(已忽略): {exc}", file=sys.stderr)
            return
        raise


async def aclose_db():
    """释放异步数据库引擎连接池（幂等）。"""
    global _async_engine, _async_session_factory
    eng = _async_engine
    _async_engine = None
    _async_session_factory = None
    if eng is not None:
        await eng.dispose()


@contextmanager
def db_session_scope():
    """同步短生命周期数据库会话上下文管理器。"""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@asynccontextmanager
async def async_db_session_scope():
    """异步短生命周期数据库会话上下文管理器，确保异常回滚并立即归还连接池。"""
    session_factory = get_async_session_factory()
    async with session_factory() as db:
        try:
            yield db
        except Exception:
            await db.rollback()
            raise


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


async def get_async_db():
    async with async_db_session_scope() as db:
        yield db
