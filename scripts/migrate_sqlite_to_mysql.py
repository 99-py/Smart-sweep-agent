"""
    若你的 SQLite 有之前的用户/会话数据，
    该脚本用于安全迁移到 MySQL（从 .env 读取目标 DATABASE_URL）。
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from session.models import UserORM, ChatSessionORM, ChatMessageORM
from utils.db import Base


def migrate(sqlite_path: str | None = None, target_url: str | None = None) -> tuple[int, int, int]:
    load_dotenv()
    source_path = sqlite_path or os.getenv("SQLITE_PATH", str(PROJECT_ROOT / "data" / "smartsweep_agent.db"))
    dest_url = target_url or os.getenv("DATABASE_URL", "")

    if not dest_url or dest_url.startswith("sqlite"):
        raise ValueError("请通过 DATABASE_URL 指定目标非 SQLite 数据库连接串（例如 mysql+pymysql://...）")

    old_engine = create_engine(f"sqlite:///{source_path}")
    new_engine = create_engine(dest_url, pool_pre_ping=True)

    Base.metadata.create_all(bind=new_engine)

    OldSession = sessionmaker(bind=old_engine)
    NewSession = sessionmaker(bind=new_engine)

    old_db = OldSession()
    new_db = NewSession()
    try:
        users = old_db.query(UserORM).all()
        for user in users:
            new_db.merge(user)

        sessions = old_db.query(ChatSessionORM).all()
        for session in sessions:
            new_db.merge(session)

        messages = old_db.query(ChatMessageORM).all()
        for msg in messages:
            new_db.merge(msg)

        new_db.commit()
        print(f"迁移完成: users={len(users)}, sessions={len(sessions)}, messages={len(messages)}")
        return len(users), len(sessions), len(messages)
    except Exception:
        new_db.rollback()
        raise
    finally:
        old_db.close()
        new_db.close()
        old_engine.dispose()
        new_engine.dispose()


if __name__ == "__main__":
    migrate()
