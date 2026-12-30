"""
    创建、读取session
    添加消息
    获取历史消息
"""
from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session
from session.repository import session_repository


class SessionManager:
    def get_or_create_session(
            self,
            db: Session,
            session_id: Optional[str] = None,
            user_id: Optional[str] = None,
    ):
        return session_repository.get_or_create_session(
            db=db,
            session_id=session_id,
            user_id=user_id,
        )

    def add_message(
            self,
            db: Session,
            session_id: str,
            role: str,
            content: str,
            metadata: Optional[dict] = None,
    ):
        return session_repository.add_message(
            db=db,
            session_id=session_id,
            role=role,
            content=content,
            metadata=metadata,
        )

    def add_turn_messages(
            self,
            db: Session,
            session_id: str,
            user_content: str,
            assistant_content: str,
            user_metadata: Optional[dict] = None,
            assistant_metadata: Optional[dict] = None,
    ):
        return session_repository.add_turn_messages(
            db=db,
            session_id=session_id,
            user_content=user_content,
            assistant_content=assistant_content,
            user_metadata=user_metadata,
            assistant_metadata=assistant_metadata,
        )

    def get_session(
            self,
            db: Session,
            session_id: str,
    ):
        return session_repository.get_session(
            db=db,
            session_id=session_id,
        )

    def get_messages(
            self,
            db: Session,
            session_id: str
    ):
        return session_repository.get_messages(
            db=db,
            session_id=session_id,
        )

    def list_sessions(
            self,
            db: Session,
            user_id: Optional[str] = None,
    ):
        return session_repository.list_sessions(
            db=db,
            user_id=user_id,
        )

    def delete_session(
            self,
            db: Session,
            session_id: str,
    ) -> bool:
        return session_repository.delete_session(
            db=db,
            session_id=session_id,
        )

    def get_user(self, db: Session, user_id: str):
        return session_repository.get_user(db=db, user_id=user_id)

    def get_user_by_username(self, db: Session, username: str):
        return session_repository.get_user_by_username(db=db, username=username)

    def create_user(self, db: Session, user_id: str, username: str, password_hash: str):
        return session_repository.create_user(
            db=db,
            user_id=user_id,
            username=username,
            password_hash=password_hash,
        )

    # ===== 异步方法 =====

    async def aget_or_create_session(
            self,
            db: AsyncSession,
            session_id: Optional[str] = None,
            user_id: Optional[str] = None,
    ):
        return await session_repository.aget_or_create_session(
            db=db,
            session_id=session_id,
            user_id=user_id,
        )

    async def aadd_message(
            self,
            db: AsyncSession,
            session_id: str,
            role: str,
            content: str,
            metadata: Optional[dict] = None,
    ):
        return await session_repository.aadd_message(
            db=db,
            session_id=session_id,
            role=role,
            content=content,
            metadata=metadata,
        )

    async def aadd_turn_messages(
            self,
            db: AsyncSession,
            session_id: str,
            user_content: str,
            assistant_content: str,
            user_metadata: Optional[dict] = None,
            assistant_metadata: Optional[dict] = None,
    ):
        return await session_repository.aadd_turn_messages(
            db=db,
            session_id=session_id,
            user_content=user_content,
            assistant_content=assistant_content,
            user_metadata=user_metadata,
            assistant_metadata=assistant_metadata,
        )

    async def aget_session(
            self,
            db: AsyncSession,
            session_id: str,
    ):
        return await session_repository.aget_session(
            db=db,
            session_id=session_id,
        )

    async def aget_messages(
            self,
            db: AsyncSession,
            session_id: str,
    ):
        return await session_repository.aget_messages(
            db=db,
            session_id=session_id,
        )

    async def alist_sessions(
            self,
            db: AsyncSession,
            user_id: Optional[str] = None,
    ):
        return await session_repository.alist_sessions(
            db=db,
            user_id=user_id,
        )

    async def adelete_session(
            self,
            db: AsyncSession,
            session_id: str,
    ) -> bool:
        return await session_repository.adelete_session(
            db=db,
            session_id=session_id,
        )

    async def aget_user(self, db: AsyncSession, user_id: str):
        return await session_repository.aget_user(db=db, user_id=user_id)

    async def aget_user_by_username(self, db: AsyncSession, username: str):
        return await session_repository.aget_user_by_username(db=db, username=username)

    async def acreate_user(self, db: AsyncSession, user_id: str, username: str, password_hash: str):
        return await session_repository.acreate_user(
            db=db,
            user_id=user_id,
            username=username,
            password_hash=password_hash,
        )


session_manager = SessionManager()



