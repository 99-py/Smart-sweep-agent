import json
import uuid
from datetime import datetime
from typing import List, Optional
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session
from session.models import ChatSessionORM, ChatMessageORM, UserORM


class SessionRepository:
    def create_session(
            self,
            db: Session,
            user_id: Optional[str] = None,
    ) -> ChatSessionORM:
        session_id = str(uuid.uuid4())

        session = ChatSessionORM(
            id=session_id,
            user_id=user_id,
            created_at=datetime.now(),
            updated_at=datetime.now(),
        )

        db.add(session)
        db.commit()
        db.refresh(session)

        return session

    def get_session(
            self,
            db: Session,
            session_id: str,
    ) -> Optional[ChatSessionORM]:
        return db.query(ChatSessionORM).filter(
            ChatSessionORM.id == session_id
        ).first()

    def get_or_create_session(
            self,
            db: Session,
            session_id: Optional[str] = None,
            user_id: Optional[str] = None,
    ) -> ChatSessionORM:
        if session_id:
            session = self.get_session(db, session_id)
            if session:
                return session

        return self.create_session(db, user_id=user_id)

    def add_message(
            self,
            db: Session,
            session_id: str,
            role: str,
            content: str,
            metadata: Optional[dict] = None,
    ) -> ChatMessageORM:
        metadata_json = json.dumps(metadata, ensure_ascii=False) if metadata else None

        message = ChatMessageORM(
            session_id=session_id,
            role=role,
            content=content,
            metadata_json=metadata_json,
            created_at=datetime.now(),
        )

        db.add(message)

        session = self.get_session(db, session_id)
        if session:
            session.updated_at = datetime.now()
            if not session.title and role == "user":
                session.title = content[:20]

        db.commit()
        db.refresh(message)

        return message

    def add_turn_messages(
            self,
            db: Session,
            session_id: str,
            user_content: str,
            assistant_content: str,
            user_metadata: Optional[dict] = None,
            assistant_metadata: Optional[dict] = None,
    ) -> tuple[ChatMessageORM, ChatMessageORM]:
        """在单个事务内原子写入一轮用户提问与助手回复，避免半截入库并减少往返。"""
        now = datetime.now()
        user_msg = ChatMessageORM(
            session_id=session_id,
            role="user",
            content=user_content,
            metadata_json=json.dumps(user_metadata, ensure_ascii=False) if user_metadata else None,
            created_at=now,
        )
        assistant_msg = ChatMessageORM(
            session_id=session_id,
            role="assistant",
            content=assistant_content,
            metadata_json=json.dumps(assistant_metadata, ensure_ascii=False) if assistant_metadata else None,
            created_at=now,
        )
        db.add(user_msg)
        db.add(assistant_msg)

        session = self.get_session(db, session_id)
        if session:
            session.updated_at = now
            if not session.title and user_content:
                session.title = user_content[:20]

        db.commit()
        db.refresh(user_msg)
        db.refresh(assistant_msg)
        return user_msg, assistant_msg

    def get_messages(
            self,
            db: Session,
            session_id: str
    ) -> List[ChatMessageORM]:
        return db.query(ChatMessageORM).filter(
            ChatMessageORM.session_id == session_id
        ).order_by(ChatMessageORM.created_at.asc(), ChatMessageORM.id.asc()).all()

    # 获取会话列表
    def list_sessions(
            self,
            db: Session,
            user_id: Optional[str] = None,
    ) -> List[ChatSessionORM]:
        query = db.query(ChatSessionORM)

        if user_id is not None:
            query = query.filter(ChatSessionORM.user_id == user_id)
        else:
            query = query.filter(ChatSessionORM.user_id.is_(None))

        return query.order_by(ChatSessionORM.updated_at.desc()).all()

    def delete_session(
            self,
            db: Session,
            session_id: str,
    ) -> bool:
        session = self.get_session(db, session_id)

        if not session:
            return False

        db.delete(session)
        db.commit()

        return True

    def get_user(self, db: Session, user_id: str) -> Optional[UserORM]:
        return db.query(UserORM).filter(UserORM.id == user_id).first()

    def get_user_by_username(self, db: Session, username: str) -> Optional[UserORM]:
        return db.query(UserORM).filter(UserORM.username == username).first()

    def create_user(
            self,
            db: Session,
            user_id: str,
            username: str,
            password_hash: str,
    ) -> UserORM:
        user = UserORM(
            id=user_id,
            username=username,
            password_hash=password_hash,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user

    # ===== 异步 ORM 方法（供 FastAPI 异步路由使用） =====

    async def acreate_session(
            self,
            db: AsyncSession,
            user_id: Optional[str] = None,
    ) -> ChatSessionORM:
        session = ChatSessionORM(
            id=str(uuid.uuid4()),
            user_id=user_id,
            created_at=datetime.now(),
            updated_at=datetime.now(),
        )
        db.add(session)
        await db.commit()
        await db.refresh(session)
        return session

    async def aget_session(
            self,
            db: AsyncSession,
            session_id: str,
    ) -> Optional[ChatSessionORM]:
        result = await db.execute(
            select(ChatSessionORM).where(ChatSessionORM.id == session_id)
        )
        return result.scalars().first()

    async def aget_or_create_session(
            self,
            db: AsyncSession,
            session_id: Optional[str] = None,
            user_id: Optional[str] = None,
    ) -> ChatSessionORM:
        if session_id:
            session = await self.aget_session(db, session_id)
            if session:
                return session
        return await self.acreate_session(db, user_id=user_id)

    async def aadd_message(
            self,
            db: AsyncSession,
            session_id: str,
            role: str,
            content: str,
            metadata: Optional[dict] = None,
    ) -> ChatMessageORM:
        metadata_json = json.dumps(metadata, ensure_ascii=False) if metadata else None
        now = datetime.now()
        message = ChatMessageORM(
            session_id=session_id,
            role=role,
            content=content,
            metadata_json=metadata_json,
            created_at=now,
        )
        db.add(message)

        session = await self.aget_session(db, session_id)
        if session:
            session.updated_at = now
            if not session.title and role == "user":
                session.title = content[:20]

        await db.commit()
        await db.refresh(message)
        return message

    async def aadd_turn_messages(
            self,
            db: AsyncSession,
            session_id: str,
            user_content: str,
            assistant_content: str,
            user_metadata: Optional[dict] = None,
            assistant_metadata: Optional[dict] = None,
    ) -> tuple[ChatMessageORM, ChatMessageORM]:
        now = datetime.now()
        user_msg = ChatMessageORM(
            session_id=session_id,
            role="user",
            content=user_content,
            metadata_json=json.dumps(user_metadata, ensure_ascii=False) if user_metadata else None,
            created_at=now,
        )
        assistant_msg = ChatMessageORM(
            session_id=session_id,
            role="assistant",
            content=assistant_content,
            metadata_json=json.dumps(assistant_metadata, ensure_ascii=False) if assistant_metadata else None,
            created_at=now,
        )
        db.add(user_msg)
        db.add(assistant_msg)

        session = await self.aget_session(db, session_id)
        if session:
            session.updated_at = now
            if not session.title and user_content:
                session.title = user_content[:20]

        await db.commit()
        await db.refresh(user_msg)
        await db.refresh(assistant_msg)
        return user_msg, assistant_msg

    async def aget_messages(
            self,
            db: AsyncSession,
            session_id: str,
    ) -> List[ChatMessageORM]:
        result = await db.execute(
            select(ChatMessageORM)
            .where(ChatMessageORM.session_id == session_id)
            .order_by(ChatMessageORM.created_at.asc(), ChatMessageORM.id.asc())
        )
        return list(result.scalars().all())

    async def alist_sessions(
            self,
            db: AsyncSession,
            user_id: Optional[str] = None,
    ) -> List[ChatSessionORM]:
        stmt = select(ChatSessionORM)
        if user_id is not None:
            stmt = stmt.where(ChatSessionORM.user_id == user_id)
        else:
            stmt = stmt.where(ChatSessionORM.user_id.is_(None))
        stmt = stmt.order_by(ChatSessionORM.updated_at.desc())
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def adelete_session(
            self,
            db: AsyncSession,
            session_id: str,
    ) -> bool:
        session = await self.aget_session(db, session_id)
        if not session:
            return False
        await db.delete(session)
        await db.commit()
        return True

    async def aget_user(self, db: AsyncSession, user_id: str) -> Optional[UserORM]:
        result = await db.execute(select(UserORM).where(UserORM.id == user_id))
        return result.scalars().first()

    async def aget_user_by_username(self, db: AsyncSession, username: str) -> Optional[UserORM]:
        result = await db.execute(select(UserORM).where(UserORM.username == username))
        return result.scalars().first()

    async def acreate_user(
            self,
            db: AsyncSession,
            user_id: str,
            username: str,
            password_hash: str,
    ) -> UserORM:
        user = UserORM(
            id=user_id,
            username=username,
            password_hash=password_hash,
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)
        return user


session_repository = SessionRepository()








