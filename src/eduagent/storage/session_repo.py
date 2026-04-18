"""Repository for Session, ChatMessage, and Progress persistence."""

from __future__ import annotations

import sqlite3

from eduagent.models.schemas import (
    ChatMessage,
    MessageRole,
    Progress,
    SectionStatus,
    Session,
    SessionStatus,
)


class SessionRepo:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    # ── Session CRUD ───────────────────────────────────────────────────

    def save_session(self, session: Session) -> None:
        self._conn.execute(
            """INSERT OR REPLACE INTO sessions
               (id, user_profile_id, syllabus_id, current_section_index, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                session.id,
                session.user_profile_id,
                session.syllabus_id,
                session.current_section_index,
                session.status.value,
                session.created_at.isoformat(),
            ),
        )
        self._conn.commit()

    def get_session(self, session_id: str) -> Session | None:
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if row is None:
            return None
        return Session(
            id=row["id"],
            user_profile_id=row["user_profile_id"],
            syllabus_id=row["syllabus_id"],
            current_section_index=row["current_section_index"],
            status=SessionStatus(row["status"]),
            created_at=row["created_at"],
        )

    def get_active_session(self, user_profile_id: str) -> Session | None:
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE user_profile_id = ? AND status = ? ORDER BY created_at DESC LIMIT 1",
            (user_profile_id, SessionStatus.ACTIVE.value),
        ).fetchone()
        if row is None:
            return None
        return Session(
            id=row["id"],
            user_profile_id=row["user_profile_id"],
            syllabus_id=row["syllabus_id"],
            current_section_index=row["current_section_index"],
            status=SessionStatus(row["status"]),
            created_at=row["created_at"],
        )

    def delete_session(self, session_id: str) -> None:
        self._conn.execute("DELETE FROM progress WHERE session_id = ?", (session_id,))
        self._conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
        self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        self._conn.commit()

    # ── ChatMessage CRUD ───────────────────────────────────────────────

    def save_message(self, message: ChatMessage) -> None:
        self._conn.execute(
            """INSERT INTO chat_messages
               (id, session_id, role, content, timestamp)
               VALUES (?, ?, ?, ?, ?)""",
            (
                message.id,
                message.session_id,
                message.role.value,
                message.content,
                message.timestamp.isoformat(),
            ),
        )
        self._conn.commit()

    def get_messages(self, session_id: str) -> list[ChatMessage]:
        rows = self._conn.execute(
            "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY timestamp",
            (session_id,),
        ).fetchall()
        return [
            ChatMessage(
                id=r["id"],
                session_id=r["session_id"],
                role=MessageRole(r["role"]),
                content=r["content"],
                timestamp=r["timestamp"],
            )
            for r in rows
        ]

    # ── Progress CRUD ──────────────────────────────────────────────────

    def save_progress(self, progress: Progress) -> None:
        self._conn.execute(
            """INSERT OR REPLACE INTO progress
               (id, session_id, section_index, status, score, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                progress.id,
                progress.session_id,
                progress.section_index,
                progress.status.value,
                progress.score,
                progress.updated_at.isoformat(),
            ),
        )
        self._conn.commit()

    def get_progress(self, session_id: str) -> list[Progress]:
        rows = self._conn.execute(
            "SELECT * FROM progress WHERE session_id = ? ORDER BY section_index",
            (session_id,),
        ).fetchall()
        return [
            Progress(
                id=r["id"],
                session_id=r["session_id"],
                section_index=r["section_index"],
                status=SectionStatus(r["status"]),
                score=r["score"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def get_section_progress(self, session_id: str, section_index: int) -> Progress | None:
        row = self._conn.execute(
            "SELECT * FROM progress WHERE session_id = ? AND section_index = ?",
            (session_id, section_index),
        ).fetchone()
        if row is None:
            return None
        return Progress(
            id=row["id"],
            session_id=row["session_id"],
            section_index=row["section_index"],
            status=SectionStatus(row["status"]),
            score=row["score"],
            updated_at=row["updated_at"],
        )
