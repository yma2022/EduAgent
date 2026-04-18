"""Repository for UserProfile persistence."""

from __future__ import annotations

import json
import sqlite3

from eduagent.models.schemas import UserProfile


class UserRepo:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save(self, profile: UserProfile) -> None:
        self._conn.execute(
            """INSERT OR REPLACE INTO user_profiles
               (id, name, experience_level, goals, interests, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                profile.id,
                profile.name,
                profile.experience_level.value,
                profile.goals,
                json.dumps(profile.interests),
                profile.created_at.isoformat(),
            ),
        )
        self._conn.commit()

    def get(self, profile_id: str) -> UserProfile | None:
        row = self._conn.execute(
            "SELECT * FROM user_profiles WHERE id = ?", (profile_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_model(row)

    def get_latest(self) -> UserProfile | None:
        row = self._conn.execute(
            "SELECT * FROM user_profiles ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        return self._row_to_model(row)

    def delete(self, profile_id: str) -> None:
        self._conn.execute(
            "DELETE FROM user_profiles WHERE id = ?", (profile_id,)
        )
        self._conn.commit()

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> UserProfile:
        return UserProfile(
            id=row["id"],
            name=row["name"],
            experience_level=row["experience_level"],
            goals=row["goals"],
            interests=json.loads(row["interests"]),
            created_at=row["created_at"],
        )
