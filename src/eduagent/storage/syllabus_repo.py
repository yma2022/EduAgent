"""Repository for Syllabus persistence."""

from __future__ import annotations

import json
import sqlite3

from eduagent.models.schemas import Syllabus, SyllabusSection


class SyllabusRepo:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save(self, syllabus: Syllabus) -> None:
        sections_json = json.dumps(
            [s.model_dump() for s in syllabus.sections]
        )
        self._conn.execute(
            """INSERT OR REPLACE INTO syllabi
               (id, user_profile_id, title, sections, generated_at)
               VALUES (?, ?, ?, ?, ?)""",
            (
                syllabus.id,
                syllabus.user_profile_id,
                syllabus.title,
                sections_json,
                syllabus.generated_at.isoformat(),
            ),
        )
        self._conn.commit()

    def get(self, syllabus_id: str) -> Syllabus | None:
        row = self._conn.execute(
            "SELECT * FROM syllabi WHERE id = ?", (syllabus_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_model(row)

    def get_by_user(self, user_profile_id: str) -> Syllabus | None:
        row = self._conn.execute(
            "SELECT * FROM syllabi WHERE user_profile_id = ? ORDER BY generated_at DESC LIMIT 1",
            (user_profile_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_model(row)

    def delete(self, syllabus_id: str) -> None:
        self._conn.execute(
            "DELETE FROM syllabi WHERE id = ?", (syllabus_id,)
        )
        self._conn.commit()

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> Syllabus:
        sections = [
            SyllabusSection(**s) for s in json.loads(row["sections"])
        ]
        return Syllabus(
            id=row["id"],
            user_profile_id=row["user_profile_id"],
            title=row["title"],
            sections=sections,
            generated_at=row["generated_at"],
        )
