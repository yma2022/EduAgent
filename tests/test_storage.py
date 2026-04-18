"""Tests for the SQLite storage layer."""

import sqlite3

import pytest

from eduagent.models.schemas import (
    ChatMessage,
    ExperienceLevel,
    MessageRole,
    Progress,
    SectionStatus,
    Session,
    SessionStatus,
    Syllabus,
    SyllabusSection,
    UserProfile,
)
from eduagent.storage.database import get_connection
from eduagent.storage.session_repo import SessionRepo
from eduagent.storage.syllabus_repo import SyllabusRepo
from eduagent.storage.user_repo import UserRepo


@pytest.fixture()
def conn():
    """In-memory SQLite database, initialized with schema."""
    c = get_connection(":memory:")
    from eduagent.storage.database import _SCHEMA_SQL

    c.executescript(_SCHEMA_SQL)
    yield c
    c.close()


def _seed_user(conn: sqlite3.Connection, user_id: str = "u1") -> UserProfile:
    """Insert a UserProfile so foreign-key constraints are satisfied."""
    profile = UserProfile(
        id=user_id,
        name="Test User",
        experience_level=ExperienceLevel.BEGINNER,
        goals="testing",
    )
    UserRepo(conn).save(profile)
    return profile


def _seed_syllabus(conn: sqlite3.Connection, user_id: str = "u1", syllabus_id: str = "s1") -> Syllabus:
    """Insert a Syllabus (and its parent user) so FK constraints are satisfied."""
    _seed_user(conn, user_id)
    syllabus = Syllabus(
        id=syllabus_id,
        user_profile_id=user_id,
        title="Test Syllabus",
        sections=[SyllabusSection(topic="Topic 1")],
    )
    SyllabusRepo(conn).save(syllabus)
    return syllabus


# ── init_db ────────────────────────────────────────────────────────────────


class TestInitDb:
    def test_creates_all_tables(self, conn: sqlite3.Connection):
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "user_profiles" in tables
        assert "syllabi" in tables
        assert "sessions" in tables
        assert "chat_messages" in tables
        assert "progress" in tables


# ── UserRepo ───────────────────────────────────────────────────────────────


class TestUserRepo:
    def _make_profile(self, **overrides) -> UserProfile:
        defaults = dict(
            name="Alice",
            experience_level=ExperienceLevel.BEGINNER,
            goals="Learn system design",
            interests=["caching", "databases"],
        )
        defaults.update(overrides)
        return UserProfile(**defaults)

    def test_save_and_get(self, conn: sqlite3.Connection):
        repo = UserRepo(conn)
        profile = self._make_profile()
        repo.save(profile)

        loaded = repo.get(profile.id)
        assert loaded is not None
        assert loaded.name == profile.name
        assert loaded.experience_level == profile.experience_level
        assert loaded.goals == profile.goals
        assert loaded.interests == profile.interests

    def test_get_returns_none_for_missing(self, conn: sqlite3.Connection):
        repo = UserRepo(conn)
        assert repo.get("nonexistent") is None

    def test_get_latest(self, conn: sqlite3.Connection):
        repo = UserRepo(conn)
        p1 = self._make_profile(name="First")
        p2 = self._make_profile(name="Second")
        repo.save(p1)
        repo.save(p2)

        latest = repo.get_latest()
        assert latest is not None
        assert latest.name == "Second"

    def test_save_update(self, conn: sqlite3.Connection):
        repo = UserRepo(conn)
        profile = self._make_profile()
        repo.save(profile)

        profile.goals = "Updated goals"
        repo.save(profile)

        loaded = repo.get(profile.id)
        assert loaded is not None
        assert loaded.goals == "Updated goals"

    def test_delete(self, conn: sqlite3.Connection):
        repo = UserRepo(conn)
        profile = self._make_profile()
        repo.save(profile)
        repo.delete(profile.id)
        assert repo.get(profile.id) is None


# ── SyllabusRepo ───────────────────────────────────────────────────────────


class TestSyllabusRepo:
    def _make_syllabus(self, conn: sqlite3.Connection, user_id: str = "u1") -> Syllabus:
        # Ensure parent user exists (idempotent thanks to INSERT OR REPLACE)
        _seed_user(conn, user_id)
        return Syllabus(
            user_profile_id=user_id,
            title="System Design 101",
            sections=[
                SyllabusSection(
                    topic="Load Balancing",
                    subtopics=["Round robin", "Consistent hashing"],
                    estimated_depth="medium",
                    learning_objectives=["Explain LB strategies"],
                ),
                SyllabusSection(topic="Caching"),
            ],
        )

    def test_save_and_get(self, conn: sqlite3.Connection):
        repo = SyllabusRepo(conn)
        syllabus = self._make_syllabus(conn)
        repo.save(syllabus)

        loaded = repo.get(syllabus.id)
        assert loaded is not None
        assert loaded.title == syllabus.title
        assert len(loaded.sections) == 2
        assert loaded.sections[0].topic == "Load Balancing"
        assert loaded.sections[0].subtopics == ["Round robin", "Consistent hashing"]

    def test_get_by_user(self, conn: sqlite3.Connection):
        repo = SyllabusRepo(conn)
        s1 = self._make_syllabus(conn, user_id="u1")
        s2 = self._make_syllabus(conn, user_id="u1")
        repo.save(s1)
        repo.save(s2)

        latest = repo.get_by_user("u1")
        assert latest is not None
        assert latest.id == s2.id  # most recent

    def test_get_returns_none_for_missing(self, conn: sqlite3.Connection):
        repo = SyllabusRepo(conn)
        assert repo.get("nonexistent") is None

    def test_delete(self, conn: sqlite3.Connection):
        repo = SyllabusRepo(conn)
        syllabus = self._make_syllabus(conn)
        repo.save(syllabus)
        repo.delete(syllabus.id)
        assert repo.get(syllabus.id) is None


# ── SessionRepo — Sessions ─────────────────────────────────────────────────


class TestSessionRepoSessions:
    def test_save_and_get(self, conn: sqlite3.Connection):
        _seed_syllabus(conn, "u1", "s1")
        repo = SessionRepo(conn)
        session = Session(user_profile_id="u1", syllabus_id="s1")
        repo.save_session(session)

        loaded = repo.get_session(session.id)
        assert loaded is not None
        assert loaded.status == SessionStatus.ACTIVE
        assert loaded.current_section_index == 0

    def test_get_active_session(self, conn: sqlite3.Connection):
        _seed_syllabus(conn, "u1", "s1")
        repo = SessionRepo(conn)
        s1 = Session(user_profile_id="u1", syllabus_id="s1", status=SessionStatus.COMPLETED)
        s2 = Session(user_profile_id="u1", syllabus_id="s1", status=SessionStatus.ACTIVE)
        repo.save_session(s1)
        repo.save_session(s2)

        active = repo.get_active_session("u1")
        assert active is not None
        assert active.id == s2.id

    def test_get_active_returns_none(self, conn: sqlite3.Connection):
        repo = SessionRepo(conn)
        assert repo.get_active_session("u1") is None

    def test_delete_cascades(self, conn: sqlite3.Connection):
        _seed_syllabus(conn, "u1", "s1")
        repo = SessionRepo(conn)
        session = Session(user_profile_id="u1", syllabus_id="s1")
        repo.save_session(session)

        msg = ChatMessage(session_id=session.id, role=MessageRole.USER, content="hi")
        repo.save_message(msg)
        prog = Progress(session_id=session.id, section_index=0)
        repo.save_progress(prog)

        repo.delete_session(session.id)
        assert repo.get_session(session.id) is None
        assert repo.get_messages(session.id) == []
        assert repo.get_progress(session.id) == []


# ── SessionRepo — ChatMessages ─────────────────────────────────────────────


class TestSessionRepoMessages:
    def test_save_and_get_messages(self, conn: sqlite3.Connection):
        _seed_syllabus(conn, "u1", "s1")
        repo = SessionRepo(conn)
        session = Session(user_profile_id="u1", syllabus_id="s1")
        repo.save_session(session)

        m1 = ChatMessage(session_id=session.id, role=MessageRole.USER, content="Hello")
        m2 = ChatMessage(session_id=session.id, role=MessageRole.INSTRUCTOR, content="Welcome!")
        repo.save_message(m1)
        repo.save_message(m2)

        messages = repo.get_messages(session.id)
        assert len(messages) == 2
        assert messages[0].role == MessageRole.USER
        assert messages[1].role == MessageRole.INSTRUCTOR

    def test_empty_messages(self, conn: sqlite3.Connection):
        repo = SessionRepo(conn)
        assert repo.get_messages("no-session") == []


# ── SessionRepo — Progress ─────────────────────────────────────────────────


class TestSessionRepoProgress:
    def test_save_and_get(self, conn: sqlite3.Connection):
        _seed_syllabus(conn, "u1", "s1")
        repo = SessionRepo(conn)
        session = Session(user_profile_id="u1", syllabus_id="s1")
        repo.save_session(session)

        p = Progress(session_id=session.id, section_index=0, status=SectionStatus.COMPLETED, score=0.9)
        repo.save_progress(p)

        results = repo.get_progress(session.id)
        assert len(results) == 1
        assert results[0].score == 0.9
        assert results[0].status == SectionStatus.COMPLETED

    def test_get_section_progress(self, conn: sqlite3.Connection):
        _seed_syllabus(conn, "u1", "s1")
        repo = SessionRepo(conn)
        session = Session(user_profile_id="u1", syllabus_id="s1")
        repo.save_session(session)

        p0 = Progress(session_id=session.id, section_index=0, status=SectionStatus.COMPLETED)
        p1 = Progress(session_id=session.id, section_index=1, status=SectionStatus.IN_PROGRESS)
        repo.save_progress(p0)
        repo.save_progress(p1)

        result = repo.get_section_progress(session.id, 1)
        assert result is not None
        assert result.status == SectionStatus.IN_PROGRESS

    def test_section_progress_returns_none(self, conn: sqlite3.Connection):
        repo = SessionRepo(conn)
        assert repo.get_section_progress("no-session", 0) is None

    def test_update_progress(self, conn: sqlite3.Connection):
        _seed_syllabus(conn, "u1", "s1")
        repo = SessionRepo(conn)
        session = Session(user_profile_id="u1", syllabus_id="s1")
        repo.save_session(session)

        p = Progress(session_id=session.id, section_index=0)
        repo.save_progress(p)

        p.status = SectionStatus.COMPLETED
        p.score = 0.75
        repo.save_progress(p)

        loaded = repo.get_section_progress(session.id, 0)
        assert loaded is not None
        assert loaded.status == SectionStatus.COMPLETED
        assert loaded.score == 0.75
