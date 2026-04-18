"""Tests for EduAgent Pydantic data models."""

import pytest
from pydantic import ValidationError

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


# ── UserProfile ────────────────────────────────────────────────────────────


class TestUserProfile:
    def test_create_with_required_fields(self):
        profile = UserProfile(
            name="Alice",
            experience_level=ExperienceLevel.BEGINNER,
            goals="Learn system design for interviews",
        )
        assert profile.name == "Alice"
        assert profile.experience_level == ExperienceLevel.BEGINNER
        assert profile.goals == "Learn system design for interviews"
        assert profile.interests == []
        assert profile.id  # auto-generated
        assert profile.created_at  # auto-generated

    def test_create_with_all_fields(self):
        profile = UserProfile(
            name="Bob",
            experience_level=ExperienceLevel.ADVANCED,
            goals="Deep dive into distributed systems",
            interests=["caching", "load balancing", "consistency"],
        )
        assert profile.interests == ["caching", "load balancing", "consistency"]

    def test_invalid_experience_level(self):
        with pytest.raises(ValidationError):
            UserProfile(
                name="X",
                experience_level="expert",  # type: ignore[arg-type]
                goals="test",
            )

    def test_missing_required_field(self):
        with pytest.raises(ValidationError):
            UserProfile(experience_level=ExperienceLevel.BEGINNER, goals="test")  # type: ignore[call-arg]


# ── SyllabusSection & Syllabus ─────────────────────────────────────────────


class TestSyllabus:
    def test_section_defaults(self):
        section = SyllabusSection(topic="Load Balancing")
        assert section.topic == "Load Balancing"
        assert section.subtopics == []
        assert section.estimated_depth == "medium"
        assert section.learning_objectives == []

    def test_section_with_details(self):
        section = SyllabusSection(
            topic="Caching",
            subtopics=["CDN", "Redis", "Write-through vs Write-back"],
            estimated_depth="deep",
            learning_objectives=["Explain cache invalidation strategies"],
        )
        assert len(section.subtopics) == 3

    def test_syllabus_creation(self):
        sections = [
            SyllabusSection(topic="Intro"),
            SyllabusSection(topic="Scaling", subtopics=["Horizontal", "Vertical"]),
        ]
        syllabus = Syllabus(
            user_profile_id="abc123",
            title="System Design 101",
            sections=sections,
        )
        assert syllabus.title == "System Design 101"
        assert len(syllabus.sections) == 2
        assert syllabus.id
        assert syllabus.generated_at

    def test_syllabus_requires_sections(self):
        with pytest.raises(ValidationError):
            Syllabus(
                user_profile_id="abc",
                title="Empty",
            )  # type: ignore[call-arg]


# ── Session ────────────────────────────────────────────────────────────────


class TestSession:
    def test_defaults(self):
        session = Session(
            user_profile_id="u1",
            syllabus_id="s1",
        )
        assert session.current_section_index == 0
        assert session.status == SessionStatus.ACTIVE
        assert session.id

    def test_custom_status(self):
        session = Session(
            user_profile_id="u1",
            syllabus_id="s1",
            status=SessionStatus.COMPLETED,
        )
        assert session.status == SessionStatus.COMPLETED


# ── ChatMessage ────────────────────────────────────────────────────────────


class TestChatMessage:
    def test_create_message(self):
        msg = ChatMessage(
            session_id="sess1",
            role=MessageRole.USER,
            content="What is a load balancer?",
        )
        assert msg.role == MessageRole.USER
        assert msg.content == "What is a load balancer?"
        assert msg.timestamp

    def test_agent_roles(self):
        for role in [MessageRole.ANALYST, MessageRole.PLANNER, MessageRole.INSTRUCTOR]:
            msg = ChatMessage(session_id="s", role=role, content="test")
            assert msg.role == role

    def test_invalid_role(self):
        with pytest.raises(ValidationError):
            ChatMessage(session_id="s", role="teacher", content="test")  # type: ignore[arg-type]


# ── Progress ───────────────────────────────────────────────────────────────


class TestProgress:
    def test_defaults(self):
        prog = Progress(session_id="sess1", section_index=0)
        assert prog.status == SectionStatus.NOT_STARTED
        assert prog.score is None

    def test_with_score(self):
        prog = Progress(
            session_id="sess1",
            section_index=2,
            status=SectionStatus.COMPLETED,
            score=0.85,
        )
        assert prog.score == 0.85
        assert prog.status == SectionStatus.COMPLETED

    def test_invalid_status(self):
        with pytest.raises(ValidationError):
            Progress(session_id="s", section_index=0, status="done")  # type: ignore[arg-type]
