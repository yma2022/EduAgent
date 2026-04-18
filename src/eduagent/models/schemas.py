"""Pydantic data models for EduAgent."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ── Enums ──────────────────────────────────────────────────────────────────


class ExperienceLevel(str, Enum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class SectionStatus(str, Enum):
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class SessionStatus(str, Enum):
    ACTIVE = "active"
    COMPLETED = "completed"
    ABANDONED = "abandoned"


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    ANALYST = "analyst"
    PLANNER = "planner"
    INSTRUCTOR = "instructor"


# ── Core Models ────────────────────────────────────────────────────────────


class UserProfile(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    name: str
    experience_level: ExperienceLevel
    goals: str
    interests: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SyllabusSection(BaseModel):
    topic: str
    subtopics: list[str] = Field(default_factory=list)
    estimated_depth: str = "medium"
    learning_objectives: list[str] = Field(default_factory=list)


class Syllabus(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    user_profile_id: str
    title: str
    sections: list[SyllabusSection]
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Session(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    user_profile_id: str
    syllabus_id: str
    current_section_index: int = 0
    status: SessionStatus = SessionStatus.ACTIVE
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ChatMessage(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    session_id: str
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Progress(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    session_id: str
    section_index: int
    status: SectionStatus = SectionStatus.NOT_STARTED
    score: Optional[float] = None
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
