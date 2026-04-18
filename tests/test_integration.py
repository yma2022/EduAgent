"""Integration tests — full pipeline with mocked LLM responses.

Exercises: create profile → run discussion → generate syllabus →
run one instructor cycle → verify progress — no real API calls.
"""

from __future__ import annotations

import sqlite3
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from eduagent.graph.discussion import CONSENSUS_MARKER, run_discussion
from eduagent.graph.instructor import (
    PASS_MARKER,
    FAIL_MARKER,
    InstructorState,
    make_initial_state,
    run_instructor_turn,
)
from eduagent.graph.syllabus import SyllabusOutput, SyllabusSectionOutput, generate_syllabus
from eduagent.models.schemas import (
    ExperienceLevel,
    Progress,
    SectionStatus,
    Session,
    SessionStatus,
    Syllabus,
    SyllabusSection,
    UserProfile,
)
from eduagent.storage.database import get_connection, init_db
from eduagent.storage.session_repo import SessionRepo
from eduagent.storage.syllabus_repo import SyllabusRepo
from eduagent.storage.user_repo import UserRepo


# ── Helpers ────────────────────────────────────────────────────────────────


def _make_profile() -> UserProfile:
    return UserProfile(
        name="Alice",
        experience_level=ExperienceLevel.INTERMEDIATE,
        goals="Learn system design for interviews",
        interests=["caching", "load balancing"],
    )


class FakeLLM:
    """Deterministic mock that cycles through canned responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self._call_count = 0

    def invoke(self, messages: list, **kwargs) -> AIMessage:
        idx = self._call_count % len(self._responses)
        self._call_count += 1
        return AIMessage(content=self._responses[idx])


class FakeStructuredLLM:
    """Mock that returns a SyllabusOutput when invoked."""

    def __init__(self, output: SyllabusOutput) -> None:
        self._output = output

    def invoke(self, messages, **kwargs) -> SyllabusOutput:
        return self._output


class FakeSyllabusLLM:
    """Mock ChatOpenAI that returns a FakeStructuredLLM via with_structured_output."""

    def __init__(self, output: SyllabusOutput) -> None:
        self._output = output

    def with_structured_output(self, schema):
        return FakeStructuredLLM(self._output)


SYLLABUS_OUTPUT = SyllabusOutput(
    title="System Design Fundamentals",
    sections=[
        SyllabusSectionOutput(
            topic="Caching Strategies",
            subtopics=["CDN caching", "Redis", "Cache invalidation"],
            estimated_depth="medium",
            learning_objectives=["Design a caching layer for a web app"],
        ),
        SyllabusSectionOutput(
            topic="Load Balancing",
            subtopics=["Round-robin", "Least connections", "Consistent hashing"],
            estimated_depth="medium",
            learning_objectives=["Choose an appropriate LB strategy"],
        ),
    ],
)


# ── Fixtures ───────────────────────────────────────────────────────────────


@pytest.fixture()
def db(tmp_path):
    """Provide a temporary SQLite database with all repos."""
    db_path = tmp_path / "integration.db"
    init_db(db_path)
    conn = get_connection(db_path)
    return {
        "user_repo": UserRepo(conn),
        "syllabus_repo": SyllabusRepo(conn),
        "session_repo": SessionRepo(conn),
        "conn": conn,
    }


# ── Tests ──────────────────────────────────────────────────────────────────


class TestFullPipeline:
    """End-to-end: onboard → discuss → syllabus → teach → evaluate → progress."""

    def test_full_flow(self, db):
        user_repo = db["user_repo"]
        syllabus_repo = db["syllabus_repo"]
        session_repo = db["session_repo"]

        # ── Step 1: Onboard ────────────────────────────────────────────
        profile = _make_profile()
        user_repo.save(profile)

        loaded = user_repo.get_latest()
        assert loaded is not None
        assert loaded.name == "Alice"

        # ── Step 2: Discussion (mocked LLM) ────────────────────────────
        discussion_llm = FakeLLM([
            "Alice has intermediate experience. She should focus on "
            "caching and load balancing at a deeper level.",
            "Agreed. I recommend: 1) Caching Strategies 2) Load Balancing. "
            f"This covers her interests well. {CONSENSUS_MARKER}",
        ])

        with patch("eduagent.graph.discussion.get_llm", return_value=discussion_llm):
            messages = run_discussion(profile, max_rounds=6)

        # Seed message + analyst + planner = 3
        assert len(messages) >= 3
        ai_msgs = [m for m in messages if isinstance(m, AIMessage)]
        assert any(CONSENSUS_MARKER in m.content for m in ai_msgs)

        # ── Step 3: Syllabus generation (mocked structured output) ─────
        fake_syllabus_llm = FakeSyllabusLLM(SYLLABUS_OUTPUT)

        with patch("eduagent.graph.syllabus.get_llm", return_value=fake_syllabus_llm):
            syllabus = generate_syllabus(profile, messages)

        assert syllabus.title == "System Design Fundamentals"
        assert len(syllabus.sections) == 2
        assert syllabus.user_profile_id == profile.id

        # Persist syllabus
        syllabus_repo.save(syllabus)
        loaded_syllabus = syllabus_repo.get_by_user(profile.id)
        assert loaded_syllabus is not None
        assert loaded_syllabus.id == syllabus.id

        # ── Step 4: Create session ─────────────────────────────────────
        session = Session(
            user_profile_id=profile.id,
            syllabus_id=syllabus.id,
        )
        session_repo.save_session(session)

        active = session_repo.get_active_session(profile.id)
        assert active is not None
        assert active.id == session.id

        # ── Step 5: Teach section 0 (mocked LLM) ──────────────────────
        state = make_initial_state(syllabus, experience_level="intermediate")

        teach_llm = FakeLLM([
            "Caching is a technique for storing frequently accessed data "
            "in a fast storage layer. CDN caching distributes content "
            "geographically. Redis provides in-memory key-value storage. "
            "Cache invalidation ensures stale data is removed.",
            "What are the three main cache invalidation strategies, "
            "and when would you use each one?",
        ])

        with patch("eduagent.graph.instructor.get_llm", return_value=teach_llm):
            state = run_instructor_turn(state)

        assert state["mode"] == "wait_for_input"
        ai_teach_msgs = [
            m for m in state["messages"]
            if isinstance(m, AIMessage) and m.name == "instructor"
        ]
        assert len(ai_teach_msgs) == 2  # lesson + question

        # Save progress as in-progress
        progress = Progress(
            session_id=session.id,
            section_index=0,
            status=SectionStatus.IN_PROGRESS,
        )
        session_repo.save_progress(progress)

        # ── Step 6: Simulate user answer + evaluate (pass) ─────────────
        state["messages"].append(
            HumanMessage(content=(
                "The three main strategies are: write-through (updates cache "
                "and DB simultaneously), write-behind (async DB update), "
                "and TTL-based expiration (automatic removal after timeout)."
            ))
        )
        state["mode"] = "evaluate"

        eval_llm = FakeLLM([
            "Excellent explanation! You correctly identified write-through, "
            "write-behind, and TTL-based expiration with accurate descriptions "
            f"of when each is used. {PASS_MARKER}",
        ])

        with patch("eduagent.graph.instructor.get_llm", return_value=eval_llm):
            state = run_instructor_turn(state)

        assert state["passed"] is True
        assert state["current_section_index"] == 1  # advanced to next section
        assert state["mode"] == "teach"

        # Save progress as completed
        progress.status = SectionStatus.COMPLETED
        session_repo.save_progress(progress)

        # ── Step 7: Verify progress ────────────────────────────────────
        section_progress = session_repo.get_section_progress(session.id, 0)
        assert section_progress is not None
        assert section_progress.status == SectionStatus.COMPLETED

        all_progress = session_repo.get_progress(session.id)
        assert len(all_progress) == 1
        assert all_progress[0].section_index == 0

    def test_fail_and_reteach_flow(self, db):
        """Test a failed evaluation followed by a successful reteach cycle."""
        user_repo = db["user_repo"]
        syllabus_repo = db["syllabus_repo"]
        session_repo = db["session_repo"]

        profile = _make_profile()
        user_repo.save(profile)

        # Create syllabus directly (skip discussion for this test)
        syllabus = Syllabus(
            user_profile_id=profile.id,
            title="System Design Fundamentals",
            sections=[
                SyllabusSection(
                    topic="Caching",
                    subtopics=["CDN", "Redis"],
                    learning_objectives=["Understand caching"],
                ),
            ],
        )
        syllabus_repo.save(syllabus)

        session = Session(
            user_profile_id=profile.id,
            syllabus_id=syllabus.id,
        )
        session_repo.save_session(session)

        # ── Teach ──────────────────────────────────────────────────────
        state = make_initial_state(syllabus, experience_level="intermediate")

        teach_llm = FakeLLM([
            "Caching stores data in fast storage...",
            "What is cache invalidation?",
        ])

        with patch("eduagent.graph.instructor.get_llm", return_value=teach_llm):
            state = run_instructor_turn(state)

        assert state["mode"] == "wait_for_input"

        # ── Evaluate — FAIL ────────────────────────────────────────────
        state["messages"].append(HumanMessage(content="I'm not sure."))
        state["mode"] = "evaluate"

        fail_llm = FakeLLM([
            f"That's not quite right. Cache invalidation is about "
            f"removing stale entries. {FAIL_MARKER}",
        ])

        with patch("eduagent.graph.instructor.get_llm", return_value=fail_llm):
            state = run_instructor_turn(state)

        assert state["passed"] is False
        assert state["current_section_index"] == 0  # stayed on same section
        assert state["mode"] == "teach"

        # Save progress as in-progress
        session_repo.save_progress(
            Progress(
                session_id=session.id,
                section_index=0,
                status=SectionStatus.IN_PROGRESS,
            )
        )

        # ── Re-teach ──────────────────────────────────────────────────
        reteach_llm = FakeLLM([
            "Let me explain differently. Cache invalidation means...",
            "Now, can you explain what cache invalidation does?",
        ])

        with patch("eduagent.graph.instructor.get_llm", return_value=reteach_llm):
            state = run_instructor_turn(state)

        assert state["mode"] == "wait_for_input"

        # ── Evaluate — PASS ────────────────────────────────────────────
        state["messages"].append(
            HumanMessage(content="Cache invalidation removes stale entries "
                         "to keep data consistent.")
        )
        state["mode"] = "evaluate"

        pass_llm = FakeLLM([
            f"Correct! Cache invalidation ensures data freshness. {PASS_MARKER}",
        ])

        with patch("eduagent.graph.instructor.get_llm", return_value=pass_llm):
            state = run_instructor_turn(state)

        assert state["passed"] is True
        assert state["mode"] == "completed"  # only 1 section, so done

        # Save completed progress
        p = session_repo.get_section_progress(session.id, 0)
        p.status = SectionStatus.COMPLETED
        session_repo.save_progress(p)

        # Mark session complete
        session.status = SessionStatus.COMPLETED
        session_repo.save_session(session)

        # ── Verify final state ─────────────────────────────────────────
        final_session = session_repo.get_session(session.id)
        assert final_session.status == SessionStatus.COMPLETED

        final_progress = session_repo.get_section_progress(session.id, 0)
        assert final_progress.status == SectionStatus.COMPLETED

    def test_session_resume_flow(self, db):
        """Test resuming a session from a saved checkpoint."""
        user_repo = db["user_repo"]
        syllabus_repo = db["syllabus_repo"]
        session_repo = db["session_repo"]

        profile = _make_profile()
        user_repo.save(profile)

        syllabus = Syllabus(
            user_profile_id=profile.id,
            title="System Design Fundamentals",
            sections=[
                SyllabusSection(topic="Caching", subtopics=["CDN"]),
                SyllabusSection(topic="Load Balancing", subtopics=["Round-robin"]),
            ],
        )
        syllabus_repo.save(syllabus)

        # Create a session already at section 1 (section 0 completed)
        session = Session(
            user_profile_id=profile.id,
            syllabus_id=syllabus.id,
            current_section_index=1,
        )
        session_repo.save_session(session)
        session_repo.save_progress(
            Progress(
                session_id=session.id,
                section_index=0,
                status=SectionStatus.COMPLETED,
            )
        )

        # Resume — verify state
        active = session_repo.get_active_session(profile.id)
        assert active is not None
        assert active.current_section_index == 1

        # Teach section 1 and pass
        state = make_initial_state(syllabus, experience_level="intermediate")
        state["current_section_index"] = active.current_section_index

        teach_llm = FakeLLM([
            "Load balancing distributes traffic...",
            "What is round-robin load balancing?",
        ])

        with patch("eduagent.graph.instructor.get_llm", return_value=teach_llm):
            state = run_instructor_turn(state)

        state["messages"].append(
            HumanMessage(content="Round-robin distributes requests evenly.")
        )
        state["mode"] = "evaluate"

        eval_llm = FakeLLM([
            f"Correct! Round-robin is simple and effective. {PASS_MARKER}",
        ])

        with patch("eduagent.graph.instructor.get_llm", return_value=eval_llm):
            state = run_instructor_turn(state)

        assert state["passed"] is True
        assert state["mode"] == "completed"

        # Save final state
        session_repo.save_progress(
            Progress(
                session_id=session.id,
                section_index=1,
                status=SectionStatus.COMPLETED,
            )
        )
        session.status = SessionStatus.COMPLETED
        session.current_section_index = state["current_section_index"]
        session_repo.save_session(session)

        # Verify all progress
        all_progress = session_repo.get_progress(session.id)
        assert len(all_progress) == 2
        assert all(p.status == SectionStatus.COMPLETED for p in all_progress)

        final = session_repo.get_session(session.id)
        assert final.status == SessionStatus.COMPLETED
