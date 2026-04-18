"""Tests for the Instructor Agent graph."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from eduagent.graph.instructor import (
    FAIL_MARKER,
    PASS_MARKER,
    InstructorState,
    _get_current_section,
    _template_vars,
    advance_node,
    build_instructor_graph,
    make_initial_state,
    run_instructor_turn,
)
from eduagent.models.schemas import Syllabus, SyllabusSection


# ── Helpers ────────────────────────────────────────────────────────────────


SAMPLE_SYLLABUS = Syllabus(
    user_profile_id="user123",
    title="System Design Fundamentals",
    sections=[
        SyllabusSection(
            topic="Caching",
            subtopics=["Cache eviction", "CDN caching"],
            learning_objectives=["Understand cache invalidation"],
        ),
        SyllabusSection(
            topic="Load Balancing",
            subtopics=["Round-robin", "Consistent hashing"],
            learning_objectives=["Choose appropriate LB strategy"],
        ),
    ],
)


def _make_state(
    *,
    mode: str = "teach",
    current_section_index: int = 0,
    messages: list[BaseMessage] | None = None,
    passed: bool = False,
) -> InstructorState:
    return InstructorState(
        messages=messages or [],
        syllabus=SAMPLE_SYLLABUS.model_dump(mode="json"),
        current_section_index=current_section_index,
        mode=mode,
        passed=passed,
        experience_level="beginner",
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


# ── Unit: helper functions ─────────────────────────────────────────────────


class TestHelpers:
    def test_get_current_section(self):
        state = _make_state(current_section_index=0)
        section = _get_current_section(state)
        assert section["topic"] == "Caching"

    def test_get_current_section_second(self):
        state = _make_state(current_section_index=1)
        section = _get_current_section(state)
        assert section["topic"] == "Load Balancing"

    def test_get_current_section_out_of_bounds(self):
        state = _make_state(current_section_index=99)
        section = _get_current_section(state)
        assert section == {}

    def test_template_vars(self):
        state = _make_state()
        tvars = _template_vars(state)
        assert tvars["section_topic"] == "Caching"
        assert "Cache eviction" in tvars["subtopics"]
        assert "CDN caching" in tvars["subtopics"]
        assert tvars["experience_level"] == "beginner"


# ── Unit: advance_node ─────────────────────────────────────────────────────


class TestAdvanceNode:
    def test_pass_advances_section(self):
        state = _make_state(passed=True, current_section_index=0)
        result = advance_node(state)
        assert result["current_section_index"] == 1
        assert result["mode"] == "teach"

    def test_pass_last_section_completes(self):
        state = _make_state(passed=True, current_section_index=1)
        result = advance_node(state)
        assert result["current_section_index"] == 2
        assert result["mode"] == "completed"

    def test_fail_stays_on_section(self):
        state = _make_state(passed=False, current_section_index=0)
        result = advance_node(state)
        assert "current_section_index" not in result
        assert result["mode"] == "teach"


# ── Integration: full graph with mocked LLM ───────────────────────────────


class TestInstructorGraph:
    def test_graph_compiles(self):
        graph = build_instructor_graph()
        assert graph is not None

    def test_teach_cycle(self):
        """Teach mode → teach_node → question_node → END with wait_for_input."""
        fake_llm = FakeLLM([
            "Caching is a technique for storing data closer to where it's needed...",
            "What is cache invalidation and why is it considered difficult?",
        ])
        state = _make_state(mode="teach")

        with patch("eduagent.graph.instructor.get_llm", return_value=fake_llm):
            result = run_instructor_turn(state)

        assert result["mode"] == "wait_for_input"
        ai_msgs = [m for m in result["messages"] if isinstance(m, AIMessage)]
        assert len(ai_msgs) == 2
        assert all(m.name == "instructor" for m in ai_msgs)

    def test_evaluate_pass(self):
        """Evaluate mode with passing answer advances section."""
        fake_llm = FakeLLM([
            f"Excellent! You understand cache invalidation well. {PASS_MARKER}",
        ])
        state = _make_state(
            mode="evaluate",
            current_section_index=0,
            messages=[HumanMessage(content="Cache invalidation means removing stale data.")],
        )

        with patch("eduagent.graph.instructor.get_llm", return_value=fake_llm):
            result = run_instructor_turn(state)

        assert result["passed"] is True
        assert result["current_section_index"] == 1
        assert result["mode"] == "teach"

    def test_evaluate_fail(self):
        """Evaluate mode with failing answer stays on section."""
        fake_llm = FakeLLM([
            f"Not quite right. Let's review this topic. {FAIL_MARKER}",
        ])
        state = _make_state(
            mode="evaluate",
            current_section_index=0,
            messages=[HumanMessage(content="I don't know.")],
        )

        with patch("eduagent.graph.instructor.get_llm", return_value=fake_llm):
            result = run_instructor_turn(state)

        assert result["passed"] is False
        assert result["current_section_index"] == 0
        assert result["mode"] == "teach"

    def test_complete_last_section(self):
        """Passing the last section sets mode to completed."""
        fake_llm = FakeLLM([
            f"Perfect answer on load balancing! {PASS_MARKER}",
        ])
        state = _make_state(
            mode="evaluate",
            current_section_index=1,  # last section
            messages=[HumanMessage(content="Round-robin distributes evenly.")],
        )

        with patch("eduagent.graph.instructor.get_llm", return_value=fake_llm):
            result = run_instructor_turn(state)

        assert result["passed"] is True
        assert result["mode"] == "completed"

    def test_full_teach_evaluate_cycle(self):
        """Full cycle: teach → question → user answer → evaluate → advance."""
        # Turn 1: Teach
        teach_llm = FakeLLM([
            "Caching stores frequently accessed data in fast storage...",
            "What is the main benefit of using a cache?",
        ])
        state = _make_state(mode="teach")

        with patch("eduagent.graph.instructor.get_llm", return_value=teach_llm):
            state = run_instructor_turn(state)

        assert state["mode"] == "wait_for_input"

        # Simulate user input
        state["messages"].append(
            HumanMessage(content="Caching reduces latency by avoiding slow lookups.")
        )
        state["mode"] = "evaluate"

        # Turn 2: Evaluate
        eval_llm = FakeLLM([
            f"Correct! Caching reduces latency significantly. {PASS_MARKER}",
        ])

        with patch("eduagent.graph.instructor.get_llm", return_value=eval_llm):
            state = run_instructor_turn(state)

        assert state["passed"] is True
        assert state["current_section_index"] == 1
        assert state["mode"] == "teach"

    def test_reteach_after_fail(self):
        """After a failed evaluation, re-teaching works correctly."""
        # First: evaluate and fail
        fail_llm = FakeLLM([
            f"That's not quite right. {FAIL_MARKER}",
        ])
        state = _make_state(
            mode="evaluate",
            messages=[HumanMessage(content="I'm not sure.")],
        )

        with patch("eduagent.graph.instructor.get_llm", return_value=fail_llm):
            state = run_instructor_turn(state)

        assert state["mode"] == "teach"
        assert state["current_section_index"] == 0

        # Now: re-teach the same section
        reteach_llm = FakeLLM([
            "Let me explain caching differently...",
            "Can you now describe what a cache does?",
        ])

        with patch("eduagent.graph.instructor.get_llm", return_value=reteach_llm):
            state = run_instructor_turn(state)

        assert state["mode"] == "wait_for_input"
        # Still on same section
        assert state["current_section_index"] == 0

    def test_messages_tagged_as_instructor(self):
        """All AI messages from the graph have name='instructor'."""
        fake_llm = FakeLLM([
            "Teaching content here...",
            "What did you learn?",
        ])
        state = _make_state(mode="teach")

        with patch("eduagent.graph.instructor.get_llm", return_value=fake_llm):
            result = run_instructor_turn(state)

        ai_msgs = [m for m in result["messages"] if isinstance(m, AIMessage)]
        assert all(m.name == "instructor" for m in ai_msgs)


# ── Unit: make_initial_state ───────────────────────────────────────────────


class TestMakeInitialState:
    def test_creates_state_from_syllabus(self):
        state = make_initial_state(SAMPLE_SYLLABUS, experience_level="beginner")
        assert state["current_section_index"] == 0
        assert state["mode"] == "teach"
        assert state["experience_level"] == "beginner"
        assert state["syllabus"]["title"] == "System Design Fundamentals"

    def test_default_experience_level(self):
        state = make_initial_state(SAMPLE_SYLLABUS)
        assert state["experience_level"] == "intermediate"

    def test_syllabus_sections_preserved(self):
        state = make_initial_state(SAMPLE_SYLLABUS)
        sections = state["syllabus"]["sections"]
        assert len(sections) == 2
        assert sections[0]["topic"] == "Caching"
        assert sections[1]["topic"] == "Load Balancing"
