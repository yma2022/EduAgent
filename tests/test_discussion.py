"""Tests for the Discussion Agent pair graph."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, BaseMessage

from eduagent.graph.discussion import (
    CONSENSUS_MARKER,
    DiscussionState,
    build_discussion_graph,
    run_discussion,
    should_continue,
)
from eduagent.models.schemas import ExperienceLevel, UserProfile


# ── Helpers ────────────────────────────────────────────────────────────────


def _make_profile(**overrides) -> UserProfile:
    defaults = dict(
        name="Alice",
        experience_level=ExperienceLevel.BEGINNER,
        goals="Learn system design for interviews",
        interests=["caching", "load balancing"],
    )
    defaults.update(overrides)
    return UserProfile(**defaults)


class FakeLLM:
    """Deterministic mock that cycles through canned responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self._call_count = 0

    def invoke(self, messages: list, **kwargs) -> AIMessage:
        idx = self._call_count % len(self._responses)
        self._call_count += 1
        return AIMessage(content=self._responses[idx])


# ── Unit: should_continue ──────────────────────────────────────────────────


class TestShouldContinue:
    def test_stops_on_consensus(self):
        state: DiscussionState = {
            "messages": [],
            "user_profile": {},
            "round": 1,
            "max_rounds": 6,
            "consensus": True,
        }
        assert should_continue(state) == "end"

    def test_stops_on_max_rounds(self):
        state: DiscussionState = {
            "messages": [],
            "user_profile": {},
            "round": 6,
            "max_rounds": 6,
            "consensus": False,
        }
        assert should_continue(state) == "end"

    def test_continues_otherwise(self):
        state: DiscussionState = {
            "messages": [],
            "user_profile": {},
            "round": 2,
            "max_rounds": 6,
            "consensus": False,
        }
        assert should_continue(state) == "continue"


# ── Integration: full graph with mocked LLM ───────────────────────────────


class TestDiscussionGraph:
    def test_graph_compiles(self):
        graph = build_discussion_graph()
        assert graph is not None

    def test_reaches_consensus(self):
        """Analyst speaks once, Planner finds consensus on round 1."""
        analyst_responses = ["The learner is a beginner. We should start with fundamentals."]
        planner_responses = [
            f"I agree. Let's cover: 1) Basics 2) Scaling 3) Caching. {CONSENSUS_MARKER}"
        ]

        # Alternate: analyst call #0 → planner call #0
        all_responses = []
        for a, p in zip(analyst_responses, planner_responses):
            all_responses.extend([a, p])
        fake_llm = FakeLLM(all_responses)

        with patch("eduagent.graph.discussion.get_llm", return_value=fake_llm):
            messages = run_discussion(_make_profile(), max_rounds=6)

        # seed + analyst + planner = 3 messages
        assert len(messages) >= 3
        # Last AI message should contain consensus marker
        ai_messages = [m for m in messages if isinstance(m, AIMessage)]
        assert any(CONSENSUS_MARKER in m.content for m in ai_messages)

    def test_stops_at_max_rounds(self):
        """Discussion stops after max_rounds even without consensus."""
        fake_llm = FakeLLM([
            "Analyst observation about the learner.",
            "Planner proposes some topics without consensus.",
        ])

        with patch("eduagent.graph.discussion.get_llm", return_value=fake_llm):
            messages = run_discussion(_make_profile(), max_rounds=2)

        # Should have: seed + (analyst + planner) * 2 = 5 messages
        ai_messages = [m for m in messages if isinstance(m, AIMessage)]
        assert len(ai_messages) == 4  # 2 analyst + 2 planner
        # No consensus marker
        assert not any(CONSENSUS_MARKER in m.content for m in ai_messages)

    def test_multi_round_before_consensus(self):
        """Two rounds of discussion, consensus on round 2."""
        fake_llm = FakeLLM([
            "Analyst: need more info about their caching knowledge.",
            "Planner: let's include caching basics first, then advanced.",
            "Analyst: agreed, that covers the gap.",
            f"Planner: Final plan — Basics → Caching → Scaling → Design Patterns. {CONSENSUS_MARKER}",
        ])

        with patch("eduagent.graph.discussion.get_llm", return_value=fake_llm):
            messages = run_discussion(_make_profile(), max_rounds=6)

        ai_messages = [m for m in messages if isinstance(m, AIMessage)]
        assert len(ai_messages) == 4  # 2 rounds × 2 agents
        assert CONSENSUS_MARKER in ai_messages[-1].content

    def test_message_names_are_tagged(self):
        """Verify analyst/planner messages have the correct name tag."""
        fake_llm = FakeLLM([
            "Analyst observation.",
            f"Planner plan. {CONSENSUS_MARKER}",
        ])

        with patch("eduagent.graph.discussion.get_llm", return_value=fake_llm):
            messages = run_discussion(_make_profile(), max_rounds=6)

        ai_messages = [m for m in messages if isinstance(m, AIMessage)]
        assert ai_messages[0].name == "analyst"
        assert ai_messages[1].name == "planner"
