"""Tests for the Syllabus Generator."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from eduagent.graph.syllabus import (
    SyllabusOutput,
    SyllabusSectionOutput,
    _build_transcript,
    generate_syllabus,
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


def _sample_discussion_messages():
    return [
        HumanMessage(content="Plan a learning path for Alice.", name="system"),
        AIMessage(content="Alice is a beginner. Start with fundamentals.", name="analyst"),
        AIMessage(content="Agreed. Basics → Scaling → Caching → Design Patterns. [CONSENSUS]", name="planner"),
    ]


def _sample_syllabus_output() -> SyllabusOutput:
    return SyllabusOutput(
        title="System Design Fundamentals",
        sections=[
            SyllabusSectionOutput(
                topic="Networking Basics",
                subtopics=["HTTP", "TCP/IP", "DNS"],
                estimated_depth="medium",
                learning_objectives=["Explain how DNS resolution works"],
            ),
            SyllabusSectionOutput(
                topic="Scaling",
                subtopics=["Horizontal vs Vertical", "Sharding"],
                estimated_depth="medium",
                learning_objectives=["Compare horizontal and vertical scaling"],
            ),
            SyllabusSectionOutput(
                topic="Caching",
                subtopics=["CDN", "Redis", "Cache invalidation"],
                estimated_depth="deep",
                learning_objectives=["Design a caching layer for a web app"],
            ),
        ],
    )


class FakeStructuredLLM:
    """Mock that returns a SyllabusOutput when invoked."""

    def __init__(self, output: SyllabusOutput) -> None:
        self._output = output

    def invoke(self, messages, **kwargs) -> SyllabusOutput:
        return self._output


class FakeLLM:
    """Mock ChatOpenAI that returns a FakeStructuredLLM via with_structured_output."""

    def __init__(self, output: SyllabusOutput) -> None:
        self._output = output

    def with_structured_output(self, schema):
        return FakeStructuredLLM(self._output)


class FailThenSucceedLLM:
    """Fails on first call, succeeds on second."""

    def __init__(self, output: SyllabusOutput) -> None:
        self._output = output
        self._call_count = 0

    def with_structured_output(self, schema):
        self._call_count += 1
        if self._call_count == 1:
            raise ValueError("Simulated parse failure")
        return FakeStructuredLLM(self._output)


# ── Unit: _build_transcript ────────────────────────────────────────────────


class TestBuildTranscript:
    def test_formats_messages(self):
        msgs = _sample_discussion_messages()
        transcript = _build_transcript(msgs)
        assert "[system]:" in transcript
        assert "[analyst]:" in transcript
        assert "[planner]:" in transcript
        assert "Alice" in transcript

    def test_empty_messages(self):
        assert _build_transcript([]) == ""


# ── Integration: generate_syllabus with mock ───────────────────────────────


class TestGenerateSyllabus:
    def test_successful_generation(self):
        fake_llm = FakeLLM(_sample_syllabus_output())

        with patch("eduagent.graph.syllabus.get_llm", return_value=fake_llm):
            syllabus = generate_syllabus(
                _make_profile(),
                _sample_discussion_messages(),
            )

        assert syllabus.title == "System Design Fundamentals"
        assert len(syllabus.sections) == 3
        assert syllabus.sections[0].topic == "Networking Basics"
        assert syllabus.sections[2].subtopics == ["CDN", "Redis", "Cache invalidation"]
        assert syllabus.user_profile_id  # set from the profile
        assert syllabus.id  # auto-generated
        assert syllabus.generated_at  # auto-generated

    def test_user_profile_id_is_set(self):
        profile = _make_profile()
        fake_llm = FakeLLM(_sample_syllabus_output())

        with patch("eduagent.graph.syllabus.get_llm", return_value=fake_llm):
            syllabus = generate_syllabus(profile, _sample_discussion_messages())

        assert syllabus.user_profile_id == profile.id

    def test_sections_have_learning_objectives(self):
        fake_llm = FakeLLM(_sample_syllabus_output())

        with patch("eduagent.graph.syllabus.get_llm", return_value=fake_llm):
            syllabus = generate_syllabus(_make_profile(), _sample_discussion_messages())

        for section in syllabus.sections:
            assert len(section.learning_objectives) >= 1

    def test_retry_on_failure(self):
        """First attempt raises, second succeeds."""
        output = _sample_syllabus_output()
        call_count = {"n": 0}

        def fake_get_llm(**kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                # Return an LLM whose with_structured_output raises
                class FailLLM:
                    def with_structured_output(self, schema):
                        raise ValueError("Parse failure")
                return FailLLM()
            return FakeLLM(output)

        with patch("eduagent.graph.syllabus.get_llm", side_effect=fake_get_llm):
            syllabus = generate_syllabus(
                _make_profile(),
                _sample_discussion_messages(),
                max_retries=2,
            )

        assert syllabus.title == "System Design Fundamentals"
        assert call_count["n"] == 2

    def test_all_retries_exhausted_raises(self):
        def always_fail(**kwargs):
            class FailLLM:
                def with_structured_output(self, schema):
                    raise ValueError("Always fails")
            return FailLLM()

        with patch("eduagent.graph.syllabus.get_llm", side_effect=always_fail):
            with pytest.raises(RuntimeError, match="Syllabus generation failed"):
                generate_syllabus(
                    _make_profile(),
                    _sample_discussion_messages(),
                    max_retries=1,
                )


# ── Schema validation ─────────────────────────────────────────────────────


class TestSyllabusOutputSchema:
    def test_valid_output(self):
        output = _sample_syllabus_output()
        assert output.title == "System Design Fundamentals"
        assert len(output.sections) == 3

    def test_minimal_section(self):
        section = SyllabusSectionOutput(topic="Basics")
        assert section.subtopics == []
        assert section.estimated_depth == "medium"
        assert section.learning_objectives == []
