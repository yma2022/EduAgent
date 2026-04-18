"""Tests for the EduAgent CLI commands."""

from __future__ import annotations

import sqlite3
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from typer.testing import CliRunner

from eduagent.cli.app import app
from eduagent.models.schemas import (
    ExperienceLevel,
    Progress,
    SectionStatus,
    Session,
    Syllabus,
    SyllabusSection,
    UserProfile,
)
from eduagent.storage.database import init_db
from eduagent.storage.session_repo import SessionRepo
from eduagent.storage.syllabus_repo import SyllabusRepo
from eduagent.storage.user_repo import UserRepo

runner = CliRunner()


# ── Fixtures ───────────────────────────────────────────────────────────────


def _make_profile(**overrides) -> UserProfile:
    defaults = dict(
        name="Alice",
        experience_level=ExperienceLevel.BEGINNER,
        goals="Learn system design",
        interests=["caching", "load balancing"],
    )
    defaults.update(overrides)
    return UserProfile(**defaults)


def _make_syllabus(user_profile_id: str) -> Syllabus:
    return Syllabus(
        user_profile_id=user_profile_id,
        title="System Design Fundamentals",
        sections=[
            SyllabusSection(
                topic="Caching",
                subtopics=["Cache eviction", "CDN"],
                estimated_depth="medium",
                learning_objectives=["Understand caching strategies"],
            ),
            SyllabusSection(
                topic="Load Balancing",
                subtopics=["Round-robin", "Consistent hashing"],
                estimated_depth="medium",
                learning_objectives=["Choose LB strategy"],
            ),
        ],
    )


@pytest.fixture()
def in_memory_db(tmp_path):
    """Provide a temporary SQLite database path and patch repo helpers."""
    db_path = tmp_path / "test.db"
    init_db(db_path)

    from eduagent.storage.database import get_connection

    conn = get_connection(db_path)
    user_repo = UserRepo(conn)
    syllabus_repo = SyllabusRepo(conn)
    session_repo = SessionRepo(conn)

    with patch("eduagent.cli.app._get_repo", return_value=user_repo), \
         patch("eduagent.cli.app._get_syllabus_repo", return_value=syllabus_repo), \
         patch("eduagent.cli.app._get_session_repo", return_value=session_repo):
        yield user_repo, syllabus_repo, session_repo, conn

    conn.close()


# ── hello command ──────────────────────────────────────────────────────────


class TestHello:
    def test_hello(self):
        result = runner.invoke(app, ["hello"])
        assert result.exit_code == 0
        assert "EduAgent is ready" in result.output


# ── onboard command ────────────────────────────────────────────────────────


class TestOnboard:
    def test_new_profile(self, in_memory_db):
        """Creating a brand new profile via interactive prompts."""
        repo, _, _, _ = in_memory_db

        # Simulate input: name, level, goals, interests
        input_text = "Alice\nbeginner\nLearn system design\ncaching, load balancing\n"
        result = runner.invoke(app, ["onboard"], input=input_text)

        assert result.exit_code == 0
        assert "Profile saved" in result.output

        # Verify it was persisted
        profile = repo.get_latest()
        assert profile is not None
        assert profile.name == "Alice"
        assert profile.experience_level == ExperienceLevel.BEGINNER
        assert profile.goals == "Learn system design"
        assert "caching" in profile.interests
        assert "load balancing" in profile.interests

    def test_update_existing_profile(self, in_memory_db):
        """When a profile exists, user can choose to update it."""
        repo, _, _, _ = in_memory_db

        # Seed an existing profile
        existing = UserProfile(
            name="Bob",
            experience_level=ExperienceLevel.BEGINNER,
            goals="Old goals",
            interests=["old interest"],
        )
        repo.save(existing)

        # Simulate: confirm update → provide new values
        # Prompts: "Would you like to update it?" → y
        # Then: name (default Bob), level (default beginner), goals, interests
        input_text = "y\nBob\nintermediate\nNew goals\nscaling, databases\n"
        result = runner.invoke(app, ["onboard"], input=input_text)

        assert result.exit_code == 0
        assert "Profile saved" in result.output

        profile = repo.get_latest()
        assert profile is not None
        assert profile.name == "Bob"
        assert profile.experience_level == ExperienceLevel.INTERMEDIATE
        assert profile.goals == "New goals"
        assert "scaling" in profile.interests

    def test_keep_existing_profile(self, in_memory_db):
        """When a profile exists, user can decline to update."""
        repo, _, _, _ = in_memory_db

        existing = UserProfile(
            name="Carol",
            experience_level=ExperienceLevel.ADVANCED,
            goals="Stay sharp",
            interests=["distributed systems"],
        )
        repo.save(existing)

        # Simulate: decline update
        input_text = "n\n"
        result = runner.invoke(app, ["onboard"], input=input_text)

        assert result.exit_code == 0
        assert "Keeping existing profile" in result.output

        # Profile should be unchanged
        profile = repo.get_latest()
        assert profile is not None
        assert profile.name == "Carol"
        assert profile.goals == "Stay sharp"

    def test_profile_preserves_id_on_update(self, in_memory_db):
        """Updating an existing profile keeps the same ID."""
        repo, _, _, _ = in_memory_db

        existing = UserProfile(
            name="Dan",
            experience_level=ExperienceLevel.BEGINNER,
            goals="Learn basics",
            interests=[],
        )
        repo.save(existing)
        original_id = existing.id

        input_text = "y\nDan\nadvanced\nMaster system design\neverything\n"
        result = runner.invoke(app, ["onboard"], input=input_text)

        assert result.exit_code == 0
        profile = repo.get_latest()
        assert profile is not None
        assert profile.id == original_id

    def test_display_shows_profile_fields(self, in_memory_db):
        """After onboarding, the displayed profile contains all fields."""
        repo, _, _, _ = in_memory_db

        input_text = "Eve\nbeginner\nInterview prep\nAPI design, caching\n"
        result = runner.invoke(app, ["onboard"], input=input_text)

        assert result.exit_code == 0
        assert "Eve" in result.output
        assert "beginner" in result.output
        assert "Interview prep" in result.output


# ── no-args shows help ─────────────────────────────────────────────────────


class TestNoArgs:
    def test_no_args_shows_help(self):
        result = runner.invoke(app, [])
        # Typer with no_args_is_help exits with code 0 or 2 depending on version
        assert "Usage" in result.output or "eduagent" in result.output


# ── generate command ───────────────────────────────────────────────────────


class TestGenerate:
    def test_no_profile_aborts(self, in_memory_db):
        """Generate fails gracefully if no profile exists."""
        result = runner.invoke(app, ["generate"])
        assert result.exit_code == 1
        assert "No profile found" in result.output

    def test_generates_syllabus(self, in_memory_db):
        """Full generate flow: discussion → syllabus → display."""
        repo, syllabus_repo, _, _ = in_memory_db
        profile = _make_profile()
        repo.save(profile)

        fake_messages = [
            AIMessage(content="Analyst says: start with basics.", name="analyst"),
            AIMessage(content="Planner says: caching first. [CONSENSUS]", name="planner"),
        ]
        fake_syllabus = _make_syllabus(profile.id)

        with patch("eduagent.graph.discussion.run_discussion", return_value=fake_messages) as mock_disc, \
             patch("eduagent.graph.syllabus.generate_syllabus", return_value=fake_syllabus) as mock_gen:
            result = runner.invoke(app, ["generate"])

        assert result.exit_code == 0
        assert "Discussion complete" in result.output
        assert "Syllabus saved" in result.output
        assert "Caching" in result.output
        assert "Load Balancing" in result.output
        mock_disc.assert_called_once()
        mock_gen.assert_called_once()

        # Verify persisted
        saved = syllabus_repo.get_by_user(profile.id)
        assert saved is not None
        assert saved.title == "System Design Fundamentals"

    def test_existing_syllabus_keep(self, in_memory_db):
        """If syllabus exists and user declines regenerate, keeps it."""
        repo, syllabus_repo, _, _ = in_memory_db
        profile = _make_profile()
        repo.save(profile)
        existing_syllabus = _make_syllabus(profile.id)
        syllabus_repo.save(existing_syllabus)

        # Decline regeneration
        result = runner.invoke(app, ["generate"], input="n\n")

        assert result.exit_code == 0
        assert "Keeping existing syllabus" in result.output

    def test_existing_syllabus_regenerate(self, in_memory_db):
        """If syllabus exists and user confirms regenerate, runs agents."""
        repo, syllabus_repo, _, _ = in_memory_db
        profile = _make_profile()
        repo.save(profile)
        old_syllabus = _make_syllabus(profile.id)
        syllabus_repo.save(old_syllabus)

        fake_messages = [AIMessage(content="New discussion.", name="analyst")]
        new_syllabus = _make_syllabus(profile.id)

        # Confirm regeneration
        with patch("eduagent.graph.discussion.run_discussion", return_value=fake_messages), \
             patch("eduagent.graph.syllabus.generate_syllabus", return_value=new_syllabus):
            result = runner.invoke(app, ["generate"], input="y\n")

        assert result.exit_code == 0
        assert "Syllabus saved" in result.output

    def test_display_shows_sections(self, in_memory_db):
        """Generated syllabus display includes section details."""
        repo, syllabus_repo, _, _ = in_memory_db
        profile = _make_profile()
        repo.save(profile)

        fake_messages = [AIMessage(content="Done.", name="analyst")]
        syllabus = _make_syllabus(profile.id)

        with patch("eduagent.graph.discussion.run_discussion", return_value=fake_messages), \
             patch("eduagent.graph.syllabus.generate_syllabus", return_value=syllabus):
            result = runner.invoke(app, ["generate"])

        assert result.exit_code == 0
        assert "Cache eviction" in result.output or "Caching" in result.output
        assert "System Design Fundamentals" in result.output


# ── learn command ──────────────────────────────────────────────────────────


def _make_fake_turn(teach_content: str, question: str):
    """Return a function that simulates a teach turn of run_instructor_turn."""
    from langchain_core.messages import AIMessage

    def _turn(state):
        state = dict(state)
        state["messages"] = list(state["messages"]) + [
            AIMessage(content=teach_content, name="instructor"),
            AIMessage(content=question, name="instructor"),
        ]
        state["mode"] = "wait_for_input"
        return state

    return _turn


def _make_fake_eval(feedback: str, passed: bool):
    """Return a function that simulates an evaluate turn of run_instructor_turn."""
    from eduagent.graph.instructor import FAIL_MARKER, PASS_MARKER
    from langchain_core.messages import AIMessage

    marker = PASS_MARKER if passed else FAIL_MARKER

    def _turn(state):
        state = dict(state)
        sections = state["syllabus"].get("sections", [])
        state["messages"] = list(state["messages"]) + [
            AIMessage(content=f"{feedback} {marker}", name="instructor"),
        ]
        state["passed"] = passed
        if passed:
            state["current_section_index"] = state["current_section_index"] + 1
            if state["current_section_index"] >= len(sections):
                state["mode"] = "completed"
            else:
                state["mode"] = "teach"
        else:
            state["mode"] = "teach"
        return state

    return _turn


class TestLearn:
    def _seed(self, in_memory_db):
        """Seed profile + syllabus and return them."""
        repo, syllabus_repo, session_repo, _ = in_memory_db
        profile = _make_profile()
        repo.save(profile)
        syllabus = _make_syllabus(profile.id)
        syllabus_repo.save(syllabus)
        return profile, syllabus, session_repo

    def test_no_profile_aborts(self, in_memory_db):
        result = runner.invoke(app, ["learn"])
        assert result.exit_code == 1
        assert "No profile found" in result.output

    def test_no_syllabus_aborts(self, in_memory_db):
        repo, _, _, _ = in_memory_db
        repo.save(_make_profile())
        result = runner.invoke(app, ["learn"])
        assert result.exit_code == 1
        assert "No syllabus found" in result.output

    def test_teach_and_pass(self, in_memory_db):
        """Full cycle: teach → answer → pass → next section."""
        profile, syllabus, session_repo = self._seed(in_memory_db)

        call_count = {"n": 0}
        teach_fn = _make_fake_turn("Caching stores data...", "What is cache?")
        eval_fn = _make_fake_eval("Great answer!", passed=True)

        def fake_turn(state):
            call_count["n"] += 1
            if state.get("mode") == "evaluate":
                return eval_fn(state)
            return teach_fn(state)

        with patch("eduagent.graph.instructor.run_instructor_turn", side_effect=fake_turn):
            # Answer the question, then quit on the next section
            result = runner.invoke(app, ["learn"], input="Caching is fast storage\nquit\n")

        assert result.exit_code == 0
        assert "Caching" in result.output
        assert "Section 1 complete" in result.output

        # Check progress was saved
        session = session_repo.get_active_session(profile.id)
        assert session is not None
        progress = session_repo.get_section_progress(session.id, 0)
        assert progress is not None
        assert progress.status == SectionStatus.COMPLETED

    def test_teach_and_fail_reteach(self, in_memory_db):
        """Fail → reteach → pass on second attempt."""
        profile, syllabus, session_repo = self._seed(in_memory_db)

        call_count = {"n": 0}
        teach_fn = _make_fake_turn("Caching explanation...", "What is cache?")
        fail_fn = _make_fake_eval("Not quite.", passed=False)
        pass_fn = _make_fake_eval("Correct!", passed=True)

        def fake_turn(state):
            call_count["n"] += 1
            if state.get("mode") == "evaluate":
                # First eval fails, second passes
                if call_count["n"] <= 2:
                    return fail_fn(state)
                return pass_fn(state)
            return teach_fn(state)

        with patch("eduagent.graph.instructor.run_instructor_turn", side_effect=fake_turn):
            # First answer wrong, then right, then quit
            result = runner.invoke(
                app, ["learn"], input="wrong answer\ncorrect answer\nquit\n"
            )

        assert result.exit_code == 0
        assert "Needs Review" in result.output
        assert "Section 1 complete" in result.output

    def test_quit_saves_session(self, in_memory_db):
        """Typing 'quit' saves progress and exits."""
        profile, syllabus, session_repo = self._seed(in_memory_db)

        teach_fn = _make_fake_turn("Lesson content...", "Question?")

        def fake_turn(state):
            return teach_fn(state)

        with patch("eduagent.graph.instructor.run_instructor_turn", side_effect=fake_turn):
            result = runner.invoke(app, ["learn"], input="quit\n")

        assert result.exit_code == 0
        assert "Session saved" in result.output

        # Session should still be active
        session = session_repo.get_active_session(profile.id)
        assert session is not None

    def test_complete_all_sections(self, in_memory_db):
        """Completing all sections shows congratulations."""
        profile, syllabus, session_repo = self._seed(in_memory_db)

        call_count = {"n": 0}
        teach_fn = _make_fake_turn("Teaching...", "Question?")
        pass_fn = _make_fake_eval("Correct!", passed=True)

        def fake_turn(state):
            call_count["n"] += 1
            if state.get("mode") == "evaluate":
                return pass_fn(state)
            return teach_fn(state)

        with patch("eduagent.graph.instructor.run_instructor_turn", side_effect=fake_turn):
            # Answer both sections correctly
            result = runner.invoke(app, ["learn"], input="answer 1\nanswer 2\n")

        assert result.exit_code == 0
        assert "Congratulations" in result.output

    def test_resume_session(self, in_memory_db):
        """Resuming a session starts from where the user left off."""
        profile, syllabus, session_repo = self._seed(in_memory_db)

        # Create an existing session at section 1 (already completed section 0)
        from eduagent.models.schemas import Session

        session = Session(
            user_profile_id=profile.id,
            syllabus_id=syllabus.id,
            current_section_index=1,
        )
        session_repo.save_session(session)

        teach_fn = _make_fake_turn("Load balancing...", "What is LB?")
        pass_fn = _make_fake_eval("Correct!", passed=True)

        def fake_turn(state):
            if state.get("mode") == "evaluate":
                return pass_fn(state)
            return teach_fn(state)

        with patch("eduagent.graph.instructor.run_instructor_turn", side_effect=fake_turn):
            result = runner.invoke(app, ["learn"], input="round-robin\n")

        assert result.exit_code == 0
        assert "Resuming" in result.output
        assert "Congratulations" in result.output


# ── progress command ───────────────────────────────────────────────────────


class TestProgress:
    def _seed_with_session(self, in_memory_db):
        """Seed profile + syllabus + active session and return them."""
        repo, syllabus_repo, session_repo, _ = in_memory_db
        profile = _make_profile()
        repo.save(profile)
        syllabus = _make_syllabus(profile.id)
        syllabus_repo.save(syllabus)
        session = Session(
            user_profile_id=profile.id,
            syllabus_id=syllabus.id,
        )
        session_repo.save_session(session)
        return profile, syllabus, session, session_repo

    def test_no_profile_aborts(self, in_memory_db):
        result = runner.invoke(app, ["progress"])
        assert result.exit_code == 1
        assert "No profile found" in result.output

    def test_no_syllabus_aborts(self, in_memory_db):
        repo, _, _, _ = in_memory_db
        repo.save(_make_profile())
        result = runner.invoke(app, ["progress"])
        assert result.exit_code == 1
        assert "No syllabus found" in result.output

    def test_no_session_shows_all_not_started(self, in_memory_db):
        repo, syllabus_repo, _, _ = in_memory_db
        profile = _make_profile()
        repo.save(profile)
        syllabus_repo.save(_make_syllabus(profile.id))
        result = runner.invoke(app, ["progress"])
        assert result.exit_code == 0
        assert "Not Started" in result.output
        assert "0/2" in result.output
        assert "0%" in result.output

    def test_partial_progress(self, in_memory_db):
        profile, syllabus, session, session_repo = self._seed_with_session(in_memory_db)
        session_repo.save_progress(
            Progress(
                session_id=session.id,
                section_index=0,
                status=SectionStatus.COMPLETED,
                score=90.0,
            )
        )
        result = runner.invoke(app, ["progress"])
        assert result.exit_code == 0
        assert "Done" in result.output
        assert "90%" in result.output
        assert "1/2" in result.output
        assert "50%" in result.output

    def test_all_complete(self, in_memory_db):
        profile, syllabus, session, session_repo = self._seed_with_session(in_memory_db)
        for i in range(len(syllabus.sections)):
            session_repo.save_progress(
                Progress(
                    session_id=session.id,
                    section_index=i,
                    status=SectionStatus.COMPLETED,
                    score=100.0,
                )
            )
        result = runner.invoke(app, ["progress"])
        assert result.exit_code == 0
        assert "2/2" in result.output
        assert "100%" in result.output

    def test_in_progress_section(self, in_memory_db):
        profile, syllabus, session, session_repo = self._seed_with_session(in_memory_db)
        session_repo.save_progress(
            Progress(
                session_id=session.id,
                section_index=0,
                status=SectionStatus.IN_PROGRESS,
            )
        )
        result = runner.invoke(app, ["progress"])
        assert result.exit_code == 0
        assert "In Progress" in result.output
        assert "0/2" in result.output


# ── learn command ──────────────────────────────────────────────────────────


def _make_fake_turn(teach_content: str, question: str):
    """Return a function that simulates a teach turn of run_instructor_turn."""
    from langchain_core.messages import AIMessage

    def _turn(state):
        state = dict(state)
        state["messages"] = list(state["messages"]) + [
            AIMessage(content=teach_content, name="instructor"),
            AIMessage(content=question, name="instructor"),
        ]
        state["mode"] = "wait_for_input"
        return state

    return _turn


def _make_fake_eval(feedback: str, passed: bool):
    """Return a function that simulates an evaluate turn of run_instructor_turn."""
    from eduagent.graph.instructor import FAIL_MARKER, PASS_MARKER
    from langchain_core.messages import AIMessage

    marker = PASS_MARKER if passed else FAIL_MARKER

    def _turn(state):
        state = dict(state)
        sections = state["syllabus"].get("sections", [])
        state["messages"] = list(state["messages"]) + [
            AIMessage(content=f"{feedback} {marker}", name="instructor"),
        ]
        state["passed"] = passed
        if passed:
            state["current_section_index"] = state["current_section_index"] + 1
            if state["current_section_index"] >= len(sections):
                state["mode"] = "completed"
            else:
                state["mode"] = "teach"
        else:
            state["mode"] = "teach"
        return state

    return _turn


class TestLearn:
    def _seed(self, in_memory_db):
        """Seed profile + syllabus and return them."""
        repo, syllabus_repo, session_repo, _ = in_memory_db
        profile = _make_profile()
        repo.save(profile)
        syllabus = _make_syllabus(profile.id)
        syllabus_repo.save(syllabus)
        return profile, syllabus, session_repo

    def test_no_profile_aborts(self, in_memory_db):
        result = runner.invoke(app, ["learn"])
        assert result.exit_code == 1
        assert "No profile found" in result.output

    def test_no_syllabus_aborts(self, in_memory_db):
        repo, _, _, _ = in_memory_db
        repo.save(_make_profile())
        result = runner.invoke(app, ["learn"])
        assert result.exit_code == 1
        assert "No syllabus found" in result.output

    def test_teach_and_pass(self, in_memory_db):
        """Full cycle: teach → answer → pass → next section."""
        profile, syllabus, session_repo = self._seed(in_memory_db)

        call_count = {"n": 0}
        teach_fn = _make_fake_turn("Caching stores data...", "What is cache?")
        eval_fn = _make_fake_eval("Great answer!", passed=True)

        def fake_turn(state):
            call_count["n"] += 1
            if state.get("mode") == "evaluate":
                return eval_fn(state)
            return teach_fn(state)

        with patch("eduagent.graph.instructor.run_instructor_turn", side_effect=fake_turn):
            # Answer the question, then quit on the next section
            result = runner.invoke(app, ["learn"], input="Caching is fast storage\nquit\n")

        assert result.exit_code == 0
        assert "Caching" in result.output
        assert "Section 1 complete" in result.output

        # Check progress was saved
        session = session_repo.get_active_session(profile.id)
        assert session is not None
        progress = session_repo.get_section_progress(session.id, 0)
        assert progress is not None
        assert progress.status == SectionStatus.COMPLETED

    def test_teach_and_fail_reteach(self, in_memory_db):
        """Fail → reteach → pass on second attempt."""
        profile, syllabus, session_repo = self._seed(in_memory_db)

        call_count = {"n": 0}
        teach_fn = _make_fake_turn("Caching explanation...", "What is cache?")
        fail_fn = _make_fake_eval("Not quite.", passed=False)
        pass_fn = _make_fake_eval("Correct!", passed=True)

        def fake_turn(state):
            call_count["n"] += 1
            if state.get("mode") == "evaluate":
                # First eval fails, second passes
                if call_count["n"] <= 2:
                    return fail_fn(state)
                return pass_fn(state)
            return teach_fn(state)

        with patch("eduagent.graph.instructor.run_instructor_turn", side_effect=fake_turn):
            # First answer wrong, then right, then quit
            result = runner.invoke(
                app, ["learn"], input="wrong answer\ncorrect answer\nquit\n"
            )

        assert result.exit_code == 0
        assert "Needs Review" in result.output
        assert "Section 1 complete" in result.output

    def test_quit_saves_session(self, in_memory_db):
        """Typing 'quit' saves progress and exits."""
        profile, syllabus, session_repo = self._seed(in_memory_db)

        teach_fn = _make_fake_turn("Lesson content...", "Question?")

        def fake_turn(state):
            return teach_fn(state)

        with patch("eduagent.graph.instructor.run_instructor_turn", side_effect=fake_turn):
            result = runner.invoke(app, ["learn"], input="quit\n")

        assert result.exit_code == 0
        assert "Session saved" in result.output

        # Session should still be active
        session = session_repo.get_active_session(profile.id)
        assert session is not None

    def test_complete_all_sections(self, in_memory_db):
        """Completing all sections shows congratulations."""
        profile, syllabus, session_repo = self._seed(in_memory_db)

        call_count = {"n": 0}
        teach_fn = _make_fake_turn("Teaching...", "Question?")
        pass_fn = _make_fake_eval("Correct!", passed=True)

        def fake_turn(state):
            call_count["n"] += 1
            if state.get("mode") == "evaluate":
                return pass_fn(state)
            return teach_fn(state)

        with patch("eduagent.graph.instructor.run_instructor_turn", side_effect=fake_turn):
            # Answer both sections correctly
            result = runner.invoke(app, ["learn"], input="answer 1\nanswer 2\n")

        assert result.exit_code == 0
        assert "Congratulations" in result.output

    def test_resume_session(self, in_memory_db):
        """Resuming a session starts from where the user left off."""
        profile, syllabus, session_repo = self._seed(in_memory_db)

        # Create an existing session at section 1 (already completed section 0)
        from eduagent.models.schemas import Session

        session = Session(
            user_profile_id=profile.id,
            syllabus_id=syllabus.id,
            current_section_index=1,
        )
        session_repo.save_session(session)

        teach_fn = _make_fake_turn("Load balancing...", "What is LB?")
        pass_fn = _make_fake_eval("Correct!", passed=True)

        def fake_turn(state):
            if state.get("mode") == "evaluate":
                return pass_fn(state)
            return teach_fn(state)

        with patch("eduagent.graph.instructor.run_instructor_turn", side_effect=fake_turn):
            result = runner.invoke(app, ["learn"], input="round-robin\n")

        assert result.exit_code == 0
        assert "Resuming" in result.output
        assert "Congratulations" in result.output
